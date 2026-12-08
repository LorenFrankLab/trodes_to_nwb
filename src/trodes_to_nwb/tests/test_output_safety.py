"""Output-safety tests for create_nwbs (#174)."""

import os
import stat

import pandas as pd
import pytest

from trodes_to_nwb import convert
from trodes_to_nwb.convert import create_nwbs

# Permission bits are advisory for the superuser, so a read-only directory is
# still writable when the suite runs as root (common in CI containers).
_is_root = getattr(os, "geteuid", lambda: 1)() == 0


@pytest.fixture
def two_sessions(monkeypatch):
    """Two sessions whose outputs are rat20230101.nwb and rat20230102.nwb.

    Fails the test if any conversion work starts, serial or parallel.
    """
    file_info = pd.DataFrame({"date": [20230101, 20230102], "animal": ["rat", "rat"]})
    monkeypatch.setattr(convert, "get_file_info", lambda path: file_info)
    monkeypatch.setattr(
        convert, "_create_nwb", lambda *a, **k: pytest.fail("conversion started")
    )
    monkeypatch.setattr(
        convert, "Client", lambda *a, **k: pytest.fail("dask cluster started")
    )


@pytest.mark.parametrize("n_workers", [1, 2])
def test_create_nwbs_refuses_existing_output_before_converting(
    tmp_path, two_sessions, n_workers
):
    existing = tmp_path / "rat20230101.nwb"
    existing.write_text("")

    with pytest.raises(FileExistsError, match="overwrite=True") as excinfo:
        create_nwbs(path=tmp_path, output_dir=str(tmp_path), n_workers=n_workers)

    message = str(excinfo.value)
    assert str(existing) in message
    assert "rat20230102.nwb" not in message  # only existing files are listed
    assert existing.read_text() == ""  # untouched


def test_create_nwbs_overwrite_true_converts_existing_output(tmp_path, monkeypatch):
    (tmp_path / "rat20230101.nwb").write_text("")
    file_info = pd.DataFrame({"date": [20230101], "animal": ["rat"]})
    monkeypatch.setattr(convert, "get_file_info", lambda path: file_info)
    converted = []
    monkeypatch.setattr(
        convert, "_create_nwb", lambda session, *a, **k: converted.append(session)
    )

    create_nwbs(path=tmp_path, output_dir=str(tmp_path), overwrite=True)

    assert converted == [(20230101, "rat")]


def test_create_nwbs_creates_missing_output_dir(tmp_path):
    out = tmp_path / "new" / "nested"
    # empty source dir -> no sessions to convert, but the output dir is still
    # created up front so a bad path fails before any conversion work.
    create_nwbs(path=tmp_path, output_dir=str(out))
    assert out.is_dir()


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission semantics")
@pytest.mark.skipif(_is_root, reason="root bypasses directory permissions")
def test_create_nwbs_refuses_non_writable_output_dir(tmp_path):
    # An existing read-only output_dir passes mkdir(exist_ok=True) but cannot be
    # written to; the create/delete probe must catch this up front rather than
    # after a full conversion.
    out = tmp_path / "readonly"
    out.mkdir()
    os.chmod(out, stat.S_IRUSR | stat.S_IXUSR)  # read + execute, no write
    try:
        with pytest.raises(PermissionError, match="not writable"):
            create_nwbs(path=tmp_path, output_dir=str(out))
    finally:
        os.chmod(out, stat.S_IRWXU)
