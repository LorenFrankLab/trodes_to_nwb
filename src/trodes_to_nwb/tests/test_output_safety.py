"""Output-safety tests for create_nwbs (#174)."""

import errno
import os
import stat

import pytest
from pynwb import NWBHDF5IO

from trodes_to_nwb import convert
from trodes_to_nwb.convert import create_nwbs
from trodes_to_nwb.tests.utils import data_path, session_file_info

# Permission bits are advisory for the superuser, so a read-only directory is
# still writable when the suite runs as root (common in CI containers).
_is_root = getattr(os, "geteuid", lambda: 1)() == 0


@pytest.fixture
def two_sessions(monkeypatch):
    """Two sessions whose outputs are rat20230101.nwb and rat20230102.nwb.

    Fails the test if any conversion work starts, serial or parallel.
    """
    file_info = session_file_info([20230101, 20230102])
    monkeypatch.setattr(convert, "get_file_info", lambda path: file_info)
    monkeypatch.setattr(
        convert, "_create_nwb", lambda *a, **k: pytest.fail("conversion started")
    )
    monkeypatch.setattr(
        convert, "Client", lambda *a, **k: pytest.fail("dask cluster started")
    )


def test_create_nwbs_existing_output_fails_only_that_session(tmp_path, monkeypatch):
    existing = tmp_path / "rat20230101.nwb"
    existing.write_text("")
    file_info = session_file_info([20230101, 20230102])
    monkeypatch.setattr(convert, "get_file_info", lambda path: file_info)

    def conversion_started(*args, **kwargs):
        raise RuntimeError("conversion started")

    monkeypatch.setattr(convert, "check_file_timing", conversion_started)

    with pytest.raises(RuntimeError, match="2 of 2 session") as excinfo:
        create_nwbs(path=tmp_path, output_dir=str(tmp_path))

    message = str(excinfo.value)
    # the session with an output is refused before any conversion work ...
    assert (
        f"(20230101, 'rat'): FileExistsError: Output file already exists: {existing}"
        in message
    )
    # ... and does not stop the next session from converting
    assert "(20230102, 'rat'): RuntimeError: conversion started" in message
    assert existing.read_text() == ""  # untouched


def test_create_nwbs_overwrite_true_converts_existing_output(tmp_path, monkeypatch):
    (tmp_path / "rat20230101.nwb").write_text("")
    file_info = session_file_info([20230101])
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


def test_create_nwbs_refuses_output_dir_that_is_a_file(tmp_path, two_sessions):
    out = tmp_path / "not_a_dir"
    out.write_text("")

    with pytest.raises(NotADirectoryError, match="not a directory") as excinfo:
        create_nwbs(path=tmp_path, output_dir=str(out))

    assert str(out) in str(excinfo.value)
    assert out.read_text() == ""  # untouched


def test_create_nwbs_reports_uncreatable_output_dir(tmp_path, two_sessions, mocker):
    # e.g. a path on a read-only filesystem: mkdir raises a bare OSError (EROFS),
    # which must surface as the documented PermissionError naming the path.
    out = tmp_path / "new"
    mocker.patch.object(
        convert.Path,
        "mkdir",
        side_effect=OSError(errno.EROFS, "Read-only file system", str(out)),
    )

    with pytest.raises(PermissionError, match="not writable") as excinfo:
        create_nwbs(path=tmp_path, output_dir=str(out))

    assert str(out) in str(excinfo.value)


# --- end-to-end on the sample session: the file only appears once complete ---

_SAMPLE_OUTPUT = "sample20230622.nwb"


def _convert_sample(output_dir, **kwargs):
    exclude_reconfig_yaml = data_path / "20230622_sample_metadataProbeReconfig.yml"
    create_nwbs(
        path=data_path,
        output_dir=str(output_dir),
        fs_gui_dir=data_path,
        n_workers=1,
        query_expression=(
            f"animal == 'sample' and full_path != '{exclude_reconfig_yaml}'"
        ),
        **kwargs,
    )


def _assert_no_partial_files(output_dir):
    leftovers = [p.name for p in output_dir.iterdir() if p.name.startswith(".")]
    assert leftovers == []


def test_failed_write_leaves_no_output_and_rerun_succeeds(tmp_path, mocker):
    real_write = NWBHDF5IO.write

    def write_then_crash(self, *args, **kwargs):
        real_write(self, *args, **kwargs)  # bytes are on disk...
        raise OSError(errno.ENOSPC, "No space left on device")  # ...then it fails

    patch = mocker.patch.object(NWBHDF5IO, "write", write_then_crash)
    with pytest.raises(RuntimeError, match="1 of 1 session"):
        _convert_sample(tmp_path)

    assert not (tmp_path / _SAMPLE_OUTPUT).exists()
    _assert_no_partial_files(tmp_path)

    # The rerun must not be blocked by the failed attempt (overwrite=False).
    mocker.stop(patch)
    _convert_sample(tmp_path)

    with NWBHDF5IO(tmp_path / _SAMPLE_OUTPUT, "r") as io:
        assert io.read().subject is not None
    assert (tmp_path / "sample20230622_nwbinspector_report.txt").exists()
    _assert_no_partial_files(tmp_path)


@pytest.mark.parametrize("overwrite", [False, True])
def test_output_created_by_another_job_mid_conversion(tmp_path, mocker, overwrite):
    # The session's existence check passes, then another job writes the same output
    # while this one is still converting.
    output_path = tmp_path / _SAMPLE_OUTPUT
    real_add_position = convert.add_position

    def other_job_writes_output(*args, **kwargs):
        output_path.write_text("other job")
        return real_add_position(*args, **kwargs)

    mocker.patch.object(convert, "add_position", other_job_writes_output)

    if overwrite:
        _convert_sample(tmp_path, overwrite=True)
        with NWBHDF5IO(output_path, "r") as io:
            assert io.read().subject is not None
    else:
        with pytest.raises(RuntimeError) as excinfo:
            _convert_sample(tmp_path)
        cause = excinfo.value.__cause__
        assert isinstance(cause, FileExistsError)
        assert str(output_path) in str(cause)
        assert output_path.read_text() == "other job"  # not replaced
    _assert_no_partial_files(tmp_path)


def test_create_nwbs_checks_output_dir_before_scanning_input(tmp_path, monkeypatch):
    not_a_dir = tmp_path / "out.nwb"
    not_a_dir.write_text("")
    monkeypatch.setattr(
        convert, "get_file_info", lambda path: pytest.fail("input folder scanned")
    )

    with pytest.raises(NotADirectoryError):
        create_nwbs(path=tmp_path, output_dir=str(not_a_dir))


def test_create_nwb_refuses_existing_output_before_converting(tmp_path, monkeypatch):
    # An existing output is refused before any of the session's conversion work.
    (tmp_path / "rat20230101.nwb").write_text("")
    monkeypatch.setattr(
        convert, "check_file_timing", lambda *a, **k: pytest.fail("conversion started")
    )

    with pytest.raises(FileExistsError, match="overwrite=True"):
        convert._create_nwb(
            (20230101, "rat"),
            session_file_info([20230101]),
            output_dir=str(tmp_path),
        )


def test_create_nwbs_requires_output_dir(tmp_path):
    # No default: a forgotten output_dir must not fall back to a shared folder.
    with pytest.raises(TypeError, match="output_dir"):
        create_nwbs(path=tmp_path)


def test_create_nwb_requires_output_dir():
    with pytest.raises(TypeError, match="output_dir"):
        convert._create_nwb((20230101, "rat"), session_file_info([20230101]))


def test_refused_rerun_keeps_the_log_of_the_earlier_conversion(tmp_path, monkeypatch):
    # The log is in the current folder and is opened with mode "w".
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "rat20230101_convert.log"
    log.write_text("log of the finished conversion")
    (tmp_path / "rat20230101.nwb").write_text("")

    with pytest.raises(FileExistsError, match="overwrite=True"):
        convert._create_nwb(
            (20230101, "rat"),
            session_file_info([20230101]),
            output_dir=str(tmp_path),
        )

    assert log.read_text() == "log of the finished conversion"
