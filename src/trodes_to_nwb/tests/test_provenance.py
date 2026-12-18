import re
import subprocess
from datetime import datetime

import h5py
import pytest

from trodes_to_nwb import __version__
from trodes_to_nwb.provenance import (
    PROVENANCE_HEADER,
    SOURCE_SCRIPT_PATH,
    append_update_record,
    conversion_record,
    describe_git_checkout,
)

KEY_VALUE_LINE = re.compile(r"^([a-z_]+): (.*)$")


def _git(repo, *arguments):
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            *arguments,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _parse(record):
    """Parse a record into its header and an ordered list of (key, value)."""
    header, *lines = record.split("\n")
    pairs = []
    for line in lines:
        match = KEY_VALUE_LINE.match(line)
        assert match, f"not a key: value line: {line!r}"
        pairs.append(match.groups())
    return header, pairs


@pytest.fixture
def checkout(tmp_path):
    """A git checkout holding a tracked package, with one commit."""
    repo = tmp_path / "repo"
    package_dir = repo / "src" / "package"
    package_dir.mkdir(parents=True)
    (package_dir / "__init__.py").write_text("")
    _git(repo, "init", "--quiet")
    _git(repo, "add", ".")
    _git(repo, "commit", "--quiet", "-m", "first")
    return repo, package_dir


def test_checkout_is_described_by_its_head_commit(checkout):
    repo, package_dir = checkout
    keys = describe_git_checkout(package_dir)
    assert keys["commit"] == _git(repo, "rev-parse", "HEAD")
    assert keys["working_tree"] == "clean"
    assert datetime.fromisoformat(keys["commit_date"]).tzinfo is not None


def test_record_follows_the_checkout_to_a_new_commit(checkout):
    """The installed version stays the same when a checkout moves; the commit must not."""
    repo, package_dir = checkout
    first = describe_git_checkout(package_dir)["commit"]
    (package_dir / "module.py").write_text("x = 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "--quiet", "-m", "second")
    second = describe_git_checkout(package_dir)["commit"]
    assert second != first
    assert second == _git(repo, "rev-parse", "HEAD")
    assert f"commit: {second}" in conversion_record(package_dir).split("\n")


def test_changed_tracked_file_marks_the_tree_modified(checkout):
    _, package_dir = checkout
    (package_dir / "__init__.py").write_text("x = 1\n")
    assert describe_git_checkout(package_dir)["working_tree"] == "modified"


def test_untracked_file_leaves_the_tree_clean(checkout):
    repo, package_dir = checkout
    (repo / "converted.nwb").write_text("output of a conversion")
    assert describe_git_checkout(package_dir)["working_tree"] == "clean"


def test_package_outside_a_checkout_has_no_git_keys(tmp_path):
    assert describe_git_checkout(tmp_path) == {}


def test_untracked_package_inside_a_checkout_has_no_git_keys(checkout):
    """An install that sits in another project's repository is not that project's code."""
    repo, _ = checkout
    installed = repo / "venv" / "site-packages" / "package"
    installed.mkdir(parents=True)
    (installed / "__init__.py").write_text("")
    assert describe_git_checkout(installed) == {}


def test_unreadable_checkout_warns_and_has_no_git_keys(checkout, monkeypatch, caplog):
    """git refuses a checkout owned by another user; the record must not fail silently."""
    _, package_dir = checkout

    def refuse(command, **kwargs):
        return subprocess.CompletedProcess(
            command,
            128,
            stdout="",
            stderr="fatal: detected dubious ownership in repository at '/shared'",
        )

    monkeypatch.setattr(subprocess, "run", refuse)
    with caplog.at_level("WARNING", logger="convert"):
        assert describe_git_checkout(package_dir) == {}
    assert "dubious ownership" in caplog.text
    assert str(package_dir) in caplog.text


def test_conversion_record_format(checkout):
    _, package_dir = checkout
    header, pairs = _parse(conversion_record(package_dir))
    assert header == PROVENANCE_HEADER
    assert [key for key, _ in pairs] == [
        "version",
        "commit",
        "commit_date",
        "working_tree",
        "provenance_format",
    ]
    assert dict(pairs)["version"] == __version__
    assert dict(pairs)["provenance_format"] == "1"


def test_conversion_record_without_a_checkout(tmp_path):
    _, pairs = _parse(conversion_record(tmp_path))
    assert pairs == [("version", __version__), ("provenance_format", "1")]


def test_update_record_is_appended_after_the_existing_text(tmp_path, checkout):
    repo, package_dir = checkout
    path = tmp_path / "file.nwb"
    original = "trodes_to_nwb 0.1.4"
    with h5py.File(path, "w") as f:
        dataset = f.create_dataset(
            SOURCE_SCRIPT_PATH, data=original, dtype=h5py.string_dtype()
        )
        dataset.attrs["file_name"] = "convert.py"

    with h5py.File(path, "r+") as f:
        append_update_record(
            f, "update_analog_data", ["/data/a/one.rec", "two.rec"], package_dir
        )
        append_update_record(f, "update_electrodes_from_config", [], package_dir)

    with h5py.File(path, "r") as f:
        text = f[SOURCE_SCRIPT_PATH][()].decode()
        assert f[SOURCE_SCRIPT_PATH].attrs["file_name"] == "convert.py"
    header, pairs = _parse(text)
    assert header == original
    commit = _git(repo, "rev-parse", "HEAD")
    first, second = pairs[:7], pairs[7:]
    assert [key for key, _ in first] == [
        "update",
        "update_date",
        "update_version",
        "update_commit",
        "update_commit_date",
        "update_working_tree",
        "update_inputs",
    ]
    assert dict(first)["update"] == "update_analog_data"
    assert dict(first)["update_commit"] == commit
    # names only: the directory of an input is not recorded
    assert dict(first)["update_inputs"] == "one.rec, two.rec"
    assert datetime.fromisoformat(dict(first)["update_date"]).tzinfo is not None
    assert dict(second)["update"] == "update_electrodes_from_config"


def test_update_record_on_a_file_with_no_source_script(tmp_path):
    path = tmp_path / "file.nwb"
    with h5py.File(path, "w") as f:
        f.create_group("general")
        append_update_record(f, "update_analog_data", ["one.rec"], tmp_path)
    with h5py.File(path, "r") as f:
        header, pairs = _parse(f[SOURCE_SCRIPT_PATH][()].decode())
        assert f[SOURCE_SCRIPT_PATH].attrs["file_name"] == "trodes_to_nwb"
    assert header == PROVENANCE_HEADER
    assert dict(pairs)["update"] == "update_analog_data"
    assert dict(pairs)["update_version"] == __version__
