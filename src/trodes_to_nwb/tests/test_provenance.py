import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import h5py
import pytest

from trodes_to_nwb import __version__, provenance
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


@pytest.fixture
def running_from(monkeypatch):
    """Make the records describe a given package directory, as if imported from it."""

    def _running_from(package_dir):
        code = {"version": __version__, **describe_git_checkout(package_dir)}
        monkeypatch.setattr(provenance, "_CODE", code)

    return _running_from


def test_checkout_is_described_by_its_head_commit(checkout):
    repo, package_dir = checkout
    keys = describe_git_checkout(package_dir)
    assert keys["commit"] == _git(repo, "rev-parse", "HEAD")
    assert keys["working_tree"] == "clean"
    assert datetime.fromisoformat(keys["commit_date"]).tzinfo is not None


def test_new_commit_is_described(checkout):
    repo, package_dir = checkout
    first = describe_git_checkout(package_dir)["commit"]
    (package_dir / "module.py").write_text("x = 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "--quiet", "-m", "second")
    second = describe_git_checkout(package_dir)["commit"]
    assert second != first
    assert second == _git(repo, "rev-parse", "HEAD")


def test_record_names_the_imported_code(checkout):
    """The checkout moves while the package is imported; the old code still runs."""
    repo, package_dir = checkout
    source = Path(provenance.__file__).read_text()
    (package_dir / "provenance.py").write_text(source)
    _git(repo, "add", ".")
    _git(repo, "commit", "--quiet", "-m", "second")
    imported = _git(repo, "rev-parse", "HEAD")
    script = (
        "import subprocess, sys; from package.provenance import conversion_record; "
        "subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@example.com', "
        "'-c', 'commit.gpgsign=false', 'commit', '-q', '--allow-empty', '-m', 'third'], "
        "check=True); print(conversion_record())"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=package_dir.parent,
        capture_output=True,
        text=True,
        check=True,
    )
    assert _git(repo, "rev-parse", "HEAD") != imported
    assert f"commit: {imported}" in result.stdout.split("\n")


def test_commit_date_is_when_the_commit_was_made(checkout, monkeypatch):
    """The committer's date, which a rebase or cherry-pick updates."""
    repo, package_dir = checkout
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2020-01-01T00:00:00+00:00")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2021-01-01T00:00:00+00:00")
    _git(repo, "commit", "--quiet", "--allow-empty", "-m", "second")
    commit_date = describe_git_checkout(package_dir)["commit_date"]
    assert datetime.fromisoformat(commit_date).year == 2021


def test_environment_does_not_choose_the_repository(checkout, tmp_path, monkeypatch):
    repo, package_dir = checkout
    commit = _git(repo, "rev-parse", "HEAD")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "other" / ".git"))
    assert describe_git_checkout(package_dir)["commit"] == commit


@pytest.mark.parametrize(
    "error", [FileNotFoundError("git"), subprocess.TimeoutExpired("git", 30)]
)
def test_no_git_keys_when_git_cannot_run(checkout, monkeypatch, error):
    def fail(command, **kwargs):
        raise error

    monkeypatch.setattr(subprocess, "run", fail)
    assert describe_git_checkout(checkout[1]) == {}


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


def test_conversion_record_format(checkout, running_from):
    running_from(checkout[1])
    header, pairs = _parse(conversion_record())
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


def test_conversion_record_without_a_checkout(tmp_path, running_from):
    running_from(tmp_path)
    _, pairs = _parse(conversion_record())
    assert pairs == [("version", __version__), ("provenance_format", "1")]


def test_update_record_is_appended_after_the_existing_text(
    tmp_path, checkout, running_from
):
    repo, package_dir = checkout
    running_from(package_dir)
    path = tmp_path / "file.nwb"
    original = "trodes_to_nwb 0.1.4"
    with h5py.File(path, "w") as f:
        dataset = f.create_dataset(
            SOURCE_SCRIPT_PATH, data=original, dtype=h5py.string_dtype()
        )
        dataset.attrs["file_name"] = "convert.py"

    with h5py.File(path, "r+") as f:
        append_update_record(f, "update_analog_data", ["/data/a/one.rec", "two.rec"])
        append_update_record(f, "update_electrodes_from_config", [])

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
        append_update_record(f, "update_analog_data", ["one.rec"])
    with h5py.File(path, "r") as f:
        header, pairs = _parse(f[SOURCE_SCRIPT_PATH][()].decode())
        assert f[SOURCE_SCRIPT_PATH].attrs["file_name"] == "trodes_to_nwb"
    assert header == PROVENANCE_HEADER
    assert dict(pairs)["update"] == "update_analog_data"
    assert dict(pairs)["update_version"] == __version__
