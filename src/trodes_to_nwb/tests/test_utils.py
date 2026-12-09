import os

from trodes_to_nwb.tests.utils import sync_tracked_files


def test_sync_tracked_files_refreshes_stale_copy(tmp_path):
    """A destination copy whose content differs is replaced, even if newer."""
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    (source / "metadata.yml").write_text("new")
    stale = destination / "metadata.yml"
    stale.write_text("old")
    source_mtime = os.stat(source / "metadata.yml").st_mtime
    os.utime(stale, (source_mtime + 100, source_mtime + 100))

    sync_tracked_files(source, destination)

    assert stale.read_text() == "new"


def test_sync_tracked_files_copies_missing_and_keeps_identical(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    (source / "missing.yml").write_text("a")
    (source / "same.yml").write_text("b")
    (destination / "same.yml").write_text("b")
    os.utime(destination / "same.yml", (0, 0))
    (destination / "untracked.rec").write_text("data")

    sync_tracked_files(source, destination)

    assert (destination / "missing.yml").read_text() == "a"
    assert os.stat(destination / "same.yml").st_mtime == 0  # not rewritten
    assert (destination / "untracked.rec").read_text() == "data"


def test_sync_tracked_files_replaces_symlink_without_writing_through(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    (source / "metadata.yml").write_text("new")
    shared = tmp_path / "shared_metadata.yml"
    shared.write_text("old")
    (destination / "metadata.yml").symlink_to(shared)

    sync_tracked_files(source, destination)

    assert not (destination / "metadata.yml").is_symlink()
    assert (destination / "metadata.yml").read_text() == "new"
    assert shared.read_text() == "old"
