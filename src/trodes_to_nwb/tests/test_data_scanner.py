from pathlib import Path

import pytest

from trodes_to_nwb.convert import create_nwbs
from trodes_to_nwb.data_scanner import (
    check_for_duplicate_files,
    drop_same_file_duplicates,
    get_file_info,
)

SESSION_FILES = [
    "20250618_rat_01_r1.rec",
    "20250618_rat_01_r1.1.h264",
    "20250618_rat_01_r1.1.videoTimeStamps.cameraHWSync",
    "20250618_rat_01_r1.1.videoPositionTracking",
    "20250618_rat_01_r1.stateScriptLog",
]


def _touch(directory: Path, names: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).touch()


def test_duplicate_files_in_subdirectory_raise(tmp_path):
    _touch(tmp_path, SESSION_FILES)
    _touch(tmp_path / "aborted_attempt", ["20250618_rat_01_r1.rec"])

    with pytest.raises(ValueError, match="aborted_attempt") as excinfo:
        check_for_duplicate_files(get_file_info(tmp_path))

    message = str(excinfo.value)
    assert str(tmp_path / "20250618_rat_01_r1.rec") in message
    assert str(tmp_path / "aborted_attempt" / "20250618_rat_01_r1.rec") in message
    # files that are not duplicated are not reported
    assert "h264" not in message


def test_duplicate_trackgeometry_files_pass(tmp_path):
    # Trodes can leave both names; they parse to the same session key, but the
    # converter never reads .trackgeometry files from the session file list
    _touch(
        tmp_path,
        SESSION_FILES
        + [
            "20250618_rat_01_r1.1.trackgeometry",
            "20250618_rat_01_r1.1.trackgeometry.trackgeometry",
        ],
    )

    check_for_duplicate_files(get_file_info(tmp_path))


def test_all_duplicate_groups_are_reported(tmp_path):
    duplicated = ["20250618_rat_01_r1.rec", "20250618_rat_01_r1.1.h264"]
    _touch(tmp_path / "a", duplicated)
    _touch(tmp_path / "b", duplicated)

    with pytest.raises(ValueError) as excinfo:
        check_for_duplicate_files(get_file_info(tmp_path))

    message = str(excinfo.value)
    for folder in ["a", "b"]:
        for name in duplicated:
            assert str(tmp_path / folder / name) in message


def test_unique_files_pass(tmp_path):
    _touch(tmp_path, SESSION_FILES)
    _touch(
        tmp_path / "other",
        [
            "20250618_rat_02_r1.rec",  # same tag, different epoch
            "20250618_rat_01_s1.rec",  # same epoch, different tag
            "20250618_rat_01_r1.2.h264",  # same epoch and tag, different camera
        ],
    )

    check_for_duplicate_files(get_file_info(tmp_path))


def test_metadata_yml_files_are_not_checked(tmp_path):
    # metadata files are checked separately (exactly one per session) during
    # conversion, and their names do not map to a unique key here
    _touch(tmp_path, ["20250618_rat_metadata.yml", "20250618_rat_metadataOld.yml"])

    check_for_duplicate_files(get_file_info(tmp_path))


def test_create_nwbs_raises_on_duplicate_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # conversion writes its log to the cwd
    # no .rec: an empty one would make header parsing hang if the check
    # were bypassed, instead of failing the test
    files = [name for name in SESSION_FILES if not name.endswith(".rec")]
    _touch(tmp_path, files + ["20250618_rat_metadata.yml"])
    _touch(tmp_path / "aborted_attempt", ["20250618_rat_01_r1.1.h264"])

    with pytest.raises(ValueError, match="aborted_attempt"):
        create_nwbs(tmp_path, output_dir=str(tmp_path / "out"))


def test_links_to_the_same_file_are_not_duplicates(tmp_path):
    # e.g. a DeepLabCut project folder of symlinks to the raw videos
    _touch(tmp_path, SESSION_FILES)
    link = tmp_path / "dlc" / "videos" / "20250618_rat_01_r1.1.h264"
    link.parent.mkdir(parents=True)
    link.symlink_to(tmp_path / "20250618_rat_01_r1.1.h264")

    # get_file_info repeats its row labels, so rows cannot be told apart by them
    file_info = get_file_info(tmp_path)
    file_info = drop_same_file_duplicates(file_info.set_axis([0] * len(file_info)))

    check_for_duplicate_files(file_info)
    videos = file_info[file_info.file_extension == ".h264"].full_path
    assert list(videos) == [str(tmp_path / "20250618_rat_01_r1.1.h264")]
    assert len(file_info) == len(SESSION_FILES)


def test_links_under_another_epochs_name_are_kept(tmp_path):
    """Both links of epoch 2 lead to epoch 1's file by mistake. Epoch 2 must not
    vanish from the session; the check of the start times then raises."""
    raw = tmp_path / "raw"
    _touch(raw, ["original.rec"])
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        for epoch in ("01", "02"):
            link = tmp_path / folder / f"20250618_rat_{epoch}_r1.rec"
            link.symlink_to(raw / "original.rec")

    file_info = get_file_info(tmp_path)
    kept = drop_same_file_duplicates(file_info[file_info.animal == "rat"])

    assert sorted(kept.epoch) == [1, 2]
