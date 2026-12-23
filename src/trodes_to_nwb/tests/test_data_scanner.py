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
]
# the converter does not read these
NOT_READ = ["20250618_rat_01_r1.stateScriptLog", "20250618_rat_01_r1.1.videoTimeStamps"]
VIDEO = "20250618_rat_01_r1.1.h264"


def _touch(directory: Path, names: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).touch()


def _link(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)


def test_all_duplicates_are_reported(tmp_path):
    _touch(tmp_path, [*SESSION_FILES, "20250618_rat_02_r1.rec"])
    _touch(tmp_path / "aborted_attempt", SESSION_FILES)

    with pytest.raises(ValueError) as excinfo:
        check_for_duplicate_files(get_file_info(tmp_path))

    message = str(excinfo.value)
    for folder in [tmp_path, tmp_path / "aborted_attempt"]:
        for name in SESSION_FILES:
            assert str(folder / name) in message
    # files that are not duplicated are not reported
    assert "20250618_rat_02_r1.rec" not in message


@pytest.mark.parametrize(
    "names",
    [
        [
            "20250618_rat_02_r1.rec",  # same tag, different epoch
            "20250618_rat_01_s1.rec",  # same epoch, different tag
            "20250618_rat_01_r1.2.h264",  # same epoch and tag, different camera
        ],
        NOT_READ,
        # Trodes can leave both names, and the converter reads neither
        [
            "20250618_rat_01_r1.1.trackgeometry",
            "20250618_rat_01_r1.1.trackgeometry.trackgeometry",
        ],
        # the conversion itself requires exactly one per session
        ["20250618_rat_metadata.yml", "20250618_rat_metadataOld.yml"],
    ],
    ids=["unique", "not_read", "trackgeometry", "metadata"],
)
def test_files_that_do_not_conflict_pass(tmp_path, names):
    _touch(tmp_path, SESSION_FILES + NOT_READ)
    _touch(tmp_path / "other", names)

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


def test_epoch_1_and_01_are_the_same_session_file(tmp_path):
    _touch(tmp_path, ["20250618_rat_1_r1.rec", "20250618_rat_01_r1.rec"])
    with pytest.raises(ValueError, match="multiple files"):
        check_for_duplicate_files(get_file_info(tmp_path))


def test_create_nwbs_drops_links_and_checks_each_session_alone(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # conversion writes its log to the cwd
    first, second = "20250618_rat_01_r1.rec", "20250619_rat_01_r1.rec"
    _touch(tmp_path / "raw", [first, second])
    _link(tmp_path / "links" / first, tmp_path / "raw" / first)
    _touch(tmp_path / "aborted", [second])

    def stop(rec_paths, logger):
        raise InterruptedError(*rec_paths)

    # the first thing a conversion does with its .rec files
    monkeypatch.setattr("trodes_to_nwb.convert.check_file_timing", stop)
    # the first session gets this far, with its one file, despite the second's copies
    with pytest.raises(InterruptedError) as excinfo:
        create_nwbs(tmp_path, output_dir=str(tmp_path / "out"))
    assert excinfo.value.args == (str(tmp_path / "raw" / first),)


def test_links_to_the_same_file_are_not_duplicates(tmp_path):
    # e.g. a DeepLabCut project folder of symlinks to the raw videos
    _touch(tmp_path, SESSION_FILES)
    _link(tmp_path / "dlc" / "videos" / VIDEO, tmp_path / VIDEO)

    # get_file_info repeats its row labels, so rows cannot be told apart by them
    file_info = get_file_info(tmp_path)
    file_info = drop_same_file_duplicates(file_info.set_axis([0] * len(file_info)))

    check_for_duplicate_files(file_info)
    videos = file_info[file_info.file_extension == ".h264"].full_path
    assert list(videos) == [str(tmp_path / VIDEO)]
    assert len(file_info) == len(SESSION_FILES)


def test_real_file_is_kept_when_its_link_is_listed_first(tmp_path):
    _touch(tmp_path / "raw", [VIDEO])
    _link(tmp_path / VIDEO, tmp_path / "raw" / VIDEO)
    file_info = get_file_info(tmp_path)
    paths = [str(tmp_path / VIDEO), str(tmp_path / "raw" / VIDEO)]
    file_info = file_info.set_index("full_path").loc[paths].reset_index()

    kept = drop_same_file_duplicates(file_info)

    assert list(kept.full_path) == [str(tmp_path / "raw" / VIDEO)]


@pytest.mark.parametrize("targets, n_kept", [("xx", 1), ("xy", 2)])
def test_links_to_files_outside_the_folder(tmp_path, targets, n_kept):
    for folder, target in zip("ab", targets, strict=True):
        _touch(tmp_path / target, [VIDEO])
        _link(tmp_path / "data" / folder / VIDEO, tmp_path / target / VIDEO)

    assert len(drop_same_file_duplicates(get_file_info(tmp_path / "data"))) == n_kept


def test_link_to_a_different_recording_is_a_duplicate(tmp_path):
    _touch(tmp_path / "data", [VIDEO])
    _touch(tmp_path / "aborted", [VIDEO])
    _link(tmp_path / "data" / "sub" / VIDEO, tmp_path / "aborted" / VIDEO)

    file_info = drop_same_file_duplicates(get_file_info(tmp_path / "data"))

    with pytest.raises(ValueError, match="multiple files"):
        check_for_duplicate_files(file_info)


def test_links_under_another_epochs_name_are_kept(tmp_path):
    """Both links of epoch 2 lead to epoch 1's file by mistake. Epoch 2 must not
    vanish from the session; the check of the start times then raises."""
    raw = tmp_path / "raw"
    _touch(raw, ["original.rec"])
    for folder in ("a", "b"):
        for epoch in ("01", "02"):
            link = tmp_path / folder / f"20250618_rat_{epoch}_r1.rec"
            _link(link, raw / "original.rec")

    file_info = get_file_info(tmp_path)
    kept = drop_same_file_duplicates(file_info[file_info.animal == "rat"])

    assert sorted(kept.epoch) == [1, 2]
