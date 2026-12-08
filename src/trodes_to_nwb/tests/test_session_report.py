import logging
from pathlib import Path

from trodes_to_nwb.convert import _warn_combined_rec_files
from trodes_to_nwb.data_scanner import get_file_info
from trodes_to_nwb.session_report import describe_sessions


def _touch(root: Path, names: list[str]) -> None:
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


EPOCH_1 = [
    "20250618_rat_01_s1/20250618_rat_01_s1.rec",
    "20250618_rat_01_s1/20250618_rat_01_s1.1.h264",
    "20250618_rat_01_s1/20250618_rat_01_s1.1.videoTimeStamps.cameraHWSync",
]
# a stray earlier attempt at epoch 2, renamed, in its own folder
EPOCH_2 = [
    "20250618_rat_02_r1/20250618_rat_02_r1.rec",
    "20250618_rat_02_r1_bad/20250618_rat_02_r1bad.rec",
]


def test_describe_sessions_lists_files_per_epoch(tmp_path):
    _touch(tmp_path, EPOCH_1 + EPOCH_2 + ["20250618_rat_metadata.yml"])

    report = describe_sessions(tmp_path).set_index("epoch")

    assert list(report.index) == [1, 2]
    assert report.loc[1, "files"] == sorted(EPOCH_1)
    assert report.loc[1, "n_rec"] == 1
    assert report.loc[1, "notes"] == ""
    assert report.loc[2, "tags"] == ["r1", "r1bad"]
    assert report.loc[2, "n_rec"] == 2
    assert report.loc[2, "n_folders"] == 2
    assert report.loc[2, "notes"] == "combines 2 .rec files; files in 2 folders"
    assert report.loc[2, "metadata"] == ["20250618_rat_metadata.yml"]


def test_describe_sessions_shows_same_name_copies_without_raising(tmp_path):
    copy = "aborted/20250618_rat_01_s1.rec"
    _touch(tmp_path, EPOCH_1 + [copy])

    report = describe_sessions(tmp_path)

    assert copy in report.loc[0, "files"]
    assert report.loc[0, "n_rec"] == 2


def test_describe_sessions_query_expression(tmp_path):
    _touch(tmp_path, EPOCH_1 + EPOCH_2)

    report = describe_sessions(tmp_path, query_expression="epoch == 2")

    assert list(report.epoch) == [2]


def test_warn_combined_rec_files(tmp_path, caplog):
    _touch(tmp_path, EPOCH_1 + EPOCH_2)
    logger = logging.getLogger("test_warn_combined_rec_files")

    with caplog.at_level(logging.WARNING, logger=logger.name):
        _warn_combined_rec_files(get_file_info(tmp_path), logger)

    assert len(caplog.records) == 1  # epoch 1 has a single .rec
    message = caplog.records[0].getMessage()
    assert message.startswith("WARNING: epoch 2 combines 2 .rec files")
    assert "20250618_rat_02_r1bad.rec" in message


def test_describe_sessions_ignores_symlinks_in_folder_count(tmp_path):
    # e.g. a DeepLabCut project folder of symlinks to the raw videos
    _touch(tmp_path, EPOCH_1)
    link = tmp_path / "dlc" / "videos" / "20250618_rat_01_s1.1.h264"
    link.parent.mkdir(parents=True)
    link.symlink_to(tmp_path / EPOCH_1[1])

    report = describe_sessions(tmp_path)

    assert report.loc[0, "n_folders"] == 1
    assert report.loc[0, "notes"] == ""
    assert "dlc/videos/20250618_rat_01_s1.1.h264" in report.loc[0, "files"]
