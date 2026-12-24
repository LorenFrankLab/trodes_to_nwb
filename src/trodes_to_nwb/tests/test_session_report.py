import logging
from pathlib import Path

import pytest

from trodes_to_nwb.convert import _warn_combined_rec_files
from trodes_to_nwb.data_scanner import check_for_duplicate_files, get_file_info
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
    assert report.loc[2, "notes"] == (
        "combines 2 .rec files; files in 2 folders; 2 tags"
    )
    assert report.loc[2, "metadata"] == ["20250618_rat_metadata.yml"]


def test_describe_sessions_raises_on_same_name_copies_like_create_nwbs(tmp_path):
    _touch(tmp_path, EPOCH_1 + ["aborted/20250618_rat_01_s1.rec"])
    with pytest.raises(ValueError) as expected:
        check_for_duplicate_files(get_file_info(tmp_path))

    with pytest.raises(ValueError) as raised:
        describe_sessions(tmp_path)

    assert str(raised.value) == str(expected.value)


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
    assert message.startswith("WARNING: epoch 2 has 2 .rec files")
    assert "20250618_rat_02_r1bad.rec" in message


def test_describe_sessions_drops_links_to_listed_files(tmp_path):
    # e.g. a DeepLabCut project folder of symlinks to the raw videos; the
    # conversion uses the linked file once, from its own folder
    _touch(tmp_path, EPOCH_1)
    link = tmp_path / "dlc" / "videos" / "20250618_rat_01_s1.1.h264"
    link.parent.mkdir(parents=True)
    link.symlink_to(tmp_path / EPOCH_1[1])

    report = describe_sessions(tmp_path)

    assert report.loc[0, "files"] == sorted(EPOCH_1)
    assert report.loc[0, "n_folders"] == 1
    assert report.loc[0, "notes"] == "0 metadata files"


def test_describe_sessions_counts_folders_of_symlinked_files(tmp_path):
    # a data folder made of links to recordings stored elsewhere, with a
    # second .rec for epoch 1 in a subfolder
    raw = tmp_path / "raw"
    _touch(raw, EPOCH_1 + EPOCH_2)
    data = tmp_path / "data"
    links = {Path(name).name: raw / name for name in EPOCH_1}
    links["sub/20250618_rat_01_s2.rec"] = raw / EPOCH_2[0]
    for name, target in links.items():
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        (data / name).symlink_to(target)

    report = describe_sessions(data)

    assert report.loc[0, "files"] == sorted(links)
    assert report.loc[0, "n_folders"] == 2
    assert report.loc[0, "notes"] == (
        "combines 2 .rec files; files in 2 folders; 2 tags; 0 metadata files"
    )


def test_describe_sessions_notes_what_a_session_lacks(tmp_path):
    _touch(
        tmp_path,
        EPOCH_1
        + [
            "20250618_rat_metadata.yml",
            # a second attempt's camera file, in the same folder as epoch 1
            "20250618_rat_01_s1/20250618_rat_01_s1bad.1.h264",
            # epoch without a recording
            "20250618_rat_03_s2.1.h264",
            # two metadata files
            "20250619_rat_01_s1.rec",
            "20250619_rat_metadata.yml",
            "20250619_rat_metadata2.yml",
            # metadata only
            "20250620_rat_metadata.yml",
        ],
    )

    report = describe_sessions(tmp_path).set_index(["date", "epoch"])

    assert report.notes.to_dict() == {
        (20250618, 1): "2 tags",
        (20250618, 3): "no .rec file",
        (20250619, 1): "2 metadata files",
        (20250620, 1): "no .rec file",
    }
    # each session has its own metadata
    assert report.loc[(20250618, 1), "metadata"] == ["20250618_rat_metadata.yml"]


def test_describe_sessions_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="no_such_folder"):
        describe_sessions(tmp_path / "no_such_folder")
