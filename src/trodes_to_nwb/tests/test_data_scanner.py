"""Filename-parsing robustness tests for ``data_scanner``.

Filename parsing uses a strict token split: animal names may not contain ``_``.
A Trodes-written file (``.rec``, ``.h264``, position, sync, statescript,
``.videoTimeStamps``) that does not follow the naming convention aborts the
scan with an error listing every such file, rather than being silently
skipped. Files of extensions shared with non-session files (``.yml`` probe and
device configs, ``.trackgeometry``, ``.mp4`` from other tools) are skipped and
logged instead. The scanner only reads file *names*, so empty placeholder files
are sufficient.
"""

import logging
from pathlib import Path

import pytest

from trodes_to_nwb.data_scanner import _process_path, get_file_info


@pytest.mark.parametrize(
    "bad_name",
    [
        "notadate_sample_01_a1.rec",  # non-integer date
        "2023O622_sample_01_a1.rec",  # letter O typed for a zero
        "20260610sample_03_r2.rec",  # missing underscore after the date
        "2026061sample_03_r2.rec",  # 7-digit date, missing underscore
        "behavior_only.rec",  # no convention at all
        "20230622_sample_xx_s1.1.h264",  # non-integer epoch
        "20230622_sample_01_s1.x.videoTimeStamps",  # non-integer camera index
        "camera.cameraHWSync",
        "20230622_sample_01.stateScriptLog",  # missing tag
    ],
)
def test_misnamed_trodes_file_raises(bad_name, tmp_path):
    # A Trodes-written file that does not parse would be silently left out of
    # the conversion, so the scan stops and names it.
    (tmp_path / "20230622_sample_01_a1.rec").touch()
    (tmp_path / "20230622_sample_metadata.yml").touch()
    (tmp_path / bad_name).touch()
    with pytest.raises(ValueError, match="naming convention") as excinfo:
        get_file_info(tmp_path)
    assert bad_name in str(excinfo.value)


def test_video_camera_suffix_parses(tmp_path):
    # Use camera 2 (not 1): tag_index for camera 1 is indistinguishable from the
    # default, so a ".2" suffix is what proves the index is actually extracted.
    (tmp_path / "20230622_sample_01_s1.2.h264").touch()

    df = get_file_info(tmp_path)

    row = df.iloc[0]
    assert row.epoch == 1
    assert row.tag == "s1"
    assert row.tag_index == 2


@pytest.mark.parametrize(
    "bad_name",
    [
        "randomfile.rec",
        "notadate_sample_01_a1.rec",
        "x_y_z.yml",
        "20230622_metadata.yml",  # .yml: 2 tokens, needs 3 (too few)
        "20230622_01_a1.rec",  # data: 3 tokens, needs 4 (too few)
        "20230622_my_rat_metadata.yml",  # .yml: 4 tokens, needs 3 (too many)
        "20230622_my_rat_01_r1.rec",  # data: 5 tokens, needs 4 (too many)
        "20230622__01_a1.rec",  # empty animal name
        "20230622__metadata.yml",
    ],
)
def test_unparseable_names_return_none(bad_name):
    assert _process_path(Path(bad_name)) is None


def test_nonconforming_shared_files_are_skipped_and_logged(tmp_path, caplog):
    # Probe configs, fsgui track geometry and .mp4 videos of other tools (e.g.
    # DeepLabCut) share the folders. A missing metadata file is caught later, by
    # the "exactly one metadata file per session" check.
    kept = {"20230622_sample_01_a1.rec", "20230622_sample_metadata.yml"}
    skipped = {
        "tetrode_12.5.yml",
        "20230622_metadata.yml",
        "20230622__metadata.yml",
        "fsgui_geometry.trackgeometry",
        "small_robot_3_frame.mp4",
        "20230622_sample_01_a1DLC_labeled.mp4",
    }
    for name in kept | skipped:
        (tmp_path / name).touch()
    with caplog.at_level(logging.INFO, logger="convert"):
        df = get_file_info(tmp_path)

    assert {Path(p).name for p in df.full_path} == kept
    # one INFO line for each file, and one WARNING with all of them
    infos, warnings = (
        [r.message for r in caplog.records if r.levelno == level]
        for level in (logging.INFO, logging.WARNING)
    )
    assert len(infos) == len(skipped)
    assert len(warnings) == 1
    for name in skipped:
        assert any(name in info for info in infos)
        assert name in warnings[0]


def test_directory_with_a_trodes_extension_is_ignored(tmp_path):
    # Only files are scanned: a folder whose name ends in a valid extension is
    # neither parsed nor reported.
    (tmp_path / "20230622_sample_01_a1.rec").touch()
    (tmp_path / "20230622_exports.rec").mkdir()
    df = get_file_info(tmp_path)  # must not raise
    assert {Path(p).name for p in df.full_path} == {"20230622_sample_01_a1.rec"}


@pytest.mark.parametrize("name", ["02_a1.rec", "01_a1.part2.rec", "01_a1.1.h264"])
def test_link_to_a_missing_file_is_kept(name, tmp_path):
    # As with raw data on a disk that is not mounted. Left out of the scan, the
    # epoch would be missing from the NWB file; kept, opening the file fails.
    (tmp_path / "20230622_sample_01_a1.rec").touch()
    link = tmp_path / f"20230622_sample_{name}"
    link.symlink_to(tmp_path / "not_mounted" / link.name)
    assert str(link) in set(get_file_info(tmp_path).full_path)


def test_all_botched_session_files_are_listed_in_the_error(tmp_path):
    # The abort collects *every* offending session file (count + listing), not
    # just the first one it hits, and gives each one's full path.
    (tmp_path / "20230622_sample_01_a1.rec").touch()  # valid
    (tmp_path / "20260610sample_03_r2.rec").touch()  # missing separator after date
    (tmp_path / "20230622_my_rat_01_r1.rec").touch()  # underscore in animal name
    (tmp_path / "20230622__01_a1.rec").touch()  # empty animal name
    (tmp_path / "behavior_only.rec").touch()  # no convention at all
    with pytest.raises(ValueError) as exc:
        get_file_info(tmp_path)
    message = str(exc.value)
    assert "4 Trodes file(s)" in message
    for name in [
        "20260610sample_03_r2.rec",
        "20230622_my_rat_01_r1.rec",
        "20230622__01_a1.rec",
        "behavior_only.rec",
    ]:
        assert str(tmp_path / name) in message


def test_output_columns_are_integer_typed(tmp_path):
    # An unparseable token must never reach the final .astype({"date": int, ...})
    # and crash the scan; a clean scan yields integer-typed columns.
    (tmp_path / "20230622_sample_01_a1.rec").touch()
    (tmp_path / "20230622_sample_metadata.yml").touch()
    df = get_file_info(tmp_path)
    assert df.date.dtype == int
    assert df.epoch.dtype == int
    assert df.tag_index.dtype == int


def test_directory_with_only_skipped_files_returns_empty_frame(tmp_path):
    # A directory with no parseable session files must not crash on the empty
    # .astype; it returns an empty, correctly-columned frame.
    (tmp_path / "tetrode_12.5.yml").touch()  # probe config only
    df = get_file_info(tmp_path)
    assert len(df) == 0
    assert list(df.columns) == [
        "date",
        "animal",
        "epoch",
        "tag",
        "tag_index",
        "file_extension",
        "full_path",
    ]


SPLIT_BASE = "20201108_peanut_20_h3"


def test_split_recording_parts_are_read_in_part_order(tmp_path):
    # Trodes splits a long recording into <base>.rec, <base>.part2.rec, ...
    # The parts must parse as one tag, ordered by integer part number (part10
    # after part9, not after the plain .rec as a string sort would put it).
    rec_names = [f"{SPLIT_BASE}.rec"] + [
        f"{SPLIT_BASE}.part{n}.rec" for n in range(2, 11)
    ]
    for name in rec_names:
        (tmp_path / name).touch()
    (tmp_path / "20201108_peanut_metadata.yml").touch()
    (tmp_path / f"{SPLIT_BASE}.2.h264").touch()  # camera 2, not a part

    df = get_file_info(tmp_path)

    rec = df[df.file_extension == ".rec"]
    assert [Path(p).name for p in rec.full_path] == rec_names
    assert set(rec.tag) == {"h3"}
    assert list(rec.tag_index) == list(range(1, 11))
    video = df[df.file_extension == ".h264"].iloc[0]
    assert (video.tag, video.tag_index) == ("h3", 2)


@pytest.mark.parametrize(
    "present, missing",
    [
        # A lone later part: the plain .rec (part 1) is absent.
        ([".part2.rec"], [".rec"]),
        # A gap in the middle.
        ([".rec", ".part3.rec"], [".part2.rec"]),
        ([".part2.rec", ".part4.rec"], [".rec", ".part3.rec"]),
    ],
)
def test_split_recording_with_missing_part_raises(present, missing, tmp_path):
    # Converting the parts that are there would leave a gap in the epoch, so
    # the scan names the epoch and every missing file.
    for suffix in present:
        (tmp_path / f"{SPLIT_BASE}{suffix}").touch()
    with pytest.raises(ValueError, match="lack a part") as excinfo:
        get_file_info(tmp_path)
    missing_names = ", ".join(f"{SPLIT_BASE}{suffix}" for suffix in missing)
    assert f"{SPLIT_BASE} (epoch 20): missing {missing_names}" in str(excinfo.value)


def test_missing_part_is_found_for_an_animal_name_with_a_dot(tmp_path):
    for name in ("20230622_a.b_01_r1.rec", "20230622_a.b_01_r1.part3.rec"):
        (tmp_path / name).touch()
    with pytest.raises(ValueError, match="missing 20230622_a.b_01_r1.part2.rec"):
        get_file_info(tmp_path)


def test_part_check_is_per_recording_not_per_epoch(tmp_path):
    # One epoch may hold several .rec files; only a recording that uses the
    # .part{N} naming must have all its parts. A second, unsplit recording in
    # the same epoch neither needs parts nor fills a gap.
    (tmp_path / f"{SPLIT_BASE}.rec").touch()
    (tmp_path / f"{SPLIT_BASE}.part2.rec").touch()
    (tmp_path / "20201108_peanut_20_h4.rec").touch()
    df = get_file_info(tmp_path)  # must not raise
    assert len(df[df.epoch == 20]) == 3

    (tmp_path / f"{SPLIT_BASE}.part2.rec").rename(tmp_path / f"{SPLIT_BASE}.part3.rec")
    with pytest.raises(ValueError, match=f"missing {SPLIT_BASE}.part2.rec"):
        get_file_info(tmp_path)


@pytest.mark.parametrize(
    "bad_name",
    [
        f"{SPLIT_BASE}.part1.rec",  # Trodes numbers the second file part2
        f"{SPLIT_BASE}.part0.rec",
        f"{SPLIT_BASE}.part02.rec",  # Trodes does not zero-pad part numbers
        f"{SPLIT_BASE}.partx.rec",
    ],
)
def test_part_names_trodes_does_not_write_raise(bad_name, tmp_path):
    (tmp_path / f"{SPLIT_BASE}.rec").touch()
    (tmp_path / bad_name).touch()
    with pytest.raises(ValueError, match="naming convention") as excinfo:
        get_file_info(tmp_path)
    assert bad_name in str(excinfo.value)
    assert "only the .rec files" not in str(excinfo.value)


@pytest.mark.parametrize(
    "ending",
    [
        "part2.1.h264",
        "part2.1.videoPositionTracking",
        "part3.1.videoTimeStamps.cameraHWSync",
        "part2.stateScriptLog",
    ],
)
def test_camera_files_of_a_later_part_raise_without_advice_to_rename(ending, tmp_path):
    # Renamed to another camera number they would pass the scan, but position is
    # read only from the first tracking file of an epoch.
    for name in (f"{SPLIT_BASE}.rec", f"{SPLIT_BASE}.part2.rec"):
        (tmp_path / name).touch()
    (tmp_path / f"{SPLIT_BASE}.{ending}").touch()
    with pytest.raises(ValueError, match="only the .rec files") as excinfo:
        get_file_info(tmp_path)
    assert f"{SPLIT_BASE}.{ending}" in str(excinfo.value)
    assert "Do not rename" in str(excinfo.value)
