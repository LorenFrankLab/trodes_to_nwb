import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pynwb import NWBHDF5IO
from pynwb.behavior import Position
from pynwb.testing.mock.file import mock_NWBFile

from trodes_to_nwb import convert, convert_rec_header, convert_yaml
from trodes_to_nwb.convert_position import (
    _concatenate_parts,
    add_associated_video_files,
    add_position,
    convert_datafile_to_pandas,
    correct_timestamps_for_camera_to_mcu_lag,
    detect_repeat_timestamps,
    detect_trodes_time_repeats_or_frame_jumps,
    estimate_camera_time_from_mcu_time,
    estimate_camera_to_mcu_lag,
    find_acquisition_timing_pause,
    find_camera_hw_sync,
    find_large_frame_jumps,
    find_position_tracking_files,
    find_video_file,
    get_position_timestamps,
    get_framerate,
    parse_dtype,
    read_trodes_datafile,
    remove_acquisition_timing_pause_non_ptp,
    wrapped_digitize,
)
from trodes_to_nwb.convert_yaml import add_cameras, load_metadata
from trodes_to_nwb.data_scanner import get_file_info
from trodes_to_nwb.tests.utils import data_path


def test_wrapped_digitize():
    x = np.array([4, 5, 6, 0, 1, 2])
    bins = np.array([4, 5, 6, 0, 1, 2])
    expected = np.array([0, 1, 2, 3, 4, 5])
    assert np.array_equal(wrapped_digitize(x, bins), expected)
    # test case no wrapping
    assert np.array_equal(wrapped_digitize(expected, expected), expected)


def test_parse_dtype_standard():
    fieldstr = "<field1 uint32><field2 int32><field3 4*float64>"
    dtype = parse_dtype(fieldstr)
    expected_dtype = np.dtype(
        [("field1", np.uint32, 1), ("field2", np.int32, 1), ("field3", np.float64, 4)]
    )
    assert dtype == expected_dtype


def test_parse_dtype_no_repeat():
    fieldstr = "<field1 uint32><field2 int32>"
    dtype = parse_dtype(fieldstr)
    expected_dtype = np.dtype([("field1", np.uint32, 1), ("field2", np.int32, 1)])
    assert dtype == expected_dtype


def test_parse_dtype_invalid_dtype():
    fieldstr = "<time nonexisttype>"
    with pytest.raises(AttributeError):
        parse_dtype(fieldstr)


def test_parse_dtype_inverted_order():
    fieldstr = "<field1 uint32><field2 float64*4>"
    dtype = parse_dtype(fieldstr)
    expected_dtype = np.dtype([("field1", np.uint32, 1), ("field2", np.float64, 4)])
    assert dtype == expected_dtype


def test_read_trodes_datafile_correct_settings(tmp_path):
    filename = tmp_path / "test_file.bin"
    content = "<Start settings>\nClock rate: 30000\nfields: <field1 uint32><field2 int32>\n<End settings>\n"
    data = [1, 2, 3, 4]
    with open(filename, "wb") as file:
        file.write(content.encode())
        file.write(np.array(data, dtype=np.uint32).tobytes())

    result = read_trodes_datafile(filename)
    assert result["clock rate"] == "30000"

    expected_data = convert_datafile_to_pandas(result)
    assert expected_data["field1"].dtype == np.uint32
    assert expected_data["field2"].dtype == np.int32
    assert np.array_equal(expected_data.field1, np.array([1, 3], dtype=np.uint32))
    assert np.array_equal(expected_data.field2, np.array([2, 4], dtype=np.uint32))


def test_read_trodes_datafile_incorrect_settings(tmp_path):
    filename = tmp_path / "incorrect_test_file.bin"
    content = "Incorrect content\n"
    with open(filename, "wb") as file:
        file.write(content.encode())

    with pytest.raises(Exception, match="Settings format not supported"):
        read_trodes_datafile(filename)


def test_read_trodes_datafile_missing_fields(tmp_path):
    filename = tmp_path / "missing_fields_test_file.bin"
    content = "<Start settings>\n<End settings>\n"
    data = [1.0, 2.0, 3.0]
    with open(filename, "wb") as file:
        file.write(content.encode())
        file.write(np.array(data, dtype=np.float64).tobytes())

    result = read_trodes_datafile(filename)
    expected_data = np.array(data, dtype=np.float64)
    assert np.array_equal(result["data"], expected_data)


def test_find_large_frame_jumps():
    convert.setup_logger("convert", "testing.log")
    frame_count = np.array([5, 10, 30, 40, 70])
    jumps = find_large_frame_jumps(frame_count, min_frame_jump=15)
    assert np.array_equal(jumps, [False, False, True, False, True])


def test_detect_repeat_timestamps():
    timestamps = np.array([1, 2, 2, 3, 3, 3, 4])
    repeats = detect_repeat_timestamps(timestamps)
    assert np.array_equal(repeats, [False, False, True, False, True, True, False])


def test_detect_trodes_time_repeats_or_frame_jumps():
    convert.setup_logger("convert", "testing.log")
    trodes_time = np.array([1, 2, 2, 3, 4, 5])
    frame_count = np.array([0, 10, 20, 30, 40, 1000])
    (
        _,
        non_repeat_timestamp_labels_id,
    ) = detect_trodes_time_repeats_or_frame_jumps(trodes_time, frame_count)
    assert non_repeat_timestamp_labels_id.size == 1
    assert np.array_equal(non_repeat_timestamp_labels_id, np.array([1], dtype=np.int32))


def test_estimate_camera_time_from_mcu_time():
    position_timestamps = pd.DataFrame([10, 20, 30], index=[1, 2, 3])
    mcu_timestamps = pd.DataFrame([15, 25], index=[1, 3])
    camera_systime, is_valid = estimate_camera_time_from_mcu_time(
        position_timestamps, mcu_timestamps
    )
    assert np.array_equal(camera_systime.squeeze(), [15, 25])
    assert np.array_equal(is_valid, [True, False, True])


def test_estimate_camera_to_mcu_lag():
    convert.setup_logger("convert", "testing.log")
    camera_systime = np.array([1000, 2000, 3000])
    dio_systime = np.array([900, 1800, 2700])
    lag = estimate_camera_to_mcu_lag(camera_systime, dio_systime)
    assert np.isclose(lag, 200.0)
    lag = estimate_camera_to_mcu_lag(camera_systime, dio_systime, n_breaks=1)
    assert np.isclose(lag, 100.0)


def test_remove_acquisition_timing_pause_non_ptp():
    dio_systime = np.array([100, 200, 300])
    frame_count = np.array([5, 10, 15])
    camera_systime = np.array([50, 150, 250])
    is_valid_camera_time = np.array([True, True, True])
    pause_mid_time = 150
    results = remove_acquisition_timing_pause_non_ptp(
        dio_systime, frame_count, camera_systime, is_valid_camera_time, pause_mid_time
    )
    assert np.array_equal(results[0], [200, 300])
    assert np.array_equal(results[1], [15])
    assert np.array_equal(results[2], [False, False, True])
    assert np.array_equal(results[3], [250])


def test_get_framerate():
    timestamps = np.array([0, 1000000000, 2000000000, 3000000000])
    framerate = get_framerate(timestamps)
    assert framerate == 1.0


def test_find_acquisition_timing_pause():
    timestamps = np.array(
        [0, 1000000000, 1500000000, 2500000000, 3500000000, 4500000000]
    )
    pause_mid_time = find_acquisition_timing_pause(
        timestamps, min_duration=0.4, max_duration=1.0, n_search=100
    )
    assert pause_mid_time == 1250000000

    pause_mid_time = find_acquisition_timing_pause(
        timestamps, min_duration=0.4, max_duration=1.1, n_search=100
    )
    assert pause_mid_time == 500000000


def test_correct_timestamps_for_camera_to_mcu_lag():
    NANOSECONDS_PER_SECOND = 1e9
    frame_count = np.arange(5)
    camera_systime = np.array([10, 20, 30, 40, 50]) * NANOSECONDS_PER_SECOND
    camera_to_mcu_lag = np.ones((5,)) * 10 * NANOSECONDS_PER_SECOND

    corrected_camera_systime = correct_timestamps_for_camera_to_mcu_lag(
        frame_count, camera_systime, camera_to_mcu_lag
    )

    expected_corrected_camera_systime = np.arange(0, 50, 10)

    # Assert that the corrected timestamps are as expected
    np.allclose(corrected_camera_systime, expected_corrected_camera_systime)


def _sample_position_inputs():
    """Return the sample session's NWB file (with cameras), metadata and files."""
    path_df = get_file_info(data_path)
    session_df = path_df[path_df.animal == "sample"]
    metadata_path = data_path / "20230622_sample_metadata.yml"
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    rec_file = data_path / "20230622_sample_01_a1.rec"
    nwbfile = convert_yaml.initialize_nwb(
        metadata, convert_rec_header.read_header(rec_file)
    )
    convert_yaml.add_cameras(nwbfile, metadata)
    return nwbfile, metadata, session_df


def _without_epoch_2(session_df, file_extension):
    """Drop epoch 2's files with the given extension."""
    return session_df[
        ~((session_df.epoch == 2) & (session_df.file_extension == file_extension))
    ]


def test_add_position(prior_position=False):
    nwbfile, metadata, session_df = _sample_position_inputs()

    # Optional test: add position data to nwbfile before running add_position
    if prior_position:
        nwbfile.create_processing_module(
            name="behavior", description="Contains all behavior-related data"
        )
        position = Position(name="position")
        nwbfile.processing["behavior"].add(position)

    add_position(nwbfile, metadata, session_df)

    # Check that the objects were properly added
    assert "position" in nwbfile.processing["behavior"].data_interfaces
    assert "non_repeat_timestamp_labels" in nwbfile.processing
    assert "position_frame_index" in nwbfile.processing

    # save the created file
    filename = data_path / "test_add_position.nwb"
    with NWBHDF5IO(filename, "w") as io:
        io.write(nwbfile)

    # Read the created file and its original counterpart
    with NWBHDF5IO(filename, "r", load_namespaces=True) as io:
        io.read()

        rec_to_nwb_file = data_path / "minirec20230622_.nwb"
        with NWBHDF5IO(rec_to_nwb_file, "r", load_namespaces=True) as io2:
            old_nwbfile = io2.read()

            # check the data series was added
            for series in [
                "led_0_series_1",
                "led_0_series_2",
                "led_1_series_1",
                "led_1_series_2",
            ]:
                # check series in new nwbfile
                assert (
                    series in nwbfile.processing["behavior"]["position"].spatial_series
                )
                # find the corresponding data in the old file
                validated = False
                for old_series in old_nwbfile.processing["behavior"][
                    "position"
                ].spatial_series:
                    # check that led number matches
                    if series.split("_")[1] != old_series.split("_")[1]:
                        continue
                    # check if timestamps end the same
                    timestamps = nwbfile.processing["behavior"]["position"][
                        series
                    ].timestamps[:]
                    old_timestamps = old_nwbfile.processing["behavior"]["position"][
                        old_series
                    ].timestamps[:]
                    if np.allclose(
                        timestamps[-30:],
                        old_timestamps[-30:],
                        rtol=0,
                        atol=np.mean(np.diff(old_timestamps[-30:])),
                    ):
                        pos = nwbfile.processing["behavior"]["position"][series].data[:]
                        old_pos = old_nwbfile.processing["behavior"]["position"][
                            old_series
                        ].data[:]
                        # check that the data is the same
                        assert np.allclose(pos[-30:], old_pos[-30:], rtol=0, atol=1e-6)
                        validated = True
                        break
                assert validated, f"Could not find matching series for {series}"
    # cleanup
    os.remove(filename)


def test_add_position_preexisting():
    test_add_position(prior_position=True)


def test_add_position_skips_epoch_without_tracking(caplog):
    # epoch 2 lists camera 1 in the metadata but has no position tracking
    # file, as when video is tracked later with DLC
    nwbfile, metadata, session_df = _sample_position_inputs()
    session_df = _without_epoch_2(session_df, ".videoPositionTracking")
    with caplog.at_level("INFO", logger="convert"):
        add_position(nwbfile, metadata, session_df)
    assert "No .videoPositionTracking file for epoch 2" in caplog.text
    assert set(nwbfile.processing["position_frame_index"].data_interfaces) == {
        "series_1"
    }


def test_add_position_raises_when_tracking_has_no_hw_sync():
    nwbfile, metadata, session_df = _sample_position_inputs()
    session_df = _without_epoch_2(session_df, ".cameraHWSync")
    with pytest.raises(FileNotFoundError, match="No .cameraHWSync file matches"):
        add_position(nwbfile, metadata, session_df)


def test_add_position_ignores_metadata_row_epoch(caplog):
    # a session whose first epoch is 2: the metadata .yml row still gets
    # epoch 1 from the file scanner, but epoch 1 has no recorded files
    nwbfile, metadata, session_df = _sample_position_inputs()
    session_df = session_df[
        (session_df.epoch == 2) | (session_df.file_extension == ".yml")
    ]
    with caplog.at_level("INFO"):
        add_position(nwbfile, metadata, session_df)
    assert not [r for r in caplog.records if "epoch 1" in r.getMessage()]
    assert set(nwbfile.processing["position_frame_index"].data_interfaces) == {
        "series_2"
    }


def test_add_position_non_ptp():
    # make session_df
    path_df = get_file_info(data_path)
    session_df = path_df[(path_df.animal == "ginny")]
    # get metadata
    metadata_path = data_path / "nonptp_metadata.yml"
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    # load the prepped non-ptp nwbfile
    with NWBHDF5IO(data_path / "non_ptp_prep.nwb", "a", load_namespaces=True) as io:
        nwbfile = io.read()
        add_position(
            nwbfile,
            metadata,
            session_df,
            ptp_enabled=False,
            rec_dci_timestamps=nwbfile.processing["sample_count"][
                "sample_count"
            ].timestamps[:]
            / 1e9,
            sample_count=nwbfile.processing["sample_count"]
            .data_interfaces["sample_count"]
            .data[:],
        )
        # read in position data to compare to
        ref_pos = pd.read_pickle(data_path / "position_df.pkl")
        # check that the data is the same
        for series in [
            "led_0_series_1",
            "led_0_series_2",
            "led_1_series_1",
            "led_1_series_2",
        ]:
            # check series in new nwbfile
            assert series in nwbfile.processing["behavior"]["position"].spatial_series
            # get the data for this series
            t_new = nwbfile.processing["behavior"]["position"][series].timestamps[:]
            pos_new = nwbfile.processing["behavior"]["position"][series].data[:]
            assert t_new.size == pos_new.shape[0]
            assert pos_new.shape[1] == 2
            validated = False
            for name in ref_pos.name.to_list():
                t_ref = ref_pos[ref_pos.name == name].timestamps.values[0]

                if t_new.size == t_ref.size and np.allclose(
                    t_ref, t_new, atol=1, rtol=0
                ):
                    pos_ref = ref_pos[ref_pos.name == name].data.to_list()[0]
                    if np.allclose(
                        pos_ref[:100, :2], pos_new[:100], atol=1e-6, rtol=0
                    ) or np.allclose(
                        pos_ref[:100, 2:], pos_new[:100], atol=1e-6, rtol=0
                    ):
                        validated = True
                        break
            assert validated, f"Could not find matching series for {series}"


def _session_df(root, names):
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return get_file_info(root)


def test_find_video_file_matches_exact_name(tmp_path):
    session_df = _session_df(
        tmp_path, ["20250618_rat_01_r1.1.h264", "20250618_rat_01_r1.10.h264"]
    )
    assert find_video_file(session_df, "20250618_rat_01_r1.1.h264") == str(
        tmp_path / "20250618_rat_01_r1.1.h264"
    )


@pytest.mark.parametrize(
    "names",
    [
        ["20250618_rat_01_r1.10.h264"],  # name is a prefix of another camera
        ["20250618_rat_01_r1.1_old/20250618_rat_02_r1.1.h264"],  # in a dir name
    ],
    ids=["other_camera", "directory_name"],
)
def test_find_video_file_does_not_match_substrings(tmp_path, names):
    session_df = _session_df(tmp_path, names)
    with pytest.raises(FileNotFoundError, match="associated_video_files"):
        find_video_file(session_df, "20250618_rat_01_r1.1.h264")


def test_find_video_file_falls_back_to_other_video_extension(tmp_path):
    session_df = _session_df(tmp_path, ["20250618_rat_01_r1.1.mp4"])
    assert find_video_file(session_df, "20250618_rat_01_r1.1.h264") == str(
        tmp_path / "20250618_rat_01_r1.1.mp4"
    )


def test_find_video_file_prefers_exact_name_over_other_extension(tmp_path):
    session_df = _session_df(
        tmp_path, ["20250618_rat_01_r1.1.mp4", "20250618_rat_01_r1.1.h264"]
    )
    assert find_video_file(session_df, "20250618_rat_01_r1.1.h264") == str(
        tmp_path / "20250618_rat_01_r1.1.h264"
    )


def test_find_video_file_raises_on_multiple_matches(tmp_path):
    session_df = _session_df(
        tmp_path, ["20250618_rat_01_r1.1.h264", "copy/20250618_rat_01_r1.1.h264"]
    )
    with pytest.raises(ValueError, match="copy"):
        find_video_file(session_df, "20250618_rat_01_r1.1.h264")


def test_find_camera_hw_sync_matches_camera(tmp_path):
    session_df = _session_df(
        tmp_path,
        [
            "20250618_rat_01_r1.2.h264",
            "20250618_rat_01_r1.1.videoTimeStamps.cameraHWSync",
            "20250618_rat_01_r1.2.videoTimeStamps.cameraHWSync",
            "20250618_rat_02_r1.2.videoTimeStamps.cameraHWSync",
        ],
    )
    video = str(tmp_path / "20250618_rat_01_r1.2.h264")
    assert find_camera_hw_sync(session_df, video) == str(
        tmp_path / "20250618_rat_01_r1.2.videoTimeStamps.cameraHWSync"
    )


def test_find_camera_hw_sync_matches_tag_of_split_epoch(tmp_path):
    # one epoch recorded in two parts, each with its own video and sync file
    session_df = _session_df(
        tmp_path,
        [
            "20250618_rat_01_r1a.1.h264",
            "20250618_rat_01_r1b.1.h264",
            "20250618_rat_01_r1a.1.videoPositionTracking",
            "20250618_rat_01_r1a.1.videoTimeStamps.cameraHWSync",
            "20250618_rat_01_r1b.1.videoTimeStamps.cameraHWSync",
        ],
    )
    for name, tag in [
        ("20250618_rat_01_r1a.1.h264", "r1a"),
        ("20250618_rat_01_r1b.1.h264", "r1b"),
        ("20250618_rat_01_r1a.1.videoPositionTracking", "r1a"),
    ]:
        assert find_camera_hw_sync(session_df, str(tmp_path / name)) == str(
            tmp_path / f"20250618_rat_01_{tag}.1.videoTimeStamps.cameraHWSync"
        )


def test_find_camera_hw_sync_ignores_other_tag_copy(tmp_path):
    session_df = _session_df(
        tmp_path,
        [
            "20250618_rat_01_r1.1.h264",
            "20250618_rat_01_r1.1.videoTimeStamps.cameraHWSync",
            "old/20250618_rat_01_r1b.1.videoTimeStamps.cameraHWSync",
        ],
    )
    video = str(tmp_path / "20250618_rat_01_r1.1.h264")
    assert find_camera_hw_sync(session_df, video) == str(
        tmp_path / "20250618_rat_01_r1.1.videoTimeStamps.cameraHWSync"
    )


def test_find_camera_hw_sync_raises_on_same_tag_copy(tmp_path):
    session_df = _session_df(
        tmp_path,
        [
            "20250618_rat_01_r1.1.h264",
            "20250618_rat_01_r1.1.videoTimeStamps.cameraHWSync",
            "old/20250618_rat_01_r1.1.videoTimeStamps.cameraHWSync",
        ],
    )
    with pytest.raises(ValueError, match="old"):
        find_camera_hw_sync(session_df, str(tmp_path / "20250618_rat_01_r1.1.h264"))


def test_find_camera_hw_sync_raises_when_missing(tmp_path):
    session_df = _session_df(
        tmp_path,
        [
            "20250618_rat_01_r1.2.h264",
            "20250618_rat_01_r1.1.videoTimeStamps.cameraHWSync",
            "20250618_rat_01_r1b.2.videoTimeStamps.cameraHWSync",
        ],
    )
    # the message lists the epoch's files
    with pytest.raises(FileNotFoundError, match=r"r1b\.2\.videoTimeStamps"):
        find_camera_hw_sync(session_df, str(tmp_path / "20250618_rat_01_r1.2.h264"))


def test_add_position_raises_when_tracking_has_no_camera_hw_sync(tmp_path):
    session_df = _session_df(
        tmp_path,
        [
            "20250618_rat_01_r1.1.videoPositionTracking",
            "20250618_rat_01_r1.2.videoTimeStamps.cameraHWSync",
        ],
    )
    metadata = {"cameras": [], "tasks": [{"camera_id": 0, "task_epochs": [1]}]}
    with pytest.raises(FileNotFoundError, match="r1.1.videoPositionTracking"):
        add_position(mock_NWBFile(), metadata, session_df)


@pytest.mark.parametrize("with_rec", [False, True])
def test_find_position_tracking_files_raises_on_stray_tag_copy(tmp_path, with_rec):
    names = [
        "20250618_rat_01_r1.1.videoPositionTracking",
        "old/20250618_rat_01_r1b.1.videoPositionTracking",
    ]
    if with_rec:
        names.append("20250618_rat_01_r1.rec")
    session_df = _session_df(tmp_path, names)
    with pytest.raises(ValueError, match=r"(?s)Move them out.*old/20250618_rat_01_r1b"):
        find_position_tracking_files(session_df, epoch=1)


def test_find_position_tracking_files_of_split_epoch(tmp_path):
    session_df = _session_df(
        tmp_path,
        [
            "20250618_rat_01_r1b.rec",
            "20250618_rat_01_r1a.rec",
            "20250618_rat_01_r1b.1.videoPositionTracking",
            "20250618_rat_01_r1a.1.videoPositionTracking",
            "20250618_rat_01_r1a.2.videoPositionTracking",
        ],
    )
    assert find_position_tracking_files(session_df, epoch=1) == [
        str(tmp_path / "20250618_rat_01_r1a.1.videoPositionTracking"),
        str(tmp_path / "20250618_rat_01_r1b.1.videoPositionTracking"),
    ]


def test_find_position_tracking_files_raises_on_same_tag_copy_of_split_epoch(
    tmp_path,
):
    session_df = _session_df(
        tmp_path,
        [
            "20250618_rat_01_r1a.rec",
            "20250618_rat_01_r1b.rec",
            "20250618_rat_01_r1a.1.videoPositionTracking",
            "20250618_rat_01_r1b.1.videoPositionTracking",
            "old/20250618_rat_01_r1b.1.videoPositionTracking",
        ],
    )
    with pytest.raises(ValueError, match="old/20250618_rat_01_r1b"):
        find_position_tracking_files(session_df, epoch=1)


def _copy_with_offset(source, destination, field, offset):
    """Copy a Trodes binary file, adding `offset` to one field of its data."""
    content = source.read_bytes()
    end = content.index(b"<End settings>") + len(b"<End settings>\n")
    records = read_trodes_datafile(source)["data"].copy()
    records[field] += np.array(offset, dtype=records.dtype[field].base)
    destination.write_bytes(content[:end] + records.tobytes())


SPLIT_EPOCH_METADATA = {
    "cameras": [{"id": 0, "meters_per_pixel": 0.001}],
    "tasks": [{"camera_id": [0], "task_epochs": [1]}],
}


SPLIT_EPOCH_SOURCE = "20230622_sample_01_a1.1"
HW_SYNC = ".videoTimeStamps.cameraHWSync"


def _write_split_epoch(tmp_path, later_tag, shift_ns):
    """Write epoch 1 as parts r1a and r1b, copies of a sample epoch's files.

    The `later_tag` part has its cameraHWSync times shifted by `shift_ns` and
    xloc + 1, to check that data stays with its times.
    """
    source = data_path / SPLIT_EPOCH_SOURCE
    for tag in ["r1a", "r1b"]:
        later = tag == later_tag
        stem = tmp_path / f"20230622_sample_01_{tag}"
        stem.with_suffix(".rec").touch()
        _copy_with_offset(
            Path(f"{source}.videoPositionTracking"),
            Path(f"{stem}.1.videoPositionTracking"),
            "xloc",
            int(later),
        )
        _copy_with_offset(
            Path(f"{source}{HW_SYNC}"),
            Path(f"{stem}.1{HW_SYNC}"),
            "HWTimestamp",
            shift_ns * later,
        )


@pytest.mark.parametrize("later_tag", ["r1b", "r1a"])
def test_add_position_concatenates_split_epoch(tmp_path, later_tag):
    # the parts are concatenated in time order whatever their tags
    shift_ns = 20 * 10**9
    _write_split_epoch(tmp_path, later_tag, shift_ns)
    nwbfile = mock_NWBFile()

    add_position(nwbfile, SPLIT_EPOCH_METADATA, get_file_info(tmp_path))

    source = data_path / SPLIT_EPOCH_SOURCE
    part = get_position_timestamps(
        f"{source}{HW_SYNC}", f"{source}.videoPositionTracking"
    )
    expected_time = np.concatenate([part.index, part.index + shift_ns / 1e9])
    series = nwbfile.processing["behavior"]["position"]["led_0_series_1"]
    assert np.all(np.diff(series.timestamps) > 0)
    np.testing.assert_allclose(series.timestamps, expected_time, rtol=0, atol=1e-6)
    xy = np.asarray(part[["xloc", "yloc"]])
    np.testing.assert_array_equal(series.data, np.concatenate([xy, xy + [1, 0]]))
    frame_index = nwbfile.processing["position_frame_index"]["series_1"]
    # frame index within each part's own video
    np.testing.assert_array_equal(
        frame_index.data, np.concatenate([part.video_frame_ind] * 2)
    )
    labels = nwbfile.processing["non_repeat_timestamp_labels"]["series_1"].data
    n_labels = part.non_repeat_timestamp_labels.max()
    np.testing.assert_array_equal(
        labels,
        np.concatenate(
            [
                part.non_repeat_timestamp_labels,
                part.non_repeat_timestamp_labels + n_labels,
            ]
        ),
    )


@pytest.mark.parametrize("tags", [["r1a", "r1b"], ["r1b", "r1a"]])
def test_add_position_names_the_joined_parts(tmp_path, caplog, tags):
    # two recordings may share an epoch number by mistake, so say what is joined
    _write_split_epoch(tmp_path, tags[1], shift_ns=20 * 10**9)
    nwbfile = mock_NWBFile()
    with caplog.at_level("WARNING", logger="convert"):
        add_position(nwbfile, SPLIT_EPOCH_METADATA, get_file_info(tmp_path))
    comments = nwbfile.processing["behavior"]["position"]["led_0_series_1"].comments
    names = [f"20230622_sample_01_{tag}.1.videoPositionTracking" for tag in tags]
    assert f"in time order from {names[0]}, {names[1]};" in comments
    assert "without position" not in comments
    assert len(caplog.records) == 1
    assert comments in caplog.records[0].getMessage()


def test_add_position_names_a_part_without_position(tmp_path, caplog):
    _write_split_epoch(tmp_path, "r1b", shift_ns=20 * 10**9)
    (tmp_path / "20230622_sample_01_r1b.1.videoPositionTracking").unlink()
    nwbfile = mock_NWBFile()
    with caplog.at_level("WARNING", logger="convert"):
        add_position(nwbfile, SPLIT_EPOCH_METADATA, get_file_info(tmp_path))
    comments = nwbfile.processing["behavior"]["position"]["led_0_series_1"].comments
    assert "without position: 20230622_sample_01_r1b.rec" in comments
    assert "r1a" not in comments
    assert len(caplog.records) == 1
    assert comments in caplog.records[0].getMessage()


def test_add_position_says_nothing_about_an_ordinary_epoch(tmp_path, caplog):
    _write_split_epoch(tmp_path, "r1b", shift_ns=0)
    for path in tmp_path.glob("*_r1b.*"):
        path.unlink()
    nwbfile = mock_NWBFile()
    with caplog.at_level("WARNING", logger="convert"):
        add_position(nwbfile, SPLIT_EPOCH_METADATA, get_file_info(tmp_path))
    series = nwbfile.processing["behavior"]["position"]["led_0_series_1"]
    assert series.comments == "no comments"  # pynwb's default
    assert not caplog.records


def _part(times, labels):
    return pd.DataFrame(
        {"non_repeat_timestamp_labels": labels, "xloc": times}, index=times
    )


def test_concatenate_parts_keeps_labels_distinct_over_three_parts():
    parts = [_part([0.0, 1.0], [1, 3]), _part([10.0, 11.0], [1, 2])]
    parts.append(_part([20.0, 21.0], [1, 2]))
    joined = _concatenate_parts(parts, ["a", "b", "c"])
    assert joined.index.to_list() == [0.0, 1.0, 10.0, 11.0, 20.0, 21.0]
    assert joined.xloc.to_list() == joined.index.to_list()
    assert joined.non_repeat_timestamp_labels.to_list() == [1, 3, 4, 5, 6, 7]


def test_concatenate_parts_raises_when_parts_share_a_time():
    parts = [_part([0.0, 1.0], [1, 1]), _part([1.0, 2.0], [1, 1])]
    with pytest.raises(ValueError, match="overlap"):
        _concatenate_parts(parts, ["a", "b"])


def test_add_position_raises_on_overlapping_parts(tmp_path):
    _write_split_epoch(tmp_path, "r1b", shift_ns=0)
    with pytest.raises(ValueError, match="overlap"):
        add_position(mock_NWBFile(), SPLIT_EPOCH_METADATA, get_file_info(tmp_path))


def test_add_position_raises_on_split_epoch_without_ptp(tmp_path):
    session_df = _session_df(
        tmp_path,
        [
            "20250618_rat_01_r1a.rec",
            "20250618_rat_01_r1b.rec",
            "20250618_rat_01_r1a.1.videoPositionTracking",
            "20250618_rat_01_r1b.1.videoPositionTracking",
        ],
    )
    nwbfile = mock_NWBFile()
    nwbfile.add_epoch(0.0, 10.0, "01_r1a")
    with pytest.raises(NotImplementedError, match="r1b.1.videoPositionTracking"):
        add_position(nwbfile, SPLIT_EPOCH_METADATA, session_df, ptp_enabled=False)


def test_find_position_tracking_files_uses_first_camera(tmp_path):
    session_df = _session_df(
        tmp_path,
        [
            "20250618_rat_01_r1.2.videoPositionTracking",
            "20250618_rat_01_r1.1.videoPositionTracking",
        ],
    )
    # reversed so the choice does not depend on get_file_info's sort order
    session_df = session_df.iloc[::-1]
    assert find_position_tracking_files(session_df, epoch=1) == [
        str(tmp_path / "20250618_rat_01_r1.1.videoPositionTracking")
    ]
    assert find_position_tracking_files(session_df, epoch=2) == []


def test_find_video_file_ignores_links_to_the_same_file(tmp_path):
    # e.g. a DeepLabCut project folder of symlinks to the raw videos
    video = tmp_path / "20250618_rat_01_r1.1.h264"
    link = tmp_path / "dlc" / "videos" / video.name
    link.parent.mkdir(parents=True)
    video.touch()
    link.symlink_to(video)

    assert find_video_file(get_file_info(tmp_path), video.name) == str(video)


def test_links_to_one_file_outside_the_session_are_one_file(tmp_path):
    outside = tmp_path / "raw.h264"
    outside.touch()
    session_dir = tmp_path / "session"
    links = [session_dir / x / "20250618_rat_01_r1.1.h264" for x in ("a", "b")]
    for link in links:
        link.parent.mkdir(parents=True)
        link.symlink_to(outside)
    assert find_video_file(get_file_info(session_dir), links[0].name) in map(str, links)


def test_add_associated_video_files_pairs_each_camera_with_its_times(tmp_path):
    source = data_path / SPLIT_EPOCH_SOURCE
    names = [f"20230622_sample_01_a1.{camera}.h264" for camera in (1, 2)]
    for camera, name in enumerate(names):
        (tmp_path / name).write_bytes(bytes([camera]))
        _copy_with_offset(
            Path(f"{source}{HW_SYNC}"),
            Path(f"{str(tmp_path / name).removesuffix('.h264')}{HW_SYNC}"),
            "HWTimestamp",
            camera * 10**9,
        )
    metadata, _ = load_metadata(data_path / "20230622_sample_metadata.yml", [])
    metadata["associated_video_files"] = [
        {"name": name, "camera_id": 0, "task_epochs": [1]} for name in names
    ]
    nwbfile = mock_NWBFile()
    add_cameras(nwbfile, metadata)
    video_directory = tmp_path / "videos"
    video_directory.mkdir()

    add_associated_video_files(
        nwbfile, metadata, get_file_info(tmp_path), str(video_directory)
    )

    videos = nwbfile.processing["video_files"]["video"].time_series
    for camera, name in enumerate(names):
        assert [Path(path).name for path in videos[name].external_file] == [name]
        assert (video_directory / name).read_bytes() == bytes([camera])
    np.testing.assert_allclose(
        np.asarray(videos[names[1]].timestamps) - videos[names[0]].timestamps, 1.0
    )
