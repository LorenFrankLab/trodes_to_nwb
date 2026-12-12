import os
import shutil

import numpy as np
import pandas as pd
import pytest
from pynwb import NWBHDF5IO
from pynwb.behavior import Position

from trodes_to_nwb import convert, convert_rec_header, convert_yaml
from trodes_to_nwb.convert_position import (
    add_position,
    convert_datafile_to_pandas,
    correct_timestamps_for_camera_to_mcu_lag,
    detect_repeat_timestamps,
    detect_trodes_time_repeats_or_frame_jumps,
    estimate_camera_time_from_mcu_time,
    estimate_camera_to_mcu_lag,
    find_acquisition_timing_pause,
    find_large_frame_jumps,
    get_framerate,
    get_position_timestamps,
    parse_dtype,
    read_trodes_datafile,
    remove_acquisition_timing_pause_non_ptp,
    wrapped_digitize,
)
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


def test_read_trodes_datafile_empty_and_colon_values(tmp_path):
    """Trodes 2.4.2 and later write "Camera_name: %1", which has no value when
    the camera has no name, and a path value may itself contain ": "."""
    filename = tmp_path / "camera.cameraHWSync"
    content = (
        "<Start settings>\n"
        "Clock rate: 30000\n"
        "Camera_name: \n"
        "Linear track saved in file: D: drive/track.trackgeometry\n"
        "Fields: <PosTimestamp uint32>\n"
        "<End settings>\n"
    )
    with open(filename, "wb") as file:
        file.write(content.encode())
        file.write(np.array([1, 2], dtype=np.uint32).tobytes())

    result = read_trodes_datafile(filename)
    assert result["camera_name"] == ""
    assert result["linear track saved in file"] == "D: drive/track.trackgeometry"
    assert result["clock rate"] == "30000"
    assert np.array_equal(result["data"]["PosTimestamp"].ravel(), [1, 2])


def test_read_trodes_datafile_line_without_colon_raises(tmp_path):
    filename = tmp_path / "bad_line.cameraHWSync"
    with open(filename, "wb") as file:
        file.write(b"<Start settings>\nClock rate 30000\n<End settings>\n")

    with pytest.raises(ValueError, match=f"Malformed settings line.*{filename.name}"):
        read_trodes_datafile(filename)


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


SAMPLE_HW_SYNC = "20230622_sample_01_a1.1.videoTimeStamps.cameraHWSync"
SAMPLE_TRACKING = "20230622_sample_01_a1.1.videoPositionTracking"


@pytest.fixture
def unreadable_tracking_file(tmp_path):
    """A copy of a valid position tracking file with all permissions removed."""
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root can read files without read permission")
    locked = tmp_path / "locked.videoPositionTracking"
    shutil.copy(data_path / SAMPLE_TRACKING, locked)
    os.chmod(locked, 0)
    if os.access(locked, os.R_OK):
        pytest.skip("file permissions are not enforced on this filesystem")
    yield locked
    os.chmod(locked, 0o644)


@pytest.fixture
def truncated_tracking_file(tmp_path):
    """A position tracking file cut off inside its settings header."""
    truncated = tmp_path / "truncated.videoPositionTracking"
    header = (data_path / SAMPLE_TRACKING).read_bytes().split(b"<End settings>")[0]
    truncated.write_bytes(header)
    return truncated


def test_read_trodes_datafile_unreadable_raises(unreadable_tracking_file):
    with pytest.raises(PermissionError, match=unreadable_tracking_file.name):
        read_trodes_datafile(unreadable_tracking_file)


def test_read_trodes_datafile_truncated_header_raises(truncated_tracking_file):
    with pytest.raises(ValueError, match=truncated_tracking_file.name):
        read_trodes_datafile(truncated_tracking_file)


def test_get_position_timestamps_unreadable_tracking_raises(
    unreadable_tracking_file,
):
    with pytest.raises(PermissionError, match=unreadable_tracking_file.name):
        get_position_timestamps(
            data_path / SAMPLE_HW_SYNC, unreadable_tracking_file, ptp_enabled=True
        )


def test_get_position_timestamps_truncated_tracking_raises(truncated_tracking_file):
    with pytest.raises(ValueError, match=truncated_tracking_file.name):
        get_position_timestamps(
            data_path / SAMPLE_HW_SYNC, truncated_tracking_file, ptp_enabled=True
        )


def test_get_position_timestamps_without_tracking_file():
    position_df = get_position_timestamps(
        data_path / SAMPLE_HW_SYNC, position_tracking_filepath=None, ptp_enabled=True
    )
    assert "video_frame_ind" in position_df.columns
    assert not {"xloc", "yloc"} & set(position_df.columns)

    with_tracking = get_position_timestamps(
        data_path / SAMPLE_HW_SYNC, data_path / SAMPLE_TRACKING, ptp_enabled=True
    )
    assert {"xloc", "yloc"} <= set(with_tracking.columns)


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
