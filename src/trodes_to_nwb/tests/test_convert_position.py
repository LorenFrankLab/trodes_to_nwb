import datetime
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pynwb import NWBHDF5IO, NWBFile, TimeSeries
from pynwb.behavior import BehavioralEvents, Position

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
    find_camera_dio_channel_per_epoch,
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
    rng = np.random.default_rng(0)
    period, lag = 1 / 30, 0.050  # seconds
    ticks = 100.0 + period * np.arange(1000)
    # frame 500 never reached Trodes, so array position != frame count after it
    frame_count = np.delete(np.arange(1, 1001), 499)
    arrival = ticks[frame_count - 1] + lag + rng.uniform(-0.004, 0.004, 999)

    assert np.isclose(
        estimate_camera_to_mcu_lag(arrival, frame_count, ticks), lag, atol=1e-3
    )

    # a spurious tick shifts the pairing of every later frame by one period
    extra_tick = np.insert(ticks, 600, ticks[600] - period / 3)
    with pytest.raises(ValueError, match="varies"):
        estimate_camera_to_mcu_lag(arrival, frame_count, extra_tick)

    # frames numbered past the last tick cannot be paired
    with pytest.raises(ValueError, match="outside"):
        estimate_camera_to_mcu_lag(arrival, frame_count, ticks[:900])


def _write_non_ptp_session(
    directory: Path,
    first_frame_count: int,
    rng: np.random.Generator,
    with_pause: bool = True,
) -> dict:
    """Simulate one non-PTP camera epoch and write its .cameraHWSync file.

    The camera is triggered every 1/30 s. The camera-ticks DIO stores both edges
    of each 1 ms tick pulse plus the initial state. Each frame reaches Trodes
    50 ms (+-4 ms jitter) after its tick. After a 0.5 s timing pause the frame
    count restarts at 1, and frame n belongs to the n-th rising edge after the
    pause. Frame 100 after the pause never reaches Trodes.
    """
    sampling_rate, start = 30_000, 1.6e9  # Hz, seconds
    period, lag = 1 / 30, 0.050  # seconds
    n_samples = 30 * sampling_rate
    sample_count = 1_000 + np.arange(n_samples)
    rec_dci_timestamps = start + np.arange(n_samples) / sampling_rate
    stop = rec_dci_timestamps[-1]

    pre_pause = start + 0.010 + period * np.arange(10)
    post_start = pre_pause[-1] + (0.5 if with_pause else period)
    post_pause = post_start + period * np.arange(int((stop - post_start) / period))
    rising = np.concatenate([pre_pause, post_pause])

    dio_times = np.concatenate([[start], rising, rising + 0.001])
    dio_states = np.concatenate([[0], np.ones(rising.size), np.zeros(rising.size)])
    order = np.argsort(dio_times, kind="stable")

    frame_count = np.concatenate(
        [first_frame_count + np.arange(10), 1 + np.arange(post_pause.size)]
    )
    jitter = rng.uniform(-0.004, 0.004, rising.size)
    # the first frame after the pause arrives unusually early, as on real data,
    # so pairing only the first frame and tick gives the wrong lag
    jitter[10] = -0.008
    arrival = rising + lag + jitter
    keep = frame_count != 100
    keep[:10] = True
    frame_count, arrival, tick = frame_count[keep], arrival[keep], rising[keep]
    arrived = arrival < stop
    frame_count, arrival, tick = frame_count[arrived], arrival[arrived], tick[arrived]

    frames = np.zeros(
        frame_count.size,
        dtype=[
            ("PosTimestamp", "<u4"),
            ("HWframeCount", "<u4"),
            ("HWTimestamp", "<u8"),
        ],
    )
    frames["PosTimestamp"] = sample_count[
        np.round((arrival - start) * sampling_rate).astype(int)
    ]
    frames["HWframeCount"] = frame_count
    frames["HWTimestamp"] = np.round((tick - start) * 1e9).astype(np.uint64)
    path = directory / "20240101_synthetic_01_r1.1.videoTimeStamps.cameraHWSync"
    with open(path, "wb") as f:
        f.write(
            b"<Start settings>\nClock rate: 30000\n"
            b"Fields: <PosTimestamp uint32><HWframeCount uint32><HWTimestamp uint64>\n"
            b"<End settings>\n"
        )
        frames.tofile(f)

    nwbfile = NWBFile(
        session_description="synthetic",
        identifier="synthetic",
        session_start_time=datetime.datetime.fromtimestamp(
            start, datetime.timezone.utc
        ),
    )
    nwbfile.create_processing_module(name="behavior", description="behavior")
    behavioral_events = BehavioralEvents(name="behavioral_events")
    behavioral_events.add_timeseries(
        TimeSeries(
            name="Camera camera ticks",
            data=dio_states[order].astype(np.uint8),
            timestamps=dio_times[order],
            unit="N/A",
        )
    )
    nwbfile.processing["behavior"].add(behavioral_events)

    return {
        "path": path,
        "nwbfile": nwbfile,
        "sample_count": sample_count,
        "rec_dci_timestamps": rec_dci_timestamps,
        "epoch_interval": [start, stop],
        "tick": tick,
    }


# first counts below and above half the counter period: above it, the counter
# restart at the pause looks like a wrap to np.unwrap
@pytest.mark.parametrize("first_frame_count", [2_125, 40_000])
def test_get_position_timestamps_non_ptp_lag(tmp_path, first_frame_count):
    convert.setup_logger("convert", "testing.log")
    session = _write_non_ptp_session(
        tmp_path, first_frame_count, np.random.default_rng(1)
    )
    dio_camera_timestamps = find_camera_dio_channel_per_epoch(
        session["nwbfile"], *session["epoch_interval"]
    )

    position_df = get_position_timestamps(
        session["path"],
        rec_dci_timestamps=session["rec_dci_timestamps"],
        dio_camera_timestamps=dio_camera_timestamps,
        sample_count=session["sample_count"],
        ptp_enabled=False,
        epoch_interval=session["epoch_interval"],
    )

    # each frame is timestamped at its tick; 1 ms is well under the 4 ms jitter
    # and the 33 ms frame period
    expected = session["tick"][position_df.video_frame_ind]
    assert np.all(position_df.video_frame_ind >= 10)  # pre-pause frames removed
    np.testing.assert_allclose(position_df.index, expected, rtol=0, atol=1e-3)


def test_get_position_timestamps_non_ptp_without_pause_raises(tmp_path):
    convert.setup_logger("convert", "testing.log")
    session = _write_non_ptp_session(
        tmp_path, 2_125, np.random.default_rng(1), with_pause=False
    )
    dio_camera_timestamps = find_camera_dio_channel_per_epoch(
        session["nwbfile"], *session["epoch_interval"]
    )

    with pytest.raises(ValueError, match=r"cameraHWSync: no acquisition timing pause"):
        get_position_timestamps(
            session["path"],
            rec_dci_timestamps=session["rec_dci_timestamps"],
            dio_camera_timestamps=dio_camera_timestamps,
            sample_count=session["sample_count"],
            ptp_enabled=False,
            epoch_interval=session["epoch_interval"],
        )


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


def test_add_position(prior_position=False):
    probe_metadata = [data_path / "tetrode_12.5.yml"]

    # make session_df
    path_df = get_file_info(data_path)
    session_df = path_df[(path_df.animal == "sample")]

    # get metadata
    metadata_path = data_path / "20230622_sample_metadata.yml"
    probe_metadata = [data_path / "tetrode_12.5.yml"]
    metadata, probe_metadata = convert_yaml.load_metadata(metadata_path, probe_metadata)
    rec_file = session_df[
        (session_df.epoch == 1) & (session_df.file_extension == ".rec")
    ].full_path.to_list()[0]
    rec_header = convert_rec_header.read_header(rec_file)

    # make nwb file
    nwbfile = convert_yaml.initialize_nwb(metadata, rec_header)

    # Optional test: add position data to nwbfile before running add_position
    if prior_position:
        nwbfile.create_processing_module(
            name="behavior", description="Contains all behavior-related data"
        )
        position = Position(name="position")
        nwbfile.processing["behavior"].add(position)

    # run add_position and prerequisite functions
    convert_yaml.add_cameras(nwbfile, metadata)

    add_position(nwbfile, metadata, session_df, rec_header)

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
