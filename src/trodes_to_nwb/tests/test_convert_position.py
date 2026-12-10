import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pynwb import NWBHDF5IO, TimeSeries
from pynwb.behavior import BehavioralEvents, Position
from pynwb.testing.mock.file import mock_NWBFile

from trodes_to_nwb import convert, convert_rec_header, convert_yaml
from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.convert_intervals import add_epochs, add_sample_count
from trodes_to_nwb.convert_position import (
    DEFAULT_MAX_PTP_PAUSE_S,
    DEFAULT_MIN_PTP_PAUSE_S,
    DEFAULT_PTP_OFFSET_WINDOW_S,
    CameraTiming,
    RecClock,
    _get_camera_timing,
    add_camera_timing_fallback_intervals,
    add_associated_video_files,
    add_position,
    compute_ptp_offsets,
    convert_datafile_to_pandas,
    correct_timestamps_for_camera_to_mcu_lag,
    detect_repeat_timestamps,
    detect_trodes_time_repeats_or_frame_jumps,
    estimate_camera_time_from_mcu_time,
    estimate_camera_to_mcu_lag,
    find_acquisition_timing_pause,
    find_large_frame_jumps,
    get_camera_timing,
    get_framerate,
    get_video_timestamps_no_ptp,
    has_camera_dio,
    parse_dtype,
    read_trodes_datafile,
    raise_on_ptp_mismatch,
    remove_acquisition_timing_pause_non_ptp,
    report_camera_timing,
    wrapped_digitize,
)
from trodes_to_nwb.data_scanner import get_file_info
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO
from trodes_to_nwb.tests.test_convert_rec_header import default_test_xml_tree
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


def _add_rec_time(nwbfile, session_df):
    """Add the session's epochs and sample counts; return its rec iterator."""
    rec_dci = RecFileDataChunkIterator(
        session_df[session_df.file_extension == ".rec"].full_path.to_list(),
        interpolate_dropped_packets=False,
        stream_id="trodes",
    )
    add_epochs(nwbfile, session_df, rec_dci.neo_io)
    add_sample_count(nwbfile, rec_dci)
    return rec_dci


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
    rec_dci = _add_rec_time(nwbfile, session_df)

    rec_clock = RecClock(
        rec_dci.neo_io,
        nwbfile.processing["sample_count"]["sample_count"].data,
        rec_dci.timestamps,
    )
    add_position(
        nwbfile,
        metadata,
        session_df,
        camera_timing=get_camera_timing(metadata, session_df, rec_clock),
    )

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


# Non-PTP test session (ginny): epoch -> base name of its video files
GINNY_VIDEOS = {1: "20211027_ginny_01_s1.1", 2: "20211027_ginny_02_r1.1"}
HW_SYNC_SUFFIX = ".videoTimeStamps.cameraHWSync"


def _write_camera_hw_sync(template: Path, path: Path, data: np.ndarray) -> None:
    """Write `data` to `path` as a .cameraHWSync file with `template`'s header."""
    raw = template.read_bytes()
    end_of_header = raw.index(b"<End settings>\n") + len(b"<End settings>\n")
    path.write_bytes(raw[:end_of_header] + data.tobytes())


@pytest.fixture
def non_ptp_session(tmp_path):
    """Session folder with the non-PTP files of epochs 1 and 2, placeholder
    .h264 videos, the metadata restricted to those videos, and a video folder.
    """
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    for stem in GINNY_VIDEOS.values():
        for suffix in (".videoPositionTracking", HW_SYNC_SUFFIX):
            os.symlink(data_path / f"{stem}{suffix}", session_dir / f"{stem}{suffix}")
        (session_dir / f"{stem}.h264").touch()
    metadata, _ = convert_yaml.load_metadata(data_path / "nonptp_metadata.yml", [])
    metadata["associated_video_files"] = [
        video
        for video in metadata["associated_video_files"]
        if video["task_epochs"][0] in GINNY_VIDEOS
    ]
    video_dir = tmp_path / "video"
    video_dir.mkdir()
    return session_dir, metadata, video_dir


def _non_ptp_kwargs(nwbfile):
    sample_count = nwbfile.processing["sample_count"]["sample_count"]
    return {
        "ptp_enabled": False,
        "rec_dci_timestamps": sample_count.timestamps[:] / 1e9,
        "sample_count": sample_count.data[:],
    }


def _add_non_ptp_position_and_video(nwbfile, metadata, session_dir, video_dir):
    session_df = get_file_info(session_dir)
    kwargs = _non_ptp_kwargs(nwbfile)
    add_position(nwbfile, metadata, session_df, **kwargs)
    add_associated_video_files(nwbfile, metadata, session_df, str(video_dir), **kwargs)


def _epoch_interval(nwbfile, epoch):
    epochs = nwbfile.epochs.to_dataframe()
    return epochs.start_time.iloc[epoch - 1], epochs.stop_time.iloc[epoch - 1]


# The camera clock fits the position-aligned frame times to sub-microsecond
# residuals on this data; 10 us is still far below a frame (15-33 ms here).
FIT_TOLERANCE_S = 1e-5


def _assert_video_on_position_clock(nwbfile, epoch, video_name, n_frames):
    """Video timestamps are finite and increasing, and match the position
    timestamps of the same .cameraHWSync rows to within FIT_TOLERANCE_S.
    Returns the timestamps and the rows that have position.
    """
    timestamps = nwbfile.processing["video_files"]["video"][video_name].timestamps
    assert timestamps.shape == (n_frames,)
    assert np.all(np.isfinite(timestamps))
    assert np.all(np.diff(timestamps) > 0)

    position_frames = nwbfile.processing["position_frame_index"][f"series_{epoch}"]
    frame_ind = np.asarray(position_frames.data)
    residual = timestamps[frame_ind] - np.asarray(position_frames.timestamps)
    assert np.max(np.abs(residual)) < FIT_TOLERANCE_S
    return timestamps, frame_ind


def test_add_associated_video_files_non_ptp_camera_clock(non_ptp_session):
    """Camera-internal HWTimestamp (~1970): video frames get the position
    timestamps, and frames without position get times on the camera clock."""
    session_dir, metadata, video_dir = non_ptp_session
    with NWBHDF5IO(data_path / "non_ptp_prep.nwb", "r", load_namespaces=True) as io:
        nwbfile = io.read()
        _add_non_ptp_position_and_video(nwbfile, metadata, session_dir, video_dir)
        for epoch, stem in GINNY_VIDEOS.items():
            hw_sync = read_trodes_datafile(session_dir / f"{stem}{HW_SYNC_SUFFIX}")
            n_frames = len(hw_sync["data"])
            timestamps, frame_ind = _assert_video_on_position_clock(
                nwbfile, epoch, f"{stem}.h264", n_frames
            )
            # some frames (before the timing pause, after the recording) have
            # no position; they are timed from the camera clock, not NaN
            assert len(frame_ind) < n_frames
            # nearly all frames are inside the epoch
            start, stop = _epoch_interval(nwbfile, epoch)
            assert np.mean((timestamps >= start) & (timestamps <= stop)) > 0.99


# A non-PTP camera clock set to wall time but not to the system clock, as on
# SC127 (20250922: 13.9 s behind SysClock, drifting about 0.5 s/day).
WALL_CLOCK_OFFSET_S = -14.0
WALL_CLOCK_DRIFT = 5e-5  # 50 ppm: 74 ms over epoch 1, several frame periods


def test_add_associated_video_files_non_ptp_wall_clock_offset(non_ptp_session):
    """A camera HWTimestamp that looks like system time (inside the epoch) but
    is 14 s off and drifting is not trusted: the video is mapped onto the
    system clock, not left 14 s off."""
    session_dir, metadata, video_dir = non_ptp_session
    with NWBHDF5IO(data_path / "non_ptp_prep.nwb", "r", load_namespaces=True) as io:
        nwbfile = io.read()
        session_df = get_file_info(session_dir)
        kwargs = _non_ptp_kwargs(nwbfile)
        add_position(nwbfile, metadata, session_df, **kwargs)
        true_times = {}
        for epoch, stem in GINNY_VIDEOS.items():
            path = session_dir / f"{stem}{HW_SYNC_SUFFIX}"
            data = read_trodes_datafile(path)["data"]
            # True frame times: ginny's own camera clock (a linear clock near
            # 1970) mapped onto the position timestamps of its frames.
            camera_ns = data["HWTimestamp"][:, 0].astype(np.int64)
            camera_time = (camera_ns - camera_ns[0]) / 1e9
            position_frames = nwbfile.processing["position_frame_index"][
                f"series_{epoch}"
            ]
            slope, intercept = np.polyfit(
                camera_time[np.asarray(position_frames.data)],
                np.asarray(position_frames.timestamps),
                1,
            )
            true_time = intercept + slope * camera_time
            # Replace the camera clock by an offset, drifting wall clock.
            wall_time = (
                true_time
                + WALL_CLOCK_OFFSET_S
                + WALL_CLOCK_DRIFT * (true_time - true_time[0])
            )
            start, stop = _epoch_interval(nwbfile, epoch)
            assert start < np.median(wall_time) < stop
            data["HWTimestamp"][:, 0] = np.round(wall_time * 1e9).astype(np.uint64)
            path.unlink()
            _write_camera_hw_sync(data_path / path.name, path, data)
            true_times[epoch] = true_time

        add_associated_video_files(
            nwbfile, metadata, session_df, str(video_dir), **kwargs
        )
        for epoch, true_time in true_times.items():
            timestamps, _ = _assert_video_on_position_clock(
                nwbfile, epoch, f"{GINNY_VIDEOS[epoch]}.h264", len(true_time)
            )
            frame_period = np.median(np.diff(true_time))
            assert np.max(np.abs(timestamps - true_time)) < frame_period


def test_add_associated_video_files_non_ptp_too_few_aligned_frames(non_ptp_session):
    """A video that stops two frames after the acquisition timing pause has too
    few aligned frames to fit the camera clock: raise naming its file rather
    than fall back to HWTimestamp."""
    session_dir, metadata, video_dir = non_ptp_session
    stem = GINNY_VIDEOS[1]
    path = session_dir / f"{stem}{HW_SYNC_SUFFIX}"
    data = read_trodes_datafile(path)["data"]
    with NWBHDF5IO(data_path / "non_ptp_prep.nwb", "r", load_namespaces=True) as io:
        nwbfile = io.read()
        session_df = get_file_info(session_dir)
        kwargs = _non_ptp_kwargs(nwbfile)
        add_position(nwbfile, metadata, session_df, **kwargs)
        first_aligned = nwbfile.processing["position_frame_index"]["series_1"].data[0]
        path.unlink()
        _write_camera_hw_sync(data_path / path.name, path, data[: first_aligned + 2])
        with pytest.raises(
            ValueError, match=rf"Only 2 frame\(s\) of .*{stem}{HW_SYNC_SUFFIX}"
        ):
            add_associated_video_files(
                nwbfile, metadata, session_df, str(video_dir), **kwargs
            )


def test_add_associated_video_files_non_ptp_video_longer_than_recording(
    non_ptp_session,
):
    """Frames whose PosTimestamp is outside the recording are timed from the
    camera clock; the other frames keep the position timestamps."""
    session_dir, metadata, video_dir = non_ptp_session
    epoch, stem = 1, GINNY_VIDEOS[1]
    path = session_dir / f"{stem}{HW_SYNC_SUFFIX}"
    data = read_trodes_datafile(path)["data"]
    hw_step = int(np.median(np.diff(data["HWTimestamp"][:, 0].astype(np.int64))))
    with NWBHDF5IO(data_path / "non_ptp_prep.nwb", "r", load_namespaces=True) as io:
        nwbfile = io.read()
        sample_count = nwbfile.processing["sample_count"]["sample_count"].data[:]
        n_before, n_after, step = 50, 300, 500
        assert sample_count.min() > n_before * step
        offsets_before = np.arange(n_before, 0, -1)
        offsets_after = np.arange(1, n_after + 1)
        before = np.repeat(data[:1], n_before)
        before["PosTimestamp"][:, 0] = sample_count.min() - step * offsets_before
        before["HWframeCount"][:, 0] = data["HWframeCount"][0, 0] - offsets_before
        before["HWTimestamp"][:, 0] = data["HWTimestamp"][0, 0] - np.uint64(
            hw_step
        ) * offsets_before.astype(np.uint64)
        after = np.repeat(data[-1:], n_after)
        after["PosTimestamp"][:, 0] = sample_count.max() + step * offsets_after
        after["HWframeCount"][:, 0] = data["HWframeCount"][-1, 0] + offsets_after
        after["HWTimestamp"][:, 0] = data["HWTimestamp"][-1, 0] + np.uint64(
            hw_step
        ) * offsets_after.astype(np.uint64)
        path.unlink()
        _write_camera_hw_sync(
            data_path / path.name, path, np.concatenate([before, data, after])
        )

        _add_non_ptp_position_and_video(nwbfile, metadata, session_dir, video_dir)
        timestamps, frame_ind = _assert_video_on_position_clock(
            nwbfile, epoch, f"{stem}.h264", n_before + len(data) + n_after
        )
        assert not np.isin(np.arange(n_before), frame_ind).any()
        assert not np.isin(np.arange(n_after) + n_before + len(data), frame_ind).any()
        # the added frames continue the camera clock: one frame step apart
        for added in (timestamps[: n_before + 1], timestamps[-n_after - 1 :]):
            assert np.allclose(np.diff(added), hw_step / 1e9, rtol=1e-4, atol=0)


def test_add_associated_video_files_non_ptp_video_outside_recording(non_ptp_session):
    """A camera-clock video with no frame inside the epoch's recording cannot be
    placed in time: raise naming its .cameraHWSync file."""
    session_dir, metadata, video_dir = non_ptp_session
    stem = GINNY_VIDEOS[1]
    path = session_dir / f"{stem}{HW_SYNC_SUFFIX}"
    data = read_trodes_datafile(path)["data"]
    with NWBHDF5IO(data_path / "non_ptp_prep.nwb", "r", load_namespaces=True) as io:
        nwbfile = io.read()
        sample_count = nwbfile.processing["sample_count"]["sample_count"].data[:]
        data["PosTimestamp"] += np.uint32(
            sample_count.max() + 1000 - data["PosTimestamp"].min()
        )
        path.unlink()
        _write_camera_hw_sync(data_path / path.name, path, data)
        with pytest.raises(ValueError, match=rf"{stem}{HW_SYNC_SUFFIX}"):
            add_associated_video_files(
                nwbfile,
                metadata,
                get_file_info(session_dir),
                str(video_dir),
                **_non_ptp_kwargs(nwbfile),
            )


def test_add_associated_video_files_non_ptp_two_cameras_one_epoch(non_ptp_session):
    """Each camera's video is timed from its own .cameraHWSync file."""
    session_dir, metadata, video_dir = non_ptp_session
    epoch, stem = 1, GINNY_VIDEOS[1]
    second_stem = stem[:-1] + "2"  # same epoch, video index 2
    data = read_trodes_datafile(session_dir / f"{stem}{HW_SYNC_SUFFIX}")["data"]
    n_second = len(data) - 20_000  # the second camera stops earlier
    _write_camera_hw_sync(
        data_path / f"{stem}{HW_SYNC_SUFFIX}",
        session_dir / f"{second_stem}{HW_SYNC_SUFFIX}",
        data[:n_second],
    )
    (session_dir / f"{second_stem}.h264").touch()
    metadata["associated_video_files"].append(
        {"name": f"{second_stem}.h264", "camera_id": 1, "task_epochs": [epoch]}
    )
    with NWBHDF5IO(data_path / "non_ptp_prep.nwb", "r", load_namespaces=True) as io:
        nwbfile = io.read()
        _add_non_ptp_position_and_video(nwbfile, metadata, session_dir, video_dir)
        first, _ = _assert_video_on_position_clock(
            nwbfile, epoch, f"{stem}.h264", len(data)
        )
        second = nwbfile.processing["video_files"]["video"][
            f"{second_stem}.h264"
        ].timestamps
        assert second.shape == (n_second,)
        assert np.all(np.isfinite(second))
        # the same frames, fitted from fewer rows: within a millisecond
        assert np.allclose(second, first[:n_second], rtol=0, atol=1e-3)


def test_add_associated_video_files_non_ptp_camera_clock_jump(non_ptp_session):
    """A camera clock that jumps mid-video does not fit the aligned frame times:
    raise naming the .cameraHWSync file rather than writing shifted times."""
    session_dir, metadata, video_dir = non_ptp_session
    stem = GINNY_VIDEOS[1]
    path = session_dir / f"{stem}{HW_SYNC_SUFFIX}"
    data = read_trodes_datafile(path)["data"]
    data["HWTimestamp"][len(data) // 2 :] += np.uint64(1_000_000_000)  # +1 s
    path.unlink()
    _write_camera_hw_sync(data_path / path.name, path, data)
    with NWBHDF5IO(data_path / "non_ptp_prep.nwb", "r", load_namespaces=True) as io:
        nwbfile = io.read()
        with pytest.raises(ValueError, match=rf"{stem}{HW_SYNC_SUFFIX}.*residual"):
            add_associated_video_files(
                nwbfile,
                metadata,
                get_file_info(session_dir),
                str(video_dir),
                **_non_ptp_kwargs(nwbfile),
            )


def test_non_ptp_with_camera_dio_unchanged(non_ptp_session):
    """With a camera DIO channel, non-PTP cameras stay aligned with its ticks:
    the video timestamps are those of get_video_timestamps_no_ptp, no camera
    is timed from the .rec clock (no camera timing needed, no fallback table)
    and the series descriptions have no timing note."""
    session_dir, metadata, video_dir = non_ptp_session
    with NWBHDF5IO(data_path / "non_ptp_prep.nwb", "r", load_namespaces=True) as io:
        nwbfile = io.read()
        session_df = get_file_info(session_dir)
        kwargs = _non_ptp_kwargs(nwbfile)
        # create_nwbs computes no camera timing for it
        assert has_camera_dio(nwbfile)
        add_position(nwbfile, metadata, session_df, **kwargs)
        add_associated_video_files(
            nwbfile, metadata, session_df, str(video_dir), **kwargs
        )
        assert FALLBACK_TABLE not in nwbfile.intervals
        position = nwbfile.processing["behavior"]["position"]
        for epoch, stem in GINNY_VIDEOS.items():
            video = nwbfile.processing["video_files"]["video"][f"{stem}.h264"]
            expected = get_video_timestamps_no_ptp(
                session_dir / f"{stem}{HW_SYNC_SUFFIX}",
                nwbfile,
                epoch,
                kwargs["rec_dci_timestamps"],
                kwargs["sample_count"],
            )
            np.testing.assert_array_equal(video.timestamps, expected)
            assert video.description == "video of animal behavior from epoch"
            assert position[f"led_0_series_{epoch}"].description == "xloc, yloc"


@pytest.mark.parametrize("other_index", [None, "2"])
def test_add_associated_video_files_missing_camera_hw_sync(
    non_ptp_session, other_index
):
    """A video without its own .cameraHWSync (none for the epoch, or only
    another camera's) raises a ValueError naming the video."""
    session_dir, metadata, video_dir = non_ptp_session
    stem = GINNY_VIDEOS[2]
    hw_sync = session_dir / f"{stem}{HW_SYNC_SUFFIX}"
    if other_index is None:
        hw_sync.unlink()
    else:
        hw_sync.rename(session_dir / f"{stem[:-1]}{other_index}{HW_SYNC_SUFFIX}")
    with NWBHDF5IO(data_path / "non_ptp_prep.nwb", "r", load_namespaces=True) as io:
        nwbfile = io.read()
        with pytest.raises(ValueError, match=rf"{stem}\.h264"):
            add_associated_video_files(
                nwbfile,
                metadata,
                get_file_info(session_dir),
                str(video_dir),
                **_non_ptp_kwargs(nwbfile),
            )


def test_add_associated_video_files_ptp_uses_hw_timestamps(ptp_session, tmp_path):
    """With PTP and every frame on PTP time (the sample), every frame's
    timestamp is the camera HWTimestamp."""
    metadata, _ = convert_yaml.load_metadata(
        data_path / "20230622_sample_metadata.yml", []
    )
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    convert_yaml.add_cameras(nwbfile, metadata)
    path_df = get_file_info(data_path)
    session_df = path_df[path_df.animal == "sample"]
    camera_timing = get_camera_timing(
        metadata, session_df, _ptp_nwbfile(ptp_session)[1]
    )
    add_associated_video_files(
        nwbfile, metadata, session_df, str(tmp_path), camera_timing=camera_timing
    )
    for video_metadata in metadata["associated_video_files"]:
        stem = video_metadata["name"].rsplit(".", 1)[0]
        hw_sync = read_trodes_datafile(data_path / f"{stem}{HW_SYNC_SUFFIX}")
        expected = np.squeeze(hw_sync["data"]["HWTimestamp"]).astype(np.float64) / 1e9
        timestamps = nwbfile.processing["video_files"]["video"][
            video_metadata["name"]
        ].timestamps
        assert timestamps.dtype == np.float64
        assert timestamps.tobytes() == expected.tobytes()


# The sample session is PTP. Its camera files: epoch -> .cameraHWSync name
SAMPLE_HW_SYNC = {
    epoch: f"20230622_sample_0{epoch}_a1.1.videoTimeStamps.cameraHWSync"
    for epoch in (1, 2)
}
HOUR_NS = 3600 * 10**9
FALLBACK_TABLE = "camera_timing_fallback"
WINDOW = DEFAULT_PTP_OFFSET_WINDOW_S


@pytest.fixture(scope="module")
def ptp_session():
    """Sample (PTP) session files, metadata and rec iterator."""
    path_df = get_file_info(data_path)
    session_df = path_df[path_df.animal == "sample"]
    metadata, _ = convert_yaml.load_metadata(
        data_path / "20230622_sample_metadata.yml", [data_path / "tetrode_12.5.yml"]
    )
    rec_dci = RecFileDataChunkIterator(
        session_df[session_df.file_extension == ".rec"].full_path.to_list(),
        interpolate_dropped_packets=False,
        stream_id="trodes",
    )
    return session_df, metadata, rec_dci


def _ptp_nwbfile(ptp_session):
    """NWB file with the cameras, epochs and sample counts add_position needs,
    and the session's RecClock."""
    session_df, metadata, rec_dci = ptp_session
    rec_file = session_df[session_df.file_extension == ".rec"].full_path.iloc[0]
    nwbfile = convert_yaml.initialize_nwb(
        metadata, convert_rec_header.read_header(rec_file)
    )
    convert_yaml.add_cameras(nwbfile, metadata)
    add_epochs(nwbfile, session_df, rec_dci.neo_io)
    add_sample_count(nwbfile, rec_dci)
    rec_clock = RecClock(
        rec_dci.neo_io,
        nwbfile.processing["sample_count"]["sample_count"].data,
        rec_dci.timestamps,
    )
    return nwbfile, rec_clock


def _add_position(nwbfile, metadata, session_df, rec_clock, offset_window=WINDOW):
    """Add position with the session's camera timing (get_camera_timing) and
    return that timing."""
    camera_timing = get_camera_timing(metadata, session_df, rec_clock, offset_window)
    add_position(nwbfile, metadata, session_df, camera_timing=camera_timing)
    return camera_timing


def _epoch_slice(session_df, rec_clock, epoch):
    rec_files = session_df[
        (session_df.epoch == epoch) & (session_df.file_extension == ".rec")
    ].full_path
    return rec_clock.epoch_slice(rec_files)


def _camera_data(path):
    """HWTimestamp (ns) and PosTimestamp columns of a .cameraHWSync file."""
    data = read_trodes_datafile(path)["data"]
    return data["HWTimestamp"][:, 0], data["PosTimestamp"][:, 0]


def _first_after_pause(hw_ns):
    """Index of the first frame after the acquisition timing pause."""
    diff_s = np.diff(hw_ns.astype(np.int64)) / 1e9
    is_pause = (diff_s > DEFAULT_MIN_PTP_PAUSE_S) & (diff_s < DEFAULT_MAX_PTP_PAUSE_S)
    return np.flatnonzero(is_pause)[0] + 1


HW_NS, POS = _camera_data(data_path / SAMPLE_HW_SYNC[1])
COUNT = read_trodes_datafile(data_path / SAMPLE_HW_SYNC[1])["data"]["HWframeCount"][
    :, 0
]
FIRST = _first_after_pause(HW_NS)  # first frame kept for position
FRAME_INTERVAL = np.median(np.diff(HW_NS.astype(np.int64))) / 1e9


def _write_camera_file(session_df, tmp_path, data, epoch=1):
    """Write `data` as epoch's .cameraHWSync in tmp_path (with the sample's
    header) and return session_df pointing at it."""
    source = data_path / SAMPLE_HW_SYNC[epoch]
    copy = tmp_path / source.name
    _write_camera_hw_sync(source, copy, data)
    session_df = session_df.copy()
    session_df.loc[session_df.full_path == str(source), "full_path"] = str(copy)
    assert (session_df.full_path == str(copy)).sum() == 1
    return session_df


def _perturbed_session(session_df, tmp_path, perturb, epoch=1):
    """Copy an epoch's .cameraHWSync into tmp_path, changed in place by
    `perturb(hw_ns, pos_timestamps)` (views of the HWTimestamp and PosTimestamp
    columns), and return session_df pointing at the copy."""
    data = read_trodes_datafile(data_path / SAMPLE_HW_SYNC[epoch])["data"].copy()
    perturb(data["HWTimestamp"][:, 0], data["PosTimestamp"][:, 0])
    return _write_camera_file(session_df, tmp_path, data, epoch)


def _sample_rec_time(session_df, rec_clock):
    """Arrival time and raw offset (camera clock minus arrival) of each frame
    of the unmodified epoch 1 camera file."""
    summary = compute_ptp_offsets(
        HW_NS / 1e9,
        POS,
        COUNT,
        camera_filepath=SAMPLE_HW_SYNC[1],
        rec_clock=rec_clock,
        epoch_slice=_epoch_slice(session_df, rec_clock, 1),
    )
    return summary.rec_time, HW_NS / 1e9 - summary.rec_time


def _summary(session_df, rec_clock, epoch=1):
    """PTPOffsetSummary of the epoch's (possibly perturbed) camera file."""
    camera_file = _camera_file(session_df, epoch)
    data = read_trodes_datafile(camera_file)["data"]
    return compute_ptp_offsets(
        data["HWTimestamp"][:, 0].astype(np.float64) / 1e9,
        data["PosTimestamp"][:, 0],
        data["HWframeCount"][:, 0],
        camera_filepath=camera_file,
        rec_clock=rec_clock,
        epoch_slice=_epoch_slice(session_df, rec_clock, epoch),
        offset_window=WINDOW,
    )


def _shift_to_1970(hw_ns, frames):
    """Put `frames` on a camera clock counting from power-on, frame 0 at 1 h
    after 1970."""
    hw_ns[frames] = hw_ns[frames] - hw_ns[0] + HOUR_NS


def _to_1970(hw_ns, pos):
    """Camera clock counting from power-on: frames start 1 h after 1970."""
    _shift_to_1970(hw_ns, slice(None))


def _plus_2_s(hw_ns, pos):
    hw_ns += 2 * 10**9


def _minus_40_s(hw_ns, pos):
    """A steady offset far outside the window (real case: SC131)."""
    hw_ns -= 40 * 10**9


def _frame_times(nwbfile, epoch=1):
    """Frame index and time of each position frame."""
    series = nwbfile.processing["position_frame_index"][f"series_{epoch}"]
    return np.asarray(series.data), np.asarray(series.timestamps)


def _camera_file(session_df, epoch=1):
    return session_df[
        (session_df.file_extension == ".cameraHWSync") & (session_df.epoch == epoch)
    ].full_path.iloc[0]


def _add_videos(nwbfile, metadata, session_df, tmp_path, camera_timing):
    video_directory = tmp_path / "videos"
    video_directory.mkdir()
    add_associated_video_files(
        nwbfile,
        metadata,
        session_df,
        str(video_directory),
        camera_timing=camera_timing,
    )
    videos = nwbfile.processing["video_files"]["video"]
    for epoch in (1, 2):
        timestamps = videos[f"20230622_sample_0{epoch}_a1.1.h264"].timestamps
        assert np.all(np.diff(timestamps) > 0), f"epoch {epoch} video not increasing"
    return videos


def _intervals(nwbfile, camera_timing):
    """Add the fallback table from camera_timing and return it as a DataFrame,
    checking that rows are sorted and have positive durations."""
    add_camera_timing_fallback_intervals(nwbfile, camera_timing, WINDOW)
    intervals = nwbfile.intervals[FALLBACK_TABLE].to_dataframe()
    assert np.all(np.diff(intervals.start_time) >= 0)
    assert np.all(intervals.stop_time > intervals.start_time)
    return intervals


def test_ptp_all_good_unchanged(ptp_session, tmp_path):
    """Unmodified PTP sample: offsets inside the window; position and video
    timestamps are HWTimestamp; no fallback intervals or notes."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)
    for epoch, name in SAMPLE_HW_SYNC.items():
        hw_ns, pos = _camera_data(data_path / name)
        summary = compute_ptp_offsets(
            hw_ns / 1e9,
            pos,
            read_trodes_datafile(data_path / name)["data"]["HWframeCount"][:, 0],
            camera_filepath=name,
            rec_clock=rec_clock,
            epoch_slice=_epoch_slice(session_df, rec_clock, epoch),
        )
        raw_offset = hw_ns / 1e9 - summary.rec_time
        print(
            f"epoch {epoch}: {summary.is_comparable.sum()} of {len(hw_ns)} "
            f"frames compared, {summary.segment[-1] + 1} camera clock segments; "
            f"de-jittered offsets {summary.offset_s.min() * 1e3:.1f} to "
            f"{summary.offset_s.max() * 1e3:.1f} ms, raw offsets "
            f"{raw_offset.min() * 1e3:.1f} to {raw_offset.max() * 1e3:.1f} ms"
        )
        # frame-arrival lag: camera time a few tens of ms before arrival
        assert -0.1 < summary.offset_s.min() < summary.offset_s.max() < 0
        assert summary.is_comparable.all()
        assert not summary.is_bad.any()
        # the frame counter restarts at the timing pause
        assert summary.segment[-1] == 1

    camera_timing = _add_position(nwbfile, metadata, session_df, rec_clock)
    assert {timing.action for timing in camera_timing.values()} == {"none"}
    videos = _add_videos(nwbfile, metadata, session_df, tmp_path, camera_timing)
    for epoch, name in SAMPLE_HW_SYNC.items():
        hw_ns, _ = _camera_data(data_path / name)
        frame_ind, timestamps = _frame_times(nwbfile, epoch)
        assert np.array_equal(timestamps, hw_ns[frame_ind] / 1e9)
        # position starts at the first frame after the timing pause
        timing = camera_timing[_camera_file(session_df, epoch)]
        assert frame_ind[0] == timing.first_frame_after_pause
        video = videos[f"{name.split('.')[0]}.1.h264"]
        assert np.array_equal(video.timestamps, hw_ns / 1e9)
        assert video.description == "video of animal behavior from epoch"
        position = nwbfile.processing["behavior"]["position"]
        assert position[f"led_0_series_{epoch}"].description == "xloc, yloc"
    add_camera_timing_fallback_intervals(nwbfile, camera_timing, WINDOW)
    assert FALLBACK_TABLE not in nwbfile.intervals


# The sample's camera clock is on PTP time, so its HWTimestamp is each frame's
# true time; perturbed frames are timed from the .rec clock and compared to it.
TRUTH = HW_NS / 1e9
# Fallback times of the sample are within this of the truth (seconds). The
# fitted lines are within 1 ms; per-frame arrival times plus the latency are
# up to 3 ms off on these frames (the sample's offsets spread over 18 ms).
SAMPLE_FIT_TOLERANCE = 0.002


def _max_error(times, frames, truth=TRUTH):
    return float(np.max(np.abs(times[frames] - truth[frames])))


@pytest.mark.parametrize(
    ("bad_frames", "shift_ns", "reason"),
    [
        # late lock: camera clock in 1970 from the start to 40 frames after
        # the timing pause
        pytest.param(slice(0, FIRST + 40), None, "clock_1970", id="late_lock_1970"),
        pytest.param(slice(100, 150), 2 * 10**9, "clock_offset", id="mid_file_2s"),
        pytest.param(
            slice(len(HW_NS) - 1, None), 3 * HOUR_NS, "clock_offset", id="last_frame"
        ),
    ],
)
def test_ptp_fallback(ptp_session, tmp_path, bad_frames, shift_ns, reason):
    """Bad frames are timed by a line through their arrival times plus the
    median latency of the good frames, close to their true time; position and
    video share the times; one interval row per stretch; the series
    descriptions say so."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)

    def perturb(hw_ns, pos):
        if shift_ns is None:
            _shift_to_1970(hw_ns, bad_frames)
        else:
            hw_ns[bad_frames] += shift_ns

    session_df = _perturbed_session(session_df, tmp_path, perturb)
    camera_timing = _add_position(nwbfile, metadata, session_df, rec_clock)

    sample_rec_time, sample_offset = _sample_rec_time(session_df, rec_clock)
    is_bad = np.zeros(len(HW_NS), dtype=bool)
    is_bad[bad_frames] = True
    summary = _summary(session_df, rec_clock)
    np.testing.assert_array_equal(summary.is_bad, is_bad)
    # the latency: median de-jittered offset of the frames on PTP time
    latency = np.median(summary.offset_s[~is_bad])
    timing = camera_timing[_camera_file(session_df)]
    times = timing.frame_timestamps
    np.testing.assert_array_equal(times[~is_bad], TRUTH[~is_bad])
    fit_error = _max_error(times, is_bad)
    per_frame_error = _max_error(
        sample_rec_time + np.median(sample_offset[~is_bad]), is_bad
    )
    print(
        f"max error: fit {fit_error * 1e3:.2f} ms, per-frame arrival + latency "
        f"{per_frame_error * 1e3:.2f} ms"
    )
    assert fit_error < SAMPLE_FIT_TOLERANCE

    frame_ind, timestamps = _frame_times(nwbfile)
    np.testing.assert_array_equal(timestamps, times[frame_ind])
    assert timing.action == "partial_fallback"
    assert timing.latency == latency
    assert timing.n_bad == is_bad.sum()
    assert timing.n_stretches == 1
    frame_interval = np.median(
        np.diff(_camera_data(tmp_path / SAMPLE_HW_SYNC[1])[0] / 1e9)
    )
    # each bad frame counts until the next frame, at most one frame interval,
    # so the late lock's timing pause (no frames) is not counted
    bad = np.flatnonzero(is_bad)
    step = np.minimum(np.append(np.diff(times), np.inf), frame_interval)
    assert timing.fallback_seconds == pytest.approx(np.sum(step[is_bad]))

    # one row per camera clock segment of bad frames: the late lock's 1970
    # stretch is split at the timing pause, where the frame counter restarts
    intervals = _intervals(nwbfile, camera_timing)
    assert len(intervals) == len(np.unique(summary.segment[is_bad]))
    assert set(intervals.camera_file) == {SAMPLE_HW_SYNC[1]}
    assert set(zip(intervals.reason, intervals.method, strict=True)) == {
        (reason, "rec_time_plus_latency")
    }
    assert set(intervals.latency) == {latency}
    assert intervals.start_time.iloc[0] == times[bad[0]]
    assert intervals.stop_time.iloc[-1] == min(
        times[bad[-1]] + frame_interval,
        times[bad[-1] + 1] if bad[-1] + 1 < len(times) else np.inf,
    )

    note = (
        f"Timestamps for {timing.fallback_seconds:.1f} s of this camera's frames "
        "(1 stretch) come from the .rec clock because the camera clock was not "
        "on PTP time; see intervals/camera_timing_fallback."
    )
    position = nwbfile.processing["behavior"]["position"]
    assert position["led_0_series_1"].description == f"xloc, yloc. {note}"
    assert position["led_0_series_2"].description == "xloc, yloc"

    # the video uses the same per-frame times, without recomputing them
    videos = _add_videos(nwbfile, metadata, session_df, tmp_path, camera_timing)
    video = videos["20230622_sample_01_a1.1.h264"]
    np.testing.assert_array_equal(video.timestamps, times)
    assert video.description == f"video of animal behavior from epoch. {note}"


def test_ptp_late_lock_at_pause(ptp_session, tmp_path):
    """Camera clock in 1970 for every frame before the timing pause and on PTP
    time after it: the pause is found on the .rec clock; position keeps the
    camera clock; the video's pre-pause frames are timed from the .rec
    clock, close to their true time."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)

    def late_lock(hw_ns, pos):
        _shift_to_1970(hw_ns, slice(None, FIRST))

    session_df = _perturbed_session(session_df, tmp_path, late_lock)
    camera_timing = _add_position(nwbfile, metadata, session_df, rec_clock)
    frame_ind, timestamps = _frame_times(nwbfile)
    assert frame_ind[0] == FIRST
    assert camera_timing[_camera_file(session_df)].first_frame_after_pause == FIRST
    assert np.array_equal(timestamps, TRUTH[frame_ind])

    videos = _add_videos(nwbfile, metadata, session_df, tmp_path, camera_timing)
    video_times = np.asarray(videos["20230622_sample_01_a1.1.h264"].timestamps)
    np.testing.assert_array_equal(video_times[FIRST:], TRUTH[FIRST:])
    fit_error = _max_error(video_times, slice(0, FIRST))
    print(f"max error of the {FIRST} pre-pause frames: {fit_error * 1e3:.2f} ms")
    assert fit_error < SAMPLE_FIT_TOLERANCE
    intervals = _intervals(nwbfile, camera_timing)
    assert list(zip(intervals.reason, intervals.method, strict=True)) == [
        ("clock_1970", "rec_time_plus_latency")
    ]


@pytest.mark.parametrize(
    ("perturb", "reason"),
    [
        pytest.param(_to_1970, "clock_1970", id="all_frames_1970"),
        pytest.param(_plus_2_s, "clock_offset", id="steady_plus_2s"),
        pytest.param(_minus_40_s, "clock_offset", id="steady_minus_40s"),
    ],
)
def test_ptp_camera_not_on_ptp(ptp_session, tmp_path, perturb, reason):
    """One camera never on PTP time, the other good: the good camera keeps its
    HWTimestamp; every frame of the bad one is timed by a line through the
    arrival times (no latency term), so late by the camera's typical
    latency, in position and video, with one interval row."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)
    session_df = _perturbed_session(session_df, tmp_path, perturb)
    camera_timing = _add_position(nwbfile, metadata, session_df, rec_clock)

    # good camera (epoch 2): unchanged
    hw_2, _ = _camera_data(data_path / SAMPLE_HW_SYNC[2])
    frame_ind, timestamps = _frame_times(nwbfile, epoch=2)
    assert np.array_equal(timestamps, hw_2[frame_ind] / 1e9)
    assert camera_timing[_camera_file(session_df, 2)].action == "none"

    # bad camera (epoch 1): its typical arrival time
    _, sample_offset = _sample_rec_time(session_df, rec_clock)
    timing = camera_timing[_camera_file(session_df)]
    times = timing.frame_timestamps
    fit_error = _max_error(times, slice(None), TRUTH - np.median(sample_offset))
    print(f"max error from the typical arrival time: {fit_error * 1e3:.2f} ms")
    assert fit_error < SAMPLE_FIT_TOLERANCE
    frame_ind, timestamps = _frame_times(nwbfile, epoch=1)
    assert frame_ind[0] == FIRST
    np.testing.assert_array_equal(timestamps, times[frame_ind])
    assert timing.action == "whole_file_fallback"
    assert timing.fallback_fraction == 1.0

    # one row per camera clock segment: before and after the timing pause,
    # where the frame counter restarts
    intervals = _intervals(nwbfile, camera_timing)
    assert len(intervals) == 2
    assert set(intervals.camera_file) == {SAMPLE_HW_SYNC[1]}
    assert set(zip(intervals.reason, intervals.method, strict=True)) == {
        (reason, "rec_time_at_arrival")
    }
    assert intervals.latency.isna().all()
    assert list(timing.fallback_runs.start_frame) == [0, FIRST]
    assert intervals.start_time.iloc[0] == times[0]
    assert intervals.stop_time.iloc[-1] == pytest.approx(times[-1] + FRAME_INTERVAL)

    videos = _add_videos(nwbfile, metadata, session_df, tmp_path, camera_timing)
    video = videos["20230622_sample_01_a1.1.h264"]
    np.testing.assert_array_equal(video.timestamps, times)
    assert "Timestamps for all of this camera's frames" in video.description
    assert np.array_equal(videos["20230622_sample_02_a1.1.h264"].timestamps, hw_2 / 1e9)


def test_ptp_whole_file_reason_is_dominant(ptp_session, tmp_path):
    """A camera mostly in 1970 with a few frames off by 2 s and fewer than 30
    on PTP time: whole-file rows, all with the reason of most bad frames, one
    per camera clock segment (split where the clock jumps by 2 s, at the
    timing pause, and where it resets to 1970)."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)

    def perturb(hw_ns, pos):
        _shift_to_1970(hw_ns, slice(20, None))  # 1970 after frame 20
        hw_ns[5:10] += 2 * 10**9  # off by 2 s

    session_df = _perturbed_session(session_df, tmp_path, perturb)
    camera_timing = _add_position(nwbfile, metadata, session_df, rec_clock)
    intervals = _intervals(nwbfile, camera_timing)
    assert (
        list(zip(intervals.reason, intervals.method, strict=True))
        == [("clock_1970", "rec_time_at_arrival")] * 5
    )
    timing = camera_timing[_camera_file(session_df)]
    assert list(timing.fallback_runs.start_frame) == [0, 5, FIRST, 10, 20]
    assert timing.n_stretches == 1
    # contiguous rows end no later than the next row starts, and have length
    runs = timing.fallback_runs
    assert np.all(runs.stop_time.to_numpy()[:-1] <= runs.start_time.to_numpy()[1:])
    assert np.all(runs.stop_time > runs.start_time)


def test_ptp_camera_not_on_ptp_video_only(ptp_session, tmp_path):
    """Without position, the video gets the times of its camera file's check."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)
    session_df = _perturbed_session(session_df, tmp_path, _to_1970)
    video_directory = tmp_path / "videos"
    video_directory.mkdir()
    camera_timing = get_camera_timing(metadata, session_df, rec_clock)
    add_associated_video_files(
        nwbfile,
        metadata,
        session_df,
        str(video_directory),
        camera_timing=camera_timing,
    )
    expected = _get_camera_timing(
        _camera_file(session_df),
        rec_clock=rec_clock,
        epoch_slice=_epoch_slice(session_df, rec_clock, 1),
        offset_window=WINDOW,
    )
    video = nwbfile.processing["video_files"]["video"]["20230622_sample_01_a1.1.h264"]
    np.testing.assert_array_equal(video.timestamps, expected.frame_timestamps)
    assert (
        list(_intervals(nwbfile, camera_timing).method) == ["rec_time_at_arrival"] * 2
    )


def test_ptp_empty_camera_file_video(ptp_session, tmp_path):
    """A camera file without frames gives an empty video series, as on main."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)
    data = read_trodes_datafile(data_path / SAMPLE_HW_SYNC[1])["data"][:0]
    session_df = _write_camera_file(session_df, tmp_path, data)
    video_directory = tmp_path / "videos"
    video_directory.mkdir()
    camera_timing = get_camera_timing(metadata, session_df, rec_clock)
    add_associated_video_files(
        nwbfile,
        metadata,
        session_df,
        str(video_directory),
        camera_timing=camera_timing,
    )
    video = nwbfile.processing["video_files"]["video"]["20230622_sample_01_a1.1.h264"]
    assert len(video.timestamps) == 0
    assert camera_timing[_camera_file(session_df)].action == "none"
    assert camera_timing[_camera_file(session_df)].first_frame_after_pause is None


def test_ptp_strict_mode_raises_on_session_timing(ptp_session, tmp_path):
    """Strict mode checks the session's camera timing, before anything is
    added: one camera file is not on PTP time."""
    session_df, metadata, _ = ptp_session
    _, rec_clock = _ptp_nwbfile(ptp_session)
    session_df = _perturbed_session(session_df, tmp_path, _to_1970)
    camera_timing = get_camera_timing(metadata, session_df, rec_clock)
    with pytest.raises(ValueError, match="in 1 camera file") as error:
        raise_on_ptp_mismatch(camera_timing)
    assert SAMPLE_HW_SYNC[1] in str(error.value)
    assert SAMPLE_HW_SYNC[2] not in str(error.value)


def test_ptp_missing_camera_timing_raises(ptp_session, tmp_path):
    """With PTP, position and video raise naming the camera file if its
    timing (get_camera_timing) is not given."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)
    camera_timing = get_camera_timing(metadata, session_df, rec_clock)
    del camera_timing[_camera_file(session_df, 2)]
    match = f"No PTP camera timing for .*{SAMPLE_HW_SYNC[2]}"
    with pytest.raises(ValueError, match=match):
        add_position(nwbfile, metadata, session_df, camera_timing=camera_timing)
    with pytest.raises(ValueError, match=match):
        add_associated_video_files(
            nwbfile,
            metadata,
            session_df,
            str(tmp_path),
            camera_timing=camera_timing,
        )
    with pytest.raises(ValueError, match="No PTP camera timing"):
        add_position(nwbfile, metadata, session_df)


def test_ptp_frozen_pos_timestamp_keeps_ptp_time(ptp_session, tmp_path):
    """Frames that arrived while the .rec clock was paused (mid-file) or
    stopped (at the end), camera on PTP time, are not compared and keep their
    HWTimestamp: across a camera clock gap of 2 s with the frame count
    advancing to match, and after a frame counter restart where the camera
    clock advances by one frame (no compared frame after it: the clock is
    continuous, so the frames keep the state of the frames before)."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)
    data = read_trodes_datafile(data_path / SAMPLE_HW_SYNC[1])["data"].copy()
    hw_ns, pos = data["HWTimestamp"][:, 0], data["PosTimestamp"][:, 0]
    count = data["HWframeCount"][:, 0]
    pos[101:140] = pos[100]
    pos[-20:] = pos[-21]
    # camera kept running (and counting) across a 2 s gap
    hw_ns[-15:] += 2 * 10**9
    count[-15:] += 60
    # the frame counter restarts; the camera clock goes on
    count[-10:] = np.arange(1, 11)
    session_df = _write_camera_file(session_df, tmp_path, data)
    camera_timing = _add_position(nwbfile, metadata, session_df, rec_clock)
    timing = camera_timing[_camera_file(session_df)]
    np.testing.assert_array_equal(timing.frame_timestamps, hw_ns / 1e9)
    assert timing.action == "none"
    add_camera_timing_fallback_intervals(nwbfile, camera_timing, WINDOW)
    assert FALLBACK_TABLE not in nwbfile.intervals


def test_ptp_frozen_pos_timestamp_in_fallback(ptp_session, tmp_path):
    """Frames that arrived while the .rec clock was paused, inside a 1970
    stretch, are timed on the stretch's line, close to their true time."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)
    late_lock = slice(0, FIRST + 80)  # 1970 from the start to here
    anchor = FIRST + 19
    frozen = slice(anchor + 1, anchor + 21)

    def perturb(hw_ns, pos):
        _shift_to_1970(hw_ns, late_lock)
        pos[frozen] = pos[anchor]

    session_df = _perturbed_session(session_df, tmp_path, perturb)
    camera_timing = _add_position(nwbfile, metadata, session_df, rec_clock)
    timing = camera_timing[_camera_file(session_df)]
    times = timing.frame_timestamps
    assert np.all(np.diff(times) > 0)
    fit_error = _max_error(times, late_lock)
    frozen_error = _max_error(times, frozen)
    print(
        f"max error: {fit_error * 1e3:.2f} ms, frozen frames {frozen_error * 1e3:.2f} ms"
    )
    assert fit_error < SAMPLE_FIT_TOLERANCE
    assert timing.n_stretches == 1

    # split at the timing pause, where the frame counter restarts
    intervals = _intervals(nwbfile, camera_timing)
    assert (
        list(zip(intervals.reason, intervals.method, strict=True))
        == [("clock_1970", "rec_time_plus_latency")] * 2
    )
    assert intervals.stop_time.iloc[-1] == pytest.approx(
        times[late_lock.stop - 1] + FRAME_INTERVAL
    )


def test_ptp_camera_clock_jump_in_fallback(ptp_session, tmp_path):
    """A camera clock jump of 3 h inside a 1970 stretch splits it into
    segments (also split at the timing pause), each with its own line and row,
    all close to the true times."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)
    late_lock = slice(0, FIRST + 80)
    jump = FIRST + 30

    def perturb(hw_ns, pos):
        _shift_to_1970(hw_ns, late_lock)
        hw_ns[jump : late_lock.stop] += 3 * HOUR_NS

    session_df = _perturbed_session(session_df, tmp_path, perturb)
    camera_timing = _add_position(nwbfile, metadata, session_df, rec_clock)
    timing = camera_timing[_camera_file(session_df)]
    fit_error = _max_error(timing.frame_timestamps, late_lock)
    print(f"max error: {fit_error * 1e3:.2f} ms")
    assert fit_error < SAMPLE_FIT_TOLERANCE
    assert timing.n_stretches == 1
    runs = timing.fallback_runs
    assert list(runs.start_frame) == [0, FIRST, jump]
    assert list(runs.stop_frame) == [FIRST - 1, jump - 1, late_lock.stop - 1]
    assert set(runs.reason) == {"clock_1970"}


def test_ptp_frozen_pos_timestamp_camera_jump_in_fallback_raises(ptp_session, tmp_path):
    """A camera clock jump at a frame that arrived while the .rec clock was
    paused, inside a 1970 stretch, with no compared frame after it before the
    clock locks to PTP time: that camera clock segment cannot be checked or
    timed, so it raises naming the file and frames."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)

    def perturb(hw_ns, pos):
        _shift_to_1970(hw_ns, slice(None, FIRST + 80))
        pos[FIRST + 20 : FIRST + 80] = pos[FIRST + 19]
        hw_ns[FIRST + 30 : FIRST + 80] += 3 * HOUR_NS

    session_df = _perturbed_session(session_df, tmp_path, perturb)
    with pytest.raises(
        ValueError,
        match=f"{SAMPLE_HW_SYNC[1]}: no frame from frame {FIRST + 30} to "
        f"{FIRST + 79} can be compared",
    ):
        _add_position(nwbfile, metadata, session_df, rec_clock)


def test_ptp_no_timing_pause_raises(ptp_session, tmp_path):
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)

    def remove_pause(hw_ns, pos):
        # arrival times continue at the frame rate across the pause
        pos[FIRST:] -= pos[FIRST] - pos[FIRST - 1] - (pos[FIRST - 1] - pos[FIRST - 2])

    session_df = _perturbed_session(session_df, tmp_path, remove_pause)
    with pytest.raises(
        ValueError, match=f"{SAMPLE_HW_SYNC[1]}: no acquisition timing pause"
    ):
        _add_position(nwbfile, metadata, session_df, rec_clock)


def test_ptp_custom_window(ptp_session, tmp_path):
    session_df, metadata, _ = ptp_session
    # a steady +2 s offset is on PTP time for a window that allows it
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)
    shifted_df = _perturbed_session(session_df, tmp_path, _plus_2_s)
    camera_timing = _add_position(
        nwbfile, metadata, shifted_df, rec_clock, (-0.25, 2.5)
    )
    assert {timing.action for timing in camera_timing.values()} == {"none"}
    # the unmodified sample (offsets about -50 ms) is not on PTP time for a
    # window that excludes it
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)
    camera_timing = _add_position(
        nwbfile, metadata, session_df, rec_clock, (-0.03, 0.1)
    )
    add_camera_timing_fallback_intervals(nwbfile, camera_timing, (-0.03, 0.1))
    table = nwbfile.intervals[FALLBACK_TABLE]
    # both cameras, before and after the timing pause
    assert list(table.to_dataframe().method) == ["rec_time_at_arrival"] * 4
    assert "[-0.03, 0.1] s" in table.description


# Synthetic .rec packets: a fake reader whose packets hold only SysClock


class _FakeRecReader:
    """Stands in for SpikeGadgetsRawIO in RecClock: 16-byte packets with the
    SysClock (int64 ns) at byte 8, read with SpikeGadgetsRawIO's code."""

    sysClock_byte = 8
    get_sys_clock_at = SpikeGadgetsRawIO.get_sys_clock_at
    _sys_clock_rows = SpikeGadgetsRawIO._sys_clock_rows

    def __init__(self, filename, sys_clock_s):
        self.filename = filename
        packets = np.zeros((len(sys_clock_s), 16), dtype=np.uint8)
        packets[:, 8:16] = (
            np.round(np.asarray(sys_clock_s) * 1e9).astype(np.int64).view(np.uint8)
        ).reshape(-1, 8)
        self._raw_memmap = packets


def _fake_rec_clock(files, regression=None):
    """RecClock of {filename: (sample_count, sys_clock_s)} in order; the
    converter's timestamps are `regression` (default: the SysClock)."""
    readers = [_FakeRecReader(name, clock) for name, (_, clock) in files.items()]
    sample_count = np.concatenate([count for count, _ in files.values()])
    sys_clock = np.concatenate([clock for _, clock in files.values()])
    return RecClock(
        readers, sample_count, sys_clock if regression is None else regression
    )


def _camera_frames(hw_s, pos, frame_count=None):
    """.cameraHWSync data; by default the frame count goes 1, 2, 3, ..."""
    data = np.zeros(
        len(hw_s),
        dtype=[
            ("PosTimestamp", "<u4", (1,)),
            ("HWframeCount", "<u4", (1,)),
            ("HWTimestamp", "<u8", (1,)),
        ],
    )
    data["PosTimestamp"][:, 0] = pos
    data["HWframeCount"][:, 0] = (
        np.arange(1, len(hw_s) + 1) if frame_count is None else frame_count
    )
    data["HWTimestamp"][:, 0] = np.round(np.asarray(hw_s) * 1e9).astype(np.uint64)
    return data


def _check_camera(camera_data, rec_clock, epoch_slice, ptp=True):
    """PTPOffsetSummary (compute_ptp_offsets) and CameraTiming
    (_get_camera_timing) of camera file data, named a.cameraHWSync; `ptp=False`
    times it as a camera without PTP or camera DIO."""
    summary = compute_ptp_offsets(
        camera_data["HWTimestamp"][:, 0].astype(np.float64) / 1e9,
        camera_data["PosTimestamp"][:, 0],
        camera_data["HWframeCount"][:, 0],
        camera_filepath="a.cameraHWSync",
        rec_clock=rec_clock,
        epoch_slice=epoch_slice,
        offset_window=WINDOW,
        ptp=ptp,
    )
    timing = _get_camera_timing(
        "a.cameraHWSync",
        rec_clock=rec_clock,
        epoch_slice=epoch_slice,
        offset_window=WINDOW,
        camera_data=camera_data,
        ptp=ptp,
    )
    return summary, timing


FS = 30_000
T0 = 1.7e9


def test_compute_ptp_offsets_wrap():
    """A counter that wraps within the epoch, with dropped packets: arrival
    times match a hand-built linear map of ticks to SysClock, including
    frames between packets and past the last packet."""
    start = 2**32 - 20 * FS  # wraps 20 s in
    ticks = np.arange(60 * FS)  # ticks since the first packet
    keep = np.ones(len(ticks), dtype=bool)
    keep[20 * FS - 50 : 20 * FS + 50] = False  # dropped around the wrap
    keep[100:200] = False
    ticks = ticks[keep]
    sample_count = ((ticks + start) % 2**32).astype(np.uint32)
    rec_clock = _fake_rec_clock({"a.rec": (sample_count, T0 + ticks / FS)})

    # 30 Hz frames, one in dropped packets, two around the wrap, some past the
    # last packet
    frame_ticks = np.sort(
        np.concatenate(
            ([150, 20 * FS - 10, 20 * FS + 20], np.arange(1150, 60 * FS + 300, 1000))
        )
    )
    pos = ((frame_ticks + start) % 2**32).astype(np.uint32)
    expected = T0 + frame_ticks / FS
    summary = compute_ptp_offsets(
        expected - 0.05,
        pos,
        # the camera's frame count follows its clock: 30 Hz frames, some
        # dropped
        1 + np.round((frame_ticks - frame_ticks[0]) / 1000).astype(int),
        camera_filepath="a.cameraHWSync",
        rec_clock=rec_clock,
        epoch_slice=slice(0, len(sample_count)),
    )
    np.testing.assert_allclose(summary.rec_time, expected, rtol=0, atol=1e-6)
    assert not summary.is_bad.any()


def test_compute_ptp_offsets_uses_raw_sys_clock():
    """A .rec with a 30 s pause where a straight-line fit of SysClock on the
    counter is off by over 1 s: the camera (exposed 50 ms before arrival) is
    on PTP time against the raw SysClock, but not against the fit."""
    ticks = np.arange(120 * FS)
    sys_clock = T0 + ticks / FS + np.where(ticks >= 60 * FS, 30.0, 0.0)  # pause
    sample_count = (ticks + 1000).astype(np.uint32)
    fit = np.polyval(np.polyfit(ticks, sys_clock, 1), ticks)
    assert np.max(np.abs(fit - sys_clock)) > 1
    rec_clock = _fake_rec_clock({"a.rec": (sample_count, sys_clock)}, regression=fit)

    frame_ind = np.arange(1100, 120 * FS, 1000)
    hw_s = sys_clock[frame_ind] - 0.05
    summary, timing = _check_camera(
        _camera_frames(hw_s, sample_count[frame_ind]),
        rec_clock,
        slice(0, len(ticks)),
    )
    assert timing.action == "none"
    np.testing.assert_allclose(summary.offset_s, -0.05, atol=1e-6)
    # against the fit, nearly every frame would be out of the window
    fit_offset = hw_s - fit[frame_ind]
    is_out = (fit_offset < WINDOW[0]) | (fit_offset > WINDOW[1])
    assert is_out.mean() > 0.9


def test_fallback_stretches_split_at_camera_frame_gap():
    """A camera on its power-on clock for the whole file with no frames for
    300 s in the middle (like DSA02 0123 and SC60 0316: a few fallback
    frames on each side of a gap of about 5 min). The gap is not fallback
    time: the frames on each side get separate rows, and the fallback
    seconds are those of the frames."""
    ticks = np.arange(600 * FS)
    sample_count = (ticks + 1000).astype(np.uint32)
    sys_clock = T0 + ticks / FS
    rec_clock = _fake_rec_clock({"a.rec": (sample_count, sys_clock)})
    frame_ind = np.concatenate(
        (np.arange(1100, 100 * FS, 1000), np.arange(400 * FS, 500 * FS, 1000))
    )
    hw_s = sys_clock[frame_ind] - T0 + 3600.0  # counting from power-on
    frame_count = 1 + np.round((hw_s - hw_s[0]) * FS / 1000).astype(int)
    timing = _get_camera_timing(
        "a.cameraHWSync",
        rec_clock=rec_clock,
        epoch_slice=slice(0, len(ticks)),
        offset_window=WINDOW,
        camera_data=_camera_frames(hw_s, sample_count[frame_ind], frame_count),
    )
    assert timing.action == "whole_file_fallback"
    frame_interval = 1000 / FS
    n_before = int(np.sum(frame_ind < 100 * FS))
    expected = len(frame_ind) * frame_interval
    assert timing.fallback_seconds == pytest.approx(expected, abs=2 * frame_interval)
    runs = timing.fallback_runs
    assert list(runs.start_frame) == [0, n_before]
    assert list(runs.stop_frame) == [n_before - 1, len(frame_ind) - 1]
    times = timing.frame_timestamps
    assert runs.stop_time.iloc[0] == pytest.approx(
        times[n_before - 1] + frame_interval, abs=1e-3
    )


def test_ptp_counter_restart_in_split_epoch(caplog):
    """An epoch in two .rec files whose counter restarts in the second: the
    check cannot match frames to packets, so the camera clock is kept (as on
    main) with one warning."""
    count_1 = np.arange(100 * FS, dtype=np.uint32) + 1_000
    count_2 = np.arange(100 * FS, dtype=np.uint32) + 2_000
    rec_clock = _fake_rec_clock(
        {
            "a.rec": (count_1, T0 + np.arange(100 * FS) / FS),
            "b.rec": (count_2, T0 + 200 + np.arange(100 * FS) / FS),
        }
    )
    hw_s = T0 + 200 + np.arange(1000, 100 * FS, 1000) / FS - 0.05
    pos = count_2[1000::1000]
    with caplog.at_level(logging.WARNING, logger="convert"):
        timing = _get_camera_timing(
            "b.1.videoTimeStamps.cameraHWSync",
            rec_clock=rec_clock,
            epoch_slice=rec_clock.epoch_slice(["a.rec", "b.rec"]),
            offset_window=WINDOW,
            camera_data=_camera_frames(hw_s, pos),
        )
    assert timing.action == "not_checked"
    # no timing pause on this camera clock
    assert timing.first_frame_after_pause is None
    np.testing.assert_array_equal(
        timing.frame_timestamps, np.round(hw_s * 1e9).astype(np.uint64) / 1e9
    )
    assert timing.fallback_runs.empty
    assert caplog.messages == [
        "b.1.videoTimeStamps.cameraHWSync: the PTP camera clock check could not "
        "run because the .rec counter restarts within the epoch (an epoch split "
        "across .rec files); the camera clock times are used unchecked."
    ]


def test_ptp_backwards_at_fallback_boundary_raises():
    """A camera clock drifting +10 ms/min from -50 ms: frames past +100 ms are
    timed from the .rec clock + the median latency (+25 ms), which puts a frame
    before the previous one. This raises, naming the file and frame."""
    n_frames = 30 * 60 * 30
    packet_ticks = np.arange(0, n_frames * 1000 + 5000, 100)
    sample_count = (packet_ticks + 1000).astype(np.uint32)
    rec_clock = _fake_rec_clock({"a.rec": (sample_count, T0 + packet_ticks / FS)})
    frame_ticks = 100 + np.arange(n_frames) * 1000
    minutes = np.arange(n_frames) / 30 / 60
    hw_s = T0 + frame_ticks / FS - 0.05 + 0.010 * minutes
    with pytest.raises(
        ValueError,
        match=r"a.cameraHWSync: timing the frames .* go backwards at \d+ frame.*"
        r"first from frame 26999 to 27000 .*This is unexpected; please report it",
    ):
        _get_camera_timing(
            "a.cameraHWSync",
            rec_clock=rec_clock,
            epoch_slice=slice(0, len(sample_count)),
            offset_window=WINDOW,
            camera_data=_camera_frames(hw_s, (frame_ticks + 1000).astype(np.uint32)),
        )


PACKET_TICKS = 30  # 1 ms packets
FRAME_TICKS = 1000  # 30 Hz frames
CAMERA_LAG_S = 0.05


def _true_counter(time):
    """Trodes counter (ticks from the first packet) running at 30 kHz."""
    return np.round((time - T0) * FS)


def _synthetic_session(
    lag_s,
    n_frames=3000,
    *,
    camera_offset_s=0.0,
    frozen=(),
    frame_count=None,
    packet_clock=None,
    counter=None,
    truth=None,
    ptp=True,
):
    """A camera, every frame exposed at its true time `truth` (default: 30 Hz
    from 1 s after the first packet) and arriving `lag_s` (per frame) later;
    its PosTimestamp is the Trodes counter at the
    next 1 ms .rec packet. Its camera clock is the true time plus
    `camera_offset_s` (per frame). `frozen` frames share the previous frame's
    packet. `packet_clock(packet_time)` gives the .rec packets kept and their
    SysClock from their true time (default: every packet, SysClock = true
    time); `counter(time)` the Trodes counter, in ticks from the first packet
    (default: the true time at 30 kHz). `ptp=False` times it as a camera
    without PTP or camera DIO. Returns the PTPOffsetSummary, the
    CameraTiming, `truth`, the camera clock and the PosTimestamps."""
    counter = counter or _true_counter
    if truth is None:
        truth = T0 + 1 + np.arange(n_frames) * FRAME_TICKS / FS
        n_ticks = (n_frames + 300) * FRAME_TICKS
    else:  # packets until 10 s after the last frame
        n_ticks = np.ceil((truth[-1] + 10 - T0) * FS)
    packet_time = T0 + np.arange(0, n_ticks, PACKET_TICKS) / FS
    keep, sys_clock = (
        (np.ones(len(packet_time), dtype=bool), packet_time)
        if packet_clock is None
        else packet_clock(packet_time)
    )
    # the 32-bit counter wraps
    sample_count = ((counter(packet_time[keep]) + 1000) % 2**32).astype(np.uint32)
    rec_clock = _fake_rec_clock({"a.rec": (sample_count, sys_clock[keep])})
    arrival_ticks = np.ceil((truth + lag_s - T0) * FS / PACKET_TICKS) * PACKET_TICKS
    pos = ((counter(T0 + arrival_ticks / FS) + 1000) % 2**32).astype(np.uint32)
    for frame in frozen:
        pos[frame] = pos[frame - 1]
    hw_s = truth + camera_offset_s
    summary, timing = _check_camera(
        _camera_frames(hw_s, pos, frame_count),
        rec_clock,
        slice(0, len(sample_count)),
        ptp=ptp,
    )
    return summary, timing, truth, hw_s, pos


def _synthetic_camera(lag_s, n_frames=3000, bad=slice(600, None), frozen=()):
    """`_synthetic_session` with the camera clock on PTP time (the true time)
    except for `bad` frames, whose clock counts from 1970. Also returns the
    times of the per-frame method this replaces."""
    camera_offset_s = np.zeros(n_frames)
    camera_offset_s[bad] = 3600.0 - T0
    _, timing, truth, hw_s, pos = _synthetic_session(
        lag_s, n_frames, camera_offset_s=camera_offset_s, frozen=frozen
    )
    # the per-frame method this replaces: arrival time plus latency, frames
    # that arrived in the previous frame's packet following the camera clock
    # from it
    arrival = T0 + (pos.astype(np.int64) - 1000) / FS
    is_bad = np.zeros(n_frames, dtype=bool)
    is_bad[bad] = True
    is_comparable = np.concatenate(([True], pos[1:] != pos[:-1]))
    latency = np.median((hw_s - arrival)[~is_bad & is_comparable])
    per_frame = np.where(is_bad, arrival + latency, hw_s)
    for frame in frozen:
        per_frame[frame] = per_frame[frame - 1] + hw_s[frame] - hw_s[frame - 1]
    return timing, truth, per_frame, is_bad


def test_ptp_fallback_late_frame_then_frozen_frame():
    """A frame that arrives 73.8 ms late, then a frame in the same packet (two
    frames in one packet), inside a 1970 stretch (real case: frame 4333 of
    20251115_SC131_08_r4.1): the per-frame method puts the second frame after
    the next one; the fitted line keeps every frame in order and near its
    true time."""
    late = 1500
    lag = np.full(3000, CAMERA_LAG_S)
    lag[late] += 0.0738
    timing, truth, per_frame, is_bad = _synthetic_camera(lag, frozen=[late + 1])
    assert np.any(np.diff(per_frame) <= 0)  # the bug this fixes
    times = timing.frame_timestamps
    assert np.all(np.diff(times) > 0)
    fit_error = np.max(np.abs(times - truth)[is_bad])
    per_frame_error = np.max(np.abs(per_frame - truth)[is_bad])
    print(
        f"max error: fit {fit_error * 1e3:.3f} ms, per-frame "
        f"{per_frame_error * 1e3:.3f} ms"
    )
    assert fit_error < FRAME_TICKS / FS
    assert fit_error < 0.001
    assert timing.action == "partial_fallback"
    assert len(timing.fallback_runs) == 1


def _one_sided_lag(rng, n_frames, late_fraction, max_late_s, base_s=CAMERA_LAG_S):
    """Arrival lag (seconds) of each frame: `base_s` plus up to 2 ms, plus up
    to `max_late_s` for a random `late_fraction` of frames. Returns the lag
    and which frames are late."""
    lag = base_s + rng.uniform(0, 0.002, n_frames)
    is_late = rng.random(n_frames) < late_fraction
    lag[is_late] += rng.uniform(0, max_late_s, is_late.sum())
    return lag, is_late


def test_ptp_fallback_one_sided_jitter():
    """Arrival times with heavy one-sided jitter (30% of frames 0-60 ms late):
    the fitted times are within 1 ms of the truth, the per-frame arrival times
    plus latency tens of ms off. Same for a whole-file fallback, against the
    typical arrival time."""
    lag, is_late = _one_sided_lag(np.random.default_rng(263), 3000, 0.3, 0.060)

    timing, truth, per_frame, is_bad = _synthetic_camera(lag)
    assert timing.action == "partial_fallback"
    fit_error = np.max(np.abs(timing.frame_timestamps - truth)[is_bad])
    per_frame_error = np.max(np.abs(per_frame - truth)[is_bad])
    print(
        f"partial: max error fit {fit_error * 1e3:.3f} ms, per-frame "
        f"{per_frame_error * 1e3:.3f} ms"
    )
    assert fit_error < 0.001
    assert per_frame_error > 0.02

    timing, truth, _, _ = _synthetic_camera(lag, bad=slice(None))
    assert timing.action == "whole_file_fallback"
    # typical arrival: the lag of the on-time frames plus up to 1 ms to the
    # next packet
    typical_arrival = truth + np.median(lag[~is_late]) + 0.0005
    fit_error = np.max(np.abs(timing.frame_timestamps - typical_arrival))
    print(f"whole file: max error from the typical arrival {fit_error * 1e3:.3f} ms")
    assert fit_error < 0.001


def _hw_read_back(hw_s):
    """Camera clock times as read back from a .cameraHWSync file (integer ns)."""
    return np.round(np.asarray(hw_s) * 1e9).astype(np.uint64) / 1e9


def test_ptp_late_delivery_stall_keeps_camera_clock():
    """A stall at the recording computer (real cases: 20260608_Embry_03_s2,
    one frame of 140,550 at -263.6 ms; 20250619_Jacob_03_s2, two frames at
    -267 ms): frame arrivals stop for 0.24 s, then the frames exposed
    meanwhile arrive in a burst, 1 ms apart. The camera clock advances one
    frame period per frame throughout, here also through a 65535 to 1 frame
    counter wrap, so it is one camera clock segment. The stalled frame's
    camera clock minus its arrival time is past the window's edge, but its
    de-jittered offset is the camera's usual one: no fallback, and every
    frame keeps its HWTimestamp."""
    n_frames, stall = 3000, 1500
    lag = np.full(n_frames, CAMERA_LAG_S)
    after = np.arange(n_frames - stall)  # frames from the stalled one on
    lag[stall:] = np.maximum(
        CAMERA_LAG_S,
        CAMERA_LAG_S + 0.24 + 0.001 * after - (after + 1) * FRAME_TICKS / FS,
    )
    frame_count = (64_000 - 1 + np.arange(n_frames)) % 65_535 + 1
    assert frame_count[1535:1537].tolist() == [65_535, 1]
    summary, timing, _, hw_s, _ = _synthetic_session(lag, frame_count=frame_count)
    raw_offset = hw_s - summary.rec_time
    print(
        f"stalled frame: camera minus arrival {raw_offset[stall] * 1e3:.1f} ms, "
        f"de-jittered {summary.offset_s[stall] * 1e3:.1f} ms"
    )
    assert raw_offset[stall] < WINDOW[0]
    assert timing.action == "none"
    np.testing.assert_array_equal(timing.frame_timestamps, _hw_read_back(hw_s))
    assert not summary.segment.any()
    np.testing.assert_allclose(summary.offset_s, -CAMERA_LAG_S, atol=0.002)


PAUSE_START = T0 + 60


def _late_block_after_pause(packet_time):
    """No packets for 50 s; those of the first 0.3 s after the pause reach
    the computer in one late block."""
    pause_stop = PAUSE_START + 50
    keep = (packet_time < PAUSE_START) | (packet_time >= pause_stop)
    is_backlog = (packet_time >= pause_stop) & (packet_time < pause_stop + 0.3)
    return keep, np.where(is_backlog, pause_stop + 0.3, packet_time)


def _no_packets_for_40_s(packet_time):
    return (packet_time < PAUSE_START) | (packet_time >= PAUSE_START + 40), packet_time


def _counter_held_for_10_s(time):
    """The Trodes counter stops for the first 10 s of the pause."""
    held = np.clip(time - PAUSE_START, 0, 10)
    return np.round((time - T0 - held) * FS)


def test_ptp_late_lock_with_delivery_stalls_converts():
    """A camera in 1970 for its first 600 frames that then locks to PTP time,
    with delivery stalls (0.24 s, then a burst) in the 1970 stretch, at the
    first frame on PTP time, and later on PTP time (shape of a real failure
    of the per-frame check: 20230909_SC1000_01_s1.2, times going backwards by
    0.25 s at frame 39602). Stalled frames are not off PTP time, the 1970
    frames are timed on their segment's line, and the times increase."""
    n_frames, lock = 3000, 600
    lag = np.full(n_frames, CAMERA_LAG_S)
    for stall in (300, lock, 1500):
        after = np.arange(100)
        lag[stall : stall + 100] = np.maximum(
            CAMERA_LAG_S,
            CAMERA_LAG_S + 0.24 + 0.001 * after - (after + 1) * FRAME_TICKS / FS,
        )
    camera_offset_s = np.where(np.arange(n_frames) < lock, 3600.0 - T0, 0.0)
    summary, timing, truth, hw_s, _ = _synthetic_session(
        lag, camera_offset_s=camera_offset_s
    )
    times = timing.frame_timestamps
    assert np.all(np.diff(times) > 0)
    np.testing.assert_array_equal(summary.is_bad, np.arange(n_frames) < lock)
    np.testing.assert_array_equal(times[lock:], _hw_read_back(hw_s)[lock:])
    fit_error = np.max(np.abs(times[:lock] - truth[:lock]))
    print(f"max error of the 1970 frames: {fit_error * 1e3:.3f} ms")
    assert fit_error < 0.001
    assert timing.action == "partial_fallback"
    assert len(timing.fallback_runs) == 1


@pytest.mark.parametrize(
    ("packet_clock", "counter", "pause_s"),
    [
        pytest.param(
            _late_block_after_pause, _true_counter, 50, id="late_block_after_pause"
        ),
        # real case: 20260914_James epoch 6, a 40 s .rec pause with one frame
        # 8.47 s off on the per-frame check
        pytest.param(
            _no_packets_for_40_s, _counter_held_for_10_s, 40, id="counter_held"
        ),
    ],
)
def test_ptp_pos_timestamp_in_rec_pause_not_compared(packet_clock, counter, pause_s):
    """The .rec file has no packets for 40-50 s (recording paused) while the
    camera runs on. A frame whose PosTimestamp falls in the pause has its
    arrival time interpolated across the pause, which is not a measurement:
    here either the packets of the first 0.3 s after the pause reach the
    computer in one late block (interpolated arrivals up to 0.3 s late), or
    the Trodes counter stops for part of the pause (interpolated arrivals up
    to 10 s early; frames during the stop repeat one PosTimestamp). These
    frames are not compared, the camera clock is one segment on PTP time,
    and no frame falls back."""
    n_frames = 3 * 60 * 30
    lag = np.full(n_frames, CAMERA_LAG_S)
    summary, timing, _, hw_s, pos = _synthetic_session(
        lag, n_frames, packet_clock=packet_clock, counter=counter
    )
    # frames whose PosTimestamp is between the packets around the pause
    count = counter(np.array([PAUSE_START - 0.001, PAUSE_START + pause_s]))
    is_in_pause = (pos - 1000 > count[0]) & (pos - 1000 < count[1])
    raw_offset = hw_s - summary.rec_time
    is_outside = (raw_offset < WINDOW[0]) | (raw_offset > WINDOW[1])
    print(
        f"{is_in_pause.sum()} frames in the pause, {is_outside[is_in_pause].sum()} "
        "outside the window by camera minus interpolated arrival, from "
        f"{raw_offset[is_in_pause].min() * 1e3:.1f} to "
        f"{raw_offset[is_in_pause].max() * 1e3:.1f} ms"
    )
    assert is_outside[is_in_pause].sum() > 100
    assert timing.action == "none"
    np.testing.assert_array_equal(timing.frame_timestamps, _hw_read_back(hw_s))
    np.testing.assert_array_equal(summary.is_comparable, ~is_in_pause)
    assert not summary.segment.any()


def test_ptp_pos_timestamp_in_rec_pause_at_counter_wrap_not_compared():
    """A 40 s .rec pause during which the Trodes counter stops for 10 s and
    then wraps (real case: 20231008_SC1002_12_h1, whose counter drops from
    4,002,114,765 to 766,450 across a pause; one frame per camera 0.38-0.46 s
    off on the per-frame check). Frames whose PosTimestamp is after the last
    packet before the wrap, or before the first packet after it, lie between
    those two packets, 40 s apart: they are in the pause and not compared,
    rather than extrapolated from one side. No frame falls back."""
    n_frames = 3 * 60 * 30
    pause_start, pause_s = T0 + 60, 40
    # the counter wraps 15 s into the pause, after its 10 s stop
    counter_start = 2**32 - 1000 - round(65 * FS)

    def packet_clock(packet_time):
        keep = (packet_time < pause_start) | (packet_time >= pause_start + pause_s)
        return keep, packet_time

    def counter(time):
        held = np.clip(time - pause_start, 0, 10)
        return counter_start + np.round((time - T0 - held) * FS)

    lag = np.full(n_frames, CAMERA_LAG_S)
    summary, timing, truth, hw_s, pos = _synthetic_session(
        lag, n_frames, packet_clock=packet_clock, counter=counter
    )
    arrival_packet_time = (
        T0 + np.ceil((truth + lag - T0) * FS / PACKET_TICKS) * PACKET_TICKS / FS
    )
    is_in_pause = (arrival_packet_time >= pause_start) & (
        arrival_packet_time < pause_start + pause_s
    )
    # frames in the pause on both sides of the wrap
    assert np.any(pos[is_in_pause] > 2**31) and np.any(pos[is_in_pause] < 2**31)
    raw_offset = hw_s - summary.rec_time
    is_outside = (raw_offset < WINDOW[0]) | (raw_offset > WINDOW[1])
    print(
        f"{is_in_pause.sum()} frames in the pause, {is_outside.sum()} outside the "
        "window by camera minus arrival, up to "
        f"{np.max(np.abs(raw_offset)):.2f} s"
    )
    assert timing.action == "none"
    np.testing.assert_array_equal(timing.frame_timestamps, _hw_read_back(hw_s))
    np.testing.assert_array_equal(summary.is_comparable, ~is_in_pause)
    assert not is_outside[~is_in_pause].any()


def test_ptp_drifting_clock_crosses_window_edge():
    """A free-running camera clock drifting 10 ms/min from the camera's
    arrival lag (-50 ms), with one-sided arrival jitter, crosses the
    window's lower edge (-250 ms) about 20 min in. Its clock is continuous,
    so it is one segment, whose fitted line has the drift as its slope: the
    de-jittered offset is linear, and only the frames past the edge are
    timed from the .rec clock, as one run, with times strictly increasing.
    (Crossing the window's upper edge instead makes the times go backwards
    and raises; see test_ptp_backwards_at_fallback_boundary_raises.)"""
    n_frames = 25 * 60 * 30
    lag, is_late = _one_sided_lag(np.random.default_rng(264), n_frames, 0.1, 0.030)
    minutes = np.arange(n_frames) * FRAME_TICKS / FS / 60
    drift = -0.010 * minutes
    summary, timing, truth, hw_s, _ = _synthetic_session(
        lag, n_frames, camera_offset_s=drift
    )
    assert not summary.segment.any()
    # the camera clock minus the typical arrival time: the lag of on-time
    # frames plus half a 1 ms packet
    typical_offset = drift - np.median(lag[~is_late]) - 0.0005
    expected_first_bad = int(np.flatnonzero(typical_offset < WINDOW[0])[0])
    first_bad = int(np.flatnonzero(summary.is_bad)[0])
    print(
        f"first frame off PTP time {first_bad} (expected {expected_first_bad}); "
        "de-jittered minus typical offset "
        f"{np.max(np.abs(summary.offset_s - typical_offset)) * 1e3:.2f} ms; "
        f"{timing.n_stretches} stretch(es)"
    )
    # 0.5 ms of offset is 90 frames of drift
    np.testing.assert_allclose(summary.offset_s, typical_offset, rtol=0, atol=5e-4)
    np.testing.assert_array_equal(summary.is_bad, np.arange(n_frames) >= first_bad)
    assert timing.action == "partial_fallback"
    assert timing.n_stretches == 1
    assert len(timing.fallback_runs) == 1
    times = timing.frame_timestamps
    assert np.all(np.diff(times) > 0)
    np.testing.assert_array_equal(times[:first_bad], _hw_read_back(hw_s)[:first_bad])


# A non-PTP session whose metadata lists no camera DIO channel
# (behavioral_events: []), with a camera clock like SC127's in September 2025:
# a wall clock seconds off the system clock and drifting against it.
NO_DIO_STEM = "20250920_synth_01_s1"
N_PRE_PAUSE = 20  # frames before the acquisition timing pause
NO_DIO_REC_PAUSE = (T0 + 120, T0 + 150)  # the .rec file has no packets here


def _no_camera_dio_session(
    tmp_path,
    n_frames=10 * 60 * 30,
    *,
    counter_step_s=0.0,
    frozen_pre_pause=False,
    clock_curvature=0.0,
):
    """A non-PTP session with no camera DIO channel, in tmp_path.

    A 30 Hz camera exposes N_PRE_PAUSE frames, pauses for 1 s (the
    acquisition timing pause; its frame counter restarts), then runs on. Its
    clock is 14 s behind the true time and drifts 10 ms/min, plus
    `clock_curvature` (s^-1) times the time since the first frame times the
    time to the last (a rate that changes steadily). Frames reach the
    computer in order, CAMERA_LAG_S after exposure plus 0-2 ms, 10% of them up
    to 30 ms later, with a delivery stall halfway (0.24 s, then a burst 1 ms
    apart); a frame's PosTimestamp is the Trodes counter at the next 1 ms
    packet, the same for all frames before the timing pause if
    `frozen_pre_pause`. The .rec file has no packets during NO_DIO_REC_PAUSE,
    across which its raw SysClock jumps 1 s more than its NWB time (the
    converter's timestamps; here the Trodes counter at 30 kHz). The counter
    is the true time, but advances `counter_step_s` more across the pause: it
    jumps forward at the start of the pause if positive, and stops for
    -`counter_step_s` there if negative.

    Returns the NWB file (an epoch, the camera device and an empty
    behavioral_events, as add_dios leaves it), metadata, session_df, keyword
    arguments for add_position and add_associated_video_files, with the
    session's rec_clock (see `_add_no_camera_dio_position`), and the true
    exposure time, camera clock and arrival time of each frame.
    """
    rng = np.random.default_rng(249)
    n_post = n_frames - N_PRE_PAUSE
    frame_slot = np.concatenate(
        (np.arange(N_PRE_PAUSE), N_PRE_PAUSE + 30 + np.arange(n_post))
    )
    truth = T0 + 1 + frame_slot * FRAME_TICKS / FS
    frame_count = np.concatenate(
        (np.arange(1, N_PRE_PAUSE + 1), np.arange(1, n_post + 1))
    )
    hw_s = (
        truth
        - 14.0
        + 0.010 * (truth - truth[0]) / 60
        + clock_curvature * (truth - truth[0]) * (truth - truth[-1])
    )

    lag = CAMERA_LAG_S + rng.uniform(0, 0.002, n_frames)
    is_late = rng.random(n_frames) < 0.1
    lag[is_late] += rng.uniform(0, 0.030, is_late.sum())
    stall = n_frames // 2
    after = np.arange(n_frames - stall)
    lag[stall:] = np.maximum(
        lag[stall:],
        CAMERA_LAG_S + 0.24 + 0.001 * after - (after + 1) * FRAME_TICKS / FS,
    )
    arrival = np.maximum.accumulate(truth + lag)

    def counter(time):
        since_pause = time - NO_DIO_REC_PAUSE[0]
        # a stop never takes back more than the time since the pause started
        step = np.where(since_pause >= 0, np.maximum(counter_step_s, -since_pause), 0)
        return np.round((time - T0 + step) * FS)

    arrival_ticks = np.ceil((arrival - T0) * FS / PACKET_TICKS) * PACKET_TICKS
    pos = (counter(T0 + arrival_ticks / FS) + 1000).astype(np.uint32)
    if frozen_pre_pause:
        pos[:N_PRE_PAUSE] = pos[0]

    packet_ticks = np.arange(0, round((arrival[-1] + 1 - T0) * FS), PACKET_TICKS)
    packet_time = T0 + packet_ticks / FS
    keep = (packet_time < NO_DIO_REC_PAUSE[0]) | (packet_time >= NO_DIO_REC_PAUSE[1])
    ticks = counter(packet_time[keep])
    nwb_time = T0 + ticks / FS
    sys_clock = packet_time[keep] + np.where(
        packet_time[keep] >= NO_DIO_REC_PAUSE[1], 1.0, 0.0
    )
    sample_count = (ticks + 1000).astype(np.uint32)
    rec_path = str(tmp_path / f"{NO_DIO_STEM}.rec")
    rec_clock = _fake_rec_clock(
        {rec_path: (sample_count, sys_clock)}, regression=nwb_time
    )

    camera_path = tmp_path / f"{NO_DIO_STEM}.1{HW_SYNC_SUFFIX}"
    _write_camera_hw_sync(
        data_path / SAMPLE_HW_SYNC[1],
        camera_path,
        _camera_frames(hw_s, pos, frame_count),
    )
    tracking_path = tmp_path / f"{NO_DIO_STEM}.1.videoPositionTracking"
    tracking_data = np.zeros(
        n_frames,
        dtype=[("time", "<u4")]
        + [(name, "<u2") for name in ("xloc", "yloc", "xloc2", "yloc2")],
    )
    tracking_data["time"] = pos
    tracking_data["xloc"] = np.arange(n_frames) % 500
    _write_camera_hw_sync(
        data_path / "20230622_sample_01_a1.1.videoPositionTracking",
        tracking_path,
        tracking_data,
    )
    video_path = tmp_path / f"{NO_DIO_STEM}.1.h264"
    video_path.touch()
    session_df = pd.DataFrame(
        {
            "epoch": 1,
            "file_extension": [
                ".rec",
                ".cameraHWSync",
                ".videoPositionTracking",
                ".h264",
            ],
            "full_path": [
                rec_path,
                str(camera_path),
                str(tracking_path),
                str(video_path),
            ],
        }
    )
    metadata = {
        "cameras": [{"id": 0, "meters_per_pixel": 0.001}],
        "tasks": [{"camera_id": [0], "task_epochs": [1]}],
        "associated_video_files": [
            {"name": video_path.name, "camera_id": 0, "task_epochs": [1]}
        ],
    }
    nwbfile = mock_NWBFile()
    nwbfile.add_epoch(start_time=nwb_time[0], stop_time=nwb_time[-1])
    nwbfile.create_device(name="camera_device 0")
    nwbfile.create_processing_module(name="behavior", description="behavior")
    nwbfile.processing["behavior"].add(BehavioralEvents(name="behavioral_events"))
    kwargs = {
        "ptp_enabled": False,
        "rec_dci_timestamps": nwb_time,
        "sample_count": sample_count,
        "rec_clock": rec_clock,
    }
    return nwbfile, metadata, session_df, kwargs, truth, hw_s, arrival


def _add_no_camera_dio_position(nwbfile, metadata, session_df, kwargs):
    """Add the session's position as create_nwbs does without PTP: without a
    camera DIO channel, time its cameras first (get_camera_timing with
    ptp=False). Returns the arguments for add_associated_video_files."""
    kwargs = dict(kwargs)
    rec_clock = kwargs.pop("rec_clock")
    if not has_camera_dio(nwbfile):
        kwargs["camera_timing"] = get_camera_timing(
            metadata, session_df, rec_clock, WINDOW, ptp=False
        )
    add_position(nwbfile, metadata, session_df, **kwargs)
    return kwargs


def _time_no_camera_dio_session(tmp_path, nwbfile, metadata, session_df, kwargs):
    """Add the session's position and video; return the camera timing and the
    video frame times."""
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    kwargs = _add_no_camera_dio_position(nwbfile, metadata, session_df, kwargs)
    add_associated_video_files(nwbfile, metadata, session_df, str(video_dir), **kwargs)
    video = nwbfile.processing["video_files"]["video"][f"{NO_DIO_STEM}.1.h264"]
    return kwargs["camera_timing"], np.asarray(video.timestamps)


def test_non_ptp_no_camera_dio_times_frames_at_arrival(tmp_path, caplog):
    """Without PTP or a camera DIO channel, each camera clock segment's frames
    are timed on a line through their arrival times on the NWB time base,
    with no latency term: within 3 ms of exposure plus the arrival lag,
    through the clock's 14 s offset and drift, the jitter, the stall and the
    .rec pause (the raw SysClock, 1 s off the NWB time after the pause, is
    not used), and strictly increasing. Position and video share the times,
    position without the frames before the timing pause. One warning; one
    fallback row per camera clock segment (split at the timing pause, where
    the frame counter restarts), reason no_camera_dio, method
    rec_time_at_arrival."""
    nwbfile, metadata, session_df, kwargs, truth, hw_s, _ = _no_camera_dio_session(
        tmp_path
    )
    with caplog.at_level(logging.WARNING, logger="convert"):
        camera_timing, times = _time_no_camera_dio_session(
            tmp_path, nwbfile, metadata, session_df, kwargs
        )
    video = nwbfile.processing["video_files"]["video"][f"{NO_DIO_STEM}.1.h264"]
    error = times - (truth + CAMERA_LAG_S)
    print(
        f"camera clock minus true time {np.median(hw_s - truth):.3f} s; frame "
        f"time minus exposure plus lag {error.min() * 1e3:.2f} to "
        f"{error.max() * 1e3:.2f} ms"
    )
    assert np.median(hw_s - truth) < -13.9  # the camera clock main writes
    assert times.shape == truth.shape
    assert np.all(np.diff(times) > 0)
    assert np.max(np.abs(error)) < 0.003

    frame_ind, position_times = _frame_times(nwbfile)
    assert frame_ind[0] == N_PRE_PAUSE
    np.testing.assert_array_equal(position_times, times[frame_ind])

    camera_name = f"{NO_DIO_STEM}.1{HW_SYNC_SUFFIX}"
    intervals = _intervals(nwbfile, camera_timing)
    assert list(intervals.camera_file) == [camera_name] * 2
    assert list(intervals.reason) == ["no_camera_dio"] * 2
    assert list(intervals.method) == ["rec_time_at_arrival"] * 2
    assert intervals.latency.isna().all()
    timing = camera_timing[session_df.full_path.iloc[1]]
    assert timing.action == "no_camera_dio"
    assert list(timing.fallback_runs.start_frame) == [0, N_PRE_PAUSE]
    assert intervals.start_time.iloc[0] == times[0]

    assert caplog.messages == [
        f"{camera_name}: no PTP, and no camera DIO channel ('camera ticks' in "
        "the metadata's behavioral_events) to align the camera with; all frames "
        "are timed by their arrival time at the recording computer (expected "
        "40-100 ms late). See intervals/camera_timing_fallback."
    ]
    note = (
        "Timestamps for all of this camera's frames come from the .rec clock "
        "(arrival time at the recording computer, 40-100 ms late) because there "
        "was no PTP and no camera DIO channel; see intervals/camera_timing_fallback."
    )
    assert video.description == f"video of animal behavior from epoch. {note}"
    position = nwbfile.processing["behavior"]["position"]
    assert position["led_0_series_1"].description == f"xloc, yloc. {note}"


def test_non_ptp_no_camera_dio_frozen_before_pause(tmp_path, caplog):
    """Like 20260914_James epoch 6, but without PTP: every frame before the
    timing pause repeats the first one's PosTimestamp, so none can be compared
    with the .rec clock, and the camera clock jumps 1 s at the pause, so they
    cannot be joined to the frames after it. A free-running camera clock does
    not step when acquisition restarts, so they are timed on the line of the
    frames after the pause, extrapolated on their camera clock: within 3 ms
    of exposure plus the arrival lag like every other frame, not their camera
    clock 14 s off, and in the fallback rows."""
    nwbfile, metadata, session_df, kwargs, truth, _, _ = _no_camera_dio_session(
        tmp_path, frozen_pre_pause=True
    )
    with caplog.at_level(logging.INFO, logger="convert"):
        camera_timing, times = _time_no_camera_dio_session(
            tmp_path, nwbfile, metadata, session_df, kwargs
        )
    error = times - (truth + CAMERA_LAG_S)
    print(
        f"frame time minus exposure plus lag: before the pause "
        f"{error[:N_PRE_PAUSE].min() * 1e3:.2f} to "
        f"{error[:N_PRE_PAUSE].max() * 1e3:.2f} ms, after "
        f"{error[N_PRE_PAUSE:].min() * 1e3:.2f} to "
        f"{error[N_PRE_PAUSE:].max() * 1e3:.2f} ms"
    )
    assert not np.isnan(times).any()
    assert np.all(np.diff(times) > 0)
    assert np.max(np.abs(error)) < 0.003
    frame_ind, position_times = _frame_times(nwbfile)
    assert frame_ind[0] == N_PRE_PAUSE
    np.testing.assert_array_equal(position_times, times[frame_ind])
    intervals = _intervals(nwbfile, camera_timing)
    assert list(intervals.reason) == ["no_camera_dio"] * 2
    assert list(intervals.method) == ["rec_time_at_arrival"] * 2
    timing = camera_timing[session_df.full_path.iloc[1]]
    assert list(timing.fallback_runs.start_frame) == [0, N_PRE_PAUSE]
    assert timing.fallback_fraction == 1.0
    assert (
        f"{NO_DIO_STEM}.1{HW_SYNC_SUFFIX}: frames 0 to {N_PRE_PAUSE - 1}, before "
        "the acquisition timing pause, cannot be compared with the .rec clock"
    ) in caplog.text
    assert (
        "they are timed on the line through the arrival times of the frames "
        "after them, extrapolated on their camera clock (position drops them)"
    ) in caplog.text


@pytest.mark.parametrize("counter_step_s", [0.1, 0.5])
def test_non_ptp_no_camera_dio_counter_step_splits(tmp_path, counter_step_s):
    """Like 20250923_SC127 epoch 4: the Trodes counter, and so the NWB time
    base, advances 0.1 s (or 0.5 s) more than the true time across a .rec
    pause, so the arrival times after it step later against the camera clock.
    The camera clock segment is split at the step, so the frames on each side
    are timed on their own line: within 3 ms of exposure plus the arrival
    lag, plus the step after the pause (the ephys samples there are as
    late), not up to half the step off one line through both sides, and not
    raising. Frames that arrived during the pause, with no packets, get the
    line before it."""
    nwbfile, metadata, session_df, kwargs, truth, _, arrival = _no_camera_dio_session(
        tmp_path, counter_step_s=counter_step_s
    )
    camera_timing, times = _time_no_camera_dio_session(
        tmp_path, nwbfile, metadata, session_df, kwargs
    )
    is_after = arrival >= NO_DIO_REC_PAUSE[1]
    error = times - (truth + CAMERA_LAG_S + counter_step_s * is_after)
    print(
        f"frame time minus exposure plus lag (plus step): before the step "
        f"{error[~is_after].min() * 1e3:.2f} to "
        f"{error[~is_after].max() * 1e3:.2f} ms, after "
        f"{error[is_after].min() * 1e3:.2f} to {error[is_after].max() * 1e3:.2f} ms"
    )
    assert np.all(np.diff(times) > 0)
    assert np.max(np.abs(error)) < 0.003
    frame_ind, position_times = _frame_times(nwbfile)
    np.testing.assert_array_equal(position_times, times[frame_ind])
    timing = camera_timing[session_df.full_path.iloc[1]]
    first_after = int(np.flatnonzero(is_after)[0])
    assert list(timing.fallback_runs.start_frame) == [0, N_PRE_PAUSE, first_after]
    assert list(timing.fallback_runs.reason) == ["no_camera_dio"] * 3


def test_non_ptp_camera_dio_without_enough_ticks_raises(tmp_path):
    """A camera DIO channel with too few ticks in the epoch is not a session
    without camera DIO: it still raises."""
    nwbfile, metadata, session_df, kwargs, *_ = _no_camera_dio_session(
        tmp_path, n_frames=300
    )
    nwbfile.processing["behavior"]["behavioral_events"].add_timeseries(
        TimeSeries(
            name="camera ticks",
            data=np.ones(5),
            unit="N/A",
            timestamps=T0 + 2 + np.arange(5.0),
        )
    )
    with pytest.raises(ValueError, match="No camera dio has sufficient ticks"):
        _add_no_camera_dio_position(nwbfile, metadata, session_df, kwargs)


def test_non_ptp_no_camera_dio_counter_held_in_rec_pause_raises(tmp_path):
    """Without PTP or camera DIO, frames are timed on the line through their
    arrival times on the NWB time base, which follows the Trodes counter. If
    the counter stops for 10 s of the 30 s .rec pause while the camera runs
    on, the arrival times after the pause step 10 s earlier against the
    camera clock. The segment is split there, but the frames exposed during
    the pause, on the line before it, then run 10 s past the first frame
    after it: the camera cannot be placed on the ephys time base, so raise
    naming the file and frames."""
    nwbfile, metadata, session_df, kwargs, *_ = _no_camera_dio_session(
        tmp_path, counter_step_s=-10.0
    )
    with pytest.raises(
        ValueError,
        match=rf"{NO_DIO_STEM}.1{HW_SYNC_SUFFIX}: timing the frames from the "
        r".rec clock makes the frame times go backwards at 1 frame\(s\), first "
        r"from frame 4438 to 4439",
    ):
        _add_no_camera_dio_position(nwbfile, metadata, session_df, kwargs)


def test_non_ptp_no_camera_dio_curved_clock_raises(tmp_path):
    """The camera clock's rate changes steadily, by 4200 ppm over the 10 min,
    too slowly to be split as a step anywhere but across the .rec pause, so
    the line through a camera clock segment's arrival times is up to 0.13 s
    off them: raise naming the file and frames rather than time frames that
    far off the ephys (without the check they would be -41 to +137 ms off)."""
    nwbfile, metadata, session_df, kwargs, *_ = _no_camera_dio_session(
        tmp_path, clock_curvature=3.5e-6
    )
    with pytest.raises(
        ValueError,
        match=rf"{NO_DIO_STEM}.1{HW_SYNC_SUFFIX}: the frames are timed on a line "
        r".* median arrival time of frames \d+ to \d+ is -0\.1\d\d s off",
    ):
        _add_no_camera_dio_position(nwbfile, metadata, session_df, kwargs)


def test_non_ptp_no_camera_dio_counter_restart_raises():
    """Without PTP or camera DIO, frames that cannot be matched to .rec packets
    (the counter restarts in an epoch split across .rec files) cannot be timed
    at all: raise naming the file, rather than keep the camera clock as PTP
    cameras do."""
    count_1 = np.arange(100 * FS, dtype=np.uint32) + 1_000
    count_2 = np.arange(100 * FS, dtype=np.uint32) + 2_000
    rec_clock = _fake_rec_clock(
        {
            "a.rec": (count_1, T0 + np.arange(100 * FS) / FS),
            "b.rec": (count_2, T0 + 200 + np.arange(100 * FS) / FS),
        }
    )
    hw_s = T0 + 200 + np.arange(1000, 100 * FS, 1000) / FS - 14
    with pytest.raises(
        ValueError,
        match=r"b.1.videoTimeStamps.cameraHWSync: the Trodes counter decreases .*"
        "the camera cannot be timed",
    ):
        _get_camera_timing(
            "b.1.videoTimeStamps.cameraHWSync",
            rec_clock=rec_clock,
            epoch_slice=rec_clock.epoch_slice(["a.rec", "b.rec"]),
            offset_window=WINDOW,
            camera_data=_camera_frames(hw_s, count_2[1000::1000]),
            ptp=False,
        )


def test_ptp_clock_step_hidden_by_acquisition_stall():
    """Real case: 20240823_SC79 epoch 9, camera 1 (8.3 Hz). At frame 17425 the
    camera clock steps 0.27 s ahead (a visible step: one frame count, 0.39 s
    of camera clock). At frame 19153 it steps back exactly while acquisition
    stalls 0.27 s, so the camera clock advances by one frame period and only
    the arrival times show the step: arrival minus camera clock goes from
    -0.13 s back to +0.14 s and stays there. The segment from 17425 is split
    at 19153, so exactly frames 17425-19152 are off PTP time and timed from
    the .rec clock, close to their true time, and the frames from 19153 keep
    their HWTimestamp. A late-delivery stall (0.24 s, then a burst) in the
    last segment does not split it."""
    n_frames, ahead, back, stall = 22_426, 17_425, 19_153, 21_000
    frame_s = 0.12038
    truth = T0 + 1 + np.arange(n_frames) * frame_s
    truth[back:] += 0.27  # acquisition stalls before frame 19153
    camera_offset_s = np.zeros(n_frames)
    camera_offset_s[ahead:back] = 0.27
    lag, _ = _one_sided_lag(
        np.random.default_rng(79), n_frames, 0.1, 0.030, base_s=0.14
    )
    lag[stall : stall + 2] += [0.24, 0.24 - frame_s + 0.001]
    summary, timing, truth, hw_s, _ = _synthetic_session(
        lag, camera_offset_s=camera_offset_s, truth=truth
    )
    np.testing.assert_allclose(
        np.diff(hw_s)[[ahead - 1, back - 1]], [frame_s + 0.27, frame_s], atol=1e-6
    )
    np.testing.assert_array_equal(
        np.flatnonzero(np.diff(summary.segment)) + 1, [ahead, back]
    )
    is_ahead = (np.arange(n_frames) >= ahead) & (np.arange(n_frames) < back)
    np.testing.assert_array_equal(summary.is_bad, is_ahead)
    times = timing.frame_timestamps
    fit_error = np.max(np.abs(times - truth)[is_ahead])
    print(f"max error of the frames ahead: {fit_error * 1e3:.3f} ms")
    assert fit_error < 0.001
    np.testing.assert_array_equal(times[~is_ahead], _hw_read_back(hw_s)[~is_ahead])
    assert timing.action == "partial_fallback"
    runs = timing.fallback_runs
    assert list(zip(runs.start_frame, runs.stop_frame, strict=True)) == [
        (ahead, back - 1)
    ]


@pytest.mark.parametrize("ptp", [True, False])
def test_ptp_arrival_time_step_splits_slewed_clock(ptp):
    """Real case: 20250923_SC127 epoch 4 (non-PTP, the same signature):
    the .rec time base steps by 0.1 s where the Trodes counter advances
    without SysClock, while the camera clock is slewed (segment slopes
    0.99977-1.00039). Here the frames' arrival times step 0.1 s later
    halfway through 5 min of a camera clock drifting 390 ppm, with one-sided
    jitter. One line through both sides would leave them about 50 ms off;
    the segment is split at the step and not elsewhere, and every frame is
    within a few ms of its side's line. Without PTP (or camera DIO), the
    frames are timed on those lines: within 3 ms of exposure plus the
    arrival lag, plus the step after it."""
    n_frames, step_frame = 9000, 4500
    rng = np.random.default_rng(127)
    lag = CAMERA_LAG_S + rng.uniform(0, 0.002, n_frames)
    truth = T0 + 1 + np.arange(n_frames) * FRAME_TICKS / FS
    step_time = truth[step_frame] + CAMERA_LAG_S - FRAME_TICKS / FS / 2

    def packet_clock(packet_time):
        return (
            np.ones(len(packet_time), dtype=bool),
            packet_time + 0.1 * (packet_time >= step_time),
        )

    summary, timing, _, hw_s, _ = _synthetic_session(
        lag,
        n_frames,
        camera_offset_s=390e-6 * (truth - truth[0]),
        packet_clock=packet_clock,
        ptp=ptp,
    )
    is_after = np.arange(n_frames) >= step_frame
    np.testing.assert_array_equal(summary.segment, is_after)
    # arrival time minus the segment's line
    residual = summary.rec_time - (hw_s - summary.offset_s)
    print(
        f"arrival minus line: {residual.min() * 1e3:.2f} to {residual.max() * 1e3:.2f} ms"
    )
    assert np.max(np.abs(residual)) < 0.003
    if ptp:
        assert timing.action == "none"
    else:
        assert timing.action == "no_camera_dio"
        error = timing.frame_timestamps - (truth + CAMERA_LAG_S + 0.1 * is_after)
        assert np.max(np.abs(error)) < 0.003


@pytest.mark.parametrize(
    "transition_s, step_s, expected_split, ptp",
    [
        # as SC127 20250923 epoch 4, frames 33,537-33,542, scaled to a 0.1 s
        # step: the transition frames are 33-80 ms above the old level
        ([0.033, 0.080, 0.069, 0.072], 0.1, 1500, True),
        # the .rec time base steps back: 20-70 ms below the old level
        ([-0.020, -0.045, -0.040, -0.070], -0.1, 1496, True),
        # without PTP or camera DIO, as SC127 (a step back would make the
        # frame times go backwards, which raises)
        ([0.033, 0.080, 0.069, 0.072], 0.1, 1500, False),
    ],
    ids=["up", "down", "up-no-ptp"],
)
def test_ptp_arrival_time_step_transition_goes_to_lower_level(
    transition_s, step_s, expected_split, ptp
):
    """Real case: 20250923_SC127 epoch 4 (non-PTP). Around a 0.1 s step of
    the .rec time base, four frames' arrival times minus camera clock lie
    between the two levels. Frames only arrive late, so they belong with the
    lower level: the segment is split at the first frame on the new level
    for a step up, or at the first frame off the old level for a step down,
    and no comparable frame's time on its segment's line (the time a frame
    timed from the .rec clock gets) is after its arrival time by more than
    the jitter (2 ms, plus up to 1 ms to the next packet). Without PTP (or
    camera DIO), the frames are timed on those lines."""
    n_frames, first_transition = 3000, 1496
    rng = np.random.default_rng(127)
    lag = CAMERA_LAG_S + rng.uniform(0, 0.002, n_frames)
    truth = T0 + 1 + np.arange(n_frames) * FRAME_TICKS / FS
    arrival_time = (
        T0 + np.ceil((truth + lag - T0) * FS / PACKET_TICKS) * PACKET_TICKS / FS
    )
    # the .rec time base minus the true time at the arrival of frames
    # first_transition - 1 to first_transition + 4, linear in between
    knots = arrival_time[first_transition - 1 : first_transition + 5]
    knot_offset = [0.0, *transition_s, step_s]

    def packet_clock(packet_time):
        return (
            np.ones(len(packet_time), dtype=bool),
            packet_time + np.interp(packet_time, knots, knot_offset),
        )

    summary, timing, _, hw_s, _ = _synthetic_session(
        lag, n_frames, packet_clock=packet_clock, ptp=ptp
    )
    split = np.flatnonzero(np.diff(summary.segment)) + 1
    # time on the segment's line minus arrival time
    late_s = (hw_s - summary.offset_s - summary.rec_time)[summary.is_comparable]
    print(f"split at {split}; line minus arrival up to {late_s.max() * 1e3:.2f} ms")
    np.testing.assert_array_equal(split, [expected_split])
    assert late_s.max() < 0.003
    if ptp:
        assert timing.action == "none"
    else:
        assert timing.action == "no_camera_dio"
        np.testing.assert_array_equal(timing.frame_timestamps, hw_s - summary.offset_s)


def test_ptp_stale_arrival_before_pause_keeps_camera_clock(caplog):
    """Real case: 20260914_James epoch 6, camera 1 (frame period 40.8 ms).
    Frames 1-104 repeat frame 0's PosTimestamp (the .rec counter was frozen),
    whose packet is 8.47 s before frame 0's camera clock: frame 0's arrival
    time is stale too, so no frame of the run is compared. Frames 0-6 are
    then a camera clock segment with no compared frame (at frame 7 the frame
    counter restarts and the camera clock steps 0.533 s), before the
    acquisition timing pause at frame 110, so position drops them: they keep
    their HWTimestamp unchecked, with no fallback row, logged at INFO. The
    frames from 7 on are checked as before and on PTP time."""
    n_pre, n_frames, frozen_stop = 110, 1_110, 105
    frame_s = 0.0408
    truth = T0 + 20 + np.arange(n_frames) * frame_s
    truth[n_pre:] += 1.0  # the acquisition timing pause
    camera_offset_s = np.where(np.arange(n_frames) < 7, -0.533, 0.0)
    frame_count = np.concatenate(
        (np.arange(1589, 1596), np.arange(1, n_pre - 6), np.arange(1, 1001))
    )
    lag = np.full(n_frames, CAMERA_LAG_S)
    lag[0] = -0.533 - 8.47  # the stale packet
    with caplog.at_level(logging.INFO, logger="convert"):
        summary, timing, _, hw_s, _ = _synthetic_session(
            lag,
            camera_offset_s=camera_offset_s,
            frozen=range(1, frozen_stop),
            frame_count=frame_count,
            truth=truth,
        )
    np.testing.assert_allclose(hw_s[0] - summary.rec_time[0], 8.47, atol=0.001)
    np.testing.assert_array_equal(
        np.flatnonzero(summary.is_comparable),
        np.arange(frozen_stop, n_frames),
    )
    assert np.isnan(summary.offset_s[:7]).all()
    np.testing.assert_allclose(summary.offset_s[7:], -CAMERA_LAG_S, atol=0.001)
    assert not summary.is_bad.any()
    np.testing.assert_array_equal(timing.frame_timestamps, _hw_read_back(hw_s))
    assert timing.action == "none"
    assert timing.fallback_runs.empty
    assert (
        "a.cameraHWSync: frames 0 to 6, before the acquisition timing pause, "
        "cannot be compared with the .rec clock" in caplog.text
    )


def test_add_camera_timing_fallback_intervals_sorted():
    """Rows of all camera files are sorted by start time."""
    nwbfile = mock_NWBFile()

    def timing(start_times):
        runs = pd.DataFrame(
            {
                "start_frame": 0,
                "stop_frame": 1,
                "start_time": start_times,
                "stop_time": np.asarray(start_times) + 1.0,
                "reason": "clock_1970",
                "method": "rec_time_plus_latency",
                "latency": -0.05,
            }
        )
        return _timing("partial_fallback", fallback_runs=runs)

    add_camera_timing_fallback_intervals(
        nwbfile,
        {"b.cameraHWSync": timing([5.0, 20.0]), "a.cameraHWSync": timing([10.0])},
        WINDOW,
    )
    intervals = nwbfile.intervals[FALLBACK_TABLE].to_dataframe()
    assert list(intervals.start_time) == [5.0, 10.0, 20.0]
    assert list(intervals.camera_file) == [
        "b.cameraHWSync",
        "a.cameraHWSync",
        "b.cameraHWSync",
    ]


def _timing(action, **kwargs):
    fields = {
        "frame_timestamps": np.zeros(3),
        "fallback_runs": pd.DataFrame(),
        "action": action,
        "latency": -0.1041,
        "n_bad": 0,
        "fallback_fraction": 0.0,
        "fallback_seconds": 0.0,
        "n_stretches": 0,
        "first_frame_after_pause": None,
    }
    return CameraTiming(**(fields | kwargs))


def test_report_camera_timing(caplog):
    partial = _timing(
        "partial_fallback",
        n_bad=4,
        fallback_fraction=0.081,
        fallback_seconds=206.04,
        n_stretches=1,
    )
    whole = _timing("whole_file_fallback", latency=np.nan, fallback_fraction=1.0)
    not_checked = _timing("not_checked", latency=np.nan)
    timing = {
        "/data/a.1.videoTimeStamps.cameraHWSync": partial,
        "/data/b.1.videoTimeStamps.cameraHWSync": whole,
        "/data/c.1.videoTimeStamps.cameraHWSync": _timing("none"),
        "/data/d.1.videoTimeStamps.cameraHWSync": not_checked,
    }
    partial_line = (
        "a.1.videoTimeStamps.cameraHWSync: camera clock not on PTP time for "
        "206.0 s (8.1% of frames, 1 stretch); those frames are timed from the "
        ".rec clock minus 104 ms camera latency. See "
        "intervals/camera_timing_fallback."
    )
    whole_line = (
        "b.1.videoTimeStamps.cameraHWSync: camera clock not on PTP time for the "
        "whole file; all frames are timed by their arrival time at the recording "
        "computer (expected 40-100 ms late). See intervals/camera_timing_fallback."
    )
    not_checked_line = (
        "d.1.videoTimeStamps.cameraHWSync: the PTP camera clock check could not "
        "run because the .rec counter restarts within the epoch (an epoch split "
        "across .rec files); the camera clock times are used unchecked."
    )
    logger = logging.getLogger("test_report_camera_timing")

    with caplog.at_level(logging.INFO, logger=logger.name):
        report_camera_timing(timing, logger)
    assert [(r.levelname, r.message) for r in caplog.records] == [
        ("WARNING", f"Camera timing summary: {partial_line}"),
        ("WARNING", f"Camera timing summary: {whole_line}"),
        ("WARNING", f"Camera timing summary: {not_checked_line}"),
    ]

    caplog.clear()
    with caplog.at_level(logging.INFO, logger=logger.name):
        report_camera_timing({"c": _timing("none")}, logger)
    assert [(r.levelname, r.message) for r in caplog.records] == [
        ("INFO", "Camera timing summary: All camera clocks on PTP time")
    ]

    # strict mode: one error listing every affected camera file; a camera
    # that could not be checked is not a mismatch
    raise_on_ptp_mismatch({"d": not_checked, "c": _timing("none")})
    with pytest.raises(ValueError, match="in 2 camera file") as error:
        raise_on_ptp_mismatch(timing)
    assert partial_line in str(error.value)
    assert whole_line in str(error.value)
    assert "on_ptp_mismatch='fallback'" in str(error.value)
    assert "disable_ptp=True" in str(error.value)
