import logging
import os
import re
import shutil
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
    UnmatchedCameraError,
    RecClock,
    _describe,
    _camera_dio_channels_per_epoch,
    _dio_arrival_times,
    _fallback_runs,
    _frame_count_runs,
    _get_camera_timing,
    _match_frames_to_dio_pulses,
    _check_carried_anchor,
    _match_camera_dio_channel,
    _match_frames,
    _time_base_minus_sys_clock,
    _get_epoch_filepaths,
    _get_position_filepaths,
    _untimed_runs,
    FRAME_COUNT_PERIOD,
    _frames_off_the_count,
    _unwrap_frame_count,
    add_camera_timing_fallback_intervals,
    add_associated_video_files,
    add_position,
    compute_ptp_offsets,
    convert_datafile_to_pandas,
    detect_repeat_timestamps,
    detect_trodes_time_repeats_or_frame_jumps,
    find_large_frame_jumps,
    get_camera_timing,
    parse_dtype,
    read_trodes_datafile,
    raise_on_ptp_mismatch,
    report_camera_timing,
    wrapped_digitize,
)
from trodes_to_nwb.data_scanner import get_file_info
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO
from trodes_to_nwb.tests.test_convert_rec_header import default_test_xml_tree
from trodes_to_nwb.tests.utils import data_path


def test_dio_arrival_times_backwards_rec_timestamps_raises():
    """Like SC43 20230710 and SC57 20240507: .rec timestamps that go backwards
    raise a clear error instead of np.digitize's "bins must be monotonically
    increasing or decreasing"."""
    rec_dci_timestamps = np.array([0.0, 1.0, 2.0, 1.5, 3.0, 4.0])
    sample_count = np.arange(6, dtype=np.uint32)
    with pytest.raises(ValueError, match=r"go backwards somewhere \(issue #172\)"):
        _dio_arrival_times(
            np.array([1, 2], dtype=np.uint32),
            rec_dci_timestamps,
            sample_count,
            [0.0, 4.0],
        )


def test_fallback_runs_split_where_reason_changes():
    """Like SC100 20250529 08_r4: the first frame after a .rec pause has no
    pulse and the next 6 are a short stretch whose pulses are off the line.
    Each reason gets its own row."""
    n_frames = 12
    hw = np.arange(n_frames) / 30.0
    is_fallback = np.zeros(n_frames, dtype=bool)
    is_fallback[3:10] = True
    reason = np.where(is_fallback, "dio_pulse_off_line", "")
    reason[3] = "no_dio_pulse"
    runs = _fallback_runs(
        hw + 100.0,
        np.full(n_frames, 1 / 30.0),
        is_fallback,
        np.zeros(n_frames, dtype=int),
        reason=reason,
        method="dio_pulse_line",
        latency=np.full(n_frames, np.nan),
    )
    assert list(runs.start_frame) == [3, 4]
    assert list(runs.stop_frame) == [3, 9]
    assert list(runs.reason) == ["no_dio_pulse", "dio_pulse_off_line"]
    np.testing.assert_allclose(runs.stop_time, 100 + np.array([4, 10]) / 30.0)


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
        # position only: the videos are not in the test data
        _add_non_ptp_position(
            nwbfile,
            {**metadata, "associated_video_files": []},
            session_df,
            _non_ptp_kwargs(nwbfile),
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
                # The reference predates timing frames by their camera DIO
                # pulses: its times are within a frame period of them (up to
                # 14.5 and 21.9 ms off). Position now also keeps the last 3-4
                # frames, which arrived after the .rec file ended but have a
                # pulse.
                if t_new.size >= t_ref.size and np.allclose(
                    t_ref,
                    t_new[: t_ref.size],
                    atol=np.median(np.diff(t_ref)),
                    rtol=0,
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
    """The session's rec_clock, on the NWB file's .rec timestamps (also its
    SysClock: the prepared file has no raw SysClock)."""
    sample_count = nwbfile.processing["sample_count"]["sample_count"]
    return {
        "rec_clock": _fake_rec_clock(
            {"a.rec": (sample_count.data[:], sample_count.timestamps[:] / 1e9)}
        )
    }


def _non_ptp_camera_timing(nwbfile, metadata, session_df, kwargs):
    """The session's camera timing as create_nwbs computes it without PTP
    (get_camera_timing with ptp=False: by the camera DIO pulses, or without
    camera DIO untimed)."""
    return get_camera_timing(
        metadata, session_df, kwargs["rec_clock"], WINDOW, ptp=False, nwb_file=nwbfile
    )


def _add_non_ptp_position(nwbfile, metadata, session_df, kwargs):
    """Add the session's position as create_nwbs does without PTP; returns
    the camera timing (`_non_ptp_camera_timing`)."""
    camera_timing = _non_ptp_camera_timing(nwbfile, metadata, session_df, kwargs)
    add_position(nwbfile, metadata, session_df, camera_timing=camera_timing)
    return camera_timing


def _add_non_ptp_position_and_video(nwbfile, metadata, session_dir, video_dir):
    session_df = get_file_info(session_dir)
    kwargs = _non_ptp_kwargs(nwbfile)
    camera_timing = _add_non_ptp_position(nwbfile, metadata, session_df, kwargs)
    add_associated_video_files(
        nwbfile, metadata, session_df, str(video_dir), camera_timing=camera_timing
    )


def _epoch_interval(nwbfile, epoch):
    epochs = nwbfile.epochs.to_dataframe()
    return epochs.start_time.iloc[epoch - 1], epochs.stop_time.iloc[epoch - 1]


def _camera_dio_pulses(nwbfile, epoch):
    """Rising edge times (seconds) of an epoch's only camera DIO channel."""
    channels, _ = _camera_dio_channels_per_epoch(
        nwbfile, *_epoch_interval(nwbfile, epoch)
    )
    (pulses,) = channels.values()
    return pulses


def _assert_video_on_position_clock(nwbfile, epoch, video_name, n_frames):
    """Video timestamps are finite and increasing, and equal the position
    timestamps of the same .cameraHWSync rows. Returns the timestamps and the
    rows that have position.
    """
    timestamps = nwbfile.processing["video_files"]["video"][video_name].timestamps
    assert timestamps.shape == (n_frames,)
    assert np.all(np.isfinite(timestamps))
    assert np.all(np.diff(timestamps) > 0)

    position_frames = nwbfile.processing["position_frame_index"][f"series_{epoch}"]
    frame_ind = np.asarray(position_frames.data)
    np.testing.assert_array_equal(
        timestamps[frame_ind], np.asarray(position_frames.timestamps)
    )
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
        _add_non_ptp_position(nwbfile, metadata, session_df, kwargs)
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

        # the video of the modified camera files
        add_associated_video_files(
            nwbfile,
            metadata,
            session_df,
            str(video_dir),
            camera_timing=_non_ptp_camera_timing(nwbfile, metadata, session_df, kwargs),
        )
        for epoch, true_time in true_times.items():
            timestamps = nwbfile.processing["video_files"]["video"][
                f"{GINNY_VIDEOS[epoch]}.h264"
            ].timestamps
            assert timestamps.shape == true_time.shape
            assert np.all(np.diff(timestamps) > 0)
            frame_period = np.median(np.diff(true_time))
            assert np.max(np.abs(timestamps - true_time)) < frame_period
            # Position was timed on the unmodified camera clock: frames with a
            # pulse get the same time; the last frame, timed on the camera
            # clock line, moves by the drift's effect on that line (< 1 us).
            position_frames = nwbfile.processing["position_frame_index"][
                f"series_{epoch}"
            ]
            np.testing.assert_allclose(
                timestamps[np.asarray(position_frames.data)],
                np.asarray(position_frames.timestamps),
                rtol=0,
                atol=1e-6,
            )


def test_add_associated_video_files_non_ptp_two_frames_after_pause(non_ptp_session):
    """A video that stops two frames after the acquisition timing pause: the
    two frames are anchored to the camera DIO pulses by their frame count, so
    they get the first two pulses after the pulse gap at the pause, and the
    frames before the pause are timed on a line of slope 1 through them."""
    session_dir, metadata, video_dir = non_ptp_session
    stem = GINNY_VIDEOS[1]
    path = session_dir / f"{stem}{HW_SYNC_SUFFIX}"
    data = read_trodes_datafile(path)["data"]
    with NWBHDF5IO(data_path / "non_ptp_prep.nwb", "r", load_namespaces=True) as io:
        nwbfile = io.read()
        session_df = get_file_info(session_dir)
        kwargs = _non_ptp_kwargs(nwbfile)
        _add_non_ptp_position(nwbfile, metadata, session_df, kwargs)
        first_aligned = nwbfile.processing["position_frame_index"]["series_1"].data[0]
        path.unlink()
        _write_camera_hw_sync(data_path / path.name, path, data[: first_aligned + 2])
        # the video of the shortened camera file
        add_associated_video_files(
            nwbfile,
            metadata,
            session_df,
            str(video_dir),
            camera_timing=_non_ptp_camera_timing(nwbfile, metadata, session_df, kwargs),
        )
        timestamps = nwbfile.processing["video_files"]["video"][
            f"{stem}.h264"
        ].timestamps
        pulses = _camera_dio_pulses(nwbfile, 1)
        after_gap = np.flatnonzero(np.diff(pulses) > 0.4)[0] + 1
        np.testing.assert_array_equal(
            timestamps[first_aligned:], pulses[after_gap : after_gap + 2]
        )
        hw = data["HWTimestamp"][: first_aligned + 2, 0].astype(np.int64) / 1e9
        offset = np.mean(timestamps[first_aligned:] - hw[first_aligned:])
        np.testing.assert_allclose(
            timestamps[:first_aligned], hw[:first_aligned] + offset, rtol=0, atol=1e-6
        )


def test_add_associated_video_files_non_ptp_video_longer_than_recording(
    non_ptp_session,
):
    """Frames exposed outside the recording have no camera DIO pulse: they are
    timed on the camera clock line through the pulse times of the frames next
    to them. Those before the acquisition timing pause are dropped from the
    position, those after it are kept, as with PTP, and are listed in the
    camera timing fallback rows."""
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

        session_df = get_file_info(session_dir)
        kwargs = _non_ptp_kwargs(nwbfile)
        camera_timing = _add_non_ptp_position(nwbfile, metadata, session_df, kwargs)
        add_associated_video_files(
            nwbfile,
            metadata,
            session_df,
            str(video_dir),
            camera_timing=camera_timing,
        )
        timestamps, frame_ind = _assert_video_on_position_clock(
            nwbfile, epoch, f"{stem}.h264", n_before + len(data) + n_after
        )
        assert not np.isin(np.arange(n_before), frame_ind).any()
        n_frames = n_before + len(data) + n_after
        assert np.isin(np.arange(n_frames - n_after, n_frames), frame_ind).all()
        # the file's last frame and the added ones are after the last pulse
        fallback = camera_timing[str(path)].fallback_runs
        assert list(fallback.start_frame) == [n_frames - n_after - 1]
        assert list(fallback.stop_frame) == [n_frames - 1]
        assert list(fallback.reason) == ["no_dio_pulse"]
        # the added frames continue the camera clock: one frame step apart
        for added in (timestamps[: n_before + 1], timestamps[-n_after - 1 :]):
            assert np.allclose(np.diff(added), hw_step / 1e9, rtol=1e-4, atol=0)


def test_add_associated_video_files_non_ptp_video_outside_recording(non_ptp_session):
    """A camera-clock video with no frame inside the epoch's recording cannot be
    placed in time: it is left out, and the session's other video is not."""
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
        session_df = get_file_info(session_dir)
        camera_timing = _non_ptp_camera_timing(
            nwbfile, metadata, session_df, _non_ptp_kwargs(nwbfile)
        )
        add_associated_video_files(
            nwbfile, metadata, session_df, str(video_dir), camera_timing=camera_timing
        )
    is_untimed = {Path(p).name: t.is_untimed for p, t in camera_timing.items()}
    assert is_untimed == {
        f"{name}{HW_SYNC_SUFFIX}": name == stem for name in GINNY_VIDEOS.values()
    }
    written = set(nwbfile.processing["video_files"]["video"].time_series)
    assert written == {f"{name}.h264" for name in GINNY_VIDEOS.values() if name != stem}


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
    """A camera clock that jumps 1 s mid-video while the frame count advances
    by one (1 s is 65.86 frames of the 66 Hz camera, so the camera clock line
    would land 0.14 periods from the wrong pulse): the frames after the jump
    are paired with pulses by count from the last frame before it, so every
    frame after the timing pause still gets its own pulse."""
    session_dir, metadata, video_dir = non_ptp_session
    stem = GINNY_VIDEOS[1]
    path = session_dir / f"{stem}{HW_SYNC_SUFFIX}"
    data = read_trodes_datafile(path)["data"]
    data["HWTimestamp"][len(data) // 2 :] += np.uint64(1_000_000_000)  # +1 s
    path.unlink()
    _write_camera_hw_sync(data_path / path.name, path, data)
    with NWBHDF5IO(data_path / "non_ptp_prep.nwb", "r", load_namespaces=True) as io:
        nwbfile = io.read()
        add_associated_video_files(
            nwbfile,
            metadata,
            get_file_info(session_dir),
            str(video_dir),
            camera_timing=_non_ptp_camera_timing(
                nwbfile, metadata, get_file_info(session_dir), _non_ptp_kwargs(nwbfile)
            ),
        )
        timestamps = nwbfile.processing["video_files"]["video"][
            f"{stem}.h264"
        ].timestamps
        pulses = _camera_dio_pulses(nwbfile, 1)
    after_gap = np.flatnonzero(np.diff(pulses) > 0.4)[0] + 1
    raw_count = data["HWframeCount"][:, 0].astype(np.int64)
    # the first frame after the pause, where the frame counter restarts
    first = int(np.flatnonzero(np.diff(raw_count) < 0)[0]) + 1
    count = _unwrap_frame_count(raw_count[first:])
    assert count[0] == 1
    pulse_ind = after_gap + count[:-1] - 1  # the last frame has no pulse
    assert first < len(data) // 2
    np.testing.assert_array_equal(timestamps[first:-1], pulses[pulse_ind])
    assert np.all(np.diff(timestamps) > 0)


def test_non_ptp_camera_dio_frames_get_their_pulse_times(non_ptp_session):
    """Real non-PTP data (ginny; 66 and 30 Hz cameras, each restarting its
    frame counter at the acquisition timing pause, with one 65535 -> 1 wrap
    after it): every frame after the pause gets the time of the camera DIO
    pulse its frame count gives, the n-th rising edge after the gap in the
    pulse train at the pause, although frames are matched on their camera
    clock (no .rec pause follows on this data, so counting is exact here).
    Position and video share the times. Only each file's last frame, exposed
    after the last pulse, is listed in camera_timing_fallback and noted in
    the series descriptions."""
    session_dir, metadata, video_dir = non_ptp_session
    with NWBHDF5IO(data_path / "non_ptp_prep.nwb", "r", load_namespaces=True) as io:
        nwbfile = io.read()
        session_df = get_file_info(session_dir)
        kwargs = _non_ptp_kwargs(nwbfile)
        camera_timing = _add_non_ptp_position(nwbfile, metadata, session_df, kwargs)
        add_associated_video_files(
            nwbfile,
            metadata,
            session_df,
            str(video_dir),
            camera_timing=camera_timing,
        )
        add_camera_timing_fallback_intervals(nwbfile, camera_timing, WINDOW)
        intervals = nwbfile.intervals[FALLBACK_TABLE].to_dataframe()
        assert list(intervals.reason) == ["no_dio_pulse"] * 2
        assert list(intervals.method) == ["dio_pulse_line"] * 2
        position = nwbfile.processing["behavior"]["position"]
        for epoch, stem in GINNY_VIDEOS.items():
            path = session_dir / f"{stem}{HW_SYNC_SUFFIX}"
            data = read_trodes_datafile(path)["data"]
            timestamps, frame_ind = _assert_video_on_position_clock(
                nwbfile, epoch, f"{stem}.h264", len(data)
            )
            pulses = _camera_dio_pulses(nwbfile, epoch)
            after_gap = np.flatnonzero(np.diff(pulses) > 0.4)[0] + 1
            first = frame_ind[0]  # the first frame after the pause
            count = _unwrap_frame_count(data["HWframeCount"][:, 0])[first:]
            assert count[0] == 1
            pulse_ind = after_gap + count - 1
            n_with_pulse = int(np.sum(pulse_ind < len(pulses)))
            assert n_with_pulse == len(data) - first - 1
            np.testing.assert_array_equal(
                timestamps[first:][:n_with_pulse], pulses[pulse_ind[:n_with_pulse]]
            )
            timing = camera_timing[str(path)]
            assert timing.action == "camera_dio"
            assert list(timing.fallback_runs.start_frame) == [len(data) - 1]
            assert intervals.start_time[
                intervals.camera_file == path.name
            ].tolist() == [timestamps[-1]]
            note = (
                "Timestamps for 0.0 s of this camera's frames (1 stretch) come "
                "from the line through the camera DIO pulse times of the frames "
                "around them against the camera clock because they have no pulse; "
                "see intervals/camera_timing_fallback."
            )
            video = nwbfile.processing["video_files"]["video"][f"{stem}.h264"]
            assert video.description == f"video of animal behavior from epoch. {note}"
            assert (
                position[f"led_0_series_{epoch}"].description == f"xloc, yloc. {note}"
            )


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
                camera_timing=_non_ptp_camera_timing(
                    nwbfile,
                    metadata,
                    get_file_info(session_dir),
                    _non_ptp_kwargs(nwbfile),
                ),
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
    return rec_clock.epoch_slice(_get_epoch_filepaths(session_df, epoch, ".rec"))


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
    for name, video in videos.time_series.items():
        assert np.all(np.diff(video.timestamps) > 0), f"{name} not increasing"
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
        hw_ns, _ = _camera_data(data_path / name)
        summary = _summary(session_df, rec_clock, epoch)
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

    is_bad = np.zeros(len(HW_NS), dtype=bool)
    is_bad[bad_frames] = True
    summary = _summary(session_df, rec_clock)
    np.testing.assert_array_equal(summary.is_bad, is_bad)
    # the latency: median de-jittered offset of the frames on PTP time
    latency = np.median(summary.offset_s[~is_bad])
    timing = camera_timing[_camera_file(session_df)]
    times = timing.frame_timestamps
    np.testing.assert_array_equal(times[~is_bad], TRUTH[~is_bad])
    assert _max_error(times, is_bad) < SAMPLE_FIT_TOLERANCE

    frame_ind, timestamps = _frame_times(nwbfile)
    np.testing.assert_array_equal(timestamps, times[frame_ind])
    assert timing.action == "partial_fallback"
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
    # that of the nearest camera clock segment, not of the whole file
    np.testing.assert_allclose(intervals.latency, latency, atol=0.001)
    assert intervals.start_time.iloc[0] == times[bad[0]]
    assert intervals.stop_time.iloc[-1] == min(
        times[bad[-1]] + frame_interval,
        times[bad[-1] + 1] if bad[-1] + 1 < len(times) else np.inf,
    )

    note = (
        f"Timestamps for {timing.fallback_seconds:.1f} s of this camera's frames "
        "(1 stretch) come from the .rec clock because the camera clock was not "
        "on PTP time (typically within 1 ms; up to about 5 ms where the camera's "
        "latency drifts); see intervals/camera_timing_fallback."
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


def _epoch_span(ptp_session, epoch):
    """NWB time of the first and last .rec packet of an epoch."""
    session_df, _, rec_dci = ptp_session
    _, rec_clock = _ptp_nwbfile(ptp_session)
    epoch_slice = _epoch_slice(session_df, rec_clock, epoch)
    timestamps = np.asarray(rec_dci.timestamps)
    return timestamps[epoch_slice.start], timestamps[epoch_slice.stop - 1]


def _assert_camera_not_written(nwbfile, epoch):
    """No position or frame index series of the epoch's camera."""
    position = nwbfile.processing["behavior"].data_interfaces.get("position")
    if position is not None:
        assert f"led_0_series_{epoch}" not in position.spatial_series
        assert f"led_1_series_{epoch}" not in position.spatial_series
    for module in ("position_frame_index", "non_repeat_timestamp_labels"):
        if module in nwbfile.processing:
            assert f"series_{epoch}" not in nwbfile.processing[module].data_interfaces


@pytest.mark.parametrize(
    ("perturb", "reason"),
    [
        pytest.param(_to_1970, "clock_1970", id="all_frames_1970"),
        pytest.param(_plus_2_s, "clock_offset", id="steady_plus_2s"),
        pytest.param(_minus_40_s, "clock_offset", id="steady_minus_40s"),
    ],
)
def test_ptp_camera_not_on_ptp_untimed(ptp_session, tmp_path, caplog, perturb, reason):
    """One camera never on PTP time, the other good: the good camera keeps its
    HWTimestamp. The bad one has no frame on PTP time to measure its latency,
    and its arrival times are 40-100 ms late, so its frames get no times: its
    position and video series are not written, it is one 'untimed' row spanning its
    epoch's .rec packets, and one warning names it."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)
    session_df = _perturbed_session(session_df, tmp_path, perturb)
    with caplog.at_level(logging.WARNING, logger="convert"):
        camera_timing = _add_position(nwbfile, metadata, session_df, rec_clock)
    warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
    assert [message.split(":")[0] for message in warnings] == [SAMPLE_HW_SYNC[1]]
    assert (
        "its position is not written, and its video file is copied but not added"
        in caplog.text
    )

    # good camera (epoch 2): unchanged
    hw_2, _ = _camera_data(data_path / SAMPLE_HW_SYNC[2])
    frame_ind, timestamps = _frame_times(nwbfile, epoch=2)
    assert np.array_equal(timestamps, hw_2[frame_ind] / 1e9)
    assert camera_timing[_camera_file(session_df, 2)].action == "none"

    # bad camera (epoch 1): no times, nothing written
    timing = camera_timing[_camera_file(session_df)]
    assert timing.action == "untimed"
    assert np.isnan(timing.frame_timestamps).all()
    assert len(timing.frame_timestamps) == len(HW_NS)
    _assert_camera_not_written(nwbfile, 1)

    intervals = _intervals(nwbfile, camera_timing)
    assert list(intervals.camera_file) == [SAMPLE_HW_SYNC[1]]
    assert list(zip(intervals.reason, intervals.method, strict=True)) == [
        (reason, "untimed")
    ]
    assert intervals.latency.isna().all()
    start, stop = _epoch_span(ptp_session, 1)
    assert (intervals.start_time.iloc[0], intervals.stop_time.iloc[0]) == (start, stop)

    videos = _add_videos(nwbfile, metadata, session_df, tmp_path, camera_timing)
    assert "20230622_sample_01_a1.1.h264" not in videos.time_series
    assert np.array_equal(videos["20230622_sample_02_a1.1.h264"].timestamps, hw_2 / 1e9)


def test_ptp_untimed_reason_is_dominant(ptp_session, tmp_path):
    """A camera mostly in 1970 with a few frames off by 2 s and fewer than 30
    on PTP time: one 'untimed' row with the reason of most bad frames."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)

    def perturb(hw_ns, pos):
        _shift_to_1970(hw_ns, slice(20, None))  # 1970 after frame 20
        hw_ns[5:10] += 2 * 10**9  # off by 2 s

    session_df = _perturbed_session(session_df, tmp_path, perturb)
    camera_timing = _add_position(nwbfile, metadata, session_df, rec_clock)
    intervals = _intervals(nwbfile, camera_timing)
    assert list(zip(intervals.reason, intervals.method, strict=True)) == [
        ("clock_1970", "untimed")
    ]
    timing = camera_timing[_camera_file(session_df)]
    assert (timing.action, timing.n_bad) == ("untimed", len(HW_NS) - 15)


def test_ptp_camera_not_on_ptp_video_only(ptp_session, tmp_path):
    """Without position, an untimed camera's video file is still copied, but
    not added to the NWB file; the other camera's video is added."""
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
    videos = nwbfile.processing["video_files"]["video"]
    assert list(videos.time_series) == ["20230622_sample_02_a1.1.h264"]
    assert sorted(path.name for path in video_directory.iterdir()) == [
        "20230622_sample_01_a1.1.h264",
        "20230622_sample_02_a1.1.h264",
    ]
    assert list(_intervals(nwbfile, camera_timing).method) == ["untimed"]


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


@pytest.mark.parametrize("videos", [{}, {"associated_video_files": None}])
def test_ptp_camera_timing_without_listed_videos(ptp_session, videos):
    """Metadata that lists no videos: the position camera files are timed."""
    session_df, metadata, _ = ptp_session
    _, rec_clock = _ptp_nwbfile(ptp_session)
    metadata = {k: v for k, v in metadata.items() if k != "associated_video_files"}
    camera_timing = get_camera_timing(metadata | videos, session_df, rec_clock)
    assert list(camera_timing) == [
        _camera_file(session_df, epoch) for epoch in SAMPLE_HW_SYNC
    ]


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
    match = f"No camera timing for .*{SAMPLE_HW_SYNC[2]}"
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
    with pytest.raises(ValueError, match="No camera timing"):
        add_position(nwbfile, metadata, session_df)


def test_ptp_frozen_pos_timestamp_keeps_ptp_time(ptp_session, tmp_path):
    """Frames that arrived while the stream was stalled (mid-file) or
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
    """Frames that arrived while the stream was stalled, inside a 1970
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


def test_ptp_frozen_pos_timestamp_camera_jump_in_1970_untimed(
    ptp_session, tmp_path, caplog
):
    """A camera clock jump at a frame that arrived while the stream was
    stalled, inside a 1970 stretch, with no compared frame after it before the
    clock locks to PTP time: that camera clock segment has no arrival time
    and is in 1970, so its frames get no times. The rest of the camera is
    timed as usual (the rest of the 1970 stretch within 2 ms of the truth);
    position leaves the untimed frames out; the video series is not written; one
    'untimed' row spans from the frame before them to the frame after them;
    one warning names the file."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)
    late_lock = slice(None, FIRST + 80)
    untimed = slice(FIRST + 30, FIRST + 80)

    def perturb(hw_ns, pos):
        _shift_to_1970(hw_ns, late_lock)
        pos[FIRST + 20 : FIRST + 80] = pos[FIRST + 19]
        hw_ns[untimed] += 3 * HOUR_NS

    session_df = _perturbed_session(session_df, tmp_path, perturb)
    with caplog.at_level(logging.WARNING, logger="convert"):
        camera_timing = _add_position(nwbfile, metadata, session_df, rec_clock)
    warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "50 frames in 1970 (not PTP time) have no .rec arrival time" in warnings[0]
    timing = camera_timing[_camera_file(session_df)]
    times = timing.frame_timestamps
    is_untimed = np.zeros(len(HW_NS), dtype=bool)
    is_untimed[untimed] = True
    np.testing.assert_array_equal(np.isnan(times), is_untimed)
    fit_error = _max_error(times, np.flatnonzero(~is_untimed[: FIRST + 80]))
    print(f"max error of the timed 1970 frames: {fit_error * 1e3:.2f} ms")
    assert fit_error < SAMPLE_FIT_TOLERANCE
    np.testing.assert_array_equal(times[FIRST + 80 :], TRUTH[FIRST + 80 :])

    # position leaves out the untimed frames (and, as before, the frames
    # before the timing pause and those repeating a PosTimestamp)
    frame_ind, timestamps = _frame_times(nwbfile)
    assert not is_untimed[frame_ind].any()
    assert frame_ind[0] == FIRST
    assert np.isin(np.arange(FIRST + 80, len(HW_NS)), frame_ind).all()
    np.testing.assert_array_equal(timestamps, times[frame_ind])
    position = nwbfile.processing["behavior"]["position"]
    assert "50 of this camera's frames have no times" in (
        position["led_0_series_1"].description
    )
    videos = _add_videos(nwbfile, metadata, session_df, tmp_path, camera_timing)
    assert "20230622_sample_01_a1.1.h264" not in videos.time_series

    intervals = _intervals(nwbfile, camera_timing)
    row = intervals[intervals.method == "untimed"]
    assert list(row.reason) == ["clock_1970"]
    assert (row.start_time.iloc[0], row.stop_time.iloc[0]) == (
        times[untimed.start - 1],
        times[untimed.stop],
    )
    assert set(intervals[intervals.method != "untimed"].method) == {
        "rec_time_plus_latency"
    }


@pytest.mark.parametrize("in_1970", [False, True], ids=["ptp_clock", "clock_1970"])
def test_ptp_camera_epoch_without_rec(ptp_session, tmp_path, caplog, in_1970):
    """A camera file whose epoch has no .rec file (the camera ran without a
    recording, as is normal): its frames have no arrival time to check. On
    PTP time, it keeps its camera clock (as on main), in position and video,
    with 'outside_rec' / 'ptp_unchecked' rows (split at the timing pause,
    found on the camera clock), a note in the series descriptions and one
    warning. In 1970, its frames get no times: one 'untimed' row with NaN
    times (no .rec to span), no position or video. The other epoch is
    unchanged."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)
    if in_1970:
        session_df = _perturbed_session(session_df, tmp_path, _to_1970)
    session_df = session_df[
        ~((session_df.epoch == 1) & (session_df.file_extension == ".rec"))
    ]
    with caplog.at_level(logging.WARNING, logger="convert"):
        camera_timing = _add_position(nwbfile, metadata, session_df, rec_clock)
    warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
    assert [message.split(":")[0] for message in warnings] == [SAMPLE_HW_SYNC[1]]
    hw_2, _ = _camera_data(data_path / SAMPLE_HW_SYNC[2])
    assert camera_timing[_camera_file(session_df, 2)].action == "none"
    _, timestamps = _frame_times(nwbfile, epoch=2)
    assert np.isin(timestamps, hw_2 / 1e9).all()

    timing = camera_timing[_camera_file(session_df)]
    runs = timing.fallback_runs
    videos = _add_videos(nwbfile, metadata, session_df, tmp_path, camera_timing)
    if in_1970:
        assert timing.action == "untimed"
        assert np.isnan(timing.frame_timestamps).all()
        assert list(zip(runs.reason, runs.method)) == [("clock_1970", "untimed")]
        assert runs[["start_time", "stop_time"]].isna().all(axis=None)
        _assert_camera_not_written(nwbfile, 1)
        assert "20230622_sample_01_a1.1.h264" not in videos.time_series
        return

    assert timing.action == "not_checked"
    np.testing.assert_array_equal(timing.frame_timestamps, TRUTH)
    assert timing.first_frame_after_pause == FIRST
    assert list(zip(runs.start_frame, runs.stop_frame)) == [
        (0, FIRST - 1),
        (FIRST, len(HW_NS) - 1),
    ]
    assert set(zip(runs.reason, runs.method)) == {("outside_rec", "ptp_unchecked")}
    assert runs.start_time.iloc[0] == TRUTH[0]
    assert runs.stop_time.iloc[-1] == pytest.approx(TRUTH[-1] + FRAME_INTERVAL)
    assert f"{len(HW_NS)} frames keep their camera clock times unchecked" in (
        warnings[0]
    )
    frame_ind, timestamps = _frame_times(nwbfile)
    assert frame_ind[0] == FIRST
    np.testing.assert_array_equal(timestamps, TRUTH[frame_ind])
    note = (
        f"{len(HW_NS)} of this camera's frames keep their camera clock times "
        "unchecked (no .rec arrival time to check them against, or a late one); see "
        "intervals/camera_timing_fallback."
    )
    position = nwbfile.processing["behavior"]["position"]
    assert position["led_0_series_1"].description == f"xloc, yloc. {note}"
    video = videos["20230622_sample_01_a1.1.h264"]
    np.testing.assert_array_equal(video.timestamps, TRUTH)
    assert video.description == f"video of animal behavior from epoch. {note}"


def _camera_restart_after_rec_stops():
    """A .rec of 60 s, and a camera with 1470 frames in it that restarts 10 s
    after it for 300 more. Returns the RecClock and the frames' true times,
    PosTimestamps and frame counts."""
    packet_ticks = np.arange(0, 60 * FS, PACKET_TICKS)
    sample_count = (packet_ticks + 1000).astype(np.uint32)
    rec_clock = _fake_rec_clock({"a.rec": (sample_count, T0 + packet_ticks / FS)})
    frame_s = FRAME_TICKS / FS
    truth = T0 + np.concatenate(
        (1 + np.arange(1470) * frame_s, 70 + np.arange(300) * frame_s)
    )
    arrival_ticks = np.ceil((truth - T0 + CAMERA_LAG_S) * FS / PACKET_TICKS)
    pos = np.minimum(arrival_ticks * PACKET_TICKS, packet_ticks[-1]) + 1000
    frame_count = np.concatenate((np.arange(1, 1471), np.arange(1, 301)))
    return rec_clock, truth, pos.astype(np.uint32), frame_count


def test_ptp_camera_restart_after_rec_stops(caplog):
    """A PTP camera that restarts (frame counter from 1, clock 20 s on) after
    the .rec stopped: its later frames all repeat the last packet's
    PosTimestamp, so they have no arrival time, and the clock steps at the
    restart, so they cannot join the checked frames. They keep their camera
    clock times unchecked, as one 'outside_rec' / 'ptp_unchecked' row, with
    one warning; the frames before are checked and on PTP time."""
    rec_clock, truth, pos, frame_count = _camera_restart_after_rec_stops()
    n_first = 1470
    frame_s = FRAME_TICKS / FS
    with caplog.at_level(logging.WARNING, logger="convert"):
        summary, timing = _check_camera(
            _camera_frames(truth, pos, frame_count),
            rec_clock,
            slice(0, len(rec_clock.sample_count)),
        )
    assert summary.is_comparable[:n_first].all()
    assert not summary.is_comparable[n_first:].any()
    np.testing.assert_allclose(summary.offset_s[:n_first], -CAMERA_LAG_S, atol=0.001)
    assert np.isnan(summary.offset_s[n_first:]).all()
    assert timing.action == "none"
    np.testing.assert_array_equal(timing.frame_timestamps, _hw_read_back(truth))
    runs = timing.fallback_runs
    assert list(zip(runs.start_frame, runs.stop_frame)) == [(n_first, len(truth) - 1)]
    assert list(zip(runs.reason, runs.method)) == [("outside_rec", "ptp_unchecked")]
    assert runs.start_time.iloc[0] == pytest.approx(truth[n_first], abs=1e-6)
    assert runs.stop_time.iloc[0] == pytest.approx(truth[-1] + frame_s, abs=1e-6)
    warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "300 frames keep their camera clock times unchecked" in warnings[0]


def test_ptp_camera_restart_after_rec_stops_clock_behind_raises():
    """As above, but the restarted camera's clock comes back 120 s behind: its
    unchecked frames would go backwards from the checked ones. This raises,
    naming the frames, instead of writing times that go backwards."""
    rec_clock, truth, pos, frame_count = _camera_restart_after_rec_stops()
    hw_s = truth.copy()
    hw_s[1470:] -= 120
    with pytest.raises(
        ValueError,
        match=r"a.cameraHWSync: the camera clock goes backwards where it cannot "
        r"be checked .* at 1 frame\(s\), first from frame 1469 to 1470 ",
    ):
        _check_camera(
            _camera_frames(hw_s, pos, frame_count),
            rec_clock,
            slice(0, len(rec_clock.sample_count)),
        )


def test_ptp_no_arrival_times_before_pause(ptp_session, tmp_path):
    """The frames before the timing pause all have the same old PosTimestamp, so
    their arrival times do not show the pause: it is found on the camera clock."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)

    def stale_before_pause(hw_ns, pos):
        pos[:FIRST] = 1000

    session_df = _perturbed_session(session_df, tmp_path, stale_before_pause)
    camera_timing = _add_position(nwbfile, metadata, session_df, rec_clock)
    assert camera_timing[_camera_file(session_df)].first_frame_after_pause == FIRST
    frame_ind, timestamps = _frame_times(nwbfile)
    # (the restarted frame count drops FIRST with the repeated PosTimestamps)
    assert frame_ind[0] == FIRST + 1
    assert np.array_equal(timestamps, TRUTH[frame_ind])


def test_ptp_no_timing_pause_raises(ptp_session, tmp_path):
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)

    def remove_pause(hw_ns, pos):
        # arrival times continue at the frame rate across the pause; the camera
        # clock moves with them, so it stays on PTP time
        shift = pos[FIRST] - pos[FIRST - 1] - (pos[FIRST - 1] - pos[FIRST - 2])
        pos[FIRST:] -= shift
        hw_ns[FIRST:] -= np.uint64(int(shift) * 10**9 // 30_000)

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
    # both cameras, with no frame on PTP time to measure their latency
    assert list(table.to_dataframe().method) == ["untimed"] * 2
    assert "[-0.03, 0.1] s" in table.description
    for epoch in (1, 2):
        _assert_camera_not_written(nwbfile, epoch)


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


def _check_camera(camera_data, rec_clock, epoch_slice):
    """PTPOffsetSummary (compute_ptp_offsets) and CameraTiming
    (_get_camera_timing) of camera file data, named a.cameraHWSync."""
    summary = compute_ptp_offsets(
        camera_data["HWTimestamp"][:, 0].astype(np.float64) / 1e9,
        camera_data["PosTimestamp"][:, 0],
        camera_data["HWframeCount"][:, 0],
        camera_filepath="a.cameraHWSync",
        rec_clock=rec_clock,
        epoch_slice=epoch_slice,
        offset_window=WINDOW,
    )
    timing = _get_camera_timing(
        "a.cameraHWSync",
        rec_clock=rec_clock,
        epoch_slice=epoch_slice,
        offset_window=WINDOW,
        camera_data=camera_data,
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
    """A camera on PTP time for 50 s, then on its power-on clock, with no
    frames for 300 s in the middle of that (like DSA02 0123 and SC60 0316: a
    few fallback frames on each side of a gap of about 5 min). The gap is not
    fallback time: the frames on each side get separate rows, the fallback
    seconds are those of the frames, and the fallback frames are within 1 ms
    of their true time."""
    ticks = np.arange(600 * FS)
    sample_count = (ticks + 1000).astype(np.uint32)
    sys_clock = T0 + ticks / FS
    rec_clock = _fake_rec_clock({"a.rec": (sample_count, sys_clock)})
    frame_ind = np.concatenate(
        (np.arange(1100, 100 * FS, 1000), np.arange(400 * FS, 500 * FS, 1000))
    )
    truth = sys_clock[frame_ind] - CAMERA_LAG_S  # exposed before arrival
    is_1970 = frame_ind >= 50 * FS
    hw_s = np.where(is_1970, truth - T0 + 3600.0, truth)  # power-on clock
    frame_count = 1 + np.round((truth - truth[0]) * FS / 1000).astype(int)
    timing = _get_camera_timing(
        "a.cameraHWSync",
        rec_clock=rec_clock,
        epoch_slice=slice(0, len(ticks)),
        offset_window=WINDOW,
        camera_data=_camera_frames(hw_s, sample_count[frame_ind], frame_count),
    )
    assert timing.action == "partial_fallback"
    times = timing.frame_timestamps
    assert np.max(np.abs(times - truth)[is_1970]) < 0.001
    frame_interval = 1000 / FS
    n_ptp = int(np.sum(~is_1970))
    n_before = int(np.sum(frame_ind < 100 * FS))
    expected = is_1970.sum() * frame_interval
    assert timing.fallback_seconds == pytest.approx(expected, abs=2 * frame_interval)
    runs = timing.fallback_runs
    assert list(runs.start_frame) == [n_ptp, n_before]
    assert list(runs.stop_frame) == [n_before - 1, len(frame_ind) - 1]
    assert runs.stop_time.iloc[0] == pytest.approx(
        times[n_before - 1] + frame_interval, abs=1e-3
    )


def _split_epoch_rec_clock(n_files=2):
    """RecClock of an epoch split across .rec files a.rec, b.rec, ...: 100 s
    each, 200 s apart, each restarting the Trodes counter at 1,000."""
    return _fake_rec_clock(
        {
            f"{name}.rec": (
                np.arange(100 * FS, dtype=np.uint32) + 1_000,
                T0 + 200 * i + np.arange(100 * FS) / FS,
            )
            for i, name in enumerate("abc"[:n_files])
        }
    )


def test_ptp_split_epoch_counter_restart_camera_in_second_file(caplog):
    """An epoch in two .rec files whose counter restarts in the second, with a
    camera named after the second: its frames are matched to that file's
    packets, so the check runs and finds the camera on PTP time (-50 ms)."""
    rec_clock = _split_epoch_rec_clock()
    frame_ticks = np.arange(1000, 100 * FS, 1000)
    hw_s = T0 + 200 + frame_ticks / FS - 0.05
    camera_data = _camera_frames(hw_s, frame_ticks + 1_000)
    epoch_slice = rec_clock.epoch_slice(["a.rec", "b.rec"])
    summary = compute_ptp_offsets(
        hw_s,
        camera_data["PosTimestamp"][:, 0],
        camera_data["HWframeCount"][:, 0],
        camera_filepath="b.1.videoTimeStamps.cameraHWSync",
        rec_clock=rec_clock,
        epoch_slice=epoch_slice,
        offset_window=WINDOW,
    )
    np.testing.assert_allclose(summary.rec_time, hw_s + 0.05, atol=1e-6)
    np.testing.assert_allclose(summary.offset_s, -0.05, atol=1e-3)
    with caplog.at_level(logging.WARNING, logger="convert"):
        timing = _get_camera_timing(
            "b.1.videoTimeStamps.cameraHWSync",
            rec_clock=rec_clock,
            epoch_slice=epoch_slice,
            offset_window=WINDOW,
            camera_data=camera_data,
        )
    assert timing.action == "none"
    assert timing.fallback_runs.empty
    np.testing.assert_array_equal(timing.frame_timestamps, _hw_read_back(hw_s))
    assert caplog.messages == []


def test_ptp_split_epoch_counter_restart_camera_across_files():
    """A camera across both .rec files of a split epoch whose counter
    restarts: PosTimestamp freezes while the .rec is stopped and drops when it
    restarts, so the frames after the drop are matched to the second file's
    packets. The camera clock is on PTP time (-50 ms) in the first file and in
    1970 from 50 s into the second, and those 1970 frames are timed from the
    .rec clock plus the latency, within 1 ms of the PTP time."""
    rec_clock = _split_epoch_rec_clock()
    # frames every 1,000 ticks over 300 s of host time; the .rec is stopped
    # from 100 s to 200 s
    host_ticks = np.arange(1000, 300 * FS - 1000, 1000)
    in_a = host_ticks < 100 * FS
    in_b = host_ticks >= 200 * FS
    pos = np.where(
        in_a, host_ticks + 1_000, np.where(in_b, host_ticks - 200 * FS + 1_000, 0)
    )
    pos[~in_a & ~in_b] = pos[in_a][-1]  # frozen at the last packet of a.rec
    ptp_s = T0 + host_ticks / FS - 0.05
    hw_s = ptp_s.copy()
    is_1970 = host_ticks >= 250 * FS
    hw_s[is_1970] -= T0 - 3600  # 1970 from 50 s into b.rec
    timing = _get_camera_timing(
        "c.1.videoTimeStamps.cameraHWSync",
        rec_clock=rec_clock,
        epoch_slice=rec_clock.epoch_slice(["a.rec", "b.rec"]),
        offset_window=WINDOW,
        camera_data=_camera_frames(hw_s, pos),
    )
    assert timing.action == "partial_fallback"
    np.testing.assert_allclose(timing.fallback_runs.latency, -0.05, atol=1e-3)
    runs = timing.fallback_runs
    assert list(zip(runs.reason, runs.method)) == [
        ("clock_1970", "rec_time_plus_latency")
    ]
    np.testing.assert_allclose(timing.frame_timestamps, ptp_s, atol=1e-3)
    np.testing.assert_array_equal(
        timing.frame_timestamps[~is_1970],
        _hw_read_back(hw_s[~is_1970]),
    )


def test_ptp_split_epoch_counter_restart_ambiguous_raises():
    """An epoch in three .rec files whose counter restarts in each, and a
    camera whose PosTimestamp drops once, named after none of them: which two
    files its frames came from is ambiguous, so the conversion raises."""
    rec_clock = _split_epoch_rec_clock(n_files=3)
    ticks = np.arange(1000, 100 * FS, 1000)
    pos = np.concatenate((ticks, ticks)) + 1_000
    hw_s = T0 + np.concatenate((ticks, 200 * FS + ticks)) / FS - 0.05
    with pytest.raises(
        ValueError,
        match=r"z\.1\.videoTimeStamps\.cameraHWSync: the \.rec counter restarts 2 "
        r"time\(s\).*PosTimestamp drops 1 time\(s\).*Name the camera file after",
    ):
        _get_camera_timing(
            "z.1.videoTimeStamps.cameraHWSync",
            rec_clock=rec_clock,
            epoch_slice=rec_clock.epoch_slice(["a.rec", "b.rec", "c.rec"]),
            offset_window=WINDOW,
            camera_data=_camera_frames(hw_s, pos),
        )


@pytest.mark.parametrize(
    "camera_name",
    ["a.1.videoTimeStamps.cameraHWSync", "z.1.videoTimeStamps.cameraHWSync"],
)
def test_ptp_split_epoch_counter_wrap_at_file_boundary(camera_name):
    """An epoch in two .rec files whose counter wraps exactly at the boundary
    (a.rec ends at 2**32 - 1, b.rec goes on from 0): one run, not a restart,
    so a camera across both files is checked and found on PTP time, whatever
    it is named after."""
    n = 100 * FS
    start = 2**32 - n
    rec_clock = _fake_rec_clock(
        {
            "a.rec": (
                (np.arange(n, dtype=np.int64) + start).astype(np.uint32),
                T0 + np.arange(n) / FS,
            ),
            "b.rec": (np.arange(n, dtype=np.uint32), T0 + 100 + np.arange(n) / FS),
        }
    )
    epoch_slice = rec_clock.epoch_slice(["a.rec", "b.rec"])
    assert [files for _, files in rec_clock.counter_runs(epoch_slice)] == [
        ["a.rec", "b.rec"]
    ]
    host_ticks = np.arange(1000, 2 * n - 1000, 1000)
    hw_s = T0 + host_ticks / FS - 0.05
    timing = _get_camera_timing(
        camera_name,
        rec_clock=rec_clock,
        epoch_slice=epoch_slice,
        offset_window=WINDOW,
        camera_data=_camera_frames(
            hw_s, ((host_ticks + start) % 2**32).astype(np.uint32)
        ),
    )
    assert timing.action == "none"
    assert timing.fallback_runs.empty
    np.testing.assert_array_equal(timing.frame_timestamps, _hw_read_back(hw_s))


def test_ptp_counter_restart_within_rec_file(caplog):
    """A .rec file whose counter restarts within it: no frame can be matched
    to a packet, so the camera clock is kept (as on main), listed as
    unchecked, with one warning."""
    count = np.tile(np.arange(100 * FS, dtype=np.uint32), 2)
    rec_clock = _fake_rec_clock(
        {"a.rec": (count + 1_000, T0 + np.arange(200 * FS) / FS)}
    )
    hw_s = T0 + 100 + np.arange(1000, 100 * FS, 1000) / FS - 0.05
    pos = np.arange(1000, 100 * FS, 1000) + 1_000
    with caplog.at_level(logging.WARNING, logger="convert"):
        timing = _get_camera_timing(
            "a.1.videoTimeStamps.cameraHWSync",
            rec_clock=rec_clock,
            epoch_slice=rec_clock.epoch_slice(["a.rec"]),
            offset_window=WINDOW,
            camera_data=_camera_frames(hw_s, pos),
        )
    assert timing.action == "not_checked"
    # no timing pause on this camera clock
    assert timing.first_frame_after_pause is None
    np.testing.assert_array_equal(timing.frame_timestamps, _hw_read_back(hw_s))
    runs = timing.fallback_runs
    assert list(zip(runs.reason, runs.method)) == [("counter_restart", "ptp_unchecked")]
    assert caplog.messages == [
        f"a.1.videoTimeStamps.cameraHWSync: {len(hw_s)} frames keep their camera "
        "clock times unchecked: they have no .rec arrival time to check them "
        "against (the .rec counter restarts within a .rec file). See "
        "intervals/camera_timing_fallback."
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
):
    """A camera, every frame exposed at its true time `truth` (default: 30 Hz
    from 1 s after the first packet) and arriving `lag_s` (per frame) later;
    its PosTimestamp is the Trodes counter at the
    next 1 ms .rec packet. Its camera clock is the true time plus
    `camera_offset_s` (per frame). `frozen` frames share the previous frame's
    packet. `packet_clock(packet_time)` gives the .rec packets kept and their
    SysClock from their true time (default: every packet, SysClock = true
    time); `counter(time)` the Trodes counter, in ticks from the first packet
    (default: the true time at 30 kHz). Returns the PTPOffsetSummary, the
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
    )
    return summary, timing, truth, hw_s, pos


def _clock_in_1970(n_frames, bad):
    """Camera clock minus true time (seconds): 0, but for the `bad` frames, whose
    clock counts from 1970."""
    offset = np.zeros(n_frames)
    offset[bad] = 3600.0 - T0
    return offset


def test_ptp_fallback_late_frame_then_frozen_frame():
    """A frame that arrives 73.8 ms late, then a frame in the same packet (two
    frames in one packet), inside a 1970 stretch (real case: frame 4333 of
    20251115_SC131_08_r4.1): timed by their own arrival, the second would come
    after the next one; the fitted line keeps every frame in order and near its
    true time."""
    late = 1500
    lag = np.full(3000, CAMERA_LAG_S)
    lag[late] += 0.0738
    _, timing, truth, _, _ = _synthetic_session(
        lag,
        camera_offset_s=_clock_in_1970(3000, slice(600, None)),
        frozen=[late + 1],
    )
    assert np.all(np.diff(timing.frame_timestamps) > 0)
    np.testing.assert_allclose(timing.frame_timestamps, truth, rtol=0, atol=0.001)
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
    the fitted times are within 1 ms of the truth. A camera never on PTP time
    gets no times."""
    lag, _ = _one_sided_lag(np.random.default_rng(263), 3000, 0.3, 0.060)
    _, timing, truth, _, _ = _synthetic_session(
        lag, camera_offset_s=_clock_in_1970(3000, slice(600, None))
    )
    assert timing.action == "partial_fallback"
    np.testing.assert_allclose(timing.frame_timestamps, truth, rtol=0, atol=0.001)

    # with no frame on PTP time there is no latency: no times
    _, timing, _, _, _ = _synthetic_session(
        lag, camera_offset_s=_clock_in_1970(3000, slice(None))
    )
    assert timing.action == "untimed"
    assert np.isnan(timing.frame_timestamps).all()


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
        # real case: 20260914_James epoch 6, a 40 s .rec gap with one frame
        # 8.47 s off on the per-frame check
        pytest.param(
            _no_packets_for_40_s, _counter_held_for_10_s, 40, id="counter_held"
        ),
    ],
)
def test_ptp_pos_timestamp_in_rec_pause_not_compared(packet_clock, counter, pause_s):
    """The .rec file has no packets for 40-50 s (a stall; a Trodes Pause
    would stop the camera file too) while the camera runs on. A frame whose
    PosTimestamp falls in the gap has its arrival time interpolated across
    the gap, which is not a measurement: here either the packets of the
    first 0.3 s after the gap reach the computer in one late block
    (interpolated arrivals up to 0.3 s late), or the Trodes counter stops
    for part of the gap (interpolated arrivals up to 10 s early; frames
    during the stop repeat one PosTimestamp). These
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
    """A 40 s .rec gap during which the Trodes counter stops for 10 s and
    then wraps (real case: 20231008_SC1002_12_h1, whose counter drops from
    4,002,114,765 to 766,450 across a gap; one frame per camera 0.38-0.46 s
    off on the per-frame check). Frames whose PosTimestamp is after the last
    packet before the wrap, or before the first packet after it, lie between
    those two packets, 40 s apart: they are in the gap and not compared,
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
# a wall clock seconds off the system clock.
NO_DIO_STEM = "20250920_synth_01_s1"


def _write_position_tracking(path, pos_timestamps):
    """A .videoPositionTracking file with a row per `pos_timestamps`."""
    data = np.zeros(
        len(pos_timestamps),
        dtype=[("time", "<u4")]
        + [(name, "<u2") for name in ("xloc", "yloc", "xloc2", "yloc2")],
    )
    data["time"] = pos_timestamps
    data["xloc"] = np.arange(len(data)) % 500
    _write_camera_hw_sync(
        data_path / "20230622_sample_01_a1.1.videoPositionTracking", path, data
    )


def _no_camera_dio_session(tmp_path, *, with_rec=True):
    """A non-PTP session with no camera DIO channel, in tmp_path.

    One epoch and one 30 Hz camera, 14 s behind the true time, with position
    tracking and a video. Its .rec file (listed only if `with_rec`) has 1 ms
    packets whose NWB time (the converter's timestamps) is 0.5 s after their
    raw SysClock.

    Returns the NWB file (the epoch, the camera device and an empty
    behavioral_events, as add_dios leaves it), metadata, session_df, the
    session's rec_clock as {"rec_clock": rec_clock} (see
    `_add_non_ptp_position`), and the NWB time of each packet.
    """
    n_frames = 300
    truth = T0 + 1 + np.arange(n_frames) * FRAME_TICKS / FS
    hw_s = truth - 14.0
    packet_ticks = np.arange(0, round((truth[-1] + 1 - T0) * FS), PACKET_TICKS)
    sys_clock = T0 + packet_ticks / FS
    nwb_time = sys_clock + 0.5
    sample_count = (packet_ticks + 1000).astype(np.uint32)
    rec_path = str(tmp_path / f"{NO_DIO_STEM}.rec")
    rec_clock = _fake_rec_clock(
        {rec_path: (sample_count, sys_clock)}, regression=nwb_time
    )
    pos = (np.ceil((truth - T0) * FS / PACKET_TICKS) * PACKET_TICKS + 1000).astype(
        np.uint32
    )

    camera_path = tmp_path / f"{NO_DIO_STEM}.1{HW_SYNC_SUFFIX}"
    _write_camera_hw_sync(
        data_path / SAMPLE_HW_SYNC[1], camera_path, _camera_frames(hw_s, pos)
    )
    tracking_path = tmp_path / f"{NO_DIO_STEM}.1.videoPositionTracking"
    _write_position_tracking(tracking_path, pos)
    video_path = tmp_path / f"{NO_DIO_STEM}.1.h264"
    video_path.touch()
    files = {
        ".rec": rec_path,
        ".cameraHWSync": str(camera_path),
        ".videoPositionTracking": str(tracking_path),
        ".h264": str(video_path),
    }
    if not with_rec:
        del files[".rec"]
    session_df = pd.DataFrame(
        {
            "epoch": 1,
            "file_extension": list(files),
            "full_path": list(files.values()),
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
    kwargs = {"rec_clock": rec_clock}
    return nwbfile, metadata, session_df, kwargs, nwb_time


@pytest.mark.parametrize("with_rec", [True, False], ids=["rec", "no_rec"])
def test_non_ptp_no_camera_dio_untimed(tmp_path, caplog, with_rec):
    """Without PTP or a camera DIO channel, a camera's frames cannot be timed
    to within 1 ms (by arrival they would be 40-100 ms late), so they get no
    times: no position, and the video file is copied but not added. The camera
    file is one 'untimed' row with reason 'no_camera_dio', spanning the NWB
    time of the epoch's first and last .rec packet (not their raw SysClock),
    or NaN if the epoch has no .rec file, with one warning."""
    nwbfile, metadata, session_df, kwargs, nwb_time = _no_camera_dio_session(
        tmp_path, with_rec=with_rec
    )
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    with caplog.at_level(logging.WARNING, logger="convert"):
        camera_timing = _add_non_ptp_position(nwbfile, metadata, session_df, kwargs)
        add_associated_video_files(
            nwbfile, metadata, session_df, str(video_dir), camera_timing=camera_timing
        )
    assert "position" not in nwbfile.processing["behavior"].data_interfaces
    _assert_camera_not_written(nwbfile, 1)
    assert "video_files" not in nwbfile.processing
    assert [path.name for path in video_dir.iterdir()] == [f"{NO_DIO_STEM}.1.h264"]

    camera_name = f"{NO_DIO_STEM}.1{HW_SYNC_SUFFIX}"
    timing = camera_timing[str(tmp_path / camera_name)]
    assert timing.action == "untimed"
    assert np.isnan(timing.frame_timestamps).all()
    add_camera_timing_fallback_intervals(nwbfile, camera_timing, WINDOW)
    intervals = nwbfile.intervals[FALLBACK_TABLE].to_dataframe()
    assert list(intervals.camera_file) == [camera_name]
    assert list(intervals.reason) == ["no_camera_dio"]
    assert list(intervals.method) == ["untimed"]
    assert intervals.latency.isna().all()
    if with_rec:
        assert intervals.start_time.iloc[0] == nwb_time[0]
        assert intervals.stop_time.iloc[0] == nwb_time[-1]
    else:
        assert intervals[["start_time", "stop_time"]].isna().all().all()
    assert caplog.messages == [
        f"{camera_name}: no PTP, and no camera DIO channel ('camera ticks' in the "
        "metadata's behavioral_events) to align the camera with, so its frames "
        "cannot be timed to within 1 ms (by arrival at the recording computer "
        "they would be 40-100 ms late): its position is not written, and its "
        "video file is copied but not added to the NWB file. See "
        "intervals/camera_timing_fallback."
    ]


@pytest.mark.parametrize("has_tracking", [True, False])
def test_non_ptp_no_camera_dio_empty_camera_file(tmp_path, caplog, has_tracking):
    """A camera file without frames is untimed like the session's others: no
    position, no video series, one row and one warning."""
    nwbfile, metadata, session_df, kwargs, nwb_time = _no_camera_dio_session(tmp_path)
    camera_path = tmp_path / f"{NO_DIO_STEM}.1{HW_SYNC_SUFFIX}"
    _write_camera_hw_sync(
        data_path / SAMPLE_HW_SYNC[1],
        camera_path,
        _camera_frames(np.zeros(0), np.zeros(0, dtype=np.uint32)),
    )
    if not has_tracking:
        session_df = session_df[session_df.file_extension != ".videoPositionTracking"]
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    with caplog.at_level(logging.WARNING, logger="convert"):
        camera_timing = _add_non_ptp_position(nwbfile, metadata, session_df, kwargs)
        add_associated_video_files(
            nwbfile, metadata, session_df, str(video_dir), camera_timing=camera_timing
        )
    assert "position" not in nwbfile.processing["behavior"].data_interfaces
    assert "video_files" not in nwbfile.processing
    assert [path.name for path in video_dir.iterdir()] == [f"{NO_DIO_STEM}.1.h264"]
    add_camera_timing_fallback_intervals(nwbfile, camera_timing, WINDOW)
    intervals = nwbfile.intervals[FALLBACK_TABLE].to_dataframe()
    assert list(intervals.reason) == ["no_camera_dio"]
    assert list(intervals.start_time) == [nwb_time[0]]
    assert list(intervals.stop_time) == [nwb_time[-1]]
    assert sum("no camera DIO channel" in line for line in caplog.messages) == 1


def test_non_ptp_camera_dio_without_enough_ticks_raises(tmp_path):
    """A camera DIO channel with too few ticks in every epoch is not a session
    without camera DIO: the metadata may name the wrong channel, so it raises."""
    nwbfile, metadata, session_df, kwargs, _ = _no_camera_dio_session(tmp_path)
    nwbfile.processing["behavior"]["behavioral_events"].add_timeseries(
        TimeSeries(
            name="camera ticks",
            data=np.ones(5),
            unit="N/A",
            timestamps=T0 + 2 + np.arange(5.0),
        )
    )
    with pytest.raises(ValueError, match="in any epoch.*remove 'camera ticks'"):
        _add_non_ptp_position(nwbfile, metadata, session_df, kwargs)
    # without camera files there is nothing to time, so nothing to stop for
    metadata["associated_video_files"] = []
    session_df = session_df[session_df.file_extension == ".rec"]
    assert _non_ptp_camera_timing(nwbfile, metadata, session_df, kwargs) == {}


# A non-PTP session with a camera DIO channel: each exposure sends a pulse on
# the channel, recorded on the .rec clock while the .rec file has packets.
DIO_STEM = "20250921_synth_01_s1"
N_PRE_PAUSE = 20  # frames before the acquisition timing pause
DIO_FRAME_PERIOD = 1 / 29.97
TIMING_PAUSE_GAP_S = 0.55  # pulse gap at the acquisition timing pause


def _camera_ticks(name, rising):
    """A camera DIO channel whose pulses rise at `rising` (seconds) and fall
    1 ms later."""
    return TimeSeries(
        name=name,
        data=np.tile([1, 0], len(rising)),
        unit="N/A",
        timestamps=np.column_stack((rising, rising + 0.001)).ravel(),
    )


def _camera_dio_session(
    tmp_path,
    minutes=10.0,
    *,
    frame_rate=1 / DIO_FRAME_PERIOD,
    restarts=(),
    restart_gap_s=0.6,
    rec_pauses=(),
    time_base_steps=None,
    split_rec_after_pause=None,
    counter_restarts_at_split=False,
    drop_fraction=0.0,
    drop_window=None,
    clock_curvature=0.0,
    clock_steps=(),
    hw_resolution_s=None,
    late_fraction=0.1,
    spurious_edges=(),
    missing_pulses=(),
    n_pre_pause=N_PRE_PAUSE,
):
    """A non-PTP session whose camera DIO channel records the camera's pulses.

    A `frame_rate` camera exposes `n_pre_pause` frames, stops for
    TIMING_PAUSE_GAP_S (the acquisition timing pause; its frame counter
    restarts at 1), then runs for `minutes`. At each of `restarts` (seconds
    after the pause) it restarts acquisition: it stops for `restart_gap_s`
    and its counter restarts at 1. Each exposure sends a pulse, rising on the
    DIO channel at the Trodes counter (30 kHz) of its true time, unless the
    .rec file has no packets then: `rec_pauses` are (start, stop) seconds
    after the pause, or the DIO channel records no pulse then while the .rec
    file records on: `missing_pulses`, likewise. With `n_pre_pause` 0 the
    camera starts at the end of the pause (its counter starts at 1 and never
    restarts). The Trodes counter, and so the NWB time base, steps
    `time_base_steps[i]` seconds forward at the start of pause i. If
    `split_rec_after_pause` is i, the packets after pause i are in a second
    .rec file of the epoch, whose Trodes counter starts over if
    `counter_restarts_at_split` (its NWB time runs on). `spurious_edges` are
    extra rising edges, seconds after the pause, from no exposure.

    The camera clock is 14 s behind the true time and drifts 10 ms/min, plus
    `clock_curvature` (s^-1) times the time since the first frame times the
    time to the last; it jumps by `step` from `time` seconds after the pause
    for each (time, step) of `clock_steps`, and is rounded to
    `hw_resolution_s` if given. `drop_fraction` of the frames after the
    pause, at random, and then the first two of each run, and every frame in
    `drop_window` ((start, stop) seconds after the pause), are dropped on the
    way to the computer: they have a pulse but no row in the .cameraHWSync
    file. Frames arrive CAMERA_LAG_S after exposure plus 0-2 ms,
    `late_fraction` of them up to 30 ms later; a frame's PosTimestamp is the
    Trodes counter at the next 1 ms packet.

    Returns the NWB file (an epoch, the camera device and the DIO channel),
    metadata, session_df, keyword arguments for add_position and
    add_associated_video_files, and per .cameraHWSync row: the NWB time of
    its pulse (NaN if the .rec file has none), its true exposure time on the
    NWB time base (the counter at its true time), and its camera clock.
    """
    rng = np.random.default_rng(261)
    period = 1 / frame_rate
    n_post = int(minutes * 60 / period)
    pause_end = T0 + 1 + (N_PRE_PAUSE - 1) * period + TIMING_PAUSE_GAP_S
    post = pause_end + np.arange(n_post) * period
    count = np.arange(1, n_post + 1)
    for restart in restarts:
        first = int(np.searchsorted(post, pause_end + restart))
        post[first:] += restart_gap_s - period
        count[first:] = np.arange(1, n_post - first + 1)
    truth = np.concatenate((T0 + 1 + np.arange(n_pre_pause) * period, post))
    frame_count = np.concatenate((np.arange(1, n_pre_pause + 1), count))
    pauses = [(pause_end + start, pause_end + stop) for start, stop in rec_pauses]
    steps = time_base_steps or [0.0] * len(pauses)
    split = None if split_rec_after_pause is None else pauses[split_rec_after_pause][1]

    def counter(time):
        step = sum(s * (time >= start) for (start, _), s in zip(pauses, steps))
        return np.round((time - T0 + step) * FS)

    def trodes_timestamp(time):
        ticks = counter(time)
        if split is not None and counter_restarts_at_split:
            ticks = np.where(time >= split, ticks - counter(split), ticks)
        return (ticks + 1000).astype(np.uint32)

    def has_packets(time):
        is_kept = np.ones(np.shape(time), dtype=bool)
        for start, stop in pauses:
            is_kept &= (time < start) | (time >= stop)
        return is_kept

    exposure = T0 + counter(truth) / FS  # the true time on the NWB time base
    has_pulse = has_packets(truth)
    for start, stop in missing_pulses:
        has_pulse &= (truth < pause_end + start) | (truth >= pause_end + stop)
    pulse = np.where(has_pulse, exposure, np.nan)
    hw_s = (
        truth
        - 14.0
        + 0.010 * (truth - truth[0]) / 60
        + clock_curvature * (truth - truth[0]) * (truth - truth[-1])
    )
    for time, step in clock_steps:
        hw_s += step * (truth >= pause_end + time)
    if hw_resolution_s is not None:
        hw_s = np.round(hw_s / hw_resolution_s) * hw_resolution_s
    lag = CAMERA_LAG_S + rng.uniform(0, 0.002, len(truth))
    is_late = rng.random(len(truth)) < late_fraction
    lag[is_late] += rng.uniform(0, 0.030, is_late.sum())
    arrival = np.maximum.accumulate(truth + lag)
    arrival_ticks = np.ceil((arrival - T0) * FS / PACKET_TICKS) * PACKET_TICKS
    pos = trodes_timestamp(T0 + arrival_ticks / FS)

    packet_ticks = np.arange(0, round((arrival[-1] + 1 - T0) * FS), PACKET_TICKS)
    packet_time = T0 + packet_ticks[has_packets(T0 + packet_ticks / FS)] / FS
    nwb_time = T0 + counter(packet_time) / FS
    sample_count = trodes_timestamp(packet_time)
    in_file = [np.ones(len(packet_time), dtype=bool)]
    if split is not None:
        in_file = [packet_time < split, packet_time >= split]
    rec_paths = [
        str(tmp_path / f"{DIO_STEM}{suffix}.rec")
        for suffix in ("", "_b")[: len(in_file)]
    ]
    rec_clock = _fake_rec_clock(
        {
            path: (sample_count[is_in], packet_time[is_in])
            for path, is_in in zip(rec_paths, in_file)
        },
        regression=nwb_time,
    )

    keep = np.ones(len(truth), dtype=bool)
    keep[n_pre_pause:] = rng.random(n_post) >= drop_fraction
    if drop_fraction:
        run_start = n_pre_pause + np.flatnonzero(count == 1)
        keep[np.concatenate((run_start, run_start + 1))] = False
    if drop_window is not None:
        keep &= (truth < pause_end + drop_window[0]) | (
            truth >= pause_end + drop_window[1]
        )
    camera_path = tmp_path / f"{DIO_STEM}.1{HW_SYNC_SUFFIX}"
    _write_camera_hw_sync(
        data_path / SAMPLE_HW_SYNC[1],
        camera_path,
        _camera_frames(hw_s[keep], pos[keep], frame_count[keep]),
    )
    tracking_path = tmp_path / f"{DIO_STEM}.1.videoPositionTracking"
    _write_position_tracking(tracking_path, pos[keep])
    video_path = tmp_path / f"{DIO_STEM}.1.h264"
    video_path.touch()
    session_df = pd.DataFrame(
        {
            "epoch": 1,
            "file_extension": [".rec"] * len(rec_paths)
            + [".cameraHWSync", ".videoPositionTracking", ".h264"],
            "full_path": rec_paths
            + [str(camera_path), str(tracking_path), str(video_path)],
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
    events = BehavioralEvents(name="behavioral_events")
    rising = np.sort(
        np.concatenate(
            (
                pulse[~np.isnan(pulse)],
                T0 + counter(pause_end + np.asarray(spurious_edges, dtype=float)) / FS,
            )
        )
    )
    events.add_timeseries(_camera_ticks("camera ticks", rising))
    nwbfile.processing["behavior"].add(events)
    kwargs = {"rec_clock": rec_clock}
    return (
        nwbfile,
        metadata,
        session_df,
        kwargs,
        pulse[keep],
        exposure[keep],
        hw_s[keep],
    )


def _time_camera_dio_session(tmp_path, session):
    """Add a `_camera_dio_session`'s position and video. Returns the camera
    timing, the video frame times, and the position frame indices and
    times; checks that position and video share the times."""
    nwbfile, metadata, session_df, kwargs, *_ = session
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    camera_timing = _add_non_ptp_position(nwbfile, metadata, session_df, kwargs)
    add_associated_video_files(
        nwbfile, metadata, session_df, str(video_dir), camera_timing=camera_timing
    )
    video = nwbfile.processing["video_files"]["video"][f"{DIO_STEM}.1.h264"]
    times = np.asarray(video.timestamps)
    frame_ind, position_times = _frame_times(nwbfile)
    np.testing.assert_array_equal(position_times, times[frame_ind])
    return camera_timing, times, frame_ind


def _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind):
    """Every frame after the timing pause with a pulse gets its pulse's time
    exactly; the others are within 0.2 ms of their exposure; the times
    increase; position has every frame after the pause."""
    has_pulse = ~np.isnan(pulse)
    has_pulse[:N_PRE_PAUSE] = False
    np.testing.assert_array_equal(times[has_pulse], pulse[has_pulse])
    error = times[~has_pulse] - exposure[~has_pulse]
    print(
        f"{int(has_pulse.sum())} frames at their pulse; {int((~has_pulse).sum())} "
        f"without, {error.min() * 1e3:+.3f} to {error.max() * 1e3:+.3f} ms off "
        "their exposure"
    )
    assert np.max(np.abs(error)) < 2e-4
    assert np.all(np.diff(times) > 0)
    np.testing.assert_array_equal(frame_ind, np.arange(N_PRE_PAUSE, len(times)))


def _assert_camera_is_left_out(tmp_path, caplog, session, why):
    """The session converts without the camera: no position, and the video file
    is copied but not added. The camera file is one 'untimed' row with reason
    'no_dio_match', spanning the epoch's .rec packets, and one warning names it
    and says why (a regular expression)."""
    nwbfile, metadata, session_df, kwargs, *_ = session
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    with caplog.at_level(logging.WARNING, logger="convert"):
        camera_timing = _add_non_ptp_position(nwbfile, metadata, session_df, kwargs)
        add_associated_video_files(
            nwbfile, metadata, session_df, str(video_dir), camera_timing=camera_timing
        )
    assert "position" not in nwbfile.processing["behavior"].data_interfaces
    assert "video_files" not in nwbfile.processing
    assert [path.name for path in video_dir.iterdir()] == [f"{DIO_STEM}.1.h264"]

    add_camera_timing_fallback_intervals(nwbfile, camera_timing, WINDOW)
    intervals = nwbfile.intervals[FALLBACK_TABLE].to_dataframe()
    camera_name = f"{DIO_STEM}.1{HW_SYNC_SUFFIX}"
    assert list(intervals.camera_file) == [camera_name]
    assert list(intervals.reason) == ["no_dio_match"]
    assert list(intervals.method) == ["untimed"]
    nwb_time = kwargs["rec_clock"].nwb_timestamps
    assert list(intervals.start_time) == [nwb_time[0]]
    assert list(intervals.stop_time) == [nwb_time[-1]]
    (message,) = caplog.messages
    assert message.startswith(
        f"{camera_name}: its frames cannot be matched to the camera DIO pulses "
        "(check that its own channel is named "
    )
    assert "its position is not written" in message
    assert re.search(why, message)


def test_non_ptp_camera_dio_frames_get_their_pulses(tmp_path, caplog):
    """Without PTP, with a camera DIO channel: every frame after the timing
    pause gets the time of its own pulse, not its arrival time
    (50-82 ms later); frames before the pause, without position, are within
    0.2 ms of their exposure on the camera clock line. Position and video
    share the times. No fallback rows, warning or description note."""
    session = _camera_dio_session(tmp_path)
    nwbfile, _, session_df, _, pulse, exposure, _ = session
    with caplog.at_level(logging.WARNING, logger="convert"):
        camera_timing, times, frame_ind = _time_camera_dio_session(tmp_path, session)
    _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind)
    timing = camera_timing[session_df.full_path.iloc[1]]
    assert timing.action == "camera_dio"
    assert timing.fallback_runs.empty
    assert caplog.messages == []
    add_camera_timing_fallback_intervals(nwbfile, camera_timing, WINDOW)
    assert nwbfile.intervals is None or FALLBACK_TABLE not in nwbfile.intervals
    position = nwbfile.processing["behavior"]["position"]
    assert position["led_0_series_1"].description == "xloc, yloc"


@pytest.mark.parametrize("n_changes", [0, 48])
def test_non_ptp_epoch_without_enough_ticks_leaves_out_its_camera(
    tmp_path, caplog, n_changes
):
    """An epoch with too few pulses (a camera without a DIO signal, or a
    recording stopped after 1-2 s) loses its own camera. The camera of the epoch
    with pulses is timed as without the other epoch."""
    session = _camera_dio_session(tmp_path, minutes=2)
    nwbfile, metadata, session_df, kwargs, pulse, exposure, _ = session
    # epoch 2: a copy of the camera's files, after the pulses of epoch 1
    stem = DIO_STEM.replace("01_s1", "02_s2")
    start = nwbfile.epochs["stop_time"][0] + 10
    files = session_df[session_df.file_extension != ".rec"].assign(epoch=2)
    for path in files.full_path:
        shutil.copy(path, path.replace(DIO_STEM, stem))
    files["full_path"] = files.full_path.str.replace(DIO_STEM, stem, regex=False)
    session_df = pd.concat([session_df, files], ignore_index=True)
    few = start + 1 + np.arange(n_changes // 2) / 30
    nwbfile = _with_camera_dio_channels(
        nwbfile, {"camera ticks": np.append(_own_camera_ticks(nwbfile), few)}
    )
    nwbfile.add_epoch(start_time=start, stop_time=start + 5)
    metadata["tasks"][0]["task_epochs"].append(2)
    metadata["associated_video_files"].append(
        {"name": f"{stem}.1.h264", "camera_id": 0, "task_epochs": [2]}
    )

    with caplog.at_level(logging.WARNING, logger="convert"):
        _, times, frame_ind = _time_camera_dio_session(
            tmp_path, (nwbfile, metadata, session_df, kwargs)
        )
    _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind)
    assert list(nwbfile.processing["video_files"]["video"].time_series) == [
        f"{DIO_STEM}.1.h264"
    ]
    (message,) = caplog.messages
    assert message.startswith(f"{stem}.1{HW_SYNC_SUFFIX}: its frames cannot be matched")
    assert "Epoch 2: no camera DIO channel has more than 100 ticks" in message
    assert f"'camera ticks': {n_changes}" in message


def test_non_ptp_camera_dio_restart_mid_file(tmp_path):
    """Issue #261: the camera restarts acquisition 3.5 and 7.25 min after the
    timing pause (its frame counter restarts at 1 after a 0.6 s pulse gap).
    Each run is anchored after its own gap, so every frame still gets its own
    pulse, across the restarts."""
    session = _camera_dio_session(tmp_path, restarts=(210.0, 435.0))
    _, _, _, _, pulse, exposure, _ = session
    _, times, frame_ind = _time_camera_dio_session(tmp_path, session)
    _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind)


def test_non_ptp_camera_dio_rec_pause(tmp_path, caplog):
    """The .rec file has no packets for 4.17 s while the camera exposes on:
    the frames then have no pulse. The camera clock line carries across the
    pause, so the frames after it get their own pulses (not ones counted
    from the gap, 125 frames off), and those during it get the line, within
    0.2 ms of exposure. One warning, one fallback row (no_dio_pulse,
    dio_pulse_line) and the description note."""
    session = _camera_dio_session(tmp_path, rec_pauses=[(120.0, 124.17)])
    nwbfile, _, session_df, _, pulse, exposure, _ = session
    with caplog.at_level(logging.WARNING, logger="convert"):
        camera_timing, times, frame_ind = _time_camera_dio_session(tmp_path, session)
    _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind)
    no_pulse = np.flatnonzero(np.isnan(pulse))
    timing = camera_timing[session_df.full_path.iloc[1]]
    assert list(timing.fallback_runs.start_frame) == [no_pulse[0]]
    assert list(timing.fallback_runs.stop_frame) == [no_pulse[-1]]
    intervals = _intervals(nwbfile, camera_timing)
    assert list(intervals.reason) == ["no_dio_pulse"]
    assert list(intervals.method) == ["dio_pulse_line"]
    assert intervals.start_time.iloc[0] == times[no_pulse[0]]
    camera_name = f"{DIO_STEM}.1{HW_SYNC_SUFFIX}"
    assert caplog.messages == [
        f"{camera_name}: {len(no_pulse)} frames after the acquisition timing "
        f"pause ({len(no_pulse) / len(times):.1%} of frames, "
        f"{timing.fallback_seconds:.1f} s in 1 stretch) have no usable camera "
        "DIO pulse (they were exposed while the .rec file had no packets, as "
        "in a stall, or outside the recording, or, in a short stretch beside a "
        ".rec pause, their pulses disagree with the camera clock); they are "
        "timed on the line through "
        "the pulse times of the frames around them against the camera clock. See "
        "intervals/camera_timing_fallback."
    ]
    position = nwbfile.processing["behavior"]["position"]
    assert position["led_0_series_1"].description.startswith(
        f"xloc, yloc. Timestamps for {timing.fallback_seconds:.1f} s of this "
        "camera's frames (1 stretch) "
        "come from the line through the camera DIO pulse times"
    )


def test_non_ptp_camera_dio_many_rec_pauses(tmp_path):
    """Eight .rec gaps (stalls) of 0.3-6 s, one right after the timing pause
    (before the first minute of anchored frames ends) and two 1 s apart: one
    fallback row each, every other frame at its pulse."""
    rec_pauses = [
        (20.0, 20.3),
        (70.0, 76.0),
        (130.0, 131.0),
        (132.0, 133.5),
        (200.0, 202.2),
        (300.0, 300.5),
        (420.0, 425.0),
        (550.0, 553.3),
    ]
    session = _camera_dio_session(tmp_path, rec_pauses=rec_pauses)
    _, _, session_df, _, pulse, exposure, _ = session
    camera_timing, times, frame_ind = _time_camera_dio_session(tmp_path, session)
    _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind)
    timing = camera_timing[session_df.full_path.iloc[1]]
    assert len(timing.fallback_runs) == len(rec_pauses)
    assert (timing.fallback_runs.reason == "no_dio_pulse").all()


def test_non_ptp_camera_dio_drift(tmp_path):
    """A 30 min file whose camera clock rate changes steadily, so one line
    through all its pulse times against the camera clock is up to a frame
    period off them (a quarter of a period would match frames to the
    neighbouring pulses): matching on a line through the last minute of
    matched frames still gives every frame its pulse."""
    session = _camera_dio_session(
        tmp_path, minutes=30.0, clock_curvature=4.1e-8, rec_pauses=[(900.0, 905.0)]
    )
    _, _, _, _, pulse, exposure, hw_s = session
    has_pulse = ~np.isnan(pulse)
    has_pulse[:N_PRE_PAUSE] = False
    line = np.polyval(np.polyfit(hw_s[has_pulse], pulse[has_pulse], 1), hw_s)
    off = np.max(np.abs(pulse[has_pulse] - line[has_pulse]))
    print(f"pulses up to {off * 1e3:.1f} ms off one line through them")
    assert off > DIO_FRAME_PERIOD / 2
    _, times, frame_ind = _time_camera_dio_session(tmp_path, session)
    _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind)


def test_non_ptp_camera_dio_dropped_frames(tmp_path):
    """2% of the frames after the timing pause are dropped on the way to the
    computer (their pulses are recorded, their rows are not), and so are the
    first two frames of each run, so each run is anchored on a frame count of
    3: the others still get their own pulses."""
    session = _camera_dio_session(tmp_path, restarts=(300.0,), drop_fraction=0.02)
    _, _, _, _, pulse, exposure, _ = session
    _, times, frame_ind = _time_camera_dio_session(tmp_path, session)
    _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind)


def test_non_ptp_camera_dio_no_gap_before_restart(tmp_path, caplog):
    """Like RS64 20260627 drinking: the camera restarts acquisition (its
    frame counter restarts) but its pulse train pauses only 0.1 s there,
    shorter than any gap the camera leaves when it restarts, so the run
    cannot be anchored by counting pulses from a gap. The camera clock does
    not step at a restart, so the run is anchored on the camera clock line of
    the matched frames before it, carried across the restart: every frame
    gets its own pulse, and the carry is logged."""
    session = _camera_dio_session(tmp_path, restarts=(210.0,), restart_gap_s=0.1)
    _, _, _, _, pulse, exposure, _ = session
    with caplog.at_level(logging.INFO, logger="convert"):
        _, times, frame_ind = _time_camera_dio_session(tmp_path, session)
    _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind)
    assert any(
        re.search(
            r"frames \d+ to \d+ are anchored to the camera DIO pulses on the "
            r"camera clock line of frames \d+ to \d+, carried 0\.1 s across "
            r"the camera's restart, because frame \d+ \(frame count 1\) arrived",
            message,
        )
        for message in caplog.messages
    )


def test_check_carried_anchor():
    """Frames anchored on a carried line: a pulse a quarter of a frame period
    off it raises; so do two frames whose pulses in a regular stretch of the
    pulse train are fewer pulses apart than their frame counts; an extra
    edge or a missing pulse between them is not a regular stretch."""
    period = 0.03
    # exposures 0-6, an extra edge 8 ms after exposure 6's pulse, exposures
    # 7-8 without a pulse, exposures 9-13 (pulses 8-12)
    pulses = np.concatenate(
        (np.arange(7) * period, [6 * period + 0.008], np.arange(9, 14) * period)
    )
    step = np.diff(pulses)
    is_gap_after = np.append(step > 1.5 * period, True)
    frames = np.arange(5)

    def check(pulse_ind, count, residual=np.zeros(5)):
        _check_carried_anchor(
            np.asarray(pulse_ind),
            residual,
            np.asarray(count),
            step,
            is_gap_after,
            frame_period=period,
            frames=frames,
            cannot="x",
        )

    check([1, 2, 3, 8, 9], [1, 2, 3, 9, 10])
    check([5, 6, 8, 9, 10], [5, 6, 9, 10, 11])
    with pytest.raises(ValueError, match=r"x: frame 2's pulse is \+8\.0 ms off"):
        check([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], np.array([0, 0, 0.008, 0, 0]))
    with pytest.raises(
        ValueError, match=r"x: frames 1 and 2 are 2 frame count\(s\) apart"
    ):
        check([1, 2, 3, 4, 5], [1, 2, 4, 5, 6])


def _pulses_resume_late_session(tmp_path, silent_s, restart=None):
    """Like SC104 20250628 01_s1: after the camera restarts acquisition (at
    `restart` seconds after the timing pause, or at the pause if None), the
    camera DIO channel records no pulse for `silent_s` while the .rec file
    records on; then an extra edge 8 ms after the first pulse, and the third
    and fourth pulses after it are missing. Returns the `_camera_dio_session`
    and the extra edge's time."""
    period = DIO_FRAME_PERIOD
    restart_gap_s = 0.6
    # the run's first frame, seconds after the timing pause
    run_start = 0.0
    if restart is not None:
        run_start = np.ceil(restart / period) * period + restart_gap_s - period
    first = int(np.ceil(silent_s / period))  # the run's first frame with a pulse
    session = _camera_dio_session(
        tmp_path,
        restarts=() if restart is None else (restart,),
        restart_gap_s=restart_gap_s,
        missing_pulses=(
            (run_start - period / 2, run_start + silent_s),
            (run_start + (first + 2.5) * period, run_start + (first + 4.5) * period),
        ),
        spurious_edges=(run_start + first * period + 0.008,),
    )
    nwbfile, *_, pulse, _, _ = session
    rising = np.asarray(
        nwbfile.processing["behavior"]["behavioral_events"]["camera ticks"].timestamps
    )[::2]
    spurious = np.setdiff1d(rising, pulse)
    assert len(spurious) == 1
    return session, spurious[0]


def test_non_ptp_camera_dio_pulses_resume_late_after_restart(tmp_path):
    """Like SC104 20250628 01_s1, but at a restart 3.5 min after the timing
    pause: the pulses resume 10.2 s after the restart, so the run after it
    cannot be anchored by counting pulses from the gap. It is anchored on the
    camera clock line of the run before it, carried across the restart:
    every frame with a pulse gets it, the extra edge goes to no frame, and
    the frames without a pulse are no_dio_pulse rows, within 0.2 ms of their
    exposure."""
    session, spurious = _pulses_resume_late_session(tmp_path, 10.2, restart=210.0)
    _, _, session_df, _, pulse, exposure, _ = session
    camera_timing, times, frame_ind = _time_camera_dio_session(tmp_path, session)
    _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind)
    assert spurious not in times
    no_pulse = np.flatnonzero(np.isnan(pulse[N_PRE_PAUSE:])) + N_PRE_PAUSE
    silent_stop = no_pulse[np.flatnonzero(np.diff(no_pulse) > 1)[0]]
    timing = camera_timing[session_df.full_path.iloc[1]]
    assert list(timing.fallback_runs.start_frame) == [no_pulse[0], no_pulse[-2]]
    assert list(timing.fallback_runs.stop_frame) == [silent_stop, no_pulse[-1]]
    assert (timing.fallback_runs.reason == "no_dio_pulse").all()


def test_non_ptp_camera_dio_pulses_resume_too_late_after_restart(tmp_path, caplog):
    """As above, but the pulses resume 70 s after the restart: the camera
    clock line is not carried that far (it could drift off the pulses), so
    leave the camera out, naming the frames."""
    session, _ = _pulses_resume_late_session(tmp_path, 70.0, restart=210.0)
    _assert_camera_is_left_out(
        tmp_path,
        caplog,
        session,
        rf"{DIO_STEM}.1{HW_SYNC_SUFFIX}: frames \d+ to \d+ cannot be "
        r"anchored to the camera DIO pulses: .*, nor on the camera clock line of "
        r"frames \d+ to \d+: no pulse is within half the 33\.4 ms frame period "
        r"of it in the 60 s",
    )


def test_non_ptp_camera_dio_pulses_resume_late_after_timing_pause(tmp_path, caplog):
    """SC104 20250628 01_s1: the pulses resume 10.2 s after the timing pause.
    The frames before the pause are not matched to pulses (the last frames
    exposed before the pause can be missing from the camera file: two on
    each camera of the ginny sample, so counting back from the pause is
    off), so there is no line to carry: leave the camera out and say why."""
    session, _ = _pulses_resume_late_session(tmp_path, 10.2)
    _assert_camera_is_left_out(
        tmp_path,
        caplog,
        session,
        rf"{DIO_STEM}.1{HW_SYNC_SUFFIX}: frames {N_PRE_PAUSE} to \d+ cannot "
        r"be anchored to the camera DIO pulses: the camera restarts acquisition "
        rf"at frame {N_PRE_PAUSE} .*, and no frame before them is matched to a "
        r"pulse to carry the camera clock line from",
    )


@pytest.mark.parametrize("drop_fraction", [0.0, 0.02])
def test_non_ptp_camera_dio_camera_starts_during_recording(tmp_path, drop_fraction):
    """Like 8 SC38 camera files: the camera starts 2.2 s into the recording,
    its frame counter starting at 1, and never restarts (its file has no
    acquisition timing pause). Its only run is anchored like a run after the
    pause, counting pulses from the start of the pulse train (the .rec file
    recorded before it): every frame gets its own pulse, also with 2% of the
    frames, and the first two, dropped on the way to the computer, and
    position keeps every frame."""
    session = _camera_dio_session(tmp_path, n_pre_pause=0, drop_fraction=drop_fraction)
    _, _, session_df, _, pulse, _, _ = session
    camera_timing, times, frame_ind = _time_camera_dio_session(tmp_path, session)
    assert not np.isnan(pulse).any()
    np.testing.assert_array_equal(times, pulse)
    np.testing.assert_array_equal(frame_ind, np.arange(len(times)))
    timing = camera_timing[session_df.full_path.iloc[1]]
    assert timing.first_frame_after_pause == 0
    assert timing.fallback_runs.empty


def _no_restart_camera(recording_start, first_pulse, file_start):
    """A 30 Hz camera exposing from 0 s with its frame counter at 1, never
    restarting, its frames arriving 50 ms after exposure; the .rec file
    records from `recording_start` (s), its camera DIO channel from
    `first_pulse` (s), and the camera file from the frame exposed at
    `file_start` (s). Returns hw_timestamps, frame_count, arrival_time (NaN
    before the recording) and pulses."""
    exposure = np.arange(3000) * DIO_FRAME_PERIOD
    arrival = exposure + CAMERA_LAG_S
    arrival[arrival < recording_start] = np.nan
    pulses = exposure[exposure >= max(recording_start, first_pulse)]
    in_file = exposure >= file_start
    return (
        exposure[in_file] - 14.0,
        np.flatnonzero(in_file) + 1,
        arrival[in_file],
        pulses,
    )


@pytest.mark.parametrize(
    "recording_start, first_pulse, file_start, match",
    [
        # the camera started 3.3 s before the recording: its pulse train has
        # no gap before the first frame that arrived during the recording
        (
            3.3,
            0.0,
            0.0,
            r"frames 0 to 2999 .*: the pulses have no gap of at least 0\.4 s "
            "before frame 98 arrived",
        ),
        # the camera DIO channel records nothing for the first 3.3 s, and the
        # camera file starts then: counting from the start of the pulse train
        # puts its first frame (frame count 100) 99 pulses late
        (
            0.0,
            3.3,
            3.3,
            r"frames 0 to 2900 .*: frame 0 \(frame count 100\) arrived -3\.2\d\d "
            "s after the pulse it would go with",
        ),
    ],
)
def test_match_frames_no_restart_cannot_anchor_raises(
    recording_start, first_pulse, file_start, match
):
    """A camera whose frame counter never restarts, whose only run cannot be
    anchored by counting pulses from the start of the pulse train, and with
    no matched frames before it to carry a line from: raise naming the file
    and why."""
    hw, frame_count, arrival, pulses = _no_restart_camera(
        recording_start, first_pulse, file_start
    )
    with pytest.raises(
        ValueError,
        match=rf"a\.cameraHWSync: {match}.*, and no frame before them is matched",
    ):
        _match_frames_to_dio_pulses(
            hw,
            frame_count,
            arrival,
            pulses,
            camera_filepath="a.cameraHWSync",
            recording_start=recording_start,
        )


def _restart_camera(n_before=7, n_after=3000, gap_s=0.57):
    """A 30 Hz camera exposing `n_before` frames (frame counts 768 on) from
    0 s, restarting acquisition (no exposures for `gap_s` s), then `n_after`
    frames with frame counts from 1; every exposure has a pulse and every
    frame arrives 50 ms after exposure (RS64 20260627 drinking). Returns
    hw_timestamps, frame_count, arrival_time and pulses."""
    exposure = np.concatenate(
        (
            np.arange(n_before) * DIO_FRAME_PERIOD,
            (n_before - 1) * DIO_FRAME_PERIOD
            + gap_s
            + np.arange(n_after) * DIO_FRAME_PERIOD,
        )
    )
    frame_count = np.concatenate((768 + np.arange(n_before), 1 + np.arange(n_after)))
    return exposure + 100.0, frame_count, exposure + CAMERA_LAG_S, exposure.copy()


def _match_restart_camera(hw, frame_count, arrival, pulses):
    return _match_frames_to_dio_pulses(
        hw,
        frame_count,
        arrival,
        pulses,
        camera_filepath="a.cameraHWSync",
        recording_start=-1.0,
    )


def test_frames_off_the_count_after_a_long_delivery_gap():
    """18 min of frames are missing from the camera file, but their pulses are
    there, and the frame count wraps meanwhile. It goes back by less than half its
    period, which the camera clock tells from a step back: every frame has the
    pulse that its count gives."""
    hw, frame_count, arrival, pulses = _restart_camera(n_after=66_100)
    frame_count[7:] = (frame_count[7:] - 1) % FRAME_COUNT_PERIOD + 1
    is_delivered = np.ones(len(hw), dtype=bool)
    is_delivered[33_007:66_007] = False
    match = _match_restart_camera(
        hw[is_delivered], frame_count[is_delivered], arrival[is_delivered], pulses
    )
    np.testing.assert_array_equal(match.pulse_ind[7:], np.flatnonzero(is_delivered)[7:])
    assert len(_frames_off_the_count(match, pulses)) == 0


def test_match_frames_stale_arrival_at_restart_is_not_the_anchor():
    """RS64 20260627 drinking: the first frame after the camera restarts has
    a stale arrival time, 0.63 s before its camera clock says, before the gap
    in the pulse train. It is not used to find the gap: the run is anchored
    on the next frame, counting from the gap, as without the stale frame."""
    hw, frame_count, arrival, pulses = _restart_camera()
    expected = _match_restart_camera(hw, frame_count, arrival, pulses)
    np.testing.assert_array_equal(expected.pulse_ind[7:], np.arange(7, len(hw)))
    stale = arrival.copy()
    stale[7] = arrival[6] + DIO_FRAME_PERIOD  # as if the run had not paused
    assert arrival[7] - stale[7] > 0.5
    match = _match_restart_camera(hw, frame_count, stale, pulses)
    np.testing.assert_array_equal(match.pulse_ind, expected.pulse_ind)
    np.testing.assert_array_equal(match.frame_timestamps, expected.frame_timestamps)


def test_match_frames_late_delivery_at_run_start():
    """Like SC127 20250919 07_h2, camera 3: the first frames arrive on time,
    then the computer falls behind by 1.3 s for over a minute. The frame that
    agrees with the run's first minute is over 1 s late, but the first frame
    goes with a pulse after the same gap: every frame gets its own pulse."""
    hw, frame_count, arrival, pulses = _restart_camera()
    arrival[12:2500] += np.minimum(1.3, 0.05 * np.arange(1, 2489))
    match = _match_restart_camera(hw, frame_count, arrival, pulses)
    np.testing.assert_array_equal(match.pulse_ind[7:], np.arange(7, len(hw)))


def test_match_frames_no_agreeing_arrival_raises():
    """A run none of whose frames arrives within MAX_ARRIVAL_DEVIATION_S of
    its median arrival time minus camera clock cannot be anchored: raise
    naming the file and why."""
    hw, frame_count, arrival, pulses = _restart_camera(n_after=2)
    arrival[7:] += [-0.3, 0.3]  # their median is between them
    with pytest.raises(
        ValueError,
        match=r"a\.cameraHWSync: frames 7 to 8 cannot be anchored to the "
        r"camera DIO pulses: none of them arrives within 0\.1 s of the median "
        r"arrival time minus camera clock of their first 60 s",
    ):
        _match_restart_camera(hw, frame_count, arrival, pulses)


def _two_run_camera(n_frames=3000, gap_s=0.6):
    """A :func:`_restart_camera` that restarts acquisition once more after
    `n_frames` frames. Returns its hw_timestamps, frame_count, arrival_time
    and pulses, and the first frame of the last run."""
    hw, frame_count, arrival, pulses = _restart_camera(n_after=2 * n_frames)
    start = 7 + n_frames
    for times in (hw, arrival, pulses):
        times[start:] += gap_s
    frame_count[start:] = np.arange(1, n_frames + 1)
    return hw, frame_count, arrival, pulses, start


@pytest.mark.parametrize("change", ["lost", "extra"])
def test_match_frames_pulse_lost_or_extra_at_restart(change):
    """The first pulse after a mid-file restart is missing (e.g. in a .rec
    stall), or there is an extra one a frame period before it. Counting from
    the gap would then put every frame of the run a whole frame off, with no
    residual; the camera clock line of the frames before the restart, and the
    frames' arrival, show it, so the run is matched on that line."""
    hw, frame_count, arrival, exposure, start = _two_run_camera()
    if change == "lost":
        pulses = np.delete(exposure, start)
    else:
        pulses = np.insert(exposure, start, exposure[start] - DIO_FRAME_PERIOD)
    match = _match_restart_camera(hw, frame_count, arrival, pulses)
    np.testing.assert_allclose(match.frame_timestamps, exposure, rtol=0, atol=1e-6)
    expected = np.flatnonzero(match.pulse_ind < 0)
    is_lost = [start] if change == "lost" else []
    np.testing.assert_array_equal(expected, [*range(7), *is_lost])


def test_match_frames_time_base_step_before_restart():
    """Like SC57 20240501 02_r1: the .rec time base steps by two frame periods
    in a 63 s .rec gap that ends 10 frames before the camera restarts. The
    camera clock line of those 10 frames puts them on pulses two frames off.
    They are not taken as a reference for the run after the restart, whose
    counted pulses arrive as long before their frames as those before the
    gap: it stays counted."""
    hw, frame_count, arrival, exposure, start = _two_run_camera()
    arrival[start - 10 :] += 2 * DIO_FRAME_PERIOD
    exposure[start - 10 :] += 2 * DIO_FRAME_PERIOD
    is_recorded = np.ones(len(hw), dtype=bool)
    is_recorded[start - 1910 : start - 12] = False
    arrival[~is_recorded] = np.nan
    match = _match_restart_camera(hw, frame_count, arrival, exposure[is_recorded])
    np.testing.assert_array_equal(match.frame_timestamps[start:], exposure[start:])


@pytest.mark.parametrize("is_second_lost", [False, True])
def test_match_frames_maybe_late_run_before_restart(is_second_lost):
    """The first pulse after the timing pause is lost in a .rec gap, so run 1
    is a frame late, with a warning. A run after a later restart whose first
    pulse was recorded is still counted from its own gap, not put on the late
    run's line; one whose first pulse is lost too is in the warning as well."""
    hw, frame_count, arrival, exposure, start = _two_run_camera()
    lost = [7, start] if is_second_lost else [7]
    pulses = np.delete(exposure, lost)
    match = _match_frames_to_dio_pulses(
        hw,
        frame_count,
        arrival,
        pulses,
        camera_filepath="a.cameraHWSync",
        recording_start=-1.0,
        is_recorded=lambda time: np.min(np.abs(exposure[lost] - time)) > 0.001,
    )
    late = match.frame_timestamps - exposure
    np.testing.assert_allclose(late[7:start], DIO_FRAME_PERIOD, atol=1e-6)
    assert "frames 7 to 3006, 1 pulse(s) or 33 ms" in match.lost_pulse_warning
    is_in_warning = f"frames {start} to {len(hw) - 1}" in match.lost_pulse_warning
    assert is_in_warning == is_second_lost
    if not is_second_lost:
        np.testing.assert_allclose(late[start:], 0, atol=1e-6)


def test_match_frames_restart_after_recording():
    """Like SC127 20250924 04_r2: the .rec file ends 20 frames before the
    camera restarts, so the frames after the restart have no pulse and no
    arrival time. They are timed on the camera clock line of the frames
    before it, like the last frames before the restart."""
    hw, frame_count, arrival, exposure, start = _two_run_camera()
    arrival[start - 20 :] = np.nan
    match = _match_restart_camera(hw, frame_count, arrival, exposure[: start - 20])
    np.testing.assert_array_equal(match.pulse_ind[start - 20 :], -1)
    np.testing.assert_allclose(match.frame_timestamps[7:], exposure[7:], atol=1e-5)


def test_match_frames_whole_frame_time_base_step_at_restart():
    """The .rec time base steps by one frame period while the camera
    restarts: the pulses and the arrival times after it both shift, so the
    frames' arrival after their counted pulses does not. Counting from the
    gap is right, although the camera clock line is a frame period off."""
    hw, frame_count, arrival, pulses, start = _two_run_camera()
    arrival[start:] += DIO_FRAME_PERIOD
    pulses[start:] += DIO_FRAME_PERIOD
    match = _match_restart_camera(hw, frame_count, arrival, pulses)
    np.testing.assert_array_equal(match.pulse_ind[7:], np.arange(7, len(hw)))


@pytest.mark.parametrize(
    "n_before, n_after, gap_s", [(3000, 25, 25.0), (12000, 3000, 6.0)]
)
def test_match_frames_own_pulses_after_long_pause_or_run(n_before, n_after, gap_s):
    """Lab recordings whose first restart is late in the file: 25 s after the
    frames before it (SC100 20250523 s3), or after minutes of frames (SC127
    20250918 07_h4). The camera clock's drift against the .rec clock (50 ppm,
    and a rate that wanders) adds up to over 1 ms over these times, but the
    pulses are the camera's own."""
    hw, frame_count, arrival, pulses = _restart_camera(n_before, n_after, gap_s)
    time = hw - hw[n_before]
    hw = hw + 5e-5 * time + 2e-8 * time**2
    match = _match_restart_camera(hw, frame_count, arrival, pulses)
    np.testing.assert_array_equal(
        match.pulse_ind[n_before:], np.arange(n_before, len(hw))
    )


def test_match_frames_own_pulses_small_time_base_steps_after_pause():
    """On some lab recordings the .rec time base steps by a few ms at a time in
    the first minute after the timing pause (SC127 20250924 14_r7), too little
    to put a pulse on the wrong frame. A line through that minute is 3 ms off
    before the pause, but the pulses are the camera's own."""
    hw, frame_count, arrival, pulses = _restart_camera(12, 3000, 0.56)
    for start_s, step_s in [(5.5, 0.0044), (12.5, 0.0027), (17, 0.0007), (30, 0.0016)]:
        is_after = hw >= hw[12] + start_s
        arrival[is_after] += step_s
        pulses[is_after] += step_s
    match = _match_restart_camera(hw, frame_count, arrival, pulses)
    np.testing.assert_array_equal(match.pulse_ind[12:], np.arange(12, len(hw)))
    np.testing.assert_allclose(match.pause_offset, 0, atol=1e-5)


@pytest.mark.parametrize("n_after", [240, 3000])
def test_match_frames_own_pulses_fast_camera_clock(n_after):
    """The DSA01 camera's clock runs 370 ppm fast against the .rec clock: its
    own pulses are still told as its own, also after a pause followed by a run
    too short (8 s) to fit the camera clock's rate."""
    hw, frame_count, arrival, pulses = _restart_camera(n_after=n_after)
    match = _match_restart_camera(hw * (1 + 3.7e-4), frame_count, arrival, pulses)
    np.testing.assert_array_equal(match.pulse_ind[7:], np.arange(7, len(hw)))


@pytest.mark.parametrize("rate", [None, 25.0], ids=["same_rate", "25_hz"])
def test_match_frames_other_cameras_pulses_raise(rate):
    """The pulses are another camera's: at the same rate, but it paused 12 ms
    longer at the timing pause than this camera's clock says, or at 25 Hz.
    They lie on a line against the camera clock either way; raise rather than
    time the frames by them."""
    hw, frame_count, arrival, pulses = _restart_camera()
    if rate is None:
        pulses[7:] += 0.012
    else:
        pulses[7:] = pulses[7] + np.arange(3000) / rate
    with pytest.raises(
        ValueError,
        match=r"a\.cameraHWSync: the camera DIO pulses are not this camera's",
    ):
        _match_restart_camera(hw, frame_count, arrival, pulses)


def test_match_frames_camera_clock_stands_still_raises():
    """A camera clock that never advances (HWTimestamp all the same) gives no
    frame period to match by: raise naming the file and why."""
    hw, frame_count, arrival, pulses = _restart_camera()
    with pytest.raises(
        ValueError, match=r"a\.cameraHWSync: the camera clock does not advance"
    ):
        _match_restart_camera(np.zeros_like(hw), frame_count, arrival, pulses)


@pytest.mark.parametrize("time_s", [5.0, 30.0])
def test_match_frames_extra_edge_in_first_minute(time_s):
    """One extra edge on the camera's channel in the first minute of a run
    does not shift the count of the frames after it, or stop the conversion."""
    hw, frame_count, arrival, exposure = _restart_camera()
    pulses = np.sort(np.append(exposure, exposure[7] + time_s + 0.010))
    match = _match_restart_camera(hw, frame_count, arrival, pulses)
    np.testing.assert_array_equal(match.frame_timestamps[7:], exposure[7:])


def _match_with_counter_step(sys_clock_late):
    """Match the frames of `_restart_camera` where the Trodes counter steps by 22 ms
    40 s in, so that they match only with the movement against SysClock taken out.
    `sys_clock_late` gives how late SysClock is (s) at a time (s). Returns the
    DioMatch and the pulse times on the .rec time base."""

    def on_time_base(time):
        return T0 + time + 0.022 * (time >= 40)

    hw, frame_count, arrival, pulses = _restart_camera()
    time = np.arange(-FS, (arrival[-1] + 1) * FS) / FS
    nwb_time = on_time_base(time)
    sample_count = np.round((nwb_time - T0 + 10) * FS).astype(np.uint32)
    rec_clock = _fake_rec_clock(
        {"a.rec": (sample_count, T0 + time + sys_clock_late(time))}, regression=nwb_time
    )
    pulses = on_time_base(pulses)
    match = _match_frames(
        hw,
        frame_count,
        on_time_base(arrival),
        pulses,
        camera_filepath="a.cameraHWSync",
        recording_start=nwb_time[0],
        rec_clock=rec_clock,
    )
    return match, pulses


def test_match_frames_counter_step():
    """Where the Trodes counter steps against SysClock, each frame still gets its
    own pulse, with a warning."""
    match, pulses = _match_with_counter_step(np.zeros_like)
    np.testing.assert_array_equal(match.frame_timestamps[7:], pulses[7:])
    assert "moves by up to 22.0 ms against SysClock" in match.time_base_warning


@pytest.mark.parametrize("late_s", [0.05, 0.25, 1.0])
@pytest.mark.parametrize("stall_s", [60.0, 100.3], ids=["middle", "end"])
def test_match_frames_counter_step_and_late_sys_clock(stall_s, late_s):
    """The recording computer stalls, so SysClock is late for some packets that it
    reads afterwards. That is not a movement of the time base: with it taken out,
    some frames would get no pulse, or another frame's, though every pulse is
    there. Do not match by it."""

    def sys_clock_late(time):
        # the waiting packets are read 50 times as fast as they were recorded
        late = late_s - 0.98 * (time - stall_s)
        return np.clip(late, 0, None) * (time >= stall_s)

    with pytest.raises(
        UnmatchedCameraError,
        match=r"a\.cameraHWSync: .* taken out, frame \d+ does not get the pulse",
    ):
        _match_with_counter_step(sys_clock_late)


def test_match_frames_counter_step_and_sys_clock_step_at_pause():
    """SysClock moves by 1.5 ms in the timing pause, so with the time base's
    movement taken out the pulses look like another camera's. They are the
    camera's own: do not say that the metadata names the wrong channel."""
    with pytest.raises(UnmatchedCameraError, match="predicts"):
        _match_with_counter_step(lambda time: 0.0015 * (time >= 0.5))


def test_non_ptp_camera_dio_rec_stall_at_timing_pause_warns(tmp_path, caplog):
    """The .rec file has no packets from the timing pause until 5 ms after the
    camera's first pulse, so that pulse is lost, and which pulse is the first
    frame's cannot be told: the times may be a frame late. Warn, and say so in
    the position and video descriptions."""
    session = _camera_dio_session(tmp_path, minutes=2.0, rec_pauses=[(-0.3, 0.005)])
    nwbfile, _, session_df, *_ = session
    with caplog.at_level(logging.WARNING, logger="convert"):
        camera_timing, *_ = _time_camera_dio_session(tmp_path, session)
    warning = camera_timing[session_df.full_path.iloc[1]].offset_warning
    assert "had no packets just before the first camera DIO pulse" in warning
    assert "may be late by a whole number of frames" in warning
    assert any(warning in message for message in caplog.messages)
    position = nwbfile.processing["behavior"]["position"]
    assert warning in position["led_0_series_1"].description


@pytest.mark.parametrize("has_sys_clock", [True, False])
def test_non_ptp_camera_dio_whole_frame_time_base_step(tmp_path, caplog, has_sys_clock):
    """Issue #260 without PTP: the NWB time base steps forward by 3 frame
    periods across a .rec gap, so the pulses after it are that much later
    against the camera clock, and lie on its line: the frames would get
    pulses 3 frames off, but they arrive 3 periods later after those. SysClock
    does not step, so with it every frame gets its own pulse; without it,
    leave the camera out."""
    session = _camera_dio_session(
        tmp_path, rec_pauses=[(120.0, 122.0)], time_base_steps=[3 * DIO_FRAME_PERIOD]
    )
    kwargs, pulse = session[3:5]
    if has_sys_clock:
        _, times, _ = _time_camera_dio_session(tmp_path, session)
        has_pulse = ~np.isnan(pulse)
        has_pulse[:N_PRE_PAUSE] = False
        np.testing.assert_array_equal(times[has_pulse], pulse[has_pulse])
        return
    kwargs["rec_clock"].has_sys_clock = False
    _assert_camera_is_left_out(
        tmp_path,
        caplog,
        session,
        rf"{DIO_STEM}.1{HW_SYNC_SUFFIX}: from frame \d+, after a gap in the "
        r"camera DIO pulse train, the frames arrive \+100\.\d ms later",
    )


# SC127 20250923 04_r2: 32.885 ms frames whose one-frame camera clock steps
# have a median of 32.8779 ms, and a 99.61 s (3,029 frame) delivery gap
LONG_GAP_PERIOD = 0.032885


def test_frame_count_runs_fitted_period():
    """The frame period is fitted to the camera clock against the frame count,
    not taken as the median one-frame step: with the camera clock rounded to
    0.1 ms, the median step is 32.9 ms, 15 us off, which over a 3,029-frame
    delivery gap adds up to 45 ms, more than half a frame period, and would
    look like a camera clock step."""
    count = np.concatenate((np.arange(1, 5001), np.arange(8030, 13001)))
    hw = np.round((count - 1) * LONG_GAP_PERIOD / 1e-4) * 1e-4
    assert np.median(np.diff(hw)[np.diff(count) == 1]) == pytest.approx(0.0329)
    run, unwrapped, frame_period, is_clock_step = _frame_count_runs(count, hw, "a")
    assert frame_period == pytest.approx(LONG_GAP_PERIOD, abs=1e-7)
    np.testing.assert_array_equal(run, 0)
    np.testing.assert_array_equal(unwrapped, count)
    assert not is_clock_step.any()


def test_non_ptp_camera_dio_long_delivery_gap(tmp_path):
    """Like SC127 20250923 04_r2: no frame reaches the computer for 99.6 s
    (their pulses are recorded) and the camera clock is rounded to 0.1 ms:
    the camera clock is not taken to step across the gap, and every frame
    gets its pulse."""
    session = _camera_dio_session(
        tmp_path,
        frame_rate=1 / LONG_GAP_PERIOD,
        drop_window=(200.0, 299.6),
        hw_resolution_s=1e-4,
    )
    _, _, _, _, pulse, exposure, _ = session
    _, times, frame_ind = _time_camera_dio_session(tmp_path, session)
    _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind)


@pytest.mark.parametrize("step_s", [1.5, -0.7])
def test_non_ptp_camera_dio_camera_clock_step(tmp_path, step_s):
    """Like SC157 20261015 03_r2: the camera clock jumps 1.5 s (or back
    0.7 s) for one frame count within an acquisition run. Frames are paired
    with pulses by count from the last matched frame before the jump, and the
    camera clock line starts over there: every frame gets its pulse."""
    session = _camera_dio_session(tmp_path, clock_steps=[(200.0, step_s)])
    _, _, _, _, pulse, exposure, _ = session
    _, times, frame_ind = _time_camera_dio_session(tmp_path, session)
    _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind)


def test_non_ptp_camera_dio_camera_clock_step_in_rec_pause(tmp_path, caplog):
    """The camera clock jumps 1.5 s during a .rec gap (a stall): the pulses of
    the frames exposed during the gap are missing, so the frames after the
    jump can be paired with pulses neither by count nor on the camera clock
    line. Leave the camera out, naming the frames."""
    session = _camera_dio_session(
        tmp_path, rec_pauses=[(120.0, 124.0)], clock_steps=[(122.0, 1.5)]
    )
    _assert_camera_is_left_out(
        tmp_path,
        caplog,
        session,
        rf"{DIO_STEM}.1{HW_SYNC_SUFFIX}: the camera clock steps from frame "
        r"\d+ to \d+ \(\+1\.500 s against the frame count\), and a camera DIO "
        r"pulse is missing between frame \d+, the last frame matched to a "
        r"pulse before it, and the step",
    )


@pytest.mark.parametrize(
    "frame_period, step_s",
    [
        # SC127 20250923 04_r2: +21.9 ms before frame 29114, 32.9 ms frames
        (DIO_FRAME_PERIOD, 0.022),
        # SC127 20250922 07_s4: +28.1 ms before frame 2495, 90.4 ms frames
        (0.0904, 0.0281),
    ],
)
def test_non_ptp_camera_dio_counter_step_without_rec_pause(
    tmp_path, caplog, frame_period, step_s
):
    """Issue #279: 200 s after the timing pause the Trodes counter, and so
    the NWB time base and the pulses on it, jumps forward while SysClock and
    the camera clock run on, with no packet missing. The pulses after the
    jump are off the camera clock line; with the jump against SysClock taken
    out they are on it, and every frame gets its own pulse, on the NWB time
    base, which jumps with them; the frames of a 2 s .rec gap after
    the jump get the line, jumped too, within 0.2 ms of their exposure. One
    warning names the step and the frames without a pulse, and the
    descriptions in the NWB file name them too."""
    session = _camera_dio_session(
        tmp_path,
        frame_rate=1 / frame_period,
        rec_pauses=[(200.0, 200.0), (300.0, 302.0)],
        time_base_steps=[step_s, 0.0],
    )
    nwbfile, _, session_df, kwargs, pulse, exposure, _ = session
    counter_step = np.diff(kwargs["rec_clock"].sample_count.astype(int))
    jump = int(np.flatnonzero(counter_step > PACKET_TICKS)[0]) + 1
    with caplog.at_level(logging.WARNING, logger="convert"):
        camera_timing, times, frame_ind = _time_camera_dio_session(tmp_path, session)
    _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind)
    timing = camera_timing[session_df.full_path.iloc[1]]
    assert list(timing.fallback_runs.reason) == ["no_dio_pulse"]
    assert len(caplog.messages) == 1
    assert caplog.messages[0].startswith(f"{DIO_STEM}.1{HW_SYNC_SUFFIX}: ")
    assert "have no usable camera DIO pulse" in caplog.messages[0]
    assert caplog.messages[0].endswith(timing.offset_warning)
    assert _describe("Video", timing).endswith(f" {timing.offset_warning}")
    assert "intervals across it are off by as much" in timing.offset_warning
    moved = re.match(
        r"The .rec time base \(the Trodes counter\) "
        rf"moves by up to {step_s * 1e3:.1f} ms against SysClock during the camera "
        rf"DIO pulses \(most at once: \+{step_s * 1e3:.1f} ms near packet (\d+) of "
        rf"{DIO_STEM}.rec\), ",
        timing.offset_warning,
    )
    # the first pulse after the jump
    assert 0 <= int(moved[1]) - jump <= frame_period * FS / PACKET_TICKS + 1


def test_non_ptp_camera_dio_counter_step_without_sys_clock(tmp_path, caplog):
    """As above (+22 ms), but the .rec file has no SysClock, so nothing says
    whether a pulse is missing at the jump: leave the camera out."""
    session = _camera_dio_session(
        tmp_path, rec_pauses=[(200.0, 200.0)], time_base_steps=[0.022]
    )
    session[3]["rec_clock"].has_sys_clock = False
    _assert_camera_is_left_out(
        tmp_path,
        caplog,
        session,
        rf"{DIO_STEM}.1{HW_SYNC_SUFFIX}: frame \d+'s camera DIO pulse is "
        r"-11\.\d ms from the time its camera clock predicts.*the camera clock "
        "and the pulses disagree",
    )


@pytest.mark.parametrize(
    "rec_pause, step_s",
    [
        # issue #260 without PTP: 1.4 frame periods across a 2 s .rec gap
        ((120.0, 122.0), 1.4 * DIO_FRAME_PERIOD),
        # +22 ms at a 0.5 s .rec gap, during which pulses are missing
        ((200.0, 200.5), 0.022),
    ],
)
def test_non_ptp_camera_dio_time_base_step_at_rec_pause(
    tmp_path, caplog, rec_pause, step_s
):
    """The Trodes counter jumps across a .rec gap (a stall) by more than
    SysClock, by a fraction of a frame period, so the pulses after the gap
    are off the camera clock line. SysClock spans the gap, so with the step
    taken out every frame with a pulse gets its own pulse. The
    frames exposed during the gap have none; they get the line, on one side
    of the step or the other (the time base is undefined in the gap), and are
    listed. One warning names the step."""
    session = _camera_dio_session(
        tmp_path, rec_pauses=[rec_pause], time_base_steps=[step_s]
    )
    _, _, session_df, _, pulse, exposure, _ = session
    with caplog.at_level(logging.WARNING, logger="convert"):
        camera_timing, times, _ = _time_camera_dio_session(tmp_path, session)
    has_pulse = ~np.isnan(pulse)
    has_pulse[:N_PRE_PAUSE] = False
    np.testing.assert_array_equal(times[has_pulse], pulse[has_pulse])
    # the frames exposed during the gap
    in_pause = ~has_pulse
    in_pause[:N_PRE_PAUSE] = False
    pause_s = rec_pause[1] - rec_pause[0]
    assert np.sum(in_pause) == pytest.approx(pause_s / DIO_FRAME_PERIOD, abs=1)
    np.testing.assert_array_less(
        np.abs(times[in_pause] - exposure[in_pause]), step_s + 1e-3
    )
    timing = camera_timing[session_df.full_path.iloc[1]]
    assert set(timing.fallback_runs.reason) == {"no_dio_pulse"}
    assert timing.fallback_runs.start_frame.min() == np.flatnonzero(in_pause)[0]
    assert timing.fallback_runs.stop_frame.max() == np.flatnonzero(in_pause)[-1]
    step_ms = float(re.search(r": \+(\d+\.\d) ms near packet", caplog.messages[0])[1])
    assert step_ms == pytest.approx(step_s * 1e3, abs=0.5)


def test_non_ptp_camera_dio_small_counter_steps_add_up(tmp_path, caplog):
    """Like SC127 20250922 07_s4: the counter jumps by a few ms at a time, 12
    times in 24 s. No jump puts a pulse a quarter of a frame period off, but
    together they shift the pulses by more than two frames. Every frame gets
    its own pulse, and one warning says how far the time base moves."""
    session = _camera_dio_session(
        tmp_path,
        rec_pauses=[(200.0 + 2 * i, 200.0 + 2 * i) for i in range(12)],
        time_base_steps=[0.006] * 12,
    )
    _, _, _, _, pulse, exposure, _ = session
    with caplog.at_level(logging.WARNING, logger="convert"):
        _, times, frame_ind = _time_camera_dio_session(tmp_path, session)
    _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind)
    assert len(caplog.messages) == 1
    assert "moves by up to 72.0 ms against SysClock" in caplog.messages[0]


def test_time_base_minus_sys_clock():
    """The offset changes where the counter steps against SysClock, not at a
    .rec pause that both clocks jump across, one of them a packet earlier
    (SC127 20250923 04_r2). It is off by at most SysClock's block jitter."""
    jitter = 0.002
    sys_clock = T0 + np.arange(20_000) * 1e-3
    sys_clock[5000:] += 5.0  # a .rec pause
    counter = sys_clock.copy()
    counter[10_000:] += 0.010  # the counter steps
    sys_clock[14_999:] += 0.08  # a .rec pause that SysClock shows first
    counter[15_000:] += 0.08
    sys_clock += jitter * (np.arange(20_000) % 8) / 7  # packets come in blocks
    count = np.round((counter - T0) * FS).astype(np.uint32)
    rec_clock = _fake_rec_clock({"a.rec": (count, sys_clock)}, regression=counter)
    packets = np.array([0, 4999, 5000, 9990, 10_010, 14_999, 15_001, 19_999])
    offset = _time_base_minus_sys_clock(rec_clock, counter[packets])
    np.testing.assert_allclose(
        offset - offset[0], [0, 0, 0, 0, 0.010, 0.010, 0.010, 0.010], atol=jitter + 1e-6
    )


@pytest.mark.parametrize(
    "n_stretch, is_short", [(7, True), (10, True), (11, False), (None, False)]
)
def test_non_ptp_camera_dio_short_stretch_after_rec_pause(
    tmp_path, n_stretch, is_short
):
    """Like SC100 20250529 08_r4: after a 40.34 s .rec pause, during which no
    frame reaches the computer, the pulses are 0.4 frame periods off the
    camera clock line, and an extra edge follows the first pulse by 22 ms.
    With the camera restarting acquisition 7 (or 10) frames later, those
    frames (bounded by the pause and the end of their run) are not trusted:
    none gets a pulse, the spurious edge included, and they are timed on the
    line and listed as fallback, while the frames before the pause and after
    the restart get their pulses. With 11 frames, or without the restart (a
    long stretch), the time base step is taken out by SysClock instead, so the
    frames after the pause all get their own pulses, the spurious edge
    unused."""
    pause = (100.0, 140.34)
    session = _camera_dio_session(
        tmp_path,
        rec_pauses=[pause],
        time_base_steps=[0.4 * DIO_FRAME_PERIOD],
        drop_window=pause,
        restarts=((pause[1] + n_stretch * DIO_FRAME_PERIOD,) if n_stretch else ()),
        spurious_edges=(pause[1] + 0.4 * DIO_FRAME_PERIOD + 0.022,),
    )
    nwbfile, metadata, session_df, kwargs, pulse, exposure, _ = session
    rising = np.asarray(
        nwbfile.processing["behavior"]["behavioral_events"]["camera ticks"].timestamps
    )[::2]
    spurious = np.setdiff1d(rising, pulse)
    assert len(spurious) == 1
    camera_timing, times, frame_ind = _time_camera_dio_session(tmp_path, session)
    assert not np.isin(times, spurious).any()
    if not is_short:
        has_pulse = ~np.isnan(pulse)
        has_pulse[:N_PRE_PAUSE] = False
        np.testing.assert_array_equal(times[has_pulse], pulse[has_pulse])
        return
    # the frames between the .rec pause and the restart
    _, rec_pause, restart_gap = np.flatnonzero(np.diff(exposure) > 0.3)
    stretch = np.arange(rec_pause + 1, restart_gap + 1)
    assert len(stretch) == n_stretch
    timing = camera_timing[session_df.full_path.iloc[1]]
    assert list(timing.fallback_runs.start_frame) == [stretch[0]]
    assert list(timing.fallback_runs.stop_frame) == [stretch[-1]]
    assert list(timing.fallback_runs.reason) == ["dio_pulse_off_line"]
    assert not np.isin(times, spurious).any()
    error = times[stretch] - exposure[stretch]
    print(f"stretch frames {error.min() * 1e3:+.1f} to {error.max() * 1e3:+.1f} ms")
    assert np.max(np.abs(error)) < DIO_FRAME_PERIOD / 2
    is_other = np.ones(len(times), dtype=bool)
    is_other[:N_PRE_PAUSE] = False
    is_other[stretch] = False
    np.testing.assert_array_equal(times[is_other], pulse[is_other])


def test_non_ptp_camera_dio_short_stretches_latency_noise(tmp_path):
    """Like SC57 20240507: 94 .rec gaps leaving short stretches of pulses
    between them (here 0.35 s, 10-23 frames, of a 65.6 Hz camera, the
    fastest non-PTP camera in the lab's data), with half the frames
    delivered up to 30 ms late (more than on lab data, where the medians of
    SC57's 11-14 frame stretches vary by +-3 ms). The median arrival latency
    of such a stretch varies by up to 8.9 ms, more than half the 15.2 ms
    frame period, so it cannot tell a shift of whole frame periods: short
    stretches are not compared, and every frame gets its pulse."""
    rec_pauses = [(10.0 + 0.6 * k, 10.25 + 0.6 * k) for k in range(94)]
    session = _camera_dio_session(
        tmp_path,
        minutes=2.0,
        frame_rate=65.6,
        rec_pauses=rec_pauses,
        late_fraction=0.5,
    )
    _, _, _, _, pulse, exposure, _ = session
    _, times, frame_ind = _time_camera_dio_session(tmp_path, session)
    _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind)


def test_non_ptp_camera_dio_epoch_split_across_rec_files(tmp_path):
    """An epoch recorded in two .rec files, 5 s apart, while the camera runs
    on (one acquisition run across both), with the Trodes counter running on
    in the second file: every frame with a pulse gets it, and the frames
    exposed between the files are fallback."""
    session = _camera_dio_session(
        tmp_path,
        rec_pauses=[(200.0, 205.0)],
        split_rec_after_pause=0,
    )
    _, _, session_df, _, pulse, exposure, _ = session
    assert (session_df.file_extension == ".rec").sum() == 2
    camera_timing, times, frame_ind = _time_camera_dio_session(tmp_path, session)
    _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind)
    timing = camera_timing[session_df.full_path.iloc[2]]
    assert len(timing.fallback_runs) == 1


def test_non_ptp_camera_dio_split_rec_counter_restart(tmp_path, caplog):
    """As above, but the Trodes counter starts over in the second .rec file:
    a frame's PosTimestamp could then be a packet of either file, so its
    arrival time, which anchors the frames to the pulses, is unknown. Leave
    the camera out rather than fail in np.digitize."""
    session = _camera_dio_session(
        tmp_path,
        rec_pauses=[(200.0, 205.0)],
        split_rec_after_pause=0,
        counter_restarts_at_split=True,
    )
    _assert_camera_is_left_out(
        tmp_path,
        caplog,
        session,
        rf"{DIO_STEM}.1{HW_SYNC_SUFFIX}: the Trodes counter decreases at 1 "
        r"packet\(s\) of the run .* \(an epoch split across .rec files whose "
        "counter starts over\\)",
    )


def _with_camera_dio_channels(nwbfile, channels):
    """A copy of a `_camera_dio_session` NWB file (its epoch, camera device
    and behavior module) whose camera DIO channels are `channels`, rising
    edge times (seconds) by name, in that order."""
    copy = mock_NWBFile()
    epoch = nwbfile.epochs.to_dataframe().iloc[0]
    copy.add_epoch(start_time=epoch.start_time, stop_time=epoch.stop_time)
    copy.create_device(name="camera_device 0")
    copy.create_processing_module(name="behavior", description="behavior")
    events = BehavioralEvents(name="behavioral_events")
    for name, rising in channels.items():
        events.add_timeseries(_camera_ticks(name, rising))
    copy.processing["behavior"].add(events)
    return copy


def _own_camera_ticks(nwbfile):
    """Rising edge times (seconds) of a `_camera_dio_session`'s camera DIO
    channel."""
    series = nwbfile.processing["behavior"]["behavioral_events"]["camera ticks"]
    return np.asarray(series.timestamps)[np.asarray(series.data) == 1]


@pytest.mark.parametrize("own_first", [True, False], ids=["own_first", "own_last"])
def test_non_ptp_camera_dio_two_channels_picks_the_cameras(tmp_path, own_first):
    """Two camera DIO channels pulse during the epoch: the camera's own, and
    another camera's that started 3 s later (its pulse train has no gap where
    this camera restarted, so this camera's frames cannot be anchored to it).
    Whatever their order in the NWB file, the frames are matched to their own
    channel's pulses, in position and in video."""
    session = _camera_dio_session(tmp_path, minutes=2.0)
    pulse, exposure = session[4:6]
    own = _own_camera_ticks(session[0])
    channels = [("camera ticks 1", own), ("camera ticks 2", own + 3.0)]
    nwbfile = _with_camera_dio_channels(
        session[0], dict(channels if own_first else channels[::-1])
    )
    _, times, frame_ind = _time_camera_dio_session(tmp_path, (nwbfile, *session[1:]))
    _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind)


@pytest.mark.parametrize(
    "extra_pauses_s, reason",
    [
        ((0.0, 0.0), "its frames match the pulses of 2 of them"),
        ((0.008, 0.012), "its frames match the pulses of none of them"),
    ],
    ids=["both_match", "both_another_cameras"],
)
def test_non_ptp_camera_dio_two_channels_ambiguous_raises(
    tmp_path, extra_pauses_s, reason
):
    """Two camera DIO channels pulse during the epoch, and the camera's frames
    match the pulses of both (they paused for the same time), or both
    are other cameras' (which paused for another time): the metadata names
    the wrong channels, which the user can change, so raise naming the epoch,
    the camera file and the channels."""
    session = _camera_dio_session(tmp_path, minutes=2.0)
    nwbfile, metadata, session_df, kwargs, *_ = session
    own = _own_camera_ticks(nwbfile)
    names = ["camera ticks A", "camera ticks B"]
    nwbfile = _with_camera_dio_channels(
        nwbfile,
        {
            name: _other_cameras_ticks(own, extra_s)
            for name, extra_s in zip(names, extra_pauses_s)
        },
    )
    with pytest.raises(ValueError, match=reason) as error:
        _add_non_ptp_position(nwbfile, metadata, session_df, kwargs)
    message = str(error.value)
    assert message.startswith("Epoch 1: 2 of 2 camera DIO channels")
    assert f"{DIO_STEM}.1{HW_SYNC_SUFFIX}" in message
    assert "cannot tell which channel triggers the camera" in message
    assert all(name in message for name in names)


def test_non_ptp_camera_dio_only_another_cameras_channel_raises(tmp_path):
    """The only camera DIO channel is another camera's, which paused 12 ms
    longer: the user can name the right one, so raise saying so."""
    session = _camera_dio_session(tmp_path, minutes=2.0)
    nwbfile, metadata, session_df, kwargs, *_ = session
    other = _other_cameras_ticks(_own_camera_ticks(nwbfile), 0.012)
    nwbfile = _with_camera_dio_channels(nwbfile, {"camera ticks": other})
    with pytest.raises(ValueError, match="are not this camera's.*Check that the"):
        _add_non_ptp_position(nwbfile, metadata, session_df, kwargs)


@pytest.mark.parametrize("other_camera", [False, True], ids=["alone", "with_other"])
@pytest.mark.parametrize("step_s", [0.005, -0.005])
def test_non_ptp_counter_moves_in_timing_pause(tmp_path, step_s, other_camera):
    """The Trodes counter jumps against SysClock inside the timing pause, so the
    camera's own pulses are off its clock across it. With the jump taken out they
    agree: the frames get their own pulses, with a warning."""
    session = _camera_dio_session(
        tmp_path, minutes=2.0, rec_pauses=[(-0.3, -0.29)], time_base_steps=[step_s]
    )
    pulse, exposure = session[4:6]
    if other_camera:
        own = _own_camera_ticks(session[0])
        other = _other_cameras_ticks(own, 0.012)
        channels = {"camera ticks 1": other, "camera ticks 2": own}
        session = (_with_camera_dio_channels(session[0], channels), *session[1:])
    camera_timing, times, frame_ind = _time_camera_dio_session(tmp_path, session)
    _assert_frames_get_their_pulses(times, pulse, exposure, frame_ind)
    (timing,) = camera_timing.values()
    assert "moves by up to 5.0 ms against SysClock" in timing.offset_warning


@pytest.mark.parametrize(
    "step_s, extra_pause_s",
    [
        pytest.param(0.005, 0.012, id="still_off_without_the_jump"),
        pytest.param(0.0009, 0.0008, id="jump_too_small_to_explain_it"),
    ],
)
def test_non_ptp_counter_moves_but_another_cameras_channel_raises(
    tmp_path, step_s, extra_pause_s
):
    """A jump of the counter in the timing pause does not make another camera's
    channel pass for this camera's."""
    nwbfile, metadata, session_df, kwargs, *_ = _camera_dio_session(
        tmp_path, minutes=2.0, rec_pauses=[(-0.3, -0.29)], time_base_steps=[step_s]
    )
    other = _other_cameras_ticks(_own_camera_ticks(nwbfile), extra_pause_s)
    nwbfile = _with_camera_dio_channels(nwbfile, {"camera ticks": other})
    with pytest.raises(ValueError, match="are not this camera's"):
        _add_non_ptp_position(nwbfile, metadata, session_df, kwargs)


@pytest.mark.parametrize("n_others", [1, 2])
def test_non_ptp_own_channel_without_enough_ticks_leaves_out_its_camera(
    tmp_path, caplog, n_others
):
    """The camera's own channel is named but has too few ticks in the epoch, and
    other cameras' channels are active: the names are right, so the camera is
    left out instead of stopping the conversion."""
    session = _camera_dio_session(tmp_path, minutes=2.0)
    own = _own_camera_ticks(session[0])
    channels = {"camera ticks 1": own[:20]}
    for i in range(n_others):
        channels[f"camera ticks {i + 2}"] = _other_cameras_ticks(own, 0.012 + 0.004 * i)
    nwbfile = _with_camera_dio_channels(session[0], channels)
    _assert_camera_is_left_out(
        tmp_path,
        caplog,
        (nwbfile, *session[1:]),
        "none of them .'camera ticks 1': only 40 ticks in the epoch; "
        "'camera ticks 2': .* are not this camera's",
    )


def _other_cameras_ticks(own, extra_pause_s):
    """Rising edges of another camera at the same rate as `own`'s, paused
    `extra_pause_s` longer at the timing pause."""
    other = own + 0.004
    other[N_PRE_PAUSE:] += extra_pause_s
    return other


@pytest.mark.parametrize("own_first", [True, False], ids=["own_first", "own_last"])
@pytest.mark.parametrize(
    "extra_pause_s, extra_edge", [(0.008, False), (0.0006, False), (0.008, True)]
)
def test_non_ptp_camera_dio_two_cameras_restart_together(
    tmp_path, own_first, extra_pause_s, extra_edge
):
    """Two cameras at the same rate, each with its own channel, restart at the
    timing pause: both pulse trains have a gap there and can be counted from
    it, but only the camera's own agrees with its clock across the pause. It
    is used even if the other is only 0.6 ms off, or it has an extra edge."""
    session = _camera_dio_session(tmp_path, minutes=2.0)
    nwbfile, metadata, session_df, kwargs, pulse, exposure, _ = session
    own = _own_camera_ticks(nwbfile)
    other = _other_cameras_ticks(own, extra_pause_s)
    if extra_edge:
        own = np.sort(np.append(own, own[N_PRE_PAUSE] + 30.010))
    channels = [("camera ticks 1", own), ("camera ticks 2", other)]
    nwbfile = _with_camera_dio_channels(
        nwbfile, dict(channels if own_first else channels[::-1])
    )
    _add_non_ptp_position(nwbfile, metadata, session_df, kwargs)
    _, times = _frame_times(nwbfile)
    np.testing.assert_array_equal(times, pulse[N_PRE_PAUSE:])


def test_non_ptp_camera_dio_defective_own_channel_is_not_replaced(tmp_path, caplog):
    """The camera's own channel cannot be matched (its pulses jump 12 ms after
    a minute): leave the camera out, rather than time the frames by the other
    camera's."""
    session = _camera_dio_session(tmp_path, minutes=3.0)
    nwbfile = session[0]
    own = _own_camera_ticks(nwbfile)
    other = _other_cameras_ticks(own, 0.008)
    own[own > own[N_PRE_PAUSE] + 90] += 0.012
    nwbfile = _with_camera_dio_channels(
        nwbfile, {"camera ticks 1": own, "camera ticks 2": other}
    )
    session = (nwbfile, *session[1:])
    _assert_camera_is_left_out(
        tmp_path, caplog, session, "its frames match the pulses of none of them"
    )


def test_match_camera_dio_channel_single_channel():
    """With one camera DIO channel in the epoch, its match is returned, or its
    own error raised, whatever its offset across the timing pause."""
    channels = {"camera ticks": np.arange(200.0)}
    kwargs = {"epoch": 1, "camera_filepath": "camera.cameraHWSync"}
    match = _match_camera_dio_channel(channels, {}, lambda pulses: pulses, **kwargs)
    assert match is channels["camera ticks"]

    def no_match(pulses):
        raise ValueError("no pulse")

    with pytest.raises(ValueError, match="^no pulse$"):
        _match_camera_dio_channel(channels, {}, no_match, **kwargs)


def test_frame_count_runs_wrap_or_restart():
    """The 16-bit frame counter wraps from 65535 to 1 within a run (the camera
    clock advances one frame period), and restarts at 1 in a new run (the
    camera clock advances by the gap): the frame count is unwrapped within
    runs only."""
    period = 0.01
    count = np.concatenate((np.arange(65530, 65536), np.arange(1, 6), np.arange(1, 4)))
    hw = np.concatenate(
        (np.arange(11) * period, 10 * period + 0.6 + np.arange(3) * period)
    )
    run, unwrapped, frame_period, _ = _frame_count_runs(count, hw, "a")
    np.testing.assert_array_equal(run, [0] * 11 + [1] * 3)
    np.testing.assert_array_equal(
        unwrapped, np.concatenate((np.arange(65530, 65541), np.arange(1, 4)))
    )
    assert frame_period == pytest.approx(period)
    # a restart from 40000, not 65535: still a new run
    count[:6] = np.arange(39995, 40001)
    run, unwrapped, _, _ = _frame_count_runs(
        count, hw + np.where(np.arange(14) > 5, 0.6, 0), "a"
    )
    np.testing.assert_array_equal(run, [0] * 6 + [1] * 5 + [2] * 3)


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


def _late_delivery_session(late_s, *, is_gradual):
    """10 min of a 12.6 Hz PTP camera whose frames arrive late for ``late_s``.

    Real case: 20230609_SC38_10_h1, camera 2, from frames 602756 and 603183.
    The recording computer stalls 2 s, drops 21 frames, and receives the next
    ones 0.25 s late, until it catches up, at once or gradually.
    """
    frame_s, first_late = 0.0792246, 3000
    frame_count = np.arange(7600)
    frame_count[first_late + 6 :] += 21  # dropped by the recording computer
    truth = T0 + 1 + frame_count * frame_s
    lag, _ = _one_sided_lag(
        np.random.default_rng(38), len(truth), 0.1, 0.006, base_s=0.094
    )
    stall = slice(first_late, first_late + 6)
    lag[stall] += 2.0 - np.arange(6) * frame_s
    since_stall = truth - truth[first_late]
    is_late = (since_stall > 0) & (since_stall < late_s)
    is_late[stall] = False
    lag[is_late] += 0.25 * (1 - since_stall[is_late] / late_s if is_gradual else 1.0)
    return truth, lag, is_late, frame_count


@pytest.mark.parametrize("is_gradual", [False, True])
@pytest.mark.parametrize("late_s", [8.0, 24.0])
def test_ptp_late_delivery_is_not_a_clock_step(late_s, is_gradual):
    """Frames that arrive late for seconds, then on time again, as after a
    stall of the recording computer that also drops frames, are not a step of
    the camera clock: it advances by the frame period times the frame count
    throughout. Every frame keeps its HWTimestamp. 24 s is the longest late
    delivery in the lab's PTP camera files (20250829_SC115_07_s4)."""
    truth, lag, is_late, frame_count = _late_delivery_session(
        late_s, is_gradual=is_gradual
    )
    summary, timing, _, hw_s, _ = _synthetic_session(
        lag, truth=truth, frame_count=frame_count
    )
    # late enough to be off PTP time if taken for a clock step
    raw_offset = hw_s - summary.rec_time
    assert np.median(raw_offset[is_late][:20]) < WINDOW[0]
    assert not summary.segment.any()
    assert not summary.is_bad.any()
    assert timing.action == "none"
    np.testing.assert_array_equal(timing.frame_timestamps, _hw_read_back(hw_s))


@pytest.mark.parametrize(
    "counter_start, camera_start_s",
    [
        # the counter wraps 1 s after the .rec's last packet
        (2**32 - 61 * FS, 1.0),
        # the camera starts before the .rec, whose counter wraps 30 s in
        (2**32 - 30 * FS, -5.0),
        # the counter wraps between the camera's start and the .rec's
        (FS, -5.0),
    ],
)
def test_ptp_frames_outside_rec_near_counter_wrap(counter_start, camera_start_s):
    """Cameras run before and after the .rec. A frame outside it is timed from
    the nearer end of the .rec, also if the counter wraps in between."""
    ticks = np.arange(0, 60 * FS, PACKET_TICKS)
    sample_count = ((ticks + counter_start) % 2**32).astype(np.uint32)
    rec_clock = _fake_rec_clock({"a.rec": (sample_count, T0 + ticks / FS)})
    truth = T0 + camera_start_s + np.arange(68 * 30) / 30
    arrival_ticks = np.round((truth + CAMERA_LAG_S - T0) * FS).astype(np.int64)
    summary, timing = _check_camera(
        _camera_frames(truth, (arrival_ticks + counter_start) % 2**32),
        rec_clock,
        slice(0, len(ticks)),
    )
    np.testing.assert_allclose(
        summary.rec_time, T0 + arrival_ticks / FS, rtol=0, atol=1e-5
    )
    assert timing.action == "none"


def test_ptp_frames_outside_rec_ignore_counter_stops():
    """The counter's rate, for frames after the last packet, leaves out the
    times the counter stood still (10 s here, in a .rec pause)."""

    def counter(time):
        since_start = time - T0
        return np.round((since_start - np.clip(since_start - 20, 0, 10)) * FS)

    truth = T0 + 1 + np.arange(150 * 30) / 30
    is_held = (truth > T0 + 19.8) & (truth < T0 + 30.2)
    truth = truth[~is_held]
    summary, timing, _, hw_s, _ = _synthetic_session(
        CAMERA_LAG_S,
        truth=truth,
        frame_count=1 + np.round((truth - truth[0]) * 30).astype(int),
        counter=counter,
        # recorded except for the pause and after 60 s
        packet_clock=lambda time: (
            ((time < T0 + 20) | (time > T0 + 30)) & (time < T0 + 60),
            time,
        ),
    )
    np.testing.assert_allclose(
        summary.rec_time, truth + CAMERA_LAG_S, rtol=0, atol=0.0015
    )
    assert timing.action == "none"


@pytest.mark.parametrize("seed", range(3))
def test_ptp_clock_rate_not_extrapolated_from_a_few_seconds(seed):
    """Frames arrive for 2 s after a camera restart, then the stream stops for
    an hour while the camera, on PTP time, runs on. The rate fitted to 2 s of
    jittery arrival times is off by far more than two clocks differ, so it is
    not used for the hour: every frame keeps its HWTimestamp."""
    before = T0 + 1 + np.arange(1200) / 30
    after = before[-1] + 1 + np.arange(3602 * 30) / 30
    truth = np.concatenate((before, after))
    lag, _ = _one_sided_lag(np.random.default_rng(seed), len(truth), 0.1, 0.030)
    summary, timing, _, hw_s, _ = _synthetic_session(
        lag,
        truth=truth,
        frame_count=np.concatenate((np.arange(1200), np.arange(len(after)) % 65535))
        + 1,
        # the counter stops with the stream
        counter=lambda time: _true_counter(np.minimum(time, after[0] + 2)),
        packet_clock=lambda time: (time < after[0] + 2, time),
    )
    np.testing.assert_allclose(summary.offset_s[-1], -CAMERA_LAG_S, atol=0.005)
    assert timing.action == "none"
    np.testing.assert_array_equal(timing.frame_timestamps, _hw_read_back(hw_s))


def test_ptp_camera_clock_at_zero_is_untimed():
    """A camera that reports no HWTimestamp (0 for every frame) has no clock to
    time its frames with: they get no times."""
    _, timing, _, _, _ = _synthetic_session(
        CAMERA_LAG_S, camera_offset_s=-(T0 + 1 + np.arange(3000) / 30)
    )
    assert timing.action == "untimed"
    assert np.isnan(timing.frame_timestamps).all()


def _check_late_frames_keep_camera_clock(timing, hw_s, late_runs):
    """Every frame keeps its HWTimestamp, and the runs of late frames (first
    and last frame) are listed as unchecked."""
    np.testing.assert_array_equal(timing.frame_timestamps, _hw_read_back(hw_s))
    assert timing.n_bad == 0
    runs = timing.fallback_runs
    assert list(zip(runs.start_frame, runs.stop_frame, strict=True)) == late_runs
    assert set(runs.reason) == {"late_arrival"}
    assert set(runs.method) == {"ptp_unchecked"}


@pytest.mark.parametrize("late_s", [8.0, 24.0, 50.0])
@pytest.mark.parametrize("side", ["end", "start"])
def test_ptp_late_arrival_until_camera_stops_or_from_its_start(side, late_s):
    """Frames that arrive 0.4 s late until the camera file ends (or from its
    start) look like a step of the camera clock hidden by a stall, but the
    camera clock is continuous. Real case: 20230912_SC1001_11_h1, camera 1,
    frames 10705-10841, late until the camera restarts."""
    n_frames, n_late = 6000, int(late_s * 30)
    late = slice(n_frames - n_late, None) if side == "end" else slice(0, n_late)
    lag, _ = _one_sided_lag(np.random.default_rng(1001), n_frames, 0.1, 0.006)
    lag[late] += 0.4
    _, timing, _, hw_s, _ = _synthetic_session(lag, n_frames)
    first, last = np.arange(n_frames)[late][[0, -1]].tolist()
    _check_late_frames_keep_camera_clock(timing, hw_s, [(first, last)])


def test_position_tracking_without_camera_file():
    """An epoch with position tracking but no .cameraHWSync file has no position."""
    files = pd.DataFrame(
        {
            "epoch": [1],
            "file_extension": [".videoPositionTracking"],
            "full_path": ["20230622_sample_01_a1.1.videoPositionTracking"],
        }
    )
    assert _get_position_filepaths(files, 1) is None


def _camera_restarts(n_frames_per_run, gap_s, burst_s=0.45):
    """A 30 Hz camera that restarts, `gap_s` after each run of frames. The
    first frames after each start arrive 2 ms apart, `burst_s` late at first.
    Returns the frames' times, lags and counts."""
    truth, lag, frame_count = [], [], []
    start = T0 + 1
    for n_frames in n_frames_per_run:
        since_start = np.arange(n_frames) / 30
        truth.append(start + since_start)
        lag.append(CAMERA_LAG_S + np.maximum(burst_s - since_start * 0.94, 0))
        frame_count.append(np.arange(1, n_frames + 1))
        start = truth[-1][-1] + gap_s
    return tuple(np.concatenate(x) for x in (truth, lag, frame_count))


@pytest.mark.parametrize("first_count", [1, 40_000])
def test_ptp_short_camera_restarts_keep_camera_clock(first_count):
    """Two camera restarts 13 frames apart: each run holds only the frames that
    arrive late after a start, so all of it is late. Real case:
    20230909_SC1000_01_s1, camera 2, frames 39595-39620. A restart after more
    than half of the 16-bit frame counter's values is not one of its wraps."""
    truth, lag, frame_count = _camera_restarts([3000, 13, 13, 3000], gap_s=5.0)
    frame_count[:3000] += first_count - 1
    _, timing, _, hw_s, _ = _synthetic_session(
        lag, truth=truth, frame_count=frame_count
    )
    _check_late_frames_keep_camera_clock(timing, hw_s, [(3000, 3012), (3013, 3025)])


def test_ptp_short_wrong_clock_before_a_clock_step_is_fallback():
    """A camera clock 0.9 s behind for the first 35 s, then stepped to PTP
    time: the clock's own step shows that it was wrong, short as it was, also
    for the frames before the timing pause. Real case: 20240605_SC59_01_s1,
    camera 2, frames 0-398."""
    truth, lag, frame_count = _camera_restarts([5, 4000], gap_s=0.54, burst_s=0)
    n_wrong = 5 + 35 * 30
    offset = np.zeros(len(truth))
    offset[:n_wrong] = -0.9
    _, timing, _, _, _ = _synthetic_session(
        lag, truth=truth, frame_count=frame_count, camera_offset_s=offset
    )
    assert timing.n_bad == n_wrong
    np.testing.assert_allclose(timing.frame_timestamps, truth, rtol=0, atol=0.002)


def test_ptp_late_frames_after_restart_do_not_tilt_the_line():
    """In a camera run of 1.3 s, the late frames after the restart are a good
    part of all: a line with a free slope follows them, and puts frames that
    arrived on time off PTP time. Real case: 20240613_SC72_02_r1, camera 1,
    frames 27010-27087."""
    truth, lag, frame_count = _camera_restarts([3000, 40, 3000], gap_s=4.0)
    lag += np.random.default_rng(72).uniform(0, 0.004, len(lag))
    summary, timing, _, hw_s, _ = _synthetic_session(
        lag, truth=truth, frame_count=frame_count
    )
    np.testing.assert_allclose(summary.offset_s, -CAMERA_LAG_S, atol=0.010)
    assert timing.action == "none"
    np.testing.assert_array_equal(timing.frame_timestamps, _hw_read_back(hw_s))


def test_ptp_latency_from_nearest_run_on_ptp_time(caplog):
    """The camera's latency changes when it restarts (from 104 to 52 ms). The
    frames in 1970 before it locks to PTP time get the latency of the run they
    are in, not the file's median, which would put them after the first frames
    on PTP time. Real case: 20230911_SC1000_07_s4, camera 2."""
    truth, lag, frame_count = _camera_restarts([3000, 6000], gap_s=4.0, burst_s=0)
    lag[:3000] += 0.052
    offset = np.zeros(len(truth))
    offset[:1000] = 100.0 - T0
    with caplog.at_level(logging.WARNING, logger="convert"):
        _, timing, _, _, _ = _synthetic_session(
            lag, truth=truth, frame_count=frame_count, camera_offset_s=offset
        )
    assert "from the .rec clock minus 102 ms camera latency" in caplog.text
    assert timing.n_bad == 1000
    np.testing.assert_allclose(timing.frame_timestamps, truth, rtol=0, atol=0.002)
    np.testing.assert_allclose(timing.fallback_runs.latency, -0.102, atol=0.002)


@pytest.mark.parametrize("n_slow", [9, 1000])
def test_ptp_frame_rate_changes_at_camera_restart(n_slow):
    """A camera restarts at another frame rate (49 instead of 11 Hz). Its
    frames are not each a step of the camera clock, so a few that arrive late
    are not off PTP time. Real case: 20260522_SC142_03_s2, camera 1."""
    slow = T0 + 1 + np.arange(n_slow) * 0.0904
    fast = slow[-1] + 1 + np.arange(6000) * 0.02038
    truth = np.concatenate((slow, fast))
    frame_count = np.concatenate((np.arange(n_slow), np.arange(6000))) + 1
    lag, _ = _one_sided_lag(np.random.default_rng(142), len(truth), 0.1, 0.006)
    lag[n_slow - 7 : n_slow - 4] += [0.4, 0.31, 0.22]
    summary, timing, _, hw_s, _ = _synthetic_session(
        lag, truth=truth, frame_count=frame_count
    )
    np.testing.assert_array_equal(
        np.flatnonzero(np.diff(summary.segment)) + 1, [n_slow]
    )
    assert timing.action == "none"
    np.testing.assert_array_equal(timing.frame_timestamps, _hw_read_back(hw_s))


def test_ptp_table_row_uses_the_run_s_frame_interval():
    """A camera restarts at 11 instead of 49 Hz with its clock 2 s ahead: its
    slow run is one row of the table, not one per frame, and counts in full."""
    fast = T0 + 1 + np.arange(6000) * 0.02038
    slow = fast[-1] + 1 + np.arange(1000) * 0.0904
    truth = np.concatenate((fast, slow))
    _, timing, _, _, _ = _synthetic_session(
        CAMERA_LAG_S,
        truth=truth,
        frame_count=np.concatenate((np.arange(6000), np.arange(1000))) + 1,
        camera_offset_s=np.where(truth < slow[0], 0.0, 2.0),
    )
    (row,) = timing.fallback_runs.itertuples()
    assert (row.start_frame, row.stop_frame) == (6000, 6999)
    assert timing.fallback_seconds == pytest.approx(1000 * 0.0904, abs=0.01)
    assert row.stop_time - row.start_time == pytest.approx(1000 * 0.0904, abs=0.01)


def test_ptp_short_run_far_behind_is_not_late():
    """A camera 40 s behind for a short run before it restarts on PTP time:
    no frame is delivered that late, so its clock was wrong."""
    truth, lag, frame_count = _camera_restarts([600, 3000], gap_s=5.0, burst_s=0)
    offset = np.zeros(len(truth))
    offset[:600] = -40.0
    _, timing, _, _, _ = _synthetic_session(
        lag, truth=truth, frame_count=frame_count, camera_offset_s=offset
    )
    assert timing.n_bad == 600
    np.testing.assert_allclose(timing.frame_timestamps, truth, rtol=0, atol=0.002)


@pytest.mark.parametrize("behind_s", [0.5, 5.0])
def test_ptp_wrong_clock_until_a_clock_step_is_not_late(behind_s):
    """The camera clock falls behind, hidden by a stall of the same size, and
    steps back to PTP time 30 s later. The frames in between look delivered late
    until their segment ends, but the clock's own step there shows that it was
    wrong."""
    truth = T0 + 1 + np.arange(9000) / 30
    truth[6000:] += behind_s  # the stall
    offset = np.zeros(9000)
    offset[6000:6900] = -behind_s
    _, timing, _, _, _ = _synthetic_session(
        CAMERA_LAG_S, truth=truth, camera_offset_s=offset
    )
    assert timing.n_bad == 900
    np.testing.assert_allclose(timing.frame_timestamps, truth, rtol=0, atol=0.002)


def test_ptp_far_behind_until_camera_stops_is_not_late():
    """A camera clock that falls 40 s behind, hidden by a stall, for the last
    30 s of the file: no frame is delivered that late, so its clock was wrong."""
    truth = T0 + 1 + np.arange(6000) / 30
    truth[5100:] += 40
    offset = np.zeros(6000)
    offset[5100:] = -40.0
    _, timing, _, _, _ = _synthetic_session(
        CAMERA_LAG_S, truth=truth, camera_offset_s=offset
    )
    assert timing.n_bad == 900
    np.testing.assert_allclose(timing.frame_timestamps, truth, rtol=0, atol=0.002)


def test_ptp_frozen_frames_among_late_ones_are_one_row():
    """Frames without an own arrival time (repeated ``PosTimestamp``) among
    late ones are late too: they do not split the table's row."""
    lag = np.full(6000, CAMERA_LAG_S)
    lag[-900:] += 0.4
    _, timing, _, hw_s, _ = _synthetic_session(lag, 6000, frozen=range(5200, 5900, 100))
    _check_late_frames_keep_camera_clock(timing, hw_s, [(5100, 5999)])


def _shifted_session(case):
    """A camera whose clock, or delay, shifts within the valid window."""
    n_frames = 6000
    truth = T0 + 1 + np.arange(n_frames) / 30
    lag, _ = _one_sided_lag(np.random.default_rng(80), n_frames, 0.1, 0.006)
    offset, frame_count = np.zeros(n_frames), None
    if case == "clock_step":  # 20241002_SC80_08_h1, camera 1: 50 ms at frame 594
        offset[:1000] = -0.05
    elif case == "restart":  # 20230910_SC1000_01_s1, camera 2
        truth[1000:] += 5
        lag[:1000] += 0.05
        frame_count = np.concatenate((np.arange(1000), np.arange(5000))) + 1
    elif case == "drift":
        offset = np.linspace(0, -0.08, n_frames)
    elif case == "ahead":  # 20250820_SC123_01_s1: 21 ms, all along
        offset[:] = CAMERA_LAG_S + 0.021
    return _synthetic_session(
        lag, truth=truth, camera_offset_s=offset, frame_count=frame_count
    )


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        (
            "clock_step",
            "shifts by 50 ms within the file (-102 to -52 ms), mostly at frame 1000",
        ),
        ("restart", "mostly at frame 1000, where the camera restarted"),
        ("drift", "shifts by 80 ms within the file (-132 to -52 ms), gradually"),
        ("ahead", "is up to 19 ms after the frames' arrival"),
    ],
)
def test_ptp_offset_shift_in_window_warns(caplog, case, expected):
    """Within the window, a shift is a wrong clock or a changed delay, and a
    camera time after the frame's arrival a wrong clock: the times are kept, with
    a warning in the log and in the NWB file, and the summary does not say that
    all is well."""
    with caplog.at_level(logging.INFO, logger="convert"):
        _, timing, _, hw_s, _ = _shifted_session(case)
        report_camera_timing({"a.cameraHWSync": timing}, logging.getLogger("convert"))
    np.testing.assert_array_equal(timing.frame_timestamps, _hw_read_back(hw_s))
    assert timing.action == "none"
    assert timing.fallback_runs.empty
    assert [r.levelname for r in caplog.records] == ["WARNING"] * 2
    for record in caplog.records:
        assert expected in record.message
        assert "The camera clock times are kept." in record.message
        assert FALLBACK_TABLE not in record.message
    # marked in the NWB file too, in the position and video series descriptions
    assert _describe("Video", timing) == f"Video. {timing.offset_warning}"
    raise_on_ptp_mismatch({"a.cameraHWSync": timing})


@pytest.mark.parametrize("shift_s", [0.0, 0.02])
def test_ptp_small_offset_shift_does_not_warn(shift_s):
    """Delays vary by some ms within a file, more after a restart, whose first
    half second of frames is late."""
    truth, lag, frame_count = _camera_restarts([3000, 6000], gap_s=4.0)
    lag[3000:] += shift_s
    _, timing, _, _, _ = _synthetic_session(lag, truth=truth, frame_count=frame_count)
    assert timing.offset_warning == ""
    assert _describe("Video", timing) == "Video"


def test_ptp_frames_long_after_rec_not_compared():
    """A camera that runs on for hours after the .rec's last packet: the
    counter drifts from SysClock, so arrival times extrapolated that far say
    nothing. Real case: 20260210_SC137_05_h2 (15 h)."""
    n_frames = 30 * 7200
    drift = 5e-5

    _, timing, _, hw_s, _ = _synthetic_session(
        CAMERA_LAG_S,
        truth=T0 + 1 + np.arange(n_frames) / 30,
        # the counter runs fast after the .rec, whose last packet is at 600 s
        counter=lambda time: np.round(
            (time - T0 + drift * np.maximum(time - T0 - 600, 0)) * FS
        ),
        packet_clock=lambda time: (time < T0 + 600, time),
    )
    assert timing.action == "none"
    np.testing.assert_array_equal(timing.frame_timestamps, _hw_read_back(hw_s))


def test_ptp_small_lasting_arrival_step_is_a_clock_step():
    """Real case: 20251114_SC131_05_s3, camera 1, frame 8377: frames arrive
    18 ms later, 35 ms a few seconds after, and stay late. Barely more than the
    smallest step looked for, but the arrival times never return to their level,
    so it is not late delivery and the segment is split there."""
    n_frames, first_rise, second_rise = 9000, 4500, 4680  # 6 s apart
    rng = np.random.default_rng(131)
    lag = CAMERA_LAG_S + rng.uniform(0, 0.002, n_frames)
    lag[first_rise:] += 0.018
    lag[second_rise:] += 0.017
    summary, timing, _, _, _ = _synthetic_session(lag, n_frames)
    (split,) = np.flatnonzero(np.diff(summary.segment)) + 1
    assert first_rise <= split <= second_rise
    assert timing.action == "none"


def test_ptp_arrival_time_step_splits_slewed_clock():
    """Real case: 20250923_SC127 epoch 4 (non-PTP, the same signature):
    the .rec time base steps by 0.1 s where the Trodes counter advances
    without SysClock, while the camera clock is slewed (segment slopes
    0.99977-1.00039). Here the frames' arrival times step 0.1 s later
    halfway through 5 min of a camera clock drifting 390 ppm, with one-sided
    jitter. One line through both sides would leave them about 50 ms off;
    the segment is split at the step and not elsewhere, and every frame is
    within a few ms of its side's line."""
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
    )
    np.testing.assert_array_equal(summary.segment, np.arange(n_frames) >= step_frame)
    # arrival time minus the segment's line
    residual = summary.rec_time - (hw_s - summary.offset_s)
    print(
        f"arrival minus line: {residual.min() * 1e3:.2f} to {residual.max() * 1e3:.2f} ms"
    )
    assert np.max(np.abs(residual)) < 0.003
    assert timing.action == "none"


@pytest.mark.parametrize(
    "transition_s, step_s, expected_split",
    [
        # as SC127 20250923 epoch 4, frames 33,537-33,542, scaled to a 0.1 s
        # step: the transition frames are 33-80 ms above the old level
        ([0.033, 0.080, 0.069, 0.072], 0.1, 3000),
        # the .rec time base steps back: 20-70 ms below the old level
        ([-0.020, -0.045, -0.040, -0.070], -0.1, 2996),
    ],
    ids=["up", "down"],
)
def test_ptp_arrival_time_step_transition_goes_to_lower_level(
    transition_s, step_s, expected_split
):
    """Real case: 20250923_SC127 epoch 4 (non-PTP). Around a 0.1 s step of
    the .rec time base, four frames' arrival times minus camera clock lie
    between the two levels. Frames only arrive late, so they belong with the
    lower level: the segment is split at the first frame on the new level
    for a step up, or at the first frame off the old level for a step down,
    and no comparable frame's time on its segment's line (the time a frame
    timed from the .rec clock gets) is after its arrival time by more than
    the jitter (2 ms, plus up to 1 ms to the next packet)."""
    # each side longer than a late delivery
    n_frames, first_transition = 6000, 2996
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
        lag, n_frames, packet_clock=packet_clock
    )
    split = np.flatnonzero(np.diff(summary.segment)) + 1
    # time on the segment's line minus arrival time
    late_s = (hw_s - summary.offset_s - summary.rec_time)[summary.is_comparable]
    print(f"split at {split}; line minus arrival up to {late_s.max() * 1e3:.2f} ms")
    np.testing.assert_array_equal(split, [expected_split])
    assert late_s.max() < 0.003
    assert timing.action == "none"


def test_ptp_stale_arrival_before_pause_keeps_camera_clock(caplog):
    """Real case: 20260914_James epoch 6, camera 1 (frame period 40.8 ms).
    Frames 1-104 repeat frame 0's PosTimestamp (the .rec counter was frozen),
    whose packet is 8.47 s before frame 0's camera clock: frame 0's arrival
    time is stale too, so no frame of the run is compared. Frames 0-6 are
    then a camera clock segment with no compared frame (at frame 7 the frame
    counter restarts and the camera clock steps 0.533 s), before the
    acquisition timing pause at frame 110, so position drops them: they keep
    their HWTimestamp unchecked, with an 'outside_rec' / 'ptp_unchecked'
    row and one warning. The frames from 7 on are checked as before and on
    PTP time."""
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
    runs = timing.fallback_runs
    assert list(zip(runs.start_frame, runs.stop_frame)) == [(0, 6)]
    assert list(zip(runs.reason, runs.method)) == [("outside_rec", "ptp_unchecked")]
    assert runs.start_time.iloc[0] == timing.frame_timestamps[0]
    warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
    assert warnings == [
        "a.cameraHWSync: 7 frames keep their camera clock times unchecked: they "
        "have no .rec arrival time to check them against (they arrived outside "
        "the .rec recording). See intervals/camera_timing_fallback."
    ]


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


def _runs(method, reason, n_frames=3, latency=np.nan):
    """One fallback table row of `n_frames` frames."""
    return pd.DataFrame(
        {
            "start_frame": [0],
            "stop_frame": [n_frames - 1],
            "reason": [reason],
            "method": [method],
            "latency": [latency],
        }
    )


def _timing(action, **kwargs):
    fields = {
        "frame_timestamps": np.zeros(3),
        "fallback_runs": pd.DataFrame(columns=["start_frame", "stop_frame", "method"]),
        "action": action,
        "n_bad": 0,
        "fallback_seconds": 0.0,
        "n_stretches": 0,
        "first_frame_after_pause": None,
        "offset_warning": "",
    }
    return CameraTiming(**(fields | kwargs))


def test_report_camera_timing(caplog):
    partial = _timing(
        "partial_fallback",
        fallback_runs=_runs("rec_time_plus_latency", "clock_1970", latency=-0.1041),
        n_bad=81,
        frame_timestamps=np.zeros(1000),
        fallback_seconds=206.04,
        n_stretches=1,
    )
    whole = _timing(
        "untimed",
        frame_timestamps=np.full(3, np.nan),
        fallback_runs=_runs("untimed", "clock_1970"),
        n_bad=3,
    )
    not_checked = _timing(
        "not_checked",
        fallback_runs=_runs("ptp_unchecked", "outside_rec"),
    )
    timing = {
        "/data/a.1.videoTimeStamps.cameraHWSync": partial,
        "/data/b.1.videoTimeStamps.cameraHWSync": whole,
        "/data/c.1.videoTimeStamps.cameraHWSync": _timing("none"),
        "/data/d.1.videoTimeStamps.cameraHWSync": not_checked,
    }
    partial_line = (
        "a.1.videoTimeStamps.cameraHWSync: camera clock not on PTP time for "
        "206.0 s (8.1% of frames, 1 stretch); those frames are timed from the "
        ".rec clock minus 104 ms camera latency (typically within 1 ms; up to "
        "about 5 ms where the camera's latency drifts). See "
        "intervals/camera_timing_fallback."
    )
    whole_line = (
        "b.1.videoTimeStamps.cameraHWSync: camera clock not on PTP time for 3 "
        "frames, and fewer than 30 frames on PTP time to measure the camera's "
        "latency, so its frames cannot be timed to within 1 ms (by arrival at "
        "the recording computer they would be 40-100 ms late): its position is "
        "not written, and its video file is copied but not added to the NWB "
        "file. See intervals/camera_timing_fallback."
    )
    not_checked_line = (
        "d.1.videoTimeStamps.cameraHWSync: 3 frames keep their camera clock "
        "times unchecked: they have no .rec arrival time to check them against "
        "(they arrived outside the .rec recording). See "
        "intervals/camera_timing_fallback."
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


@pytest.mark.parametrize(
    "epoch_span, expected",
    [
        # timed frames inside the epoch: runs at the ends reach its packets
        ((4.0, 7.0), [(4.0, 5.0), (5.0, 6.0), (6.0, 7.0)]),
        # camera running before and after the .rec: the end runs stop at the
        # timed frames, never before they start
        ((5.5, 5.8), [(5.0, 5.0), (5.0, 6.0), (6.0, 6.0)]),
        # no .rec file
        ((np.nan, np.nan), [(np.nan, 5.0), (5.0, 6.0), (6.0, np.nan)]),
    ],
)
def test_untimed_runs_rows(epoch_span, expected):
    frame_timestamps = np.array([np.nan, np.nan, 5.0, np.nan, 6.0, np.nan])
    runs = _untimed_runs(
        frame_timestamps,
        np.isnan(frame_timestamps),
        reason="clock_1970",
        epoch_span=epoch_span,
    )
    assert list(zip(runs.start_frame, runs.stop_frame)) == [(0, 1), (3, 3), (5, 5)]
    np.testing.assert_array_equal(
        np.column_stack((runs.start_time, runs.stop_time)), expected
    )
