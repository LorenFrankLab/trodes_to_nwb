import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pynwb import NWBHDF5IO
from pynwb.behavior import Position

from trodes_to_nwb import convert, convert_rec_header, convert_yaml
from trodes_to_nwb.convert_position import (
    add_associated_video_files,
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
    parse_dtype,
    read_trodes_datafile,
    remove_acquisition_timing_pause_non_ptp,
    wrapped_digitize,
)
from trodes_to_nwb.data_scanner import get_file_info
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


def test_add_associated_video_files_ptp_uses_hw_timestamps(tmp_path):
    """With PTP, every frame's timestamp is the camera HWTimestamp."""
    metadata, _ = convert_yaml.load_metadata(
        data_path / "20230622_sample_metadata.yml", []
    )
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    convert_yaml.add_cameras(nwbfile, metadata)
    path_df = get_file_info(data_path)
    session_df = path_df[path_df.animal == "sample"]
    add_associated_video_files(nwbfile, metadata, session_df, str(tmp_path))
    for video_metadata in metadata["associated_video_files"]:
        stem = video_metadata["name"].rsplit(".", 1)[0]
        hw_sync = read_trodes_datafile(data_path / f"{stem}{HW_SYNC_SUFFIX}")
        expected = np.squeeze(hw_sync["data"]["HWTimestamp"]).astype(np.float64) / 1e9
        timestamps = nwbfile.processing["video_files"]["video"][
            video_metadata["name"]
        ].timestamps
        assert timestamps.dtype == np.float64
        assert timestamps.tobytes() == expected.tobytes()
