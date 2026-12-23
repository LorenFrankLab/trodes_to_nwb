"""Edge cases of the camera timing: which .rec packets, camera file and options
each frame's time comes from."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from trodes_to_nwb import convert, convert_position
from trodes_to_nwb.convert_position import (
    RecClock,
    _find_counter_wrap,
    _get_camera_timing,
    add_associated_video_files,
    add_position,
    compute_ptp_offsets,
    get_camera_timing,
    raise_on_ptp_mismatch,
    read_trodes_datafile,
)
from trodes_to_nwb.tests.test_convert import _convert_sample
from trodes_to_nwb.tests.test_convert_position import (
    CAMERA_LAG_S,
    FIRST,
    FRAME_TICKS,
    FS,
    SAMPLE_HW_SYNC,
    T0,
    TRUTH,
    WINDOW,
    _camera_file,
    _camera_frames,
    _check_camera,
    _epoch_span,
    _fake_rec_clock,
    _frame_times,
    _hw_read_back,
    _perturbed_session,
    _ptp_nwbfile,
    _runs,
    _shift_to_1970,
    _split_epoch_rec_clock,
    _synthetic_session,
    _timing,
    _to_1970,
    _write_camera_hw_sync,
    ptp_session,  # noqa: F401 (fixture)
)
from trodes_to_nwb.tests.utils import data_path

FRAME_S = FRAME_TICKS / FS


# --- create_nwbs options -----------------------------------------------------


class _StopConversion(Exception):
    """Ends a conversion once the calls under test were made."""


def test_disable_ptp_reaches_position_and_video(tmp_path, monkeypatch):
    """disable_ptp=True on a PTP recording: position and video are both timed
    without PTP, from the .rec samples, and the camera clock is not checked."""
    calls = {}

    def record_position(*args, **kwargs):
        calls["position"] = kwargs

    def record_video(*args, **kwargs):
        calls["video"] = kwargs
        raise _StopConversion

    def no_check(*args, **kwargs):
        raise AssertionError("the PTP camera check ran with disable_ptp=True")

    monkeypatch.setattr(convert, "add_position", record_position)
    monkeypatch.setattr(convert, "add_associated_video_files", record_video)
    monkeypatch.setattr(convert, "get_camera_timing", no_check)
    with pytest.raises(_StopConversion):
        _convert_sample(tmp_path, disable_ptp=True)
    for kwargs in (calls["position"], calls["video"]):
        assert kwargs["ptp_enabled"] is False
        assert len(kwargs["rec_dci_timestamps"]) == len(kwargs["sample_count"])


def test_parallel_conversion_passes_ptp_options(tmp_path, monkeypatch):
    """n_workers > 1 gives every session the same PTP options as n_workers=1."""

    class SerialClient:
        def __init__(self, **kwargs):
            pass

        def map(self, function, arguments):
            return [
                SimpleNamespace(result=lambda result=function(argument): result)
                for argument in arguments
            ]

    calls = []
    monkeypatch.setattr(convert, "Client", SerialClient)
    monkeypatch.setattr(convert, "_create_nwb", lambda *a, **k: calls.append((a, k)))
    options = {"ptp_offset_window": (-0.03, 0.1), "on_ptp_mismatch": "raise"}
    for n_workers in (1, 2):
        convert.create_nwbs(
            path=data_path,
            device_metadata_paths=[],
            output_dir=str(tmp_path),
            n_workers=n_workers,
            query_expression="animal == 'sample'",
            disable_ptp=True,
            **options,
        )
    (serial_args, serial), (parallel_args, parallel) = calls
    assert parallel == serial
    assert {key: parallel[key] for key in options} == options
    assert parallel_args[2:] == serial_args[2:]


def test_strict_mode_lists_camera_with_some_untimed_frames():
    """Strict mode raises for a camera whose checked frames are all on PTP
    time but which has unchecked 1970 frames: the default would leave out its
    video."""
    timing = _timing(
        "none",
        frame_timestamps=np.array([1.0, np.nan, 3.0]),
        fallback_runs=_runs("untimed", "clock_1970", n_frames=1),
    )
    with pytest.raises(ValueError, match="in 1 camera file"):
        raise_on_ptp_mismatch({"a.cameraHWSync": timing})


# --- which camera file -------------------------------------------------------


def test_ptp_two_cameras_in_one_epoch_use_their_own_clock(
    ptp_session,  # noqa: F811
    tmp_path,
):
    """Two PTP cameras in one epoch, position tracked on the second: position
    and the second video use the second camera's frame times, the first video
    the first camera's."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)
    source = data_path / SAMPLE_HW_SYNC[1]
    data = read_trodes_datafile(source)["data"].copy()
    data["HWTimestamp"][:, 0] += 7_000_000  # exposed 7 ms after camera 1
    stem = "20230622_sample_01_a1.2"
    second_hw_sync = tmp_path / f"{stem}.videoTimeStamps.cameraHWSync"
    _write_camera_hw_sync(source, second_hw_sync, data)
    second_video = tmp_path / f"{stem}.h264"
    second_video.touch()
    tracking = tmp_path / f"{stem}.videoPositionTracking"
    tracking.write_bytes(
        (data_path / "20230622_sample_01_a1.1.videoPositionTracking").read_bytes()
    )
    session_df = session_df.copy()
    is_tracking = (session_df.epoch == 1) & (
        session_df.file_extension == ".videoPositionTracking"
    )
    session_df.loc[is_tracking, "full_path"] = str(tracking)
    rows = []
    for path, extension in (
        (second_hw_sync, ".cameraHWSync"),
        (second_video, ".h264"),
    ):
        row = session_df[
            (session_df.epoch == 1) & (session_df.file_extension == extension)
        ].iloc[[0]]
        rows.append(row.assign(full_path=str(path)))
    session_df = pd.concat([session_df, *rows], ignore_index=True)
    videos = metadata["associated_video_files"]
    metadata = metadata | {
        "associated_video_files": [
            *videos,
            videos[0] | {"name": f"{stem}.h264"},
        ]
    }

    camera_timing = get_camera_timing(metadata, session_df, rec_clock)
    add_position(nwbfile, metadata, session_df, camera_timing=camera_timing)
    video_directory = tmp_path / "videos"
    video_directory.mkdir()
    add_associated_video_files(
        nwbfile,
        metadata,
        session_df,
        str(video_directory),
        camera_timing=camera_timing,
    )
    second_times = data["HWTimestamp"][:, 0] / 1e9
    frame_ind, timestamps = _frame_times(nwbfile)
    np.testing.assert_array_equal(timestamps, second_times[frame_ind])
    series = nwbfile.processing["video_files"]["video"].time_series
    np.testing.assert_array_equal(series[f"{stem}.h264"].timestamps, second_times)
    np.testing.assert_array_equal(
        series["20230622_sample_01_a1.1.h264"].timestamps, TRUTH
    )


def test_ptp_video_only_camera_checked_against_its_own_epoch(
    ptp_session,  # noqa: F811
    tmp_path,
):
    """A camera without position tracking is checked against the packets of
    its video's epoch: in 1970, its untimed row spans that epoch."""
    session_df, metadata, _ = ptp_session
    _, rec_clock = _ptp_nwbfile(ptp_session)
    session_df = _perturbed_session(session_df, tmp_path, _to_1970, epoch=2)
    session_df = session_df[
        ~(
            (session_df.epoch == 2)
            & (session_df.file_extension == ".videoPositionTracking")
        )
    ]
    camera_timing = get_camera_timing(metadata, session_df, rec_clock)
    runs = camera_timing[_camera_file(session_df, 2)].fallback_runs
    assert list(runs.method) == ["untimed"]
    assert (runs.start_time.iloc[0], runs.stop_time.iloc[0]) == _epoch_span(
        ptp_session, 2
    )


def test_ptp_position_leaves_out_frames_without_times(
    ptp_session,  # noqa: F811
    tmp_path,
):
    """A camera without a .rec file that locks to PTP time 40 frames after the
    timing pause: its 1970 frames have no times, and position starts at the
    first frame on PTP time instead of holding NaN times."""
    session_df, metadata, _ = ptp_session
    nwbfile, rec_clock = _ptp_nwbfile(ptp_session)
    lock = FIRST + 40
    session_df = _perturbed_session(
        session_df, tmp_path, lambda hw_ns, pos: _shift_to_1970(hw_ns, slice(0, lock))
    )
    session_df = session_df[
        ~((session_df.epoch == 1) & (session_df.file_extension == ".rec"))
    ]
    camera_timing = get_camera_timing(metadata, session_df, rec_clock)
    add_position(nwbfile, metadata, session_df, camera_timing=camera_timing)
    frame_ind, timestamps = _frame_times(nwbfile)
    assert frame_ind[0] == lock
    np.testing.assert_array_equal(timestamps, TRUTH[frame_ind])


def test_camera_file_with_frame_count_field():
    """Files that call the frame counter ``frameCount`` are timed the same."""
    ticks = np.arange(0, 30 * FS, 30)
    rec_clock = _fake_rec_clock({"a.rec": ((ticks + 1000), T0 + ticks / FS)})
    frame_ticks = np.arange(3000, 25 * FS, 1000)
    hw_s = T0 + frame_ticks / FS - CAMERA_LAG_S
    data = _camera_frames(hw_s, frame_ticks + 1000)
    data.dtype.names = ("PosTimestamp", "frameCount", "HWTimestamp")
    timing = _get_camera_timing(
        "a.cameraHWSync",
        rec_clock=rec_clock,
        epoch_slice=slice(0, len(ticks)),
        offset_window=WINDOW,
        camera_data=data,
    )
    np.testing.assert_array_equal(timing.frame_timestamps, _hw_read_back(hw_s))


# --- which .rec packets ------------------------------------------------------


@pytest.mark.parametrize("wrap", [999, 1000, 1001])
def test_counter_wrap_found_at_chunk_boundary(monkeypatch, wrap):
    """The counter is searched for decreases in chunks: a wrap between the
    last packet of one chunk and the first of the next is found too."""
    monkeypatch.setattr(convert_position, "_COUNTER_CHUNK_SIZE", 1000)
    sample_count = (np.arange(2500) - wrap).astype(np.uint32)
    assert _find_counter_wrap(sample_count) == wrap


def test_epoch_packets_are_only_the_epochs_files():
    """An epoch's packets and counter runs do not include the next epoch's
    .rec file, and files with another epoch's file between them raise."""
    rec_clock = _split_epoch_rec_clock(n_files=3)
    n = 100 * FS
    epoch_slice = rec_clock.epoch_slice(["a.rec"])
    assert epoch_slice == slice(0, n)
    assert rec_clock.counter_runs(epoch_slice) == [(slice(0, n), ["a.rec"])]
    with pytest.raises(ValueError, match="not consecutive files"):
        rec_clock.epoch_slice(["a.rec", "c.rec"])


@pytest.mark.parametrize(
    ("rec_names", "camera_name"),
    [
        # two parts, but only one .rec file from the camera's on
        pytest.param(["a.rec", "b.rec", "c.rec"], "c", id="more_parts_than_files"),
        # both files are named like the camera
        pytest.param(["a.part1.rec", "a.part2.rec"], "a", id="two_files_named"),
    ],
)
def test_ptp_split_epoch_camera_name_does_not_fit_raises(rec_names, camera_name):
    """The .rec file named like the camera file is only used if it is the only
    one and has enough files after it for the camera's parts; else the frames
    cannot be matched to packets and the conversion raises."""
    n = 100 * FS
    rec_clock = _fake_rec_clock(
        {
            name: (
                np.arange(n, dtype=np.uint32) + 1_000,
                T0 + 200 * i + np.arange(n) / FS,
            )
            for i, name in enumerate(rec_names)
        }
    )
    n_parts = len(rec_names) - 1
    ticks = np.arange(1000, n, 1000)
    host_ticks = np.concatenate([200 * FS * i + ticks for i in range(n_parts)])
    with pytest.raises(ValueError, match="cannot be matched to the .rec files"):
        _get_camera_timing(
            f"{camera_name}.1.videoTimeStamps.cameraHWSync",
            rec_clock=rec_clock,
            epoch_slice=rec_clock.epoch_slice(rec_names),
            offset_window=WINDOW,
            camera_data=_camera_frames(
                T0 + host_ticks / FS - CAMERA_LAG_S, np.tile(ticks, n_parts) + 1_000
            ),
        )


def test_ptp_split_epoch_with_counter_wrap_in_first_file():
    """An epoch in two .rec files whose counter wraps within the first and
    restarts in the second: the camera's PosTimestamp drops twice, but the
    wrap is not a restart, so its frames are matched to the two files."""
    n = 100 * FS
    start = 2**32 - 50 * FS
    rec_clock = _fake_rec_clock(
        {
            "a.rec": (
                ((np.arange(n) + start) % 2**32).astype(np.uint32),
                T0 + np.arange(n) / FS,
            ),
            "b.rec": (
                np.arange(n, dtype=np.uint32) + 1_000,
                T0 + 200 + np.arange(n) / FS,
            ),
        }
    )
    ticks = np.arange(1000, n, 1000)
    pos = np.concatenate(((ticks + start) % 2**32, ticks + 1_000)).astype(np.uint32)
    arrival = T0 + np.concatenate((ticks, 200 * FS + ticks)) / FS
    summary = compute_ptp_offsets(
        arrival - CAMERA_LAG_S,
        pos,
        1 + np.arange(len(pos)),
        camera_filepath="z.1.videoTimeStamps.cameraHWSync",
        rec_clock=rec_clock,
        epoch_slice=rec_clock.epoch_slice(["a.rec", "b.rec"]),
    )
    np.testing.assert_allclose(summary.rec_time, arrival, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "counter_start",
    [
        pytest.param(10 * FS, id="no_wrap"),
        pytest.param(2**32 - 20 * FS, id="counter_wraps"),
    ],
)
def test_ptp_frames_before_first_packet(counter_start):
    """A camera started before the .rec: the PosTimestamps of its first 20
    frames, up to the acquisition timing pause, are before the first packet.
    Their arrival times are extrapolated back from it, and every frame keeps
    its camera clock."""
    n_pre, n_frames = 20, 1000
    ticks = np.arange(60 * FS)
    rec_clock = _fake_rec_clock(
        {
            "a.rec": (
                ((ticks + counter_start) % 2**32).astype(np.uint32),
                T0 + ticks / FS,
            )
        }
    )
    frame_ticks = np.arange(n_frames) * FRAME_TICKS + 100
    frame_ticks[:n_pre] -= round(0.6 * FS)  # the pause
    frame_ticks -= n_pre * FRAME_TICKS
    arrival = T0 + frame_ticks / FS
    summary, timing = _check_camera(
        _camera_frames(
            arrival - CAMERA_LAG_S,
            ((frame_ticks + counter_start) % 2**32).astype(np.uint32),
            np.concatenate((np.arange(n_pre), np.arange(n_frames - n_pre))) + 1,
        ),
        rec_clock,
        slice(0, len(ticks)),
    )
    np.testing.assert_allclose(summary.rec_time, arrival, rtol=0, atol=1e-6)
    assert summary.first_frame_after_pause == n_pre
    assert timing.action == "none"


@pytest.mark.parametrize(("gap_s", "is_compared"), [(0.004, True), (0.050, False)])
def test_ptp_frame_in_packet_gap_compared_only_if_gap_is_short(gap_s, is_compared):
    """A frame whose packet was dropped is compared if the packets around it
    are a few ms apart (dropped packets), not if they are 50 ms apart."""
    n_frames, gap_frame = 600, 300
    gap_middle = T0 + 1 + gap_frame * FRAME_S + CAMERA_LAG_S

    def packet_clock(packet_time):
        return np.abs(packet_time - gap_middle) > gap_s / 2 - 1e-4, packet_time

    summary, _, _, _, _ = _synthetic_session(
        np.full(n_frames, CAMERA_LAG_S), n_frames, packet_clock=packet_clock
    )
    assert summary.is_comparable[gap_frame] == is_compared
    assert summary.is_comparable[: gap_frame - 2].all()


def test_ptp_without_sys_clock_uses_converter_timestamps():
    """A recording without SysClock is checked against the converter's
    timestamps, even if only one of its .rec files has none."""
    ticks = np.arange(20 * FS)
    timestamps = T0 + np.arange(2 * len(ticks)) / FS

    def reader(name, sys_clock_byte):
        return SimpleNamespace(
            filename=name, sysClock_byte=sys_clock_byte, _raw_memmap=ticks[:, None]
        )

    rec_clock = RecClock(
        [reader("a.rec", 8), reader("b.rec", None)],
        np.arange(2 * len(ticks)),
        timestamps,
    )
    packets = np.array([0, len(ticks), 2 * len(ticks) - 1])
    np.testing.assert_array_equal(rec_clock.host_time(packets), timestamps[packets])


# --- camera clock segments and their lines -----------------------------------


def test_ptp_uncompared_start_joins_following_1970_frames():
    """A camera in 1970 whose first 20 frames share one PosTimestamp and whose
    frame counter then restarts while its clock goes on: the first frames are
    timed on the following frames' line, not left without times."""
    n_frames, restart, lock = 3000, 20, 600
    frame_count = np.concatenate(
        (1589 + np.arange(restart), 1 + np.arange(n_frames - restart))
    )
    _, timing, truth, _, _ = _synthetic_session(
        np.full(n_frames, CAMERA_LAG_S),
        n_frames,
        camera_offset_s=np.where(np.arange(n_frames) < lock, 3600.0 - T0, 0.0),
        frozen=range(1, restart),
        frame_count=frame_count,
    )
    np.testing.assert_allclose(timing.frame_timestamps, truth, rtol=0, atol=1e-3)


@pytest.mark.parametrize(
    "compared",
    [
        pytest.param(np.arange(20), id="20_frames_in_0.6_s"),
        pytest.param(np.arange(5) * 9, id="5_frames_in_1.2_s"),
    ],
)
def test_ptp_few_compared_frames_do_not_set_the_clock_rate(compared):
    """A 1970 segment of 200 frames of which only a few, over a short time,
    have an arrival time (a few ms of jitter): the camera clock's rate is not
    fitted to them, so the last frames, seconds later, are not tens of ms
    off."""
    n_frames, lock = 3000, 200
    lag = CAMERA_LAG_S + np.random.default_rng(7).uniform(0, 0.006, n_frames)
    # the frame right after a compared one starts the next frozen run
    lag[compared] = CAMERA_LAG_S + np.linspace(0, 0.006, len(compared))
    is_1970 = np.arange(n_frames) < lock
    truth = T0 + 1 + np.arange(n_frames) * FRAME_S
    # packets missing around the other 1970 frames' arrivals
    others = np.setdiff1d(np.arange(lock), compared)
    others_arrival = truth[others] + lag[others]

    def packet_clock(packet_time):
        nearest = np.clip(
            np.searchsorted(others_arrival, packet_time), 1, len(others) - 1
        )
        distance = np.minimum(
            np.abs(packet_time - others_arrival[nearest - 1]),
            np.abs(packet_time - others_arrival[nearest]),
        )
        return distance > 0.010, packet_time

    summary, timing, _, _, _ = _synthetic_session(
        lag,
        n_frames,
        camera_offset_s=np.where(is_1970, 3600.0 - T0, 0.0),
        packet_clock=packet_clock,
    )
    np.testing.assert_array_equal(
        np.flatnonzero(summary.is_comparable[:lock]), compared
    )
    error = np.abs(timing.frame_timestamps - truth)[is_1970]
    assert error.max() < 0.005


def test_ptp_latency_needs_compared_frames():
    """Only frames whose arrival time is known count towards the 30 frames on
    PTP time needed for the latency: 10 such frames and 100 that share a
    PosTimestamp are not enough, and the camera is untimed."""
    n_frames, n_good, lock = 3000, 11, 111
    _, timing, _, _, _ = _synthetic_session(
        np.full(n_frames, CAMERA_LAG_S),
        n_frames,
        camera_offset_s=np.where(np.arange(n_frames) < lock, 0.0, 3600.0 - T0),
        frozen=range(n_good, lock),
    )
    assert timing.action == "untimed"


def test_ptp_pause_after_100_frames_that_share_a_pos_timestamp():
    """The timing pause is looked for in the first 100 frames with a new
    PosTimestamp: a pause at frame 130, after 100 frames that share one, is
    found."""
    n_pre, n_frames = 130, 1100
    truth = T0 + 1 + np.arange(n_frames) * FRAME_S
    truth[n_pre:] += 0.6
    summary, _, _, _, _ = _synthetic_session(
        np.full(n_frames, CAMERA_LAG_S), frozen=range(1, 101), truth=truth
    )
    assert summary.first_frame_after_pause == n_pre


def test_ptp_arrival_times_decreasing_with_camera_clock_raises():
    """Arrival times that go down while the camera clock goes up cannot check
    it: raise, naming the frames."""
    ticks = np.arange(30 * FS)
    rec_clock = _fake_rec_clock({"a.rec": (ticks + 1_000, T0 + ticks / FS)})
    frame_ticks = np.arange(600) * FRAME_TICKS
    with pytest.raises(ValueError, match="frames 0 to 599 do not increase"):
        _check_camera(
            _camera_frames(T0 + frame_ticks / FS, frame_ticks[::-1] + 1_000),
            rec_clock,
            slice(0, len(ticks)),
        )


def test_ptp_small_camera_clock_step_near_segment_end_is_split():
    """A camera clock 2 s off for 600 frames that also steps by 60 ms (less
    than two frame periods) 3 s before the end of that stretch, too near for
    the arrival times to show it: the camera clock's own step splits it, and
    both parts are timed to within 1 ms."""
    n_frames, start, step, stop = 3000, 600, 1100, 1200
    camera_offset_s = np.zeros(n_frames)
    camera_offset_s[start:stop] = 2.0
    camera_offset_s[step:stop] += 0.060
    summary, timing, truth, _, _ = _synthetic_session(
        np.full(n_frames, CAMERA_LAG_S), n_frames, camera_offset_s=camera_offset_s
    )
    np.testing.assert_array_equal(
        np.flatnonzero(np.diff(summary.segment)) + 1, [start, step, stop]
    )
    np.testing.assert_allclose(timing.frame_timestamps, truth, rtol=0, atol=1e-3)


def test_ptp_arrivals_late_for_more_than_a_minute_are_steps():
    """Frames that arrive 0.1 s late for 90 s, longer than any late delivery,
    are taken for steps of the arrival times: the segment is split at both."""
    n_frames, late = 9000, slice(3000, 5700)
    lag = np.full(n_frames, CAMERA_LAG_S)
    lag[late] += 0.1
    summary, _, _, _, _ = _synthetic_session(lag, n_frames)
    np.testing.assert_array_equal(
        np.flatnonzero(np.diff(summary.segment)) + 1, [late.start, late.stop]
    )


def test_ptp_late_burst_at_segment_end_does_not_tilt_its_line():
    """A delivery stall (0.24 s, then a burst) in the last frames of a 1970
    stretch: the late arrivals are left out of the fit, so the line is not
    tilted and every frame is timed to within 1 ms."""
    n_frames, stall, lock = 3000, 590, 600
    lag = np.full(n_frames, CAMERA_LAG_S)
    after = np.arange(20)
    lag[stall : stall + 20] += np.maximum(0, 0.24 + 0.001 * after - after * FRAME_S)
    _, timing, truth, _, _ = _synthetic_session(
        lag,
        n_frames,
        camera_offset_s=np.where(np.arange(n_frames) < lock, 3600.0 - T0, 0.0),
    )
    np.testing.assert_allclose(timing.frame_timestamps, truth, rtol=0, atol=1e-3)


def test_ptp_early_arrivals_for_30_s_are_steps():
    """Frames are never delivered early, so arrival times 0.1 s earlier for
    30 s (the .rec time base stepped back, then forward) are two steps, not
    late delivery: the segment is split at both."""
    n_frames, early = 6000, slice(3000, 3900)
    lag = np.full(n_frames, 0.15)
    lag[early] -= 0.1
    summary, _, _, _, _ = _synthetic_session(lag, n_frames)
    np.testing.assert_array_equal(
        np.flatnonzero(np.diff(summary.segment)) + 1, [early.start, early.stop]
    )
