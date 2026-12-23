"""Unmatched PTP video frames in ``get_position_timestamps`` (#172).

Each test writes a synthetic camera-timestamps file and position-tracking file
in the Trodes binary format and runs the full PTP path, so unmatched frames
arise exactly as in real data: from the left-merge of camera frames onto
tracking rows. The camera data contain an acquisition pause so that pause
removal succeeds. Leading/trailing video frames with no tracking are trimmed,
interior ones are kept as NaN rows, and no frame matching at all raises.
"""

from pathlib import Path

import numpy as np
import pytest

from trodes_to_nwb.convert_position import (
    DEFAULT_PTP_OFFSET_WINDOW_S,
    _get_camera_timing,
    get_position_timestamps,
    read_trodes_datafile,
)
from trodes_to_nwb.tests.test_convert_position import _fake_rec_clock

FS = 30.0  # camera frames/s
SAMPLES_PER_FRAME = 1000  # 30 kHz Trodes clock / 30 frames/s
EPOCH_2023 = 1.7e9  # seconds, ~2023 (avoids the <2000 warning path)
N_FRAMES = 200
N_PRE_PAUSE = 10  # frames before the acquisition pause, discarded by pause removal
ARRIVAL_LATENCY_S = 0.05  # frames reach the recording computer after exposure

CAMERA_DTYPE = np.dtype(
    [("PosTimestamp", "<u4"), ("HWframeCount", "<u4"), ("HWTimestamp", "<u8")]
)
TRACKING_DTYPE = np.dtype(
    [
        ("time", "<u4"),
        ("xloc", "<u2"),
        ("yloc", "<u2"),
        ("xloc2", "<u2"),
        ("yloc2", "<u2"),
    ]
)


def _write_trodes_datafile(path: Path, fields: str, data: np.ndarray) -> None:
    with open(path, "wb") as file:
        file.write(
            "<Start settings>\nClock rate: 30000\n"
            f"Fields: {fields}\n<End settings>\n".encode()
        )
        data.tofile(file)


def _ptp_seconds() -> np.ndarray:
    """PTP frame times (s), with a 0.6 s pause before frame ``N_PRE_PAUSE``."""
    seconds = EPOCH_2023 + np.arange(N_FRAMES) / FS
    seconds[N_PRE_PAUSE:] += 0.6  # within the 0.4-2.0 s pause window
    return seconds


def _get_ptp_position(tmp_path, seconds, is_tracked=None, tracking_offset=0):
    """Write camera + tracking files and run the PTP position-timestamp path.

    Parameters
    ----------
    seconds : np.ndarray, shape (n_frames,)
        PTP time of each video frame.
    is_tracked : np.ndarray of bool, shape (n_frames,), optional
        Which frames have a position-tracking row. Default: all frames.
    tracking_offset : int, optional
        Shift (Trodes samples) of tracking times relative to the camera frames.

    Returns
    -------
    position_df : pd.DataFrame
    timestamps_path : Path
    """
    n_frames = len(seconds)
    # the Trodes clock keeps running through the pause
    ticks = np.round((seconds - seconds[0]) * FS * SAMPLES_PER_FRAME).astype(int)
    trodes_time = ticks + SAMPLES_PER_FRAME
    if is_tracked is None:
        is_tracked = np.ones(n_frames, dtype=bool)

    camera = np.zeros(n_frames, dtype=CAMERA_DTYPE)
    camera["PosTimestamp"] = trodes_time
    camera["HWframeCount"] = np.arange(n_frames)
    camera["HWTimestamp"] = np.round(np.asarray(seconds) * 1e9).astype(np.uint64)
    timestamps_path = tmp_path / "20230622_sample_01_a1.1.videoTimeStamps.cameraHWSync"
    _write_trodes_datafile(
        timestamps_path,
        "<PosTimestamp uint32><HWframeCount uint32><HWTimestamp uint64>",
        camera,
    )

    tracking = np.zeros(int(is_tracked.sum()), dtype=TRACKING_DTYPE)
    tracking["time"] = trodes_time[is_tracked] + tracking_offset
    for column in ("xloc", "yloc", "xloc2", "yloc2"):
        tracking[column] = np.nonzero(is_tracked)[0] + 100
    tracking_path = tmp_path / "20230622_sample_01_a1.1.videoPositionTracking"
    _write_trodes_datafile(
        tracking_path,
        "<time uint32><xloc uint16><yloc uint16><xloc2 uint16><yloc2 uint16>",
        tracking,
    )

    # one .rec packet per Trodes tick, on the same clock as the camera
    packet_ticks = np.arange(ticks[-1] + 2 * SAMPLES_PER_FRAME)
    rec_clock = _fake_rec_clock(
        {
            "a.rec": (
                (packet_ticks + SAMPLES_PER_FRAME).astype(np.uint32),
                seconds[0]
                + ARRIVAL_LATENCY_S
                + packet_ticks / (FS * SAMPLES_PER_FRAME),
            )
        }
    )
    timing = _get_camera_timing(
        timestamps_path,
        read_trodes_datafile(timestamps_path)["data"],
        rec_clock=rec_clock,
        epoch_slice=slice(0, len(packet_ticks)),
        offset_window=DEFAULT_PTP_OFFSET_WINDOW_S,
    )
    position_df = get_position_timestamps(
        timestamps_path,
        tracking_path,
        ptp_enabled=True,
        camera_timing={str(timestamps_path): timing},
    )
    return position_df, timestamps_path


def test_only_leading_and_trailing_unmatched_frames_are_trimmed(tmp_path):
    is_tracked = np.ones(N_FRAMES, dtype=bool)
    leading = [N_PRE_PAUSE, N_PRE_PAUSE + 1]  # tracking starts after the camera
    interior = [50, 51, 120]  # e.g. offline tracking skipped frames labeled bad
    trailing = [N_FRAMES - 3, N_FRAMES - 2, N_FRAMES - 1]  # camera ran past tracking
    is_tracked[leading + interior + trailing] = False

    out, _ = _get_ptp_position(tmp_path, _ptp_seconds(), is_tracked)

    assert out.video_frame_ind.tolist() == list(
        range(N_PRE_PAUSE + len(leading), N_FRAMES - len(trailing))
    )
    position_columns = ["xloc", "yloc", "xloc2", "yloc2"]
    is_nan_row = out[position_columns].isna().all(axis=1)
    assert out.video_frame_ind[is_nan_row].tolist() == interior
    assert not out.loc[~is_nan_row, position_columns].isna().any().any()


def test_no_frame_matching_tracking_raises(tmp_path):
    # Tracking times that never coincide with a camera frame: the tracking file
    # does not belong to this video.
    with pytest.raises(
        ValueError, match="(?s)matches any row.*Replace it.*or remove it"
    ) as excinfo:
        _get_ptp_position(
            tmp_path, _ptp_seconds(), tracking_offset=SAMPLES_PER_FRAME // 2
        )
    assert "videoTimeStamps.cameraHWSync" in str(excinfo.value)
