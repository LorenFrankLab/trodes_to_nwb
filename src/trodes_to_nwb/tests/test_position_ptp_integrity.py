"""Unmatched PTP video frames in ``get_position_timestamps`` (#172).

Each test writes a synthetic camera-timestamps file and position-tracking file
in the Trodes binary format, so unmatched frames arise exactly as in real data:
from the left-merge of camera frames onto tracking rows. Leading/trailing video
frames with no tracking are trimmed, interior ones are kept as NaN rows, and
nothing is trimmed if no frame matches.
"""

import numpy as np
import pandas as pd

from trodes_to_nwb.convert_position import CameraTiming, get_position_timestamps
from trodes_to_nwb.tests.test_convert_position import (
    FRAME_TICKS,
    FS,
    T0,
    _camera_frames,
)

N_FRAMES = 200
N_PRE_PAUSE = 10  # frames before the acquisition pause, which position leaves out
POSITION_COLUMNS = ["xloc", "yloc", "xloc2", "yloc2"]


def _write_trodes_datafile(path, fields, data):
    header = f"<Start settings>\nClock rate: {FS}\nFields: {fields}\n<End settings>\n"
    path.write_bytes(header.encode() + data.tobytes())


def _get_ptp_position(tmp_path, is_tracked, tracking_offset=0):
    """Write camera + tracking files and get the PTP position timestamps.

    Parameters
    ----------
    is_tracked : np.ndarray of bool, shape (N_FRAMES,)
        Which frames have a position-tracking row.
    tracking_offset : int, optional
        Shift (Trodes samples) of tracking times relative to the camera frames.

    Returns
    -------
    pd.DataFrame
    """
    trodes_time = (1 + np.arange(N_FRAMES)) * FRAME_TICKS
    seconds = T0 + trodes_time / FS
    timestamps_path = tmp_path / "20230622_sample_01_a1.1.videoTimeStamps.cameraHWSync"
    _write_trodes_datafile(
        timestamps_path,
        "<PosTimestamp uint32><HWframeCount uint32><HWTimestamp uint64>",
        _camera_frames(seconds, trodes_time),
    )

    tracking = np.zeros(
        is_tracked.sum(),
        dtype=[("time", "<u4"), *((column, "<u2") for column in POSITION_COLUMNS)],
    )
    tracking["time"] = trodes_time[is_tracked] + tracking_offset
    for column in POSITION_COLUMNS:
        tracking[column] = np.flatnonzero(is_tracked) + 100
    tracking_path = tmp_path / "20230622_sample_01_a1.1.videoPositionTracking"
    _write_trodes_datafile(
        tracking_path,
        "<time uint32><xloc uint16><yloc uint16><xloc2 uint16><yloc2 uint16>",
        tracking,
    )

    timing = CameraTiming(
        frame_timestamps=seconds,
        fallback_runs=pd.DataFrame(),
        action="none",
        n_bad=0,
        fallback_seconds=0.0,
        n_stretches=0,
        first_frame_after_pause=N_PRE_PAUSE,
        offset_warning="",
    )
    return get_position_timestamps(
        timestamps_path,
        tracking_path,
        ptp_enabled=True,
        camera_timing={str(timestamps_path): timing},
    )


def test_only_leading_and_trailing_unmatched_frames_are_trimmed(tmp_path):
    is_tracked = np.ones(N_FRAMES, dtype=bool)
    leading = [N_PRE_PAUSE, N_PRE_PAUSE + 1]  # tracking starts after the camera
    interior = [50, 51, 120]  # e.g. offline tracking skipped frames labeled bad
    trailing = [N_FRAMES - 3, N_FRAMES - 2, N_FRAMES - 1]  # camera ran past tracking
    is_tracked[leading + interior + trailing] = False

    out = _get_ptp_position(tmp_path, is_tracked)

    assert out.video_frame_ind.tolist() == list(
        range(N_PRE_PAUSE + len(leading), N_FRAMES - len(trailing))
    )
    is_nan_row = out[POSITION_COLUMNS].isna().all(axis=1)
    assert out.video_frame_ind[is_nan_row].tolist() == interior
    assert not out.loc[~is_nan_row, POSITION_COLUMNS].isna().any().any()


def test_no_frame_matching_tracking_keeps_all_frames(tmp_path):
    # Tracking times that never coincide with a camera frame, e.g. another
    # recording's tracking file: the conversion goes on without position.
    out = _get_ptp_position(
        tmp_path, np.ones(N_FRAMES, dtype=bool), tracking_offset=FRAME_TICKS // 2
    )
    assert out.video_frame_ind.tolist() == list(range(N_PRE_PAUSE, N_FRAMES))
