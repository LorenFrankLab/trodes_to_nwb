"""PTP position-timestamp integrity in ``get_position_timestamps`` (#172).

Each test writes a synthetic camera-timestamps file and position-tracking file
in the Trodes binary format and runs the full PTP path, so unmatched frames
arise exactly as in real data: from the left-merge of camera frames onto
tracking rows. Unless a test is about the pause itself, the data contain an
acquisition pause so that pause removal succeeds and each test exercises only
its own failure mode:

- (b) PTP timestamps that would be written are not strictly increasing -> raise;
- (c) no acquisition pause in the first 100 frames -> keep all frames;
- (d) leading/trailing video frames with no tracking are trimmed, interior ones
      are kept as NaN rows; no frame matching at all -> raise.
"""

from pathlib import Path

import numpy as np
import pytest

from trodes_to_nwb.convert_position import get_position_timestamps

FS = 30.0  # camera frames/s
SAMPLES_PER_FRAME = 1000  # 30 kHz Trodes clock / 30 frames/s
EPOCH_2023 = 1.7e9  # seconds, ~2023 (avoids the <2000 warning path)
N_FRAMES = 200
N_PRE_PAUSE = 10  # frames before the acquisition pause, discarded by pause removal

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


def _ptp_seconds(pause: bool = True) -> np.ndarray:
    """PTP frame times (s); a 0.6 s pause before frame ``N_PRE_PAUSE`` if ``pause``."""
    seconds = EPOCH_2023 + np.arange(N_FRAMES) / FS
    if pause:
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
    trodes_time = (np.arange(n_frames) + 1) * SAMPLES_PER_FRAME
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

    position_df = get_position_timestamps(
        timestamps_path, tracking_path, ptp_enabled=True
    )
    return position_df, timestamps_path


def test_no_pause_keeps_all_frames_without_raising(tmp_path):
    out, _ = _get_ptp_position(tmp_path, _ptp_seconds(pause=False))
    assert len(out) == N_FRAMES  # would previously have raised IndexError


def test_pause_is_still_removed_when_present(tmp_path):
    out, _ = _get_ptp_position(tmp_path, _ptp_seconds())
    assert out.video_frame_ind.tolist() == list(range(N_PRE_PAUSE, N_FRAMES))


@pytest.mark.parametrize("corruption", ["backward_jump", "repeat"])
def test_non_increasing_written_timestamps_raise(tmp_path, corruption):
    seconds = _ptp_seconds()
    if corruption == "backward_jump":
        seconds[100:] -= 5.0  # PTP clock steps back between frames 99 and 100
    else:
        seconds[100] = seconds[99]  # stalled PTP timestamp
    with pytest.raises(ValueError, match="not strictly increasing") as excinfo:
        _get_ptp_position(tmp_path, seconds)
    message = str(excinfo.value)
    assert "videoTimeStamps.cameraHWSync" in message
    assert "video frame 99" in message and "video frame 100" in message


def test_non_increasing_timestamps_in_discarded_pre_pause_frames_are_ignored(
    tmp_path,
):
    # Only the timestamps that are written are checked; frames before the
    # acquisition pause are discarded, so a repeat there is harmless.
    seconds = _ptp_seconds()
    seconds[5] = seconds[4]
    out, _ = _get_ptp_position(tmp_path, seconds)
    assert out.video_frame_ind.tolist() == list(range(N_PRE_PAUSE, N_FRAMES))
    assert np.all(np.diff(out.index) > 0)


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
    with pytest.raises(ValueError, match="matches any row") as excinfo:
        _get_ptp_position(
            tmp_path, _ptp_seconds(), tracking_offset=SAMPLES_PER_FRAME // 2
        )
    assert "videoTimeStamps.cameraHWSync" in str(excinfo.value)
