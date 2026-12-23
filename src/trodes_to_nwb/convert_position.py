"""Handles the conversion of position tracking data (from .videoPositionTracking,
.cameraHWSync files) and associated video files (.h264) into NWB Position spatial series
and ImageSeries. Includes logic for PTP and non-PTP timestamp alignment.
"""

import datetime
import logging
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from pynwb import NWBFile, TimeSeries
from pynwb.behavior import BehavioralEvents, Position
from pynwb.epoch import TimeIntervals
from pynwb.image import ImageSeries
from scipy.ndimage import label, median_filter

NANOSECONDS_PER_SECOND = 1e9
DEFAULT_MIN_PTP_PAUSE_S = (
    0.4  # Minimum duration for detecting acquisition timing pause (PTP)
)
DEFAULT_MAX_PTP_PAUSE_S = (
    2.0  # Maximum duration for detecting acquisition timing pause (PTP)
)
# Valid range (seconds) of PTP camera time minus .rec time for each frame
# (HWTimestamp minus the line through the arrival times of the frame's camera
# clock segment; see `compute_ptp_offsets`). See `create_nwbs` for how it was
# chosen.
DEFAULT_PTP_OFFSET_WINDOW_S = (-0.250, 0.100)
# Fewest frames on PTP time to estimate a camera's latency from, for timing
# its other frames from the .rec clock: about 1 s of a 30 Hz camera. The
# latency is their median offset, whose spread within a file is a few ms. A
# camera file with fewer has no times: by arrival time alone its frames would
# be 40-100 ms late.
MIN_PTP_GOOD_FRAMES = 30
# A frame with no .rec packet of its own is compared with the .rec clock only
# if the packets before and after it are at most this far apart (seconds) on
# SysClock. Dropped packets leave gaps of a few ms; a wider gap is a .rec
# pause, across which the interpolated arrival time is meaningless.
MAX_INTERPOLATION_GAP_S = 0.010
# SysClock per counter tick, for frames outside the .rec, is measured over this
# many intervals of the .rec, without those whose rate differs from the median
# by more than this fraction (the counter stood still in them)
N_RATE_INTERVALS = 100
MAX_RATE_DEVIATION = 0.01
# A frame that arrived longer than this (seconds) before the first or after the
# last .rec packet is not compared with the .rec clock: the Trodes counter
# drifts from SysClock (by 1.3 s in 15 h, 20260210_SC137_05_h2)
MAX_EXTRAPOLATION_S = 60.0
# Camera times before 2000 are from a camera clock counting from power-on
YEAR_2000_S = datetime.datetime(2000, 1, 1, tzinfo=datetime.timezone.utc).timestamp()

# Frames timed from the .rec clock, kept on the camera clock unchecked, or
# without times are listed in this NWB intervals table, one row per stretch
# of frames with one reason and one method.
CAMERA_TIMING_FALLBACK_TABLE = "camera_timing_fallback"
# Why: the camera clock is not on PTP time ("clock_1970", "clock_offset"), or
# it cannot be checked because the frames have no .rec arrival time: they
# arrived outside the .rec recording (its epoch has no .rec file, or the .rec
# was stopped; "outside_rec"), the .rec counter restarts within
# a .rec file ("counter_restart") or they arrived late for a short time before
# or after the camera stopped or restarted ("late_arrival"; see `_late_segments`);
# or, without PTP, the frame is not timed by its own camera DIO pulse
# ("no_camera_dio", "no_dio_pulse", "dio_pulse_off_line")
FALLBACK_REASONS = (
    "clock_1970",
    "clock_offset",
    "outside_rec",
    "counter_restart",
    "late_arrival",
    "no_camera_dio",
    "no_dio_pulse",
    "dio_pulse_off_line",
)
# Consecutive frames whose times are more than this many frame intervals apart
# have a gap between them (the camera made no frames): a fallback row ends at it,
# and it is not counted as fallback time.
FRAME_GAP_INTERVALS = 1.5
# How it is timed: "untimed" frames get no time (the camera file's video is
# copied but not added to the NWB file, and its position leaves them out);
# "ptp_unchecked" frames keep their camera clock unchecked; "dio_pulse_line"
# frames, without PTP, get the line through their camera file's camera DIO
# pulses
FALLBACK_METHODS = (
    "rec_time_plus_latency",
    "untimed",
    "ptp_unchecked",
    "dio_pulse_line",
)
# Fewest frames and shortest span (seconds) of a camera clock segment to fit
# its rate to the arrival times; see `_fit_camera_clock`
MIN_FIT_FRAMES = 10
MIN_FIT_SECONDS = 10.0
# The fitted rate is used only if its standard error, over the time between the
# segment's compared frames and its farthest other frame, moves that frame's
# line by at most this (seconds); see `_fit_camera_clock`
MAX_RATE_ERROR_S = 0.010
# Arrival time residuals up to this (seconds) are never outliers of the fit
MIN_OUTLIER_RESIDUAL_S = 1e-4
_MAX_FIT_ITERATIONS = 10
# A camera clock segment is also split where the median arrival time minus
# camera clock of the comparable frames in ARRIVAL_STEP_WINDOW_S after a
# frame differs from that of the same time before it by more than
# ARRIVAL_STEP_MIN_S (see `_arrival_steps`). A shift must last more than
# half the window, 5 s, to be found; one that ends within
# LATE_DELIVERY_MAX_S is late delivery, not a clock step.
# The smallest step is 3 times below the 0.1 s steps of the .rec time base
# seen on lab data (SC127 20250923 epoch 4) and about 8 times above what a
# camera clock slewed by 390 ppm (slopes 0.99977-1.00039 there) drifts in
# 10 s, 3.9 ms.
ARRIVAL_STEP_WINDOW_S = 10.0
ARRIVAL_STEP_MIN_S = 0.030
# Frames that arrive late for up to this long (seconds), then on time again,
# were delivered late (`_split_late_delivery`). In a scan of the lab's
# 5,280 PTP camera files the longest late delivery lasted 24 s
# (20250829_SC115_07_s4); the one hidden camera clock step known (20240823_SC79
# epoch 9) lasted 208 s.
LATE_DELIVERY_MAX_S = 60.0
# Frames this late (seconds) or later until the camera stops were not delivered
# late, the camera clock is behind (`_split_late_delivery`, `_late_segments`).
# The latest frames in that scan were 8 s late (20230608_SC38_12_h1, camera 2).
MAX_LATENESS_S = 10.0
# A camera whose de-jittered offset shifts by more than this (seconds) within the
# file, but stays in the window, is warned about. The delay of the lab's steady
# cameras varies by up to about 12 ms within a file.
MAX_OFFSET_SHIFT_S = 0.030
# The Trodes counter (PosTimestamp, .rec sample count) is 32-bit
TRODES_COUNTER_PERIOD = 2**32
# accuracy of frame times from the .rec clock plus the camera latency, measured
# on 20 lab cameras that stayed on PTP time by timing 1-300 s of their frames
# this way: 99% of frames within 0.1-0.8 ms on most, about 5 ms on the two
# whose latency drifted during the file
REC_TIME_PLUS_LATENCY_ACCURACY = (
    "typically within 1 ms; up to about 5 ms where the camera's latency drifts"
)
# Ends the errors raised for non-PTP camera files whose frames cannot be
# matched to their camera DIO pulses: disable_ptp=True cannot help a session
# without PTP
UNEXPECTED_DIO_TIMING = (
    "This is unexpected; please report it as an issue at "
    "https://github.com/LorenFrankLab/trodes_to_nwb/issues with this message."
)
# Ends the errors raised for PTP camera files whose frames cannot be timed
UNEXPECTED_CAMERA_TIMING = (
    f"{UNEXPECTED_DIO_TIMING} As a last resort only, disable_ptp=True converts "
    "the whole session without PTP, aligning all its cameras with the camera "
    "DIO ticks (without a camera DIO channel, they get no times)."
)


def find_wrap_point(t: np.ndarray) -> int | None:
    """Finds the point at which the timestamps wrap around due to overflow.

    Returns None if no wrap point is found.

    Parameters
    ----------
    t : np.ndarray, shape (n_timestamps,)
        Array of timestamps.

    Returns
    -------
    wrap_point : int or None
        Index of the wrap point or None if no wrap point is found.
    """
    wrap_point = None
    rng = [0, len(t) - 1]
    while t[rng[1]] <= t[rng[0]]:
        mid = np.mean(rng, dtype=int)
        if t[mid] <= t[rng[0]]:
            rng[1] = mid
        else:
            rng[0] = mid
        if rng[0] == rng[1]:
            wrap_point = rng[0] + 1
            break
    return wrap_point


def wrapped_digitize(
    x: np.ndarray,
    bins: np.ndarray,
) -> np.ndarray:
    """Digitize a location with timestamps that wrap around due to overflow.

    Parameters
    ----------
    x : np.ndarray, shape (n_indices,)
        Indices to digitize.
    bins : np.ndarray, shape (n_bins,)
        Bins to digitize into.

    Returns
    -------
    np.ndarray, shape (n_indices,)
        Digitized indices.
    """
    wrap_point = find_wrap_point(bins)
    if wrap_point is None:
        return np.digitize(x, bins, right=True)
    ind_first = np.digitize(x, bins[:wrap_point], right=True)
    ind_second = np.digitize(x, bins[wrap_point:], right=True) + wrap_point
    section = (x < bins[0]).astype(int)  # True if in the second section (post-wrap)
    return ind_first * (1 - section) + ind_second * section


def parse_dtype(fieldstr: str) -> np.dtype:
    """
    Parses the last fields parameter (<time uint32><...>) as a single string.
    Assumes it is formatted as <name number * type> or <name type>. Returns a numpy dtype object.

    Parameters
    ----------
    fieldstr : str
        The string to parse.

    Returns
    -------
    np.dtype
        The numpy dtype object.

    Raises
    ------
    AttributeError
        If the field type is not valid.

    Examples
    --------
    >>> fieldstr = '<time uint32><x float32><y float32><z float32>'
    >>> parse_dtype(fieldstr)
    dtype([('time', '<u4', (1,)), ('x', '<f4', (1,)), ('y', '<f4', (1,)), ('z', '<f4', (1,))])

    """
    # Returns np.dtype from field string
    sep = " ".join(
        fieldstr.replace("><", " ").replace(">", " ").replace("<", " ").split()
    ).split()

    typearr = []

    # Every two elemets is fieldname followed by datatype
    for i in range(0, len(sep), 2):
        fieldname = sep[i]
        repeats = 1
        ftype = "uint32"
        # Finds if a <num>* is included in datatype
        if "*" in sep[i + 1]:
            temptypes = re.split(r"\*", sep[i + 1])
            # Results in the correct assignment, whether str is num*dtype or dtype*num
            ftype = temptypes[temptypes[0].isdigit()]
            repeats = int(temptypes[temptypes[1].isdigit()])
        else:
            ftype = sep[i + 1]
        try:
            fieldtype = getattr(np, ftype)
        except AttributeError as err:
            raise AttributeError(ftype + " is not a valid field type.\n") from err
        else:
            typearr.append((str(fieldname), fieldtype, repeats))

    return np.dtype(typearr)


def read_trodes_datafile(filename: Path) -> dict[str, Any] | None:
    """
    Read trodes binary.

    Parameters
    ----------
    filename : Path
        Path to the trodes binary file.

    Returns
    -------
    dict or None
        A dictionary containing the settings and data from the trodes binary file,
        or None if an error occurs (e.g., file not found).

    Raises
    ------
    Exception
        If the settings format is not supported.

    """
    logger = logging.getLogger("convert")
    try:
        with open(filename, "rb") as file:
            # Check if first line is start of settings block
            if file.readline().decode().strip() != "<Start settings>":
                raise Exception("Settings format not supported")
            fields_text = {}
            for line in file:
                # Read through block of settings
                line = line.decode().strip()
                # filling in fields dict
                if line != "<End settings>":
                    settings_name, setting = line.split(": ")
                    fields_text[settings_name.lower()] = setting
                # End of settings block, signal end of fields
                else:
                    break
            # Reads rest of file at once, using dtype format generated by parse_dtype()
            try:
                fields_text["data"] = np.fromfile(
                    file, dtype=parse_dtype(fields_text["fields"])
                )
            except KeyError:
                fields_text["data"] = np.fromfile(file)
            return fields_text
    except FileNotFoundError:
        logger.error(f"File not found: {filename}")
        return None
    except PermissionError:
        logger.error(f"Permission denied when trying to read: {filename}")
        return None
    except OSError as e:
        logger.error(f"An I/O error occurred while reading {filename}: {e}")
        return None
    except Exception as e:  # Catch-all for unexpected errors during file processing
        logger.error(f"An unexpected error occurred processing {filename}: {e}")
        raise


def convert_datafile_to_pandas(datafile: dict[str, Any]) -> pd.DataFrame:
    """Takes the output of read_trodes_datafile and converts it to a pandas dataframe.
    Added for changes identified in numpy 2.2.2

    Parameters
    ----------
    datafile : Dict[str, Any]
        The data file dictionary containing the data to convert.

    Returns
    -------
    pd.DataFrame
        A pandas DataFrame containing the converted data.
    """
    return pd.DataFrame(
        {key: np.squeeze(datafile["data"][key]) for key in datafile["data"].dtype.names}
    )


def _first_frame_after_pause(
    times: np.ndarray,
    min_duration: float = DEFAULT_MIN_PTP_PAUSE_S,
    max_duration: float = DEFAULT_MAX_PTP_PAUSE_S,
    n_search: int = 100,
) -> int | None:
    """Find the first frame after the acquisition timing pause.

    The pause is the first gap between consecutive times, among the first
    ``n_search``, longer than ``min_duration`` and shorter than
    ``max_duration``.

    Parameters
    ----------
    times : np.ndarray, shape (n_frames,)
        Time of each frame, in seconds.
    min_duration : float, optional
        The minimum duration of the pause in seconds, by default
        ``DEFAULT_MIN_PTP_PAUSE_S``.
    max_duration : float, optional
        The maximum duration of the pause in seconds, by default
        ``DEFAULT_MAX_PTP_PAUSE_S``.
    n_search : int, optional
        The number of frames to search for the pause, by default 100.

    Returns
    -------
    int or None
        Index in ``times`` of the first frame after the pause, or None if
        there is no pause in the first ``n_search`` frames.
    """
    time_diff = np.diff(times[:n_search])
    pause_start_ind = np.flatnonzero(
        (time_diff > min_duration) & (time_diff < max_duration)
    )
    return int(pause_start_ind[0] + 1) if len(pause_start_ind) else None


def _first_frame_after_timing_pause(
    times: np.ndarray, pos_timestamps: np.ndarray
) -> int | None:
    """Find a camera file's first frame after the acquisition timing pause.

    The pause is looked for (:func:`_first_frame_after_pause`) among the
    frames whose ``PosTimestamp`` differs from the previous frame's: a
    repeated ``PosTimestamp`` (the stream stopped or stalled) gives no
    new arrival time.

    Parameters
    ----------
    times : np.ndarray, shape (n_frames,)
        Time of each frame of the camera file, in seconds: its arrival time
        on the .rec clock or, if that is unknown, its camera clock time.
    pos_timestamps : np.ndarray, shape (n_frames,)
        Trodes timestamp (``PosTimestamp``) of each frame.

    Returns
    -------
    int or None
        Frame index in the camera file of the first frame after the pause, or
        None if there is no pause.
    """
    pos_timestamps = np.asarray(pos_timestamps)
    new_time_frames = np.flatnonzero(
        np.concatenate(([True], pos_timestamps[1:] != pos_timestamps[:-1]))
    )
    pause = _first_frame_after_pause(np.asarray(times)[new_time_frames])
    return None if pause is None else int(new_time_frames[pause])


def find_large_frame_jumps(
    frame_count: np.ndarray, min_frame_jump: int = 15
) -> np.ndarray:
    """Find large frame jumps in the video.

    Parameters
    ----------
    frame_count : np.ndarray, shape (n_frames,)
        An array of frame counts for each frame in the video.
    min_frame_jump : int, optional
        The minimum number of frames to consider a jump as large, by default 15.

    Returns
    -------
    np.ndarray, shape (n_frames,)
        A boolean array indicating whether each frame has a large jump.
    """
    logger = logging.getLogger("convert")
    frame_count = np.asarray(frame_count)

    is_large_frame_jump = np.insert(np.diff(frame_count) > min_frame_jump, 0, False)

    logger.info(f"big frame jumps: {np.nonzero(is_large_frame_jump)[0]}")

    return is_large_frame_jump


def detect_repeat_timestamps(timestamps: np.ndarray) -> np.ndarray:
    """Detects repeated timestamps in an array of timestamps.

    Parameters
    ----------
    timestamps : np.ndarray, shape (n_timestamps,)
        Array of timestamps.

    Returns
    -------
    np.ndarray, shape (n_timestamps,)
        Boolean array indicating whether each timestamp is repeated.
    """
    if len(timestamps) < 2:
        return np.array([False] * len(timestamps), dtype=bool)
    # Detect where current timestamp is <= previous timestamp
    return np.insert(timestamps[:-1] >= timestamps[1:], 0, False)


def detect_trodes_time_repeats_or_frame_jumps(
    trodes_time: np.ndarray, frame_count: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Detects if a Trodes time index repeats, indicating that the Trodes clock has frozen
    due to headstage disconnects. Also detects large frame jumps.

    Parameters
    ----------
    trodes_time : np.ndarray, shape (n_frames,)
        Array of Trodes time indices.
    frame_count : np.ndarray, shape (n_frames,)
        Array of frame counts.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        A tuple containing two arrays:
        - non_repeat_timestamp_labels : np.ndarray, shape (n_valid_frames,)
            Array of labels for non-repeating timestamps.
        - non_repeat_timestamp_labels_id : np.ndarray, shape (n_unique_labels,)
            Array of unique IDs for non-repeating timestamps.
    """
    logger = logging.getLogger("convert")

    trodes_time = np.asarray(trodes_time)
    is_repeat_timestamp = detect_repeat_timestamps(trodes_time)
    logger.info(f"repeat timestamps ind: {np.nonzero(is_repeat_timestamp)[0]}")

    is_large_frame_jump = find_large_frame_jumps(frame_count)
    is_repeat_timestamp = np.logical_or(is_repeat_timestamp, is_large_frame_jump)

    repeat_timestamp_labels = label(is_repeat_timestamp)[0]
    repeat_timestamp_labels_id, repeat_timestamp_label_counts = np.unique(
        repeat_timestamp_labels, return_counts=True
    )
    is_repeat = np.logical_and(
        repeat_timestamp_labels_id != 0, repeat_timestamp_label_counts > 2
    )
    repeat_timestamp_labels_id = repeat_timestamp_labels_id[is_repeat]
    repeat_timestamp_label_counts = repeat_timestamp_label_counts[is_repeat]
    is_repeat_timestamp[
        ~np.isin(repeat_timestamp_labels, repeat_timestamp_labels_id)
    ] = False

    non_repeat_timestamp_labels = label(~is_repeat_timestamp)[0]
    non_repeat_timestamp_labels_id = np.unique(non_repeat_timestamp_labels)
    non_repeat_timestamp_labels_id = non_repeat_timestamp_labels_id[
        non_repeat_timestamp_labels_id != 0
    ]

    return (non_repeat_timestamp_labels, non_repeat_timestamp_labels_id)


def find_camera_dio_channel(nwb_file: NWBFile) -> np.ndarray:
    """Finds the timestamp data for the camera DIO channel within an NWB file's
    behavioral events. Assumes a single channel name contains "camera ticks".

    Parameters
    ----------
    nwb_file : NWBFile
        The NWBFile object to search within.

    Returns
    -------
    np.ndarray, shape (n_camera_ticks,)
        The timestamps (in seconds) of the camera DIO channel.

    Raises
    ------
    ValueError
        If zero or multiple DIO channels containing "camera ticks" are found,
        or if the necessary processing modules/interfaces are missing.
    KeyError
        If 'behavior' processing module or 'behavioral_events' interface is missing.
    """
    try:
        behavior_module = nwb_file.processing["behavior"]
        behavior_module.data_interfaces["behavioral_events"]
    except KeyError as e:
        raise KeyError(
            f"Missing required NWB structure: {e}. Ensure 'behavior' module and 'behavioral_events' interface exist."
        ) from e

    dio_camera_name = [
        key
        for key in nwb_file.processing["behavior"]
        .data_interfaces["behavioral_events"]
        .time_series
        if "camera ticks" in key
    ]
    if len(dio_camera_name) > 1:
        raise ValueError(
            f"Multiple camera DIO channels found by name ('camera ticks'): {dio_camera_name}. "
            "Processing supports only one such channel for non-PTP alignment."
        )

    if len(dio_camera_name) == 0:
        raise ValueError(
            "No camera DIO channel found by name containing 'camera ticks'. "
            "Check channel names in NWB file or metadata YAML. Required for non-PTP alignment."
        )

    return (
        nwb_file.processing["behavior"]
        .data_interfaces["behavioral_events"]
        .time_series[dio_camera_name[0]]
        .timestamps
    )


def _unwrap_frame_count(frame_count: np.ndarray) -> np.ndarray:
    """Unwrap a camera's frame counter.

    On PvAPI cameras the counter wraps from 65535 to 1.

    Parameters
    ----------
    frame_count : np.ndarray, shape (n_frames,)
        ``HWframeCount`` of each frame.

    Returns
    -------
    np.ndarray, shape (n_frames,)
        The frame count, increasing through each wrap.
    """
    return np.unwrap(
        np.asarray(frame_count).astype(np.int32), period=np.iinfo(np.uint16).max
    )


def _frame_count(camera_data: np.ndarray) -> np.ndarray:
    """Camera frame counter of each frame of a .cameraHWSync file's data.

    Named ``frameCount`` in some files.
    """
    names = camera_data.dtype.names
    field = "HWframeCount" if "HWframeCount" in names else "frameCount"
    return np.asarray(camera_data[field]).reshape(-1)


def _hw_timestamps_s(camera_data: np.ndarray) -> np.ndarray:
    """Camera ``HWTimestamp`` (nanoseconds in the file) in seconds.

    Parameters
    ----------
    camera_data : np.ndarray
        Data of a .cameraHWSync file (:func:`read_trodes_datafile`).

    Returns
    -------
    np.ndarray, shape (n_frames,)
        ``HWTimestamp`` of each frame, in seconds.
    """
    return (
        np.asarray(camera_data["HWTimestamp"]).reshape(-1).astype(np.float64)
        / NANOSECONDS_PER_SECOND
    )


def _get_position_timestamps_ptp(
    video_timestamps: pd.DataFrame,
    camera_timing: "CameraTiming",
    camera_filepath: Path,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Processes video timestamps using PTP logic, or, without PTP, the same
    frame times from the camera DIO pulses. Sets index to the frame times
    (seconds) and removes initial frames before the timing pause and frames
    without times.

    Parameters
    ----------
    video_timestamps : pd.DataFrame
        DataFrame containing 'HWTimestamp' (nanoseconds), 'HWframeCount' and
        'video_frame_ind' columns. Index is typically Trodes time (sample count).
    camera_timing : CameraTiming
        Times of the camera file's frames and its first frame after the
        timing pause (:func:`get_camera_timing`).
    camera_filepath : Path
        The .cameraHWSync file, named in errors.
    logger : logging.Logger
        Logger instance.

    Returns
    -------
    pd.DataFrame
        Processed DataFrame indexed by frame time in seconds, with initial pause
        frames removed.

    Raises
    ------
    KeyError
        If 'HWTimestamp' column is missing from the input DataFrame.
    ValueError
        If the camera file is untimed, or there is no timing pause in the
        first 100 frames.
    """
    if "HWTimestamp" not in video_timestamps.columns:
        raise KeyError(
            "'HWTimestamp' column missing from input DataFrame for PTP processing."
        )

    if camera_timing.is_untimed:
        raise ValueError(
            f"{Path(camera_filepath).name}: the camera's frames have no times "
            f"(see {_FALLBACK_TABLE_PATH})"
        )
    frame_ind = video_timestamps["video_frame_ind"].to_numpy()
    video_timestamps = video_timestamps.drop(
        columns=["HWframeCount", "HWTimestamp"]
    ).set_index(pd.Index(camera_timing.frame_timestamps[frame_ind], name="time"))

    # Ignore positions before the timing pause. With PTP it is found on the
    # frames' arrival times at the recording computer, not the camera clock: a
    # camera that locks to PTP time at the pause jumps from 1970 there, which
    # hides the pause in its clock. With camera DIO it is where the frame
    # counter restarts.
    first_frame = camera_timing.first_frame_after_pause
    if first_frame is None:
        raise ValueError(
            f"{Path(camera_filepath).name}: no acquisition timing pause (a "
            f"{DEFAULT_MIN_PTP_PAUSE_S}-{DEFAULT_MAX_PTP_PAUSE_S} s gap between "
            "frame arrival times on the .rec clock) in the first 100 frames, so "
            "the frames before the camera's timing sync cannot be dropped from "
            f"the position. {UNEXPECTED_CAMERA_TIMING}"
        )
    # frames without times (camera clock in 1970 with no .rec arrival time)
    video_timestamps = video_timestamps.loc[
        (frame_ind >= first_frame) & ~np.isnan(video_timestamps.index)
    ]
    if len(video_timestamps.index) > 1:
        frame_rate = 1 / np.median(np.diff(video_timestamps.index))
        logger.info(
            f"Camera frame rate estimated from frame times (after pause removal):"
            f" {frame_rate:.1f} frames/s"
        )
    else:
        logger.warning(
            "Less than 2 timestamps remain after PTP pause removal; cannot estimate frame rate."
        )

    return video_timestamps


class PTPOffsetSummary(NamedTuple):
    """Offsets of a PTP camera clock from the frames' arrival times, frame by frame.

    Attributes
    ----------
    rec_time : np.ndarray, shape (n_frames,)
        Host clock time (seconds) of each frame's arrival: the raw SysClock of
        the packet whose Trodes timestamp is the frame's ``PosTimestamp``.
    is_comparable : np.ndarray of bool, shape (n_frames,)
        False where ``rec_time`` does not give the frame's arrival time: its
        ``PosTimestamp`` equals the previous or the next frame's (Trodes'
        counter froze: the stream stopped or stalled while the camera kept
        running; the first frame of such a run may already be stale), or it
        has no packet of its own and the packets around it are more than
        ``MAX_INTERPOLATION_GAP_S`` apart (it is inside a gap of the .rec
        file, e.g. a stall) or it arrived more than ``MAX_EXTRAPOLATION_S``
        before or after the .rec.
    segment : np.ndarray of int, shape (n_frames,)
        Camera clock segment of each frame, numbered from 0 in frame order
        (see :func:`_camera_clock_segments`). Within a segment the camera
        clock is continuous, so it is in one state, on PTP time or not.
    offset_s : np.ndarray, shape (n_frames,)
        De-jittered offset of every frame, in seconds: ``HWTimestamp`` minus
        the segment's line through its comparable frames' arrival times
        against their camera clock (:func:`_fit_camera_clock`), evaluated at
        the frame's ``HWTimestamp``. Single late arrivals do not move it. NaN
        for the frames of a segment with no comparable frame and for the
        frames of ``is_late``, which are not checked.
    is_bad : np.ndarray of bool, shape (n_frames,)
        Checked frames whose camera time is in 1970 or whose ``offset_s`` is
        outside the valid window.
    is_late : np.ndarray of bool, shape (n_frames,)
        Frames that arrived late for up to ``LATE_DELIVERY_MAX_S`` before or
        after the camera stopped or restarted: their arrival times cannot tell
        a late delivery from a camera clock that is behind, and nothing else
        shows a step of the clock, so it is kept, unchecked.
    frame_period : np.ndarray, shape (n_frames,)
        Frame period (seconds) of the camera at each frame
        (:func:`_frame_periods`).
    is_restart : np.ndarray of bool, shape (n_frames,)
        First frames after a camera restart: the frame count does not go on.
    first_frame_after_pause : int or None
        Frame index of the first frame after the acquisition timing pause,
        found on ``rec_time`` (:func:`_first_frame_after_timing_pause`), or
        None if there is no pause.
    """

    rec_time: np.ndarray
    is_comparable: np.ndarray
    segment: np.ndarray
    offset_s: np.ndarray
    is_bad: np.ndarray
    is_late: np.ndarray
    frame_period: np.ndarray
    is_restart: np.ndarray
    first_frame_after_pause: int | None


class CounterRestartError(ValueError):
    """The .rec Trodes counter decreases within a .rec file other than by one wrap."""


def _is_counter_restart(step):
    """Whether steps of the Trodes counter are restarts.

    A decrease by more than half the counter's period is a wrap instead.
    """
    return (-TRODES_COUNTER_PERIOD // 2 < step) & (step < 0)


# packets compared per step when looking for counter decreases, to bound memory
_COUNTER_CHUNK_SIZE = 2**24


def _find_counter_wrap(sample_count: np.ndarray) -> int | None:
    """Find where a run of the Trodes counter wraps.

    Parameters
    ----------
    sample_count : np.ndarray, shape (n_packets,)
        Trodes timestamp of each packet of the run (:meth:`RecClock.counter_runs`).

    Returns
    -------
    int or None
        Index of the first packet after the wrap, or None if the counter only
        increases.

    Raises
    ------
    CounterRestartError
        If the counter decreases more than once, or once without wrapping
        (the parts before and after overlap in value).
    """
    decrease = []
    for start in range(0, max(len(sample_count) - 1, 0), _COUNTER_CHUNK_SIZE):
        chunk = sample_count[start : start + _COUNTER_CHUNK_SIZE + 1]
        decrease.extend(start + np.flatnonzero(chunk[1:] < chunk[:-1]))
    if not decrease:
        return None
    if len(decrease) == 1 and sample_count[-1] < sample_count[0]:
        return int(decrease[0]) + 1
    raise CounterRestartError(
        f"the Trodes counter decreases at {len(decrease)} packet(s) of the run "
        f"(first at packet {decrease[0] + 1})"
    )


class RecClock:
    """Trodes counter and host clock of each packet of a session's .rec files.

    The host clock is each packet's raw SysClock, read from the .rec file only
    at the packets asked for. PTP camera time is on the same host clock, so
    the camera check compares the two directly, without the straight-line fit
    of SysClock on the Trodes counter used for the ephys timestamps. SysClock
    has a few ms of block jitter because packets reach the computer in
    USB/ethernet blocks.

    Parameters
    ----------
    neo_io : list[SpikeGadgetsRawIO]
        The session's .rec readers in packet order (``rec_dci.neo_io``).
    sample_count : np.ndarray, shape (n_packets,)
        Trodes timestamp of each packet of the session, in the same order.
    rec_dci_timestamps : np.ndarray, shape (n_packets,)
        The converter's timestamp (seconds) of each packet, used as the host
        clock only for recordings without SysClock.
    """

    def __init__(
        self,
        neo_io: list,
        sample_count: np.ndarray,
        rec_dci_timestamps: np.ndarray,
    ):
        self.sample_count = sample_count
        self._neo_io = neo_io
        self._timestamps = rec_dci_timestamps
        self._io_start = np.concatenate(
            ([0], np.cumsum([io._raw_memmap.shape[0] for io in neo_io]))
        )
        if self._io_start[-1] != len(sample_count):
            raise ValueError(
                f"{len(sample_count)} sample counts for {self._io_start[-1]} "
                ".rec packets"
            )
        self.has_sys_clock = all(io.sysClock_byte for io in neo_io)

    def epoch_slice(self, rec_filepaths: list[str]) -> slice:
        """Packets of an epoch's .rec files.

        Parameters
        ----------
        rec_filepaths : list[str]
            The epoch's .rec files.

        Returns
        -------
        slice
            The epoch's packets in the session.

        Raises
        ------
        ValueError
            If none of the files is in the session or they are not consecutive.
        """
        rec_filepaths = {str(path) for path in rec_filepaths}
        io_ind = np.flatnonzero([io.filename in rec_filepaths for io in self._neo_io])
        if not len(io_ind) or np.any(np.diff(io_ind) != 1):
            raise ValueError(
                f"The .rec files {sorted(rec_filepaths)} are not consecutive files "
                "of the session"
            )
        return slice(
            int(self._io_start[io_ind[0]]), int(self._io_start[io_ind[-1] + 1])
        )

    def counter_runs(self, epoch_slice: slice) -> list[tuple[slice, list[str]]]:
        """An epoch's packets, split where the Trodes counter restarts.

        The counter restarts where it decreases between the last packet of
        one .rec file and the first of the next (the recording was stopped
        and started again), by less than half the counter period (more is a
        wrap).

        Parameters
        ----------
        epoch_slice : slice
            The epoch's packets (:meth:`epoch_slice`).

        Returns
        -------
        list[tuple[slice, list[str]]]
            Each run's packets and its .rec files, in order.
        """
        io_ind = np.flatnonzero(
            (self._io_start[:-1] >= epoch_slice.start)
            & (self._io_start[:-1] < epoch_slice.stop)
        )
        runs = []
        for i in io_ind:
            start, stop = int(self._io_start[i]), int(self._io_start[i + 1])
            step = int(self.sample_count[start]) - int(self.sample_count[start - 1])
            if not runs or _is_counter_restart(step):
                runs.append([start, stop, []])
            runs[-1][1] = stop
            runs[-1][2].append(self._neo_io[i].filename)
        return [(slice(start, stop), files) for start, stop, files in runs]

    def host_time(self, packet_ind: np.ndarray) -> np.ndarray:
        """Host clock time of packets.

        Parameters
        ----------
        packet_ind : np.ndarray of int, shape (n,)
            Session index of each packet.

        Returns
        -------
        np.ndarray, shape (n,)
            The packets' raw SysClock in seconds.
        """
        packet_ind = np.asarray(packet_ind)
        if not self.has_sys_clock:
            # Without SysClock, the converter's timestamps (the header sampling
            # rate from the file's creation time) are the only host time. No
            # PTP-flagged .rec file without SysClock was found among the 4,205
            # PTP-flagged lab .rec files scanned.
            return self._timestamps[packet_ind]
        host_time = np.empty(len(packet_ind), dtype=np.float64)
        io_ind = np.searchsorted(self._io_start, packet_ind, side="right") - 1
        for i in np.unique(io_ind):
            is_io = io_ind == i
            host_time[is_io] = (
                self._neo_io[i].get_sys_clock_at(packet_ind[is_io] - self._io_start[i])
                / NANOSECONDS_PER_SECOND
            )
        return host_time

    @property
    def nwb_timestamps(self) -> np.ndarray:
        """The converter's timestamps (seconds) of every packet of the session.

        Returns
        -------
        np.ndarray, shape (n_packets,)
            ``rec_dci_timestamps`` as given.
        """
        return self._timestamps

    def nwb_time(self, packet_ind: np.ndarray) -> np.ndarray:
        """NWB time of packets, the time base of the ephys.

        Parameters
        ----------
        packet_ind : np.ndarray of int, shape (n,)
            Session index of each packet.

        Returns
        -------
        np.ndarray, shape (n,)
            The converter's timestamps (seconds) of the packets: SysClock
            regressed on the Trodes counter, or without SysClock the counter
            at the header sampling rate.
        """
        return self._timestamps[np.asarray(packet_ind)]

    def file_packet(self, packet: int) -> tuple[str, int]:
        """The .rec file holding a packet, and the packet's index in it.

        Parameters
        ----------
        packet : int
            Session index of the packet.

        Returns
        -------
        filename : str
            The .rec file's name.
        packet_in_file : int
            The packet's index in that file.
        """
        i = int(np.searchsorted(self._io_start, packet, side="right")) - 1
        return Path(self._neo_io[i].filename).name, int(packet - self._io_start[i])


def _arrival_times(
    pos_timestamps: np.ndarray,
    *,
    rec_clock: RecClock,
    epoch_slice: slice,
    camera_filepath: Path | str,
) -> tuple[np.ndarray, np.ndarray]:
    """Host clock time of each frame's arrival, from its ``PosTimestamp``.

    See :func:`compute_ptp_offsets` for how a frame's arrival time is found.
    In an epoch split across .rec files whose Trodes counter restarts
    between them (:meth:`RecClock.counter_runs`), a ``PosTimestamp`` could
    be a packet of either run. Frames are in time order, and their
    ``PosTimestamp`` drops where the counter restarted (a drop of more than
    half the 32-bit counter is a wrap), so the frames are split at those
    drops and each part is looked up in one run's packets
    (:func:`_run_arrival_times`): in order, if there are as many parts as
    runs; else from the run of the .rec file named like the camera file
    (Trodes names a camera file after its recording), if exactly one is.

    Parameters
    ----------
    pos_timestamps : np.ndarray, shape (n_frames,)
        Trodes timestamp (``PosTimestamp``) of each frame.
    rec_clock : RecClock
        The session's packets.
    epoch_slice : slice
        The camera's epoch's packets (:meth:`RecClock.epoch_slice`).
    camera_filepath : Path or str
        The .cameraHWSync file, matched to a .rec file by name and named in
        errors.

    Returns
    -------
    rec_time : np.ndarray, shape (n_frames,)
        Arrival time (seconds) of each frame on the host clock.
    is_arrival_unknown : np.ndarray of bool, shape (n_frames,)
        Frames with no packet of their own whose packets before and after are
        more than ``MAX_INTERPOLATION_GAP_S`` apart, or that arrived more than
        ``MAX_EXTRAPOLATION_S`` before or after the run's packets.

    Raises
    ------
    CounterRestartError
        If the Trodes counter decreases within a .rec file other than by one
        wrap.
    ValueError
        If the counter restarts between the epoch's .rec files and the frames
        cannot be assigned to the runs unambiguously.
    """
    runs = rec_clock.counter_runs(epoch_slice)
    if len(runs) == 1:
        return _run_arrival_times(
            pos_timestamps, rec_clock=rec_clock, run_slice=epoch_slice
        )
    pos_timestamps = np.asarray(pos_timestamps).astype(np.int64)
    step = np.diff(pos_timestamps)
    drops = np.flatnonzero(_is_counter_restart(step)) + 1
    parts = np.split(np.arange(len(pos_timestamps)), drops)
    stem = Path(camera_filepath).name.split(".")[0]
    named = [
        i
        for i, (_, files) in enumerate(runs)
        if stem in {Path(file).name.split(".")[0] for file in files}
    ]
    if len(parts) == len(runs):
        first_run = 0
    elif len(named) == 1 and named[0] + len(parts) <= len(runs):
        first_run = named[0]
    else:
        raise ValueError(
            f"{Path(camera_filepath).name}: the .rec counter restarts "
            f"{len(runs) - 1} time(s) between the epoch's .rec files "
            f"({', '.join(Path(file).name for _, files in runs for file in files)}), "
            f"and the camera's PosTimestamp drops {len(drops)} time(s), so its "
            "frames cannot be matched to the .rec files unambiguously. Name the "
            "camera file after the .rec file it was recorded with, or give the "
            ".rec files separate epochs."
        )
    rec_time = np.empty(len(pos_timestamps))
    is_arrival_unknown = np.empty(len(pos_timestamps), dtype=bool)
    for frames, (run_slice, _) in zip(parts, runs[first_run:]):
        rec_time[frames], is_arrival_unknown[frames] = _run_arrival_times(
            pos_timestamps[frames], rec_clock=rec_clock, run_slice=run_slice
        )
    return rec_time, is_arrival_unknown


def _seconds_per_tick(ticks: np.ndarray, time: np.ndarray) -> float:
    """SysClock seconds per tick of the Trodes counter while it runs.

    The counter can stand still while SysClock runs on (a .rec pause or stall).
    Intervals whose rate is more than ``MAX_RATE_DEVIATION`` off the median
    are left out.

    Parameters
    ----------
    ticks : np.ndarray of int, shape (n,)
        Counter of packets spread over the recording, increasing.
    time : np.ndarray, shape (n,)
        Their SysClock, in seconds.

    Returns
    -------
    float
        Seconds per tick (NaN for fewer than two packets).
    """
    if len(ticks) < 2:
        return np.nan
    tick_step, time_step = np.diff(ticks), np.diff(time)
    rate = time_step / tick_step
    median_rate = np.median(rate)
    is_running = np.abs(rate - median_rate) <= MAX_RATE_DEVIATION * median_rate
    return float(time_step[is_running].sum() / tick_step[is_running].sum())


def _run_arrival_times(
    pos_timestamps: np.ndarray, *, rec_clock: RecClock, run_slice: slice
) -> tuple[np.ndarray, np.ndarray]:
    """Host clock time of frames' arrival in one run of the Trodes counter.

    See :func:`compute_ptp_offsets` for how a frame's arrival time is found.

    Parameters
    ----------
    pos_timestamps : np.ndarray, shape (n_frames,)
        Trodes timestamp (``PosTimestamp``) of each frame.
    rec_clock : RecClock
        The session's packets.
    run_slice : slice
        Packets of the run (:meth:`RecClock.counter_runs`), in which the
        counter does not restart.

    Returns
    -------
    rec_time : np.ndarray, shape (n_frames,)
        Arrival time (seconds) of each frame on the host clock.
    is_arrival_unknown : np.ndarray of bool, shape (n_frames,)
        Frames with no packet of their own whose packets before and after are
        more than ``MAX_INTERPOLATION_GAP_S`` apart, or that arrived more than
        ``MAX_EXTRAPOLATION_S`` before or after the run's packets.

    Raises
    ------
    CounterRestartError
        If the Trodes counter decreases within the run other than by one
        wrap.
    """
    run_sample_count = rec_clock.sample_count[run_slice]
    n_packets = len(run_sample_count)
    # Like `wrapped_digitize`, a counter that wraps once within the run is
    # searched in its two sorted parts.
    wrap_point = _find_counter_wrap(run_sample_count)
    # first packet after the wrap (n_packets: none)
    after_wrap = n_packets if wrap_point is None else wrap_point

    def packet_ticks(ind):
        """Counter of these packets, counting on through the wrap."""
        return run_sample_count[ind].astype(np.int64) + TRODES_COUNTER_PERIOD * (
            ind >= after_wrap
        )

    first_tick, last_tick = packet_ticks(np.array([0, n_packets - 1])).tolist()
    # Frames' ticks counted on from the first packet. A camera can run before
    # and after the .rec: a frame outside it is nearer to one of its ends.
    pos_ticks = (
        first_tick
        + (np.asarray(pos_timestamps).astype(np.int64) - first_tick)
        % TRODES_COUNTER_PERIOD
    )
    is_before = (pos_ticks > last_tick) & (
        first_tick + TRODES_COUNTER_PERIOD - pos_ticks < pos_ticks - last_tick
    )
    pos_ticks[is_before] -= TRODES_COUNTER_PERIOD

    # packets at or after (after) and before (before) each frame's timestamp;
    # the first or last packet for both outside the run
    after = np.where(pos_ticks > last_tick, n_packets - 1, 0)
    before = after.copy()
    is_inside = (pos_ticks >= first_tick) & (pos_ticks <= last_tick)
    is_wrapped = pos_ticks >= TRODES_COUNTER_PERIOD
    for is_part, start, stop in (
        (is_inside & ~is_wrapped, 0, after_wrap),
        (is_inside & is_wrapped, after_wrap, n_packets),
    ):
        # match the counter's dtype so searchsorted does not copy the counter
        values = (pos_ticks[is_part] % TRODES_COUNTER_PERIOD).astype(
            run_sample_count.dtype
        )
        # (start or stop: between the packets on the two sides of the wrap)
        after[is_part] = start + np.searchsorted(run_sample_count[start:stop], values)
        before[is_part] = np.maximum(after[is_part] - 1, 0)
    before_ticks, after_ticks = packet_ticks(before), packet_ticks(after)

    rate_ind = np.unique(
        np.linspace(0, n_packets - 1, N_RATE_INTERVALS + 1).astype(np.int64)
    )
    # read each packet's SysClock once
    read_ind, read_inverse = np.unique(
        np.concatenate((before, after, rate_ind)), return_inverse=True
    )
    before_time, after_time, rate_time = np.split(
        rec_clock.host_time(run_slice.start + read_ind)[read_inverse],
        [len(before), len(before) + len(after)],
    )
    seconds_per_tick = _seconds_per_tick(packet_ticks(rate_ind), rate_time)
    # dropped packet: interpolate between the packets before and after
    is_between = (before_ticks < pos_ticks) & (pos_ticks < after_ticks)
    between_fraction = (pos_ticks - before_ticks) / np.where(
        is_between, after_ticks - before_ticks, 1
    )
    # otherwise: from the nearest packet (exact match, or before the first or
    # after the last packet), by the signed tick difference
    tick_diff = pos_ticks - after_ticks
    rec_time = np.where(
        is_between,
        before_time + between_fraction * (after_time - before_time),
        after_time + tick_diff * seconds_per_tick,
    )
    is_arrival_unknown = np.where(
        is_between,
        after_time - before_time > MAX_INTERPOLATION_GAP_S,
        np.abs(rec_time - after_time) > MAX_EXTRAPOLATION_S,
    )
    return rec_time, is_arrival_unknown


def compute_ptp_offsets(
    hw_timestamps: np.ndarray,
    pos_timestamps: np.ndarray,
    frame_count: np.ndarray,
    *,
    camera_filepath: Path | str,
    rec_clock: RecClock,
    epoch_slice: slice,
    offset_window: tuple[float, float] = DEFAULT_PTP_OFFSET_WINDOW_S,
) -> PTPOffsetSummary:
    """Compare each frame's PTP camera time with the host clock time of its arrival.

    The arrival time of a frame is the raw SysClock (see :class:`RecClock`) of
    the packet whose Trodes timestamp equals the frame's ``PosTimestamp``. A
    frame with no such packet in the epoch gets SysClock interpolated between
    the packets before and after it (a dropped packet; at a counter wrap, the
    last packet before the wrap and the first after it), or, before the first
    or after the last packet, the nearest packet's SysClock plus the tick
    difference times the SysClock seconds per tick of the running counter
    (:func:`_seconds_per_tick`). Only the epoch's
    packets are searched, without copying them, and SysClock is read only at
    the packets used. Frames that arrived while the stream was stopped or
    stalled, or inside a gap of the .rec file, are not comparable; see
    ``PTPOffsetSummary.is_comparable``.

    Whether the camera clock is on PTP time can only change where the clock
    is discontinuous: locking to or unlocking from PTP time steps it. A late
    delivery of frames to the recording computer moves only their arrival
    times. So the frames are split into camera clock segments where the
    camera clock is discontinuous, or where their arrival time minus camera
    clock steps and stays there (a clock step hidden by an acquisition stall
    of the same size; :func:`_camera_clock_segments`), and a
    robust line through each segment's arrival times against its camera
    clock (:func:`_fit_camera_clock`) gives every frame of the segment a
    de-jittered offset, ``HWTimestamp`` minus the line. A frame is off PTP
    time if its camera clock is in 1970 or its de-jittered offset is outside
    ``offset_window``. The line can have a slope other than 1 (a free-running
    camera clock drifts), so only part of a segment may be off PTP time. A
    segment with no comparable frame (every frame arrived outside the .rec
    recording), and frames that arrived late around a camera stop or restart
    (``PTPOffsetSummary.is_late``), are left unchecked: NaN offset, not bad.

    Parameters
    ----------
    hw_timestamps : np.ndarray, shape (n_frames,)
        Camera ``HWTimestamp`` of every frame of the camera file, in seconds.
    pos_timestamps : np.ndarray, shape (n_frames,)
        Trodes timestamp (``PosTimestamp``) of each frame.
    frame_count : np.ndarray, shape (n_frames,)
        Camera ``HWframeCount`` of each frame.
    camera_filepath : Path or str
        The .cameraHWSync file, named in errors.
    rec_clock : RecClock
        The session's packets.
    epoch_slice : slice
        The camera's epoch's packets (:meth:`RecClock.epoch_slice`).
    offset_window : tuple[float, float], optional
        Valid ``(min, max)`` de-jittered offset in seconds, by default
        ``DEFAULT_PTP_OFFSET_WINDOW_S``.

    Returns
    -------
    PTPOffsetSummary
        Per-frame arrival times, camera clock segments, de-jittered offsets,
        the frames off PTP time, and the first frame after the timing pause.

    Raises
    ------
    CounterRestartError
        If the Trodes counter decreases within a .rec file other than by one
        wrap, so frames cannot be matched to packets.
    ValueError
        If a segment's arrival times do not increase with its camera clock, or
        if the counter restarts between the epoch's .rec files and the frames
        cannot be assigned to them (:func:`_arrival_times`).
    """
    hw_timestamps = np.asarray(hw_timestamps)
    pos_timestamps = np.asarray(pos_timestamps)
    rec_time, is_arrival_unknown = _arrival_times(
        pos_timestamps,
        rec_clock=rec_clock,
        epoch_slice=epoch_slice,
        camera_filepath=camera_filepath,
    )

    # every frame of a run sharing one PosTimestamp, the first included: the
    # counter froze before the next frame, so it may have frozen before this one
    is_frozen = _repeats_neighbour(pos_timestamps)
    is_comparable = ~is_frozen & ~is_arrival_unknown
    # the timing pause, found on the arrival times; position drops the frames
    # before it
    first_frame_after_pause = _first_frame_after_timing_pause(rec_time, pos_timestamps)
    frame_period = _frame_periods(hw_timestamps, frame_count)
    segment, is_clock_step = _camera_clock_segments(
        hw_timestamps, frame_count, frame_period, is_comparable
    )
    segment, is_late = _split_at_arrival_steps(
        segment,
        is_clock_step,
        hw_timestamps,
        rec_time,
        is_comparable,
        frame_period,
        offset_window,
    )
    offset_s = _dejittered_offsets(
        hw_timestamps,
        rec_time,
        is_comparable & ~is_late,
        segment,
        camera_filepath=camera_filepath,
    )
    is_late |= _late_segments(
        hw_timestamps, offset_s, segment, is_clock_step, offset_window
    )
    offset_s[is_late] = np.nan
    is_bad = ~np.isnan(offset_s) & (
        (hw_timestamps < YEAR_2000_S) | ~_is_in_window(offset_s, offset_window)
    )
    return PTPOffsetSummary(
        rec_time=rec_time,
        is_comparable=is_comparable,
        segment=segment,
        offset_s=offset_s,
        is_bad=is_bad,
        is_late=is_late,
        frame_period=frame_period,
        is_restart=np.append(False, np.diff(_unwrap_frame_count(frame_count)) <= 0),
        first_frame_after_pause=first_frame_after_pause,
    )


def _camera_clock_segments(
    hw_timestamps: np.ndarray,
    frame_count: np.ndarray,
    frame_period: np.ndarray,
    is_comparable: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a camera file's frames where the camera clock is discontinuous.

    The camera clock advances by the frame period times the frame count step
    while its state does not change. A new segment starts at a frame where

    - the camera clock step differs from the frame count step times the
      frame period by more than half a frame period (the clock was stepped,
      e.g. on locking to PTP time),
    - the frame count does not increase (the camera restarted acquisition,
      as at the acquisition timing pause; the 65535 to 1 wrap is unwrapped
      first), or
    - the camera clock crosses into or out of 1970 (before 2000).

    (:func:`_split_at_arrival_steps` finds the clock steps that a stall hides.)

    A segment with no comparable frame (all arrived while the stream was stopped
    or stalled, or inside a .rec gap) cannot be checked on its own. It is joined
    to the segment before it, or else after it, if the camera clock advances by
    one frame period (within half a period) between them without crossing 1970:
    only the frame counter restarted, the clock did not step, so its state did
    not change. Otherwise it is left unchecked (see :func:`_dejittered_offsets`):
    its frames arrived outside the .rec recording, e.g. a camera restart after
    the .rec stopped.

    Parameters
    ----------
    hw_timestamps : np.ndarray, shape (n_frames,)
        Camera ``HWTimestamp`` of every frame of the camera file, in seconds.
    frame_count : np.ndarray, shape (n_frames,)
        Camera ``HWframeCount`` of each frame.
    frame_period : np.ndarray, shape (n_frames,)
        Frame period (seconds) at each frame (:func:`_frame_periods`).
    is_comparable : np.ndarray of bool, shape (n_frames,)
        Frames whose arrival time can be compared with their camera clock.

    Returns
    -------
    segment : np.ndarray of int, shape (n_frames,)
        Segment of each frame, numbered from 0 in frame order.
    is_clock_step : np.ndarray of bool, shape (n_frames,)
        First frames of the segments that begin with a step of the camera clock
        itself: it differs from the step of the frame count, which goes on.
    """
    hw_step = np.diff(hw_timestamps)
    count_step = np.diff(_unwrap_frame_count(frame_count))
    period = frame_period[1:]
    is_1970 = hw_timestamps < YEAR_2000_S
    is_1970_crossing = is_1970[1:] != is_1970[:-1]
    is_split = (
        (np.abs(hw_step - count_step * period) > period / 2)
        | (count_step <= 0)
        | is_1970_crossing
    )
    is_continuous = (np.abs(hw_step - period) <= period / 2) & ~is_1970_crossing

    segment = _segment_of(is_split)
    edges = np.searchsorted(segment, np.arange(segment[-1] + 2))
    is_empty = ~np.logical_or.reduceat(is_comparable, edges[:-1])
    for start, stop in zip(edges[:-1][is_empty], edges[1:][is_empty], strict=True):
        if start > 0 and is_continuous[start - 1]:
            is_split[start - 1] = False
        elif stop < len(segment) and is_continuous[stop - 1]:
            is_split[stop - 1] = False
    is_clock_step = np.append(False, is_split & _is_count_up(frame_count))
    return _segment_of(is_split), is_clock_step


def _repeats_neighbour(values: np.ndarray) -> np.ndarray:
    """Whether each value equals the one before or after it."""
    is_repeat = values[1:] == values[:-1]
    return np.append(False, is_repeat) | np.append(is_repeat, False)


def _segment_of(is_split: np.ndarray) -> np.ndarray:
    """Segment of each frame, given at which frame steps a new one starts."""
    return np.append(0, np.cumsum(is_split))


def _split_at_arrival_steps(
    segment: np.ndarray,
    is_clock_step: np.ndarray,
    hw_timestamps: np.ndarray,
    rec_time: np.ndarray,
    is_comparable: np.ndarray,
    frame_period: np.ndarray,
    offset_window: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Split camera clock segments where the frames' arrival times step.

    Where the comparable frames' arrival time minus camera clock steps by more
    than ``ARRIVAL_STEP_MIN_S`` and stays there (:func:`_arrival_steps`), the
    camera clock stepped while acquisition stalled by as much, so its step per
    frame looks normal (20240823_SC79 epoch 9, camera 1: back 0.27 s at frame
    19153, under a 0.27 s stall), or the arrival times' clock stepped. Frames
    that were only delivered late for up to ``LATE_DELIVERY_MAX_S`` do not split
    a segment (:func:`_split_late_delivery`).

    Parameters
    ----------
    segment : np.ndarray of int, shape (n_frames,)
        Segment of each frame (:func:`_camera_clock_segments`).
    is_clock_step : np.ndarray of bool, shape (n_frames,)
        First frames of the segments that begin with a step of the camera clock.
    hw_timestamps : np.ndarray, shape (n_frames,)
        Camera ``HWTimestamp`` of every frame of the camera file, in seconds.
    rec_time : np.ndarray, shape (n_frames,)
        Arrival time (seconds) of each frame on the host clock.
    is_comparable : np.ndarray of bool, shape (n_frames,)
        Frames whose arrival time can be compared with their camera clock.
    frame_period : np.ndarray, shape (n_frames,)
        Frame period (seconds) at each frame (:func:`_frame_periods`).
    offset_window : tuple[float, float]
        Valid ``(min, max)`` camera minus arrival time in seconds.

    Returns
    -------
    segment : np.ndarray of int, shape (n_frames,)
        Segment of each frame, numbered from 0 in frame order.
    is_late : np.ndarray of bool, shape (n_frames,)
        Frames that arrive late until their segment ends or from its start.
    """
    is_split = np.diff(segment) > 0
    is_late = np.zeros(len(segment), dtype=bool)
    edges = np.searchsorted(segment, np.arange(segment[-1] + 2))
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        frames = start + np.flatnonzero(is_comparable[start:stop])
        # (no period if the camera reports no clock or frame count)
        if len(frames) < 2 or not frame_period[start] > 0:
            continue
        # odd, so the medians are centred on frames
        window = int(np.ceil(ARRIVAL_STEP_WINDOW_S / frame_period[start])) // 2 * 2 + 1
        arrival_minus_hw = rec_time[frames] - hw_timestamps[frames]
        steps, late_until, late_from = _split_late_delivery(
            _arrival_steps(arrival_minus_hw, window, ARRIVAL_STEP_MIN_S),
            arrival_minus_hw,
            hw_timestamps[frames],
            window,
            offset_window,
            is_end_stepped=stop < len(segment) and is_clock_step[stop],
        )
        if late_until > 0:
            is_late[start : frames[late_until]] = True
        if late_from < len(frames):
            is_late[frames[late_from] : stop] = True
        is_split[frames[steps] - 1] = True
    return _segment_of(is_split), is_late


def _frame_periods(hw_timestamps: np.ndarray, frame_count: np.ndarray) -> np.ndarray:
    """Frame period of the camera at each frame.

    The frame rate can change when the camera restarts (20260522_SC142_03_s2,
    camera 1: from 11 to 49 Hz), so each run of frames between restarts has its
    own period.

    Parameters
    ----------
    hw_timestamps : np.ndarray, shape (n_frames,)
        Camera ``HWTimestamp`` of every frame of the camera file, in seconds.
    frame_count : np.ndarray, shape (n_frames,)
        Camera ``HWframeCount`` of each frame, not unwrapped.

    Returns
    -------
    np.ndarray, shape (n_frames,)
        Median camera clock step (seconds) over the steps by one frame in the
        frame's run, or in the whole file if the run has fewer than 3; NaN if
        the file has none.
    """
    hw_step = np.diff(hw_timestamps)
    is_one_frame = np.diff(_unwrap_frame_count(frame_count)) == 1
    if not is_one_frame.any():
        return np.full(len(hw_timestamps), np.nan)
    frame_period = np.full(len(hw_timestamps), np.median(hw_step[is_one_frame]))
    restarts = np.flatnonzero(~_is_count_up(frame_count)) + 1
    for start, stop in zip(
        np.append(0, restarts), np.append(restarts, len(hw_timestamps)), strict=True
    ):
        # (with the step to its first frame: by one frame at a counter wrap)
        steps = slice(max(start - 1, 0), stop - 1)
        run_step = hw_step[steps][is_one_frame[steps]]
        if len(run_step) >= 3:
            frame_period[start:stop] = np.median(run_step)
    return frame_period


def _is_count_up(frame_count: np.ndarray) -> np.ndarray:
    """Whether the frame count, as read, increases at each frame step.

    (When unwrapped, a camera restart after more than half of the counter's
    values looks like a wrap.)
    """
    return np.diff(np.asarray(frame_count).astype(np.int64)) > 0


def _arrival_steps(
    arrival_minus_hw: np.ndarray, window: int, min_step: float
) -> np.ndarray:
    """Find persistent steps in a camera clock segment's arrival times.

    A step of the camera clock shows as a step of arrival time minus camera
    clock that persists, as does a step of the .rec time base. A delivery
    stall followed by a burst makes only the few frames exposed during the
    stall late (on lab data by up to 0.24-0.27 s, so about 8 frames at
    30 Hz), after which arrival minus camera clock returns to its level. A
    free-running or slewed camera clock drifts slowly (up to 390 ppm, 3.9 ms
    in 10 s, on lab data). So at each comparable frame the median over the
    ``window`` comparable frames from it is compared with the median over
    the ``window`` before it: late frames fewer than half the window do not
    move either median, a drift moves them apart by its rate times the
    window, and a step that lasts more than half the window moves them
    apart by its size, at the ``window`` frames around it. Each run of
    frames whose medians differ by more than ``min_step`` in one direction is
    one step. It is placed by fitting two levels with a step between them to the frames
    within ``window`` of the run's middle, by least absolute deviation,
    starting from the two medians there and alternating between placing
    the step and taking each side's median. Frames only arrive late, so
    arrival minus camera clock is a level plus one-sided jitter, and frames
    between the two levels (a transition) belong with the lower one: a step
    up is then moved forward to the first frame at or above the higher
    level minus ``min_step / 2``, and a step down back over the frames just
    before it that are below the higher level minus ``min_step / 2``. Half
    the smallest step keeps this threshold between the two levels, and is
    several times how far frames on a level fall below its median (a few
    ms of drift and packet rounding). On lab data (SC127 20250923 epoch 4,
    a 0.1 s step of the .rec time base) the fit alone put frames
    33,538-33,542 on the higher level, timing them 20-102 ms after they
    arrived. Steps placed fewer than 10 frames apart are one.
    Steps within about ``window`` comparable frames of the segment's ends
    are not found.

    Parameters
    ----------
    arrival_minus_hw : np.ndarray, shape (n_comparable,)
        Arrival time minus camera clock (seconds) of the segment's
        comparable frames, in frame order.
    window : int
        Number of comparable frames compared on each side, odd.
    min_step : float
        Smallest step (seconds) found.

    Returns
    -------
    np.ndarray of int, shape (n_steps,)
        Position in ``arrival_minus_hw`` of the first frame after each step,
        increasing, each at least 1.
    """
    n_frames = len(arrival_minus_hw)
    if n_frames < 2 * window:
        return np.array([], dtype=int)
    half = window // 2
    # median of arrival_minus_hw[i - half : i + half + 1]
    centred = median_filter(arrival_minus_hw, size=window, mode="nearest")
    ind = np.arange(window, n_frames - window + 1)
    after, before = centred[ind + half], centred[ind - half - 1]
    # 1 where the level steps up, -1 where it steps down
    direction = np.where(np.abs(after - before) > min_step, np.sign(after - before), 0)
    edges = np.flatnonzero(np.diff(direction, prepend=0, append=0))
    steps = []
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        if not direction[start]:
            continue
        middle = (start + stop - 1) // 2
        first = max(ind[middle] - window, 0)
        values = arrival_minus_hw[first : ind[middle] + window]
        # two levels, with the step before values[step], fitted by least
        # absolute deviation, alternating between the step and the levels
        level_before, level_after, step = before[middle], after[middle], 0
        for _ in range(_MAX_FIT_ITERATIONS):
            cost_before = np.cumsum(np.abs(values - level_before))
            cost_after = np.cumsum(np.abs(values - level_after)[::-1])[::-1]
            # cost of a step before values[k]: cost_before[k - 1] + cost_after[k]
            new_step = 1 + int(np.argmin(cost_before[:-1] + cost_after[1:]))
            if new_step == step:
                break
            step = new_step
            level_before = np.median(values[:step])
            level_after = np.median(values[step:])
        tol = min_step / 2
        if level_after > level_before:
            # forward to the first frame on the new level (one exists: at
            # least half of values[step:] are at or above its median)
            step += int(np.argmax(values[step:] >= level_after - tol))
        else:
            # back over the frames before it that have left the old level
            # (values[:step] are not all off it: their median is the level)
            is_off = values[:step] < level_before - tol
            step -= int(np.argmin(is_off[::-1]))
        steps.append(first + step)
    steps = np.unique(np.asarray(steps, dtype=int))
    # a run broken by noise is one step, placed at nearly the same frame
    min_distance = 10
    return steps[np.diff(steps, prepend=-min_distance) >= min_distance]


def _is_in_window(offset_s, offset_window: tuple[float, float]):
    """Whether offsets (seconds, camera minus arrival time) are valid, NaN not."""
    return (offset_window[0] <= offset_s) & (offset_s <= offset_window[1])


def _split_late_delivery(
    steps: np.ndarray,
    arrival_minus_hw: np.ndarray,
    hw_timestamps: np.ndarray,
    window: int,
    offset_window: tuple[float, float],
    *,
    is_end_stepped: bool,
) -> tuple[np.ndarray, int, int]:
    """Remove the arrival steps around frames that were only delivered late.

    After a stall of the recording computer, frames can arrive late for
    seconds until it catches up, at once or gradually (20230609_SC38_10_h1,
    camera 2: 1.6 s of stall and 21 dropped frames, then frames 0.2 s late,
    back on time over 25 s). Their arrival minus camera clock steps up and then
    returns to its level. A step of the camera clock, or of the .rec time base,
    stays. So a step to later arrival is removed if, within
    ``LATE_DELIVERY_MAX_S``, the median of ``window`` frames is back within
    half of ``ARRIVAL_STEP_MIN_S`` of the level before the step, and with it
    the steps up to the middle of those frames. (All of ``ARRIVAL_STEP_MIN_S``
    would also remove a lasting step barely larger than it.)

    If the segment ends within ``LATE_DELIVERY_MAX_S`` of a step to later
    arrival, the frames had no time to be back (20230912_SC1001_11_h1, camera
    1: late from frame 10705 until the camera restarts at frame 10842). A camera
    clock that steps back under a stall of the same size would look the same,
    but is far rarer and, if the frames before the step are on PTP time, wrongly
    assuming it moves correct times. So the step is removed too, and the late
    frames returned, unless the frames are ``MAX_LATENESS_S`` late or the camera
    clock itself steps at the segment's end, which shows that it was wrong.

    Likewise, frames before a step to earlier arrival within
    ``LATE_DELIVERY_MAX_S`` of the segment's start, after which they are on PTP
    time, were late from its start: nothing hides a camera clock's step forward.

    Parameters
    ----------
    steps : np.ndarray of int, shape (n_steps,)
        Position in ``arrival_minus_hw`` of the first frame after each step
        (:func:`_arrival_steps`).
    arrival_minus_hw : np.ndarray, shape (n_comparable,)
        Arrival time minus camera clock (seconds) of the segment's comparable
        frames, in frame order.
    hw_timestamps : np.ndarray, shape (n_comparable,)
        Camera clock (seconds) of the same frames.
    window : int
        Number of frames whose median is a level, odd.
    offset_window : tuple[float, float]
        Valid ``(min, max)`` camera minus arrival time in seconds.
    is_end_stepped : bool
        Whether the camera clock steps at the segment's end.

    Returns
    -------
    kept : np.ndarray of int, shape (n_kept,)
        The steps that are kept.
    late_until, late_from : int
        Positions: the frames before ``late_until``, and from ``late_from``,
        arrived late next to the segment's start and end (0 and
        ``n_comparable`` if none did).
    """

    half = window // 2
    n_comparable = len(arrival_minus_hw)
    kept = []
    late_until, late_from = 0, n_comparable
    on_time_from = 0  # frames before it were compared with an earlier level
    for step in steps:
        if step <= on_time_from:
            continue
        level = np.median(arrival_minus_hw[max(step - window, late_until) : step])
        level_after = np.median(arrival_minus_hw[step : step + window])
        n_near = np.searchsorted(
            hw_timestamps[step:], hw_timestamps[step] + LATE_DELIVERY_MAX_S, "right"
        )
        # lateness[k]: median of the window frames from step + k, minus the level
        after = arrival_minus_hw[step : step + n_near]
        lateness = median_filter(after, size=window, mode="nearest")[half:-half] - level
        is_back = np.flatnonzero(np.abs(lateness) <= ARRIVAL_STEP_MIN_S / 2)
        if len(is_back) and np.all(lateness[: is_back[0]] > 0):
            on_time_from = step + is_back[0] + half
        elif (
            0 < level_after - level < MAX_LATENESS_S
            and not is_end_stepped
            and step + n_near == n_comparable
            and _is_in_window(-level, offset_window)
        ):
            late_from = int(step)
            break
        elif (
            level_after < level
            and hw_timestamps[step] - hw_timestamps[0] <= LATE_DELIVERY_MAX_S
            and _is_in_window(-level_after, offset_window)
        ):
            kept.clear()
            late_until = on_time_from = int(step)
        else:
            kept.append(step)
    return np.asarray(kept, dtype=int), late_until, late_from


def _late_segments(
    hw_timestamps: np.ndarray,
    offset_s: np.ndarray,
    segment: np.ndarray,
    is_clock_step: np.ndarray,
    offset_window: tuple[float, float],
) -> np.ndarray:
    """Find short segments all of whose frames may only have arrived late.

    After a camera starts, its first frames arrive up to 0.5 s late, less with
    each frame. A camera that restarts again within that time leaves a segment
    of late frames only (20230909_SC1000_01_s1, camera 2: 13 frames, restart,
    13 frames, restart), whose offset is below the window like that of a
    camera clock that is behind. The two differ in that late delivery is
    short, and that a wrong clock is stepped when it is set right, which the
    frame count shows unless the camera restarts there. So neighbouring
    segments with the same offset (within ``ARRIVAL_STEP_MIN_S``) below the
    window, but by less than ``MAX_LATENESS_S``, are late if together they
    last at most ``LATE_DELIVERY_MAX_S``, no step of the camera clock begins
    or ends them, and the camera is on PTP time elsewhere in the file for
    longer.

    Parameters
    ----------
    hw_timestamps : np.ndarray, shape (n_frames,)
        Camera ``HWTimestamp`` of every frame of the camera file, in seconds.
    offset_s : np.ndarray, shape (n_frames,)
        De-jittered offset of each frame (:func:`_dejittered_offsets`).
    segment : np.ndarray of int, shape (n_frames,)
        Camera clock segment of each frame.
    is_clock_step : np.ndarray of bool, shape (n_frames,)
        First frames of the segments that begin with a step of the camera clock
        (:func:`_camera_clock_segments`).
    offset_window : tuple[float, float]
        Valid ``(min, max)`` de-jittered offset in seconds.

    Returns
    -------
    np.ndarray of bool, shape (n_frames,)
        Frames of such segments.
    """
    starts = np.flatnonzero(np.diff(segment, prepend=-1))
    offset = np.array([np.median(x) for x in np.split(offset_s, starts[1:])])
    # (NaN offsets, of unchecked segments, compare False)
    is_group_start = np.concatenate(
        ([True], ~(np.abs(np.diff(offset)) <= ARRIVAL_STEP_MIN_S))
    )
    group_starts = starts[is_group_start]
    group_stops = np.append(group_starts[1:], len(hw_timestamps))
    group_offset = offset[is_group_start]
    duration = hw_timestamps[group_stops - 1] - hw_timestamps[group_starts]
    is_on_ptp_time = _is_in_window(group_offset, offset_window)
    longest_on_ptp_time = np.max(duration, initial=0.0, where=is_on_ptp_time)
    # whether a clock step begins the group or the next one
    is_stepped = is_clock_step[group_starts]
    is_stepped |= np.append(is_clock_step[group_starts[1:]], False)
    is_group_late = (
        (offset_window[0] - MAX_LATENESS_S < group_offset)
        & (group_offset < offset_window[0])
        & (duration <= min(LATE_DELIVERY_MAX_S, longest_on_ptp_time))
        & ~is_stepped
    )
    return np.repeat(is_group_late, group_stops - group_starts)


def _dejittered_offsets(
    hw_timestamps: np.ndarray,
    rec_time: np.ndarray,
    is_comparable: np.ndarray,
    segment: np.ndarray,
    *,
    camera_filepath: Path | str,
) -> np.ndarray:
    """Camera clock minus each camera clock segment's line through its arrival times.

    Parameters
    ----------
    hw_timestamps : np.ndarray, shape (n_frames,)
        Camera ``HWTimestamp`` of every frame of the camera file, in seconds.
    rec_time : np.ndarray, shape (n_frames,)
        Arrival time (seconds) of each frame on the host clock.
    is_comparable : np.ndarray of bool, shape (n_frames,)
        Frames used to fit each segment's line.
    segment : np.ndarray of int, shape (n_frames,)
        Camera clock segment of each frame (:func:`_camera_clock_segments`).
    camera_filepath : Path or str
        The .cameraHWSync file, named in errors.

    Returns
    -------
    np.ndarray, shape (n_frames,)
        ``HWTimestamp`` minus the segment's line (:func:`_fit_camera_clock`)
        at the frame's ``HWTimestamp``, in seconds; NaN in a segment with no
        comparable frame (left unchecked by :func:`_camera_clock_segments`).

    Raises
    ------
    ValueError
        If a segment's fitted slope is not positive.
    """
    offset_s = np.full(len(hw_timestamps), np.nan)
    segment_start = np.flatnonzero(np.diff(segment, prepend=-1))
    segment_stop = np.append(segment_start[1:], len(segment))
    for start, stop in zip(segment_start, segment_stop, strict=True):
        frames = slice(start, stop)
        is_fit = is_comparable[frames]
        if not is_fit.any():
            continue
        fit_hw = hw_timestamps[frames][is_fit]
        intercept, slope = _fit_camera_clock(
            fit_hw,
            rec_time[frames][is_fit],
            extrapolate_s=max(
                fit_hw[0] - hw_timestamps[start], hw_timestamps[stop - 1] - fit_hw[-1]
            ),
        )
        if slope <= 0:
            raise ValueError(
                f"{Path(camera_filepath).name}: the arrival times of frames "
                f"{start} to {stop - 1} do not increase "
                f"with their camera clock (fitted slope {slope:.3g}), so whether "
                "their camera clock is on PTP time cannot be checked. "
                f"{UNEXPECTED_CAMERA_TIMING}"
            )
        offset_s[frames] = hw_timestamps[frames] - (
            intercept + slope * (hw_timestamps[frames] - fit_hw[0])
        )
    return offset_s


class CameraTiming(NamedTuple):
    """Times of a camera file's frames and which came from the .rec clock.

    Attributes
    ----------
    frame_timestamps : np.ndarray, shape (n_frames,)
        Time of each frame in seconds; NaN for frames without times (method
        ``"untimed"``).
    fallback_runs : pd.DataFrame, shape (n_runs, 7)
        One row per run of consecutive frames timed from the .rec clock, kept
        on the camera clock unchecked, or without times, with
        one reason, method and camera clock segment (one fitted line):
        ``start_frame`` and ``stop_frame`` (frame index
        in the camera file of the first and last frame), ``start_time`` (the
        first frame's time) and ``stop_time`` (the last frame's time plus the
        camera's frame interval, or the next frame's time if earlier,
        so rows do not overlap), ``reason`` (one of
        ``FALLBACK_REASONS``), ``method`` (one of ``FALLBACK_METHODS``) and
        ``latency`` (seconds added to the fitted arrival time; NaN without a
        latency term). An ``"untimed"`` row spans from the time of the timed
        frame before its frames to that of the timed frame after them, or to
        the NWB time of the epoch's first or last .rec packet (NaN if the
        epoch has no .rec file).
    action : str
        ``"none"`` (every checked frame on PTP time), ``"partial_fallback"``
        (frames not on PTP time get their fitted arrival time plus the
        latency), ``"untimed"`` (no frame has a time: too few frames on PTP
        time to estimate the latency, every frame in 1970 without an
        arrival time, or no PTP and no camera DIO channel; the file's position
        is not written, nor its video added), ``"camera_dio"`` (a camera
        without PTP, timed by its camera DIO pulses; frames after the
        acquisition timing pause without a pulse are the fallback frames; see
        :func:`_get_camera_dio_timing`) or
        ``"not_checked"`` (no frame has a .rec arrival time: the epoch has no
        .rec file or the .rec counter restarts within it; the camera clock is
        used unchecked). Unchecked frames of a checked file are only in
        ``fallback_runs``.
    n_bad : int
        Number of frames whose camera clock is not on PTP time; with camera
        DIO, the fallback frames.
    fallback_seconds : float
        Total time (seconds) of the frames timed from the .rec clock, each
        counted until the next frame, but at most one frame interval (a gap
        without frames does not count).
    n_stretches : int
        Number of stretches of consecutive frames timed from the .rec clock.
    first_frame_after_pause : int or None
        Frame index in the camera file of the first frame after the
        acquisition timing pause (:func:`_first_frame_after_timing_pause`),
        found on the frames' arrival times or, if no frame has one
        (``"not_checked"``), on the camera clock, or, with camera DIO
        (``"camera_dio"``), where the frame counter restarts; None if there is
        no pause or no frame. Position drops the frames before it.
    offset_warning : str
        Sentences on a camera clock that is suspect although it is within the
        window (:func:`_offset_warning`), or if camera DIO pulses may be
        missing where the camera (re)started, so that its times may be whole
        frames late (:class:`DioMatch`), or "". The frame times are kept.
    """

    frame_timestamps: np.ndarray
    fallback_runs: pd.DataFrame
    action: str
    n_bad: int = 0
    fallback_seconds: float = 0.0
    n_stretches: int = 0
    first_frame_after_pause: int | None = None
    offset_warning: str = ""

    @property
    def has_fallback(self) -> bool:
        """Whether any frame is timed from the .rec clock, or with camera DIO
        without its own pulse."""
        return self.action == "partial_fallback" or (
            self.action == "camera_dio" and self.n_stretches > 0
        )

    @property
    def is_untimed(self) -> bool:
        """Whether no frame has a time (position and video series not written)."""
        return self.action == "untimed"

    @property
    def needs_report(self) -> bool:
        """Whether the file has rows in the fallback table or a suspect clock."""
        return bool(len(self.fallback_runs) or self.offset_warning)

    @property
    def has_untimed_frames(self) -> bool:
        """Whether any frame has no time (the video series is not written)."""
        return self.is_untimed or bool(np.isnan(self.frame_timestamps).any())


_FALLBACK_RUN_COLUMNS = [
    "start_frame",
    "stop_frame",
    "start_time",
    "stop_time",
    "reason",
    "method",
    "latency",
]


def _unchecked_offsets(
    hw_timestamps: np.ndarray, pos_timestamps: np.ndarray, frame_count: np.ndarray
) -> PTPOffsetSummary:
    """Summary of a camera file none of whose frames can be checked."""
    n_frames = len(hw_timestamps)
    return PTPOffsetSummary(
        rec_time=np.full(n_frames, np.nan),
        is_comparable=np.zeros(n_frames, dtype=bool),
        segment=np.zeros(n_frames, dtype=int),
        offset_s=np.full(n_frames, np.nan),
        is_bad=np.zeros(n_frames, dtype=bool),
        is_late=np.zeros(n_frames, dtype=bool),
        frame_period=_frame_periods(hw_timestamps, frame_count),
        is_restart=np.zeros(n_frames, dtype=bool),
        first_frame_after_pause=_first_frame_after_timing_pause(
            hw_timestamps, pos_timestamps
        ),
    )


def _true_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and last index of each run of consecutive True values."""
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1


def _untimed_runs(
    frame_timestamps: np.ndarray,
    is_untimed: np.ndarray,
    *,
    reason: str,
    epoch_span: tuple[float, float],
) -> pd.DataFrame:
    """Rows of the fallback table for the frames of a file without times.

    Frames are in time order, so a run of untimed frames lies between the
    timed frames around it: its row spans from the time of the timed frame
    before it (or the epoch's first .rec packet, if earlier than the timed
    frame after it) to that of the timed frame after it (or the epoch's last
    .rec packet, if later than the timed frame before it).

    Parameters
    ----------
    frame_timestamps : np.ndarray, shape (n_frames,)
        Time (seconds) of each frame, NaN where untimed.
    is_untimed : np.ndarray of bool, shape (n_frames,)
        Frames without times.
    reason : str
        The rows' reason, one of ``FALLBACK_REASONS``.
    epoch_span : tuple[float, float]
        NWB time (seconds) of the epoch's first and last .rec packet.

    Returns
    -------
    pd.DataFrame, shape (n_runs, 7)
        One ``"untimed"`` row per run; see ``CameraTiming.fallback_runs``.
    """
    run_first, run_last = _true_runs(is_untimed)
    padded = np.concatenate(([epoch_span[0]], frame_timestamps, [epoch_span[1]]))
    # the frame before the run (padded index run_first) and after it
    # (padded index run_last + 2)
    before, after = padded[run_first], padded[run_last + 2]
    # a camera running before or after the .rec can have timed frames outside
    # the epoch's packets: a run at the file's start or end then ends at them
    is_first, is_last = run_first == 0, run_last == len(is_untimed) - 1
    return pd.DataFrame(
        {
            "start_frame": run_first,
            "stop_frame": run_last,
            "start_time": np.where(is_first, np.minimum(before, after), before),
            "stop_time": np.where(is_last, np.maximum(before, after), after),
            "reason": reason,
            "method": "untimed",
            "latency": np.nan,
        },
    )


def _fallback_extent(
    frame_timestamps: np.ndarray, frame_interval: np.ndarray, is_fallback: np.ndarray
) -> tuple[float, int]:
    """How long the fallback frames last, and in how many stretches.

    Parameters
    ----------
    frame_timestamps, frame_interval : np.ndarray, shape (n_frames,)
        Time and frame interval (seconds) of each frame. A frame lasts until
        the next one, at most one frame interval.
    is_fallback : np.ndarray of bool, shape (n_frames,)
        The fallback frames.

    Returns
    -------
    seconds : float
        Total time of the fallback frames.
    n_stretches : int
        Number of runs of consecutive fallback frames.
    """
    frame_seconds = np.fmin(np.diff(frame_timestamps, append=np.inf), frame_interval)
    return float(np.sum(frame_seconds[is_fallback])), label(is_fallback)[1]


def _fallback_runs(
    frame_timestamps: np.ndarray,
    frame_interval: np.ndarray,
    is_fallback: np.ndarray,
    segment: np.ndarray,
    *,
    reason: np.ndarray,
    method: str,
    latency: np.ndarray,
) -> pd.DataFrame:
    """Rows of the fallback table for one camera file.

    Parameters
    ----------
    frame_timestamps : np.ndarray, shape (n_frames,)
        Time (seconds) of each frame of the camera file.
    frame_interval : np.ndarray, shape (n_frames,)
        The camera's frame interval (seconds) at each frame.
    is_fallback : np.ndarray of bool, shape (n_frames,)
        Frames listed in the table.
    segment : np.ndarray of int, shape (n_frames,)
        Segment of each frame; a row never spans two segments.
    reason : np.ndarray of str, shape (n_frames,)
        Each frame's reason, one of ``FALLBACK_REASONS`` at the fallback
        frames.
    method : str
        The frames' method, one of ``FALLBACK_METHODS``.
    latency : np.ndarray, shape (n_frames,)
        Seconds added to each fallback frame's fitted arrival time, the same
        within a segment (NaN for none).

    Returns
    -------
    pd.DataFrame, shape (n_runs, 7)
        One row per run of consecutive fallback frames within one segment
        with one reason, split where the camera has no frames; see
        ``CameraTiming.fallback_runs``.
    """
    # runs of consecutive fallback frames within one segment with one reason, split
    # where the camera has no frames (the frame times are more than FRAME_GAP_INTERVALS
    # frame intervals apart), so a row does not cover a gap
    frame_step = np.diff(frame_timestamps)
    is_gap_before = np.concatenate(
        ([False], frame_step > FRAME_GAP_INTERVALS * frame_interval[:-1])
    )
    is_new_segment = np.diff(segment, prepend=-1) != 0
    is_new_reason = np.concatenate(([True], reason[1:] != reason[:-1]))
    is_first = is_fallback & (
        is_new_segment
        | is_new_reason
        | is_gap_before
        | ~np.concatenate(([False], is_fallback[:-1]))
    )
    is_last = is_fallback & np.concatenate((is_first[1:] | ~is_fallback[1:], [True]))
    run_first, run_last = np.flatnonzero(is_first), np.flatnonzero(is_last)
    # a run ends one frame interval after its last frame, but never after the
    # next frame's time, so the rows of contiguous runs do not overlap
    next_frame_time = np.append(frame_timestamps[1:], np.inf)[run_last]
    # (fmin: frames without times are NaN)
    run_stop_time = np.fmin(
        frame_timestamps[run_last] + frame_interval[run_last], next_frame_time
    )
    return pd.DataFrame(
        {
            "start_frame": run_first,
            "stop_frame": run_last,
            "start_time": frame_timestamps[run_first],
            "stop_time": run_stop_time,
            "reason": reason[run_first],
            "method": method,
            "latency": latency[run_first],
        }
    )


def _fit_camera_clock(
    hw_timestamps: np.ndarray, arrival_time: np.ndarray, *, extrapolate_s: float = 0.0
) -> tuple[float, float]:
    """Fit a frame's arrival time as a line in its camera clock time.

    Within a camera clock segment (:func:`_camera_clock_segments`), the
    camera clock is precise but offset from the host clock and may drift from
    it by parts per million, while each frame's arrival time carries the
    host's arrival jitter.
    A line through the arrival times keeps the camera clock's precision and
    averages out the jitter.

    The jitter is one-sided: frames arrive late (USB/ethernet blocks, host
    scheduling), never early, by up to tens of ms. A least-squares line is
    therefore pulled late, and its slope tilted, by the late frames. So
    frames whose residual is more than 3 scaled MADs above the line are
    dropped and the line refitted until the kept frames no longer change;
    then the line is moved so that the kept frames' median residual is 0, the
    typical arrival time. The camera clock minus this line is each frame's
    de-jittered offset (:func:`compute_ptp_offsets`); the camera latency, the
    median de-jittered offset of nearby frames on PTP time, is added to
    the line to time frames that are not.

    A segment with fewer than ``MIN_FIT_FRAMES`` frames or shorter than
    ``MIN_FIT_SECONDS`` keeps slope 1 (the camera clock runs at the host
    clock's rate): the rates differ by parts per million (up to 390 on lab
    data, 4 ms over 10 s), while a slope fitted to a few arrival times can be
    off by much more: in a camera run of up to 2 s, it follows the late frames
    after the camera's start (20240613_SC72_02_r1, camera 1, frame 27010: by
    0.3 s). Only the offset is then estimated, the same way. The same holds
    if the line is used far from the compared frames (the stream stopped a few
    seconds into the segment, and the camera ran on for an hour): the slope is
    1 if its standard error times ``extrapolate_s`` is more than
    ``MAX_RATE_ERROR_S``.

    Parameters
    ----------
    hw_timestamps : np.ndarray, shape (n_frames,)
        Camera clock time (seconds) of the segment's compared frames, not
        decreasing.
    arrival_time : np.ndarray, shape (n_frames,)
        Their arrival times (seconds) on the host clock.
    extrapolate_s : float, optional
        How far (seconds) from these frames the line is used, by default 0.

    Returns
    -------
    intercept, slope : float
        ``arrival_time ≈ intercept + slope * (hw_timestamps - hw_timestamps[0])``.
    """
    # centre both clocks so the fit is well conditioned
    x = hw_timestamps - hw_timestamps[0]
    y = arrival_time - arrival_time[0]
    fit_slope = len(x) >= MIN_FIT_FRAMES and x[-1] >= MIN_FIT_SECONDS
    intercept, slope, is_kept, spread = _fit_one_sided_line(x, y, fit_slope=fit_slope)
    if fit_slope:
        slope_error = spread / (np.std(x[is_kept]) * np.sqrt(is_kept.sum()))
        if slope_error * extrapolate_s > MAX_RATE_ERROR_S:
            intercept, slope, _, _ = _fit_one_sided_line(x, y, fit_slope=False)
    return float(arrival_time[0] + intercept), float(slope)


def _fit_one_sided_line(
    x: np.ndarray, y: np.ndarray, *, fit_slope: bool
) -> tuple[float, float, np.ndarray, float]:
    """Fit a line leaving out the points far above it (:func:`_fit_camera_clock`).

    Parameters
    ----------
    x, y : np.ndarray, shape (n,)
        Points to fit.
    fit_slope : bool
        False: the slope is 1 and only the intercept is fitted.

    Returns
    -------
    intercept, slope : float
        The line, through the kept points' median residual.
    keep : np.ndarray of bool, shape (n,)
        Points the line was fitted to.
    spread : float
        Scaled MAD of the kept points' residuals.
    """
    keep = np.ones(len(x), dtype=bool)
    for _ in range(_MAX_FIT_ITERATIONS):
        if fit_slope:
            slope, intercept = np.polyfit(x[keep], y[keep], 1)
        else:
            slope, intercept = 1.0, float(np.mean(y[keep] - x[keep]))
        residual = y - (intercept + slope * x)
        center = np.median(residual[keep])
        # 1.4826 scales the MAD to the standard deviation of normal jitter
        spread = 1.4826 * np.median(np.abs(residual[keep] - center))
        is_kept = residual <= center + max(3 * spread, MIN_OUTLIER_RESIDUAL_S)
        if np.array_equal(is_kept, keep):
            break
        keep = is_kept
    intercept += np.median(residual[keep])
    return intercept, slope, keep, spread


def _nearest_latency(
    offset_s: np.ndarray, is_good: np.ndarray, segment: np.ndarray
) -> np.ndarray:
    """Camera latency for the frames of each segment, from the nearest good one.

    The latency can change when the camera restarts (20230911_SC1000_07_s4,
    camera 2: from 104 to 52 ms), so a segment gets that of the nearest segment
    (itself, if possible; the earlier of two as near) with at least
    ``MIN_PTP_GOOD_FRAMES`` frames on PTP time, or of the whole file if there
    is none. A file with fewer such frames in all has no latency.

    Parameters
    ----------
    offset_s : np.ndarray, shape (n_frames,)
        De-jittered offset of each frame (:class:`PTPOffsetSummary`).
    is_good : np.ndarray of bool, shape (n_frames,)
        Comparable frames on PTP time.
    segment : np.ndarray of int, shape (n_frames,)
        Camera clock segment of each frame, numbered from 0.

    Returns
    -------
    np.ndarray, shape (n_frames,)
        Median offset (seconds) of the good frames of the segment used for each
        frame; NaN if the file has too few.
    """
    edges = np.searchsorted(segment, np.arange(segment[-1] + 2))
    n_good = np.add.reduceat(is_good, edges[:-1], dtype=int)
    if n_good.sum() < MIN_PTP_GOOD_FRAMES:
        return np.full(len(offset_s), np.nan)
    usable = np.flatnonzero(n_good >= MIN_PTP_GOOD_FRAMES)
    if not len(usable):
        return np.full(len(offset_s), np.median(offset_s[is_good]))
    latency = np.array(
        [
            np.median(offset_s[start:stop][is_good[start:stop]])
            for start, stop in zip(edges[usable], edges[usable + 1], strict=True)
        ]
    )
    # usable segments at or after, and before, each segment
    segments = np.arange(len(n_good))
    after = np.searchsorted(usable, segments).clip(max=len(usable) - 1)
    before = np.maximum(after - 1, 0)
    is_before_nearer = segments - usable[before] <= np.abs(usable[after] - segments)
    nearest = np.where(is_before_nearer, before, after)
    return latency[nearest][segment]


def _offset_warning(
    summary: PTPOffsetSummary, is_good: np.ndarray, hw_timestamps: np.ndarray
) -> str:
    """Warn about camera times that are within the window, but suspect.

    The window allows for any camera's delay, so the camera's or the recording
    computer's clock can be off by up to its width. Two signs of it are looked for in the
    de-jittered offsets of the segments with at least ``MIN_FIT_SECONDS`` of
    frames on PTP time:

    - The offset shifts by more than ``MAX_OFFSET_SHIFT_S`` (20241002_SC80_08_h1,
      camera 1: the camera clock steps 50 ms at frame 594; 20260904_James_05_s5:
      the recording computer's clock wanders by 150 ms over minutes). The delay
      can change too, above all with the frame rate at a camera restart
      (20230910_SC1000_01_s1, camera 2). The offset does not tell which it was.
    - The camera clock is later than the frames' arrival (20250820_SC123_01_s1:
      by 21 ms): frames cannot arrive before they are taken.

    Parameters
    ----------
    summary : PTPOffsetSummary
        Output of :func:`compute_ptp_offsets`.
    is_good : np.ndarray of bool, shape (n_frames,)
        Comparable frames on PTP time.
    hw_timestamps : np.ndarray, shape (n_frames,)
        Camera ``HWTimestamp`` of each frame, in seconds.

    Returns
    -------
    str
        One or two sentences, or "" if there is no sign of either.
    """
    good = np.flatnonzero(is_good)
    if not len(good):
        return ""
    # first and last good frame of each segment: its line is lowest or highest there
    is_first = np.diff(summary.segment[good], prepend=-1) != 0
    first, last = good[is_first], good[np.append(is_first[1:], True)]
    is_long = hw_timestamps[last] - hw_timestamps[first] >= MIN_FIT_SECONDS
    first, last = first[is_long], last[is_long]
    if not len(first):
        return ""
    offset_ms = summary.offset_s * 1e3
    ends_ms = offset_ms[np.stack((first, last))]
    low, high = ends_ms.min(), ends_ms.max()
    sentences = []
    if high - low > MAX_OFFSET_SHIFT_S * 1e3:
        where = "gradually"
        if len(first) > 1:
            step_ms = np.abs(offset_ms[first[1:]] - offset_ms[last[:-1]])
            largest = int(np.argmax(step_ms))
            if step_ms[largest] > (high - low) / 2:
                before, after = last[largest], first[largest + 1]
                where = f"mostly at frame {after}"
                if summary.is_restart[before + 1 : after + 1].any():
                    where += ", where the camera restarted"
        sentences.append(
            f"The camera clock minus the frames' arrival time shifts by "
            f"{high - low:.0f} ms within the file ({low:.0f} to {high:.0f} ms), "
            f"{where}: the camera's or the recording computer's clock was off by as "
            "much for part of the file, or the frames took longer to arrive."
        )
    if high > 0:
        sentences.append(
            f"The camera clock is up to {high:.0f} ms after the frames' arrival, so "
            "one of the two clocks is off by at least that much."
        )
    if sentences:
        sentences.append("The camera clock times are kept.")
    return " ".join(sentences)


def _get_ptp_frame_timestamps(
    camera_filepath: Path | str,
    summary: PTPOffsetSummary,
    hw_timestamps: np.ndarray,
    *,
    epoch_span: tuple[float, float],
    unchecked_reason: str = "outside_rec",
) -> CameraTiming:
    """Frame times for a PTP camera, falling back to the .rec clock where needed.

    Frames are classified by their de-jittered offset, the camera clock minus
    their camera clock segment's line through its arrival times (see
    :func:`compute_ptp_offsets`), so frames delivered late to the recording
    computer, or whose ``PosTimestamp`` falls in a .rec gap, are not off
    PTP time.

    - Frames on PTP time keep their ``HWTimestamp``.
    - Frames off PTP time (camera time in 1970 or de-jittered offset outside
      the window) get their segment's line at their ``HWTimestamp``, plus the
      camera latency ``L``, the median de-jittered offset of the comparable
      frames on PTP time in the nearest segment that has enough of them
      (:func:`_nearest_latency`; method ``"rec_time_plus_latency"``). The
      camera clock gives the frames' spacing; the arrival times only the line's offset and rate, so one late
      frame does not move its time.
    - Unchecked frames (NaN offset: no .rec arrival time, or a late one; see
      :func:`compute_ptp_offsets`) keep their ``HWTimestamp`` unchecked
      (method ``"ptp_unchecked"``, reason ``unchecked_reason`` or
      ``"late_arrival"``), except in
      1970, which is not PTP time: those get no time (method ``"untimed"``,
      reason ``"clock_1970"``). Each run of them is one row, spanning from
      the timed frame before it to the timed frame after it.
    - If fewer than ``MIN_PTP_GOOD_FRAMES`` comparable frames are on PTP time,
      ``L`` cannot be estimated. The line alone would put the frames 40-100
      ms late (the camera's frame latency), and another camera's latency is
      not used (cameras in a session differ by 20-250 ms), so no frame of the
      file gets a time (method ``"untimed"``): one row for the whole file
      with the reason of most frames off PTP time.

    Each run of consecutive fallback or unchecked frames within one camera
    clock segment is one row of ``fallback_runs``. A camera file with any
    row is logged as one warning.

    Parameters
    ----------
    camera_filepath : Path or str
        The .cameraHWSync file, named in warnings and errors.
    summary : PTPOffsetSummary
        Output of :func:`compute_ptp_offsets` for these frames.
    hw_timestamps : np.ndarray, shape (n_frames,)
        Camera ``HWTimestamp`` of each frame, in seconds.
    epoch_span : tuple[float, float]
        NWB time (seconds) of the first and last .rec packet of the camera's
        epoch (NaN without a .rec file), where ``"untimed"`` rows at the
        start or end of the file begin or end.
    unchecked_reason : str, optional
        Reason of the rows of the unchecked frames that did not arrive late, by
        default ``"outside_rec"``.

    Returns
    -------
    CameraTiming
        The frame times and their rows.

    Raises
    ------
    ValueError
        If the frame times would not increase where frames timed from the
        .rec clock, or frames whose camera clock is kept unchecked, meet
        other frames.
    """
    logger = logging.getLogger("convert")
    name = Path(camera_filepath).name
    n_frames = len(hw_timestamps)
    is_good = summary.is_comparable & ~summary.is_bad & ~np.isnan(summary.offset_s)
    n_bad = int(summary.is_bad.sum())
    frame_latency = _nearest_latency(summary.offset_s, is_good, summary.segment)
    is_1970 = hw_timestamps < YEAR_2000_S
    is_unchecked = np.isnan(summary.offset_s)

    if n_bad and np.isnan(frame_latency).any():
        # no latency: the whole file is untimed
        n_bad_1970 = int((summary.is_bad & is_1970).sum())
        untimed_reason = "clock_1970" if 2 * n_bad_1970 >= n_bad else "clock_offset"
        is_fallback = np.zeros(n_frames, dtype=bool)
        is_kept_unchecked = is_fallback
        is_untimed = ~is_fallback
    else:
        untimed_reason = "clock_1970"
        is_fallback = summary.is_bad
        is_kept_unchecked = is_unchecked & ~is_1970
        is_untimed = is_unchecked & is_1970
    # the segment's line at the frame's camera clock time, plus the latency
    frame_timestamps = np.where(
        is_fallback, hw_timestamps - summary.offset_s + frame_latency, hw_timestamps
    )
    frame_timestamps[is_untimed] = np.nan

    timed = np.flatnonzero(~is_untimed)
    is_not_checked = (is_fallback | is_kept_unchecked)[timed]
    is_backwards = (np.diff(frame_timestamps[timed]) <= 0) & (
        is_not_checked[:-1] | is_not_checked[1:]
    )
    if is_backwards.any():
        i, j = timed[np.flatnonzero(is_backwards)[0] + np.array([0, 1])]
        cause = (
            "timing the frames whose camera clock is not on PTP time from the "
            ".rec clock makes the frame times go backwards"
            if is_fallback[[i, j]].any()
            else "the camera clock goes backwards where it cannot be checked "
            "against the .rec (no arrival time, e.g. the camera restarted "
            "outside the .rec with a wrong clock)"
        )
        raise ValueError(
            f"{name}: {cause} at {int(is_backwards.sum())} frame(s), first from "
            f"frame {i} to {j} "
            f"({frame_timestamps[i]:.3f} s then {frame_timestamps[j]:.3f} s). "
            f"{UNEXPECTED_CAMERA_TIMING}"
        )

    # (without steps by one frame, there is no frame period)
    median_step = np.median(np.diff(hw_timestamps)) if n_frames > 1 else 0.0
    frame_interval = np.where(
        np.isnan(summary.frame_period), median_step, summary.frame_period
    )
    fallback_seconds, n_stretches = _fallback_extent(
        frame_timestamps, frame_interval, is_fallback
    )
    fallback_runs = _fallback_runs(
        frame_timestamps,
        frame_interval,
        is_fallback,
        summary.segment,
        reason=np.where(is_1970, "clock_1970", "clock_offset"),
        method="rec_time_plus_latency",
        latency=frame_latency,
    )
    unchecked_runs = _fallback_runs(
        frame_timestamps,
        frame_interval,
        is_kept_unchecked,
        summary.segment,
        reason=np.where(summary.is_late, "late_arrival", unchecked_reason),
        method="ptp_unchecked",
        latency=np.full(n_frames, np.nan),
    )
    untimed_runs = _untimed_runs(
        frame_timestamps, is_untimed, reason=untimed_reason, epoch_span=epoch_span
    )
    runs = [run for run in (fallback_runs, unchecked_runs, untimed_runs) if len(run)]
    if is_untimed.all():
        action = "untimed"
    elif n_bad:
        action = "partial_fallback"
    elif is_unchecked.all():
        action = "not_checked"
    else:
        action = "none"
    camera_timing = CameraTiming(
        frame_timestamps=frame_timestamps,
        fallback_runs=(
            pd.concat(runs).sort_values("start_frame", kind="stable")
            if runs
            else fallback_runs
        ),
        action=action,
        n_bad=n_bad,
        fallback_seconds=fallback_seconds,
        n_stretches=n_stretches,
        first_frame_after_pause=summary.first_frame_after_pause,
        offset_warning=(
            "" if is_untimed.all() else _offset_warning(summary, is_good, hw_timestamps)
        ),
    )
    if camera_timing.needs_report:
        logger.warning(camera_timing_message(camera_filepath, camera_timing))
    else:
        n_segments = int(summary.segment[-1]) + 1
        logger.info(
            f"\t{name}: camera clock on PTP time; de-jittered camera minus .rec "
            f"clock over {n_frames} frames in {n_segments} camera clock "
            f"segment(s): {np.nanmin(summary.offset_s) * 1e3:.1f} to "
            f"{np.nanmax(summary.offset_s) * 1e3:.1f} ms"
        )
    return camera_timing


_FALLBACK_TABLE_PATH = f"intervals/{CAMERA_TIMING_FALLBACK_TABLE}"


def _stretches(n_stretches: int) -> str:
    """``"1 stretch"`` or ``"<n> stretches"``."""
    return f"{n_stretches} {'stretch' if n_stretches == 1 else 'stretches'}"


def _n_frames(runs: pd.DataFrame) -> int:
    """Number of frames in these rows of ``CameraTiming.fallback_runs``."""
    return int((runs.stop_frame - runs.start_frame + 1).sum())


def _n_frames_by_method(camera_timing: CameraTiming, method: str) -> int:
    """Number of frames in the camera file's rows with this method."""
    runs = camera_timing.fallback_runs
    return _n_frames(runs[runs.method == method])


# Why frames keep their camera clock unchecked, for the summary line
_NO_ARRIVAL_TIME = "they have no .rec arrival time to check them against"
_WHY_UNCHECKED = {
    "outside_rec": f"{_NO_ARRIVAL_TIME} (they arrived outside the .rec recording)",
    "counter_restart": (
        f"{_NO_ARRIVAL_TIME} (the .rec counter restarts within a .rec file)"
    ),
    "late_arrival": (
        "they arrived late just before or after the camera stopped or restarted, "
        "which does not show that the camera clock was wrong"
    ),
}


def camera_timing_message(
    camera_filepath: Path | str, camera_timing: CameraTiming
) -> str:
    """One-line summary of a camera file with frames off PTP time or suspect.

    Parameters
    ----------
    camera_filepath : Path or str
        The .cameraHWSync file; its name starts the line.
    camera_timing : CameraTiming
        Timing of the file (:func:`_get_camera_timing` or
        :func:`_get_camera_dio_timing`), with ``needs_report``.

    Returns
    -------
    str
        The summary line.
    """
    name = Path(camera_filepath).name
    runs = camera_timing.fallback_runs
    sentences = []
    if camera_timing.is_untimed:
        cannot_time = (
            "so its frames cannot be timed to within 1 ms (by arrival at the "
            "recording computer they would be 40-100 ms late)"
        )
        if set(runs.reason) == {"no_camera_dio"}:
            why = (
                "no PTP, and no camera DIO channel ('camera ticks' in the "
                "metadata's behavioral_events) to align the camera with, "
                f"{cannot_time}"
            )
        elif camera_timing.n_bad:
            why = (
                f"camera clock not on PTP time for {camera_timing.n_bad} frames, "
                f"and fewer than {MIN_PTP_GOOD_FRAMES} frames on PTP time to "
                f"measure the camera's latency, {cannot_time}"
            )
        else:
            why = (
                "camera clock in 1970 (not PTP time), and no .rec arrival time to "
                "time the frames from"
            )
        sentences.append(
            f"{why}: its position is not written, and its video file is copied "
            "but not added to the NWB file."
        )
    elif camera_timing.action == "camera_dio" and camera_timing.n_bad:
        sentences.append(
            f"{camera_timing.n_bad} frames after the acquisition timing pause "
            f"({camera_timing.n_bad / len(camera_timing.frame_timestamps):.1%} of frames, "
            f"{camera_timing.fallback_seconds:.1f} s in "
            f"{_stretches(camera_timing.n_stretches)}) have no usable camera DIO "
            "pulse (they were exposed while the .rec file had no packets, as in "
            "a stall, or outside the recording, or, in a short stretch beside a "
            ".rec pause, their pulses disagree with the camera clock); they are "
            "timed on the line through "
            "the pulse times of the frames around them against the camera clock."
        )
    elif camera_timing.has_fallback:
        # one latency per camera clock segment
        latency_ms = np.unique(np.round(runs.latency.dropna() * 1e3))[[0, -1]]
        latency_text = " to ".join(
            f"{'minus' if ms <= 0 else 'plus'} {abs(ms):.0f}"
            for ms in np.unique(latency_ms)
        )
        sentences.append(
            "camera clock not on PTP time for "
            f"{camera_timing.fallback_seconds:.1f} s "
            f"({camera_timing.n_bad / len(camera_timing.frame_timestamps):.1%} of frames, "
            f"{_stretches(camera_timing.n_stretches)}); those frames are timed "
            f"from the .rec clock {latency_text} ms camera latency "
            f"({REC_TIME_PLUS_LATENCY_ACCURACY})."
        )
    for reason, why in _WHY_UNCHECKED.items():
        n_unchecked = _n_frames(runs[runs.reason == reason])
        if n_unchecked:
            sentences.append(
                f"{n_unchecked} frames keep their camera clock times unchecked: {why}."
            )
    n_untimed = _n_frames_by_method(camera_timing, "untimed")
    if n_untimed and not camera_timing.is_untimed:
        sentences.append(
            f"{n_untimed} frames in 1970 (not PTP time) have no .rec arrival "
            "time to time them from: they get no times, so the camera's video "
            "file is copied but not added to the NWB file, and its position "
            "leaves them out."
        )
    if sentences:
        sentences.append(f"See {_FALLBACK_TABLE_PATH}.")
    if camera_timing.offset_warning:
        sentences.append(camera_timing.offset_warning)
    return f"{name}: {' '.join(sentences)}"


def _camera_timing_note(camera_timing: CameraTiming) -> str:
    """Sentences for the description of a camera's position and video series.

    Parameters
    ----------
    camera_timing : CameraTiming
        Output of :func:`_get_ptp_frame_timestamps` or
        :func:`_get_camera_dio_timing`.

    Returns
    -------
    str
        The sentences, or "" if every frame is on PTP time and the camera clock
        is not suspect.
    """
    clauses = []
    if camera_timing.action == "camera_dio" and camera_timing.has_fallback:
        clauses.append(
            f"Timestamps for {camera_timing.fallback_seconds:.1f} s of this "
            f"camera's frames ({_stretches(camera_timing.n_stretches)}) come from "
            "the line through the camera DIO pulse times of the frames around "
            "them against the camera clock because they have no pulse"
        )
    elif camera_timing.has_fallback:
        clauses.append(
            f"Timestamps for {camera_timing.fallback_seconds:.1f} s of this "
            f"camera's frames ({_stretches(camera_timing.n_stretches)}) come from "
            "the .rec clock because the camera clock was not on PTP time "
            f"({REC_TIME_PLUS_LATENCY_ACCURACY})"
        )
    n_unchecked = _n_frames_by_method(camera_timing, "ptp_unchecked")
    if n_unchecked:
        clauses.append(
            f"{n_unchecked} of this camera's frames keep their camera clock times "
            "unchecked (no .rec arrival time to check them against, or a late one)"
        )
    n_untimed = _n_frames_by_method(camera_timing, "untimed")
    if n_untimed:
        clauses.append(
            f"{n_untimed} of this camera's frames have no times and are left out"
        )
    sentences = []
    if clauses:
        sentences.append(f"{'. '.join(clauses)}; see {_FALLBACK_TABLE_PATH}.")
    if camera_timing.offset_warning:
        sentences.append(camera_timing.offset_warning)
    return " ".join(sentences)


def _describe(description: str, camera_timing: CameraTiming | None) -> str:
    """Append the camera timing note to a series description if needed."""
    note = "" if camera_timing is None else _camera_timing_note(camera_timing)
    return f"{description}. {note}" if note else description


def add_camera_timing_fallback_intervals(
    nwb_file: NWBFile,
    camera_timing: dict[str, CameraTiming],
    offset_window: tuple[float, float],
) -> None:
    """Add the frames timed from the .rec clock, or without their camera DIO pulse.

    The rows of all camera files go to
    ``nwb_file.intervals[CAMERA_TIMING_FALLBACK_TABLE]``, sorted by start time.
    The table is only created if there is a row.

    Parameters
    ----------
    nwb_file : NWBFile
        The NWB file.
    camera_timing : dict[str, CameraTiming]
        Timing of each camera file, keyed by .cameraHWSync path.
    offset_window : tuple[float, float]
        The ``(min, max)`` camera minus .rec clock offset (seconds) of frames on
        PTP time, stated in the table's description.
    """
    runs = [
        timing.fallback_runs.assign(camera_file=Path(path).name)
        for path, timing in camera_timing.items()
        if len(timing.fallback_runs)
    ]
    if not runs:
        return
    runs = pd.concat(runs).sort_values(["start_time", "camera_file"], kind="stable")
    table = TimeIntervals(
        name=CAMERA_TIMING_FALLBACK_TABLE,
        description=(
            "Camera frames timed from the .rec clock because the camera clock "
            "was not on PTP time, kept on the camera clock without being checked "
            "because they have no .rec arrival time or arrived late, or without "
            "times, and "
            "frames of a recording without PTP that have no camera DIO pulse. "
            "Each camera file's frames are split into "
            "camera clock segments where the camera clock is discontinuous (it "
            "steps by more than half a frame period beyond the frame count, the "
            "frame counter restarts, or the clock crosses into or out of 1970); "
            "PTP lock or unlock steps the clock, so within a segment it is in "
            "one state. In each segment a straight line is fitted to the "
            "frames' arrival times at the recording computer against their "
            "camera clock, so that frames arriving late do not pull it. "
            "Arrival times are the host clock (the .rec file's raw SysClock), "
            "the same clock as PTP camera time; frames whose arrival time is "
            "unknown (they arrived while the stream was stopped or stalled, "
            "or inside a gap of the .rec file) are not used for the fit. A "
            "frame's camera clock is on PTP time if it is after 1970 and its "
            "camera clock time minus its segment's line is within "
            f"[{offset_window[0]}, {offset_window[1]}] s, so frames delivered "
            "late or in a .rec gap are not timed from the .rec clock. Frames "
            "that are not are timed on their segment's line. One row per run "
            "of consecutive such frames within one segment of one camera file, "
            "split where the camera made no frames for more than "
            f"{FRAME_GAP_INTERVALS:g} frame intervals, "
            "from the first frame's time to one frame interval after the last "
            "frame's, or to the next frame's time if that is earlier, so rows "
            "do not overlap. Expected accuracy: the fit's error, typically under "
            "1 ms, plus any error in the latency (the latency varies by a median "
            "of 3 ms within a camera file on lab data). A camera file with too "
            "few frames on PTP time to measure its latency is 'untimed': its "
            "frames would be late by the camera's frame latency, typically "
            "40-100 ms, so they get no times, and its position and video are not "
            "in this file. Its one row spans its epoch's .rec file(s), from the "
            "first packet to the last, can include a few frames whose camera "
            "clock was within the window, and has the reason of most of the "
            "file's frames that were not. Frames with no .rec arrival time "
            "(their camera clock segment has none, or their epoch has no .rec "
            "file) cannot be checked: they keep their camera clock times "
            "('ptp_unchecked'), or, in 1970, get no times ('untimed'; the "
            "camera's video is then not in this file and its position leaves "
            "them out; the row spans from the timed frame before them to the one "
            "after them, or the epoch's first or last .rec packet, NaN without a "
            ".rec file). Frames that arrive late for up to "
            f"{LATE_DELIVERY_MAX_S:g} s before or after the camera stops or "
            "restarts, where a camera clock that is behind would look the same, "
            "also keep their camera clock times ('ptp_unchecked'), unless the "
            "camera clock itself steps after them or they are "
            f"{MAX_LATENESS_S:g} s late or more: then the clock was wrong. "
            "In a recording without PTP and without a camera DIO "
            "channel, no camera's frames can be timed to within 1 ms: each "
            "camera file is one 'untimed' row with reason 'no_camera_dio', "
            "spanning its epoch's .rec file(s), and its position and video are "
            "not in this file. In a recording "
            "without PTP that has a camera DIO channel, each frame after the "
            "acquisition timing pause gets the time of its own camera DIO pulse, "
            "matched on a line of pulse time against camera clock; "
            "'no_dio_pulse' rows list the frames that have no pulse (exposed "
            "while the .rec file had no packets, as in a stall, or outside the "
            "recording), and "
            "'dio_pulse_off_line' rows the frames of a short stretch beside a "
            ".rec pause whose pulses disagree with the camera clock, both timed on "
            "the line through the pulse times of the matched frames within "
            f"{DIO_FIT_S:g} s of camera clock before and after them "
            "('dio_pulse_line'), accurate "
            "to the fit, typically well under 1 ms, except frames exposed during "
            "a .rec gap (a stall) where the .rec time base steps against SysClock "
            "(issue #279): the time base is not defined in the gap, so they can be "
            "off by up to the step's size, given in the camera file's warning."
        ),
    )
    table.add_column(
        name="camera_file", description="name of the camera's .cameraHWSync file"
    )
    table.add_column(
        name="reason",
        description=(
            "why the frames are listed: 'clock_1970' = "
            "camera clock counting from power-on (time before 2000); "
            "'clock_offset' = camera clock outside the window in the table "
            "description; 'outside_rec' = no .rec arrival time to check the "
            "camera clock against: the frames arrived while the .rec was not "
            "recording (stopped, or no .rec file for the epoch); "
            "'counter_restart' = the .rec counter restarts within a .rec file, "
            "so frames cannot be matched to packets; 'late_arrival' = the frames "
            "arrived late just before or after the camera stopped or restarted, "
            "which does not show that the camera clock was wrong; 'no_camera_dio' = "
            "recording without PTP and without a camera DIO channel ('camera "
            "ticks') to align the camera with; "
            "'no_dio_pulse' = recording without PTP whose camera DIO channel has "
            "no pulse for the frames (exposed while the .rec file had no packets, "
            "as in a stall, or outside the recording); 'dio_pulse_off_line' = "
            "recording without PTP whose camera "
            f"DIO pulses, in a stretch of at most {MAX_UNTRUSTED_STRETCH_FRAMES} "
            "frames beside a .rec pause, are more than a quarter frame period off "
            "the line through the other pulses against the camera clock"
        ),
    )
    table.add_column(
        name="method",
        description=(
            "how the frames are timed: 'rec_time_plus_latency' = the line "
            "through their arrival times (see the table description) plus this "
            "camera's latency (column latency), "
            f"{REC_TIME_PLUS_LATENCY_ACCURACY}; 'untimed' = not at all "
            "(too few frames on PTP time to estimate the latency, in 1970 "
            "without a .rec arrival time, or without PTP or camera DIO); "
            "'ptp_unchecked' = the camera clock, unchecked; "
            "'dio_pulse_line' = the line through the camera DIO pulse times of "
            "the matched frames around them against their camera clock"
        ),
    )
    table.add_column(
        name="latency",
        description=(
            "seconds added to the fitted arrival time: the median camera clock minus "
            "segment line of the frames on PTP time in the nearest camera clock "
            "segment (negative: "
            "frames are exposed before they arrive); NaN if no latency was added"
        ),
    )
    for run in runs.drop(columns=["start_frame", "stop_frame"]).to_dict("records"):
        # (the check for ragged values scans the whole table for each row)
        table.add_row(**run, check_ragged=False)
    nwb_file.add_time_intervals(table)


def _epoch_span(rec_clock: RecClock, epoch_slice: slice | None) -> tuple[float, float]:
    """NWB time (seconds) of an epoch's first and last .rec packet.

    NaN if the epoch has no .rec file (``epoch_slice`` is None).
    """
    if epoch_slice is None:
        return np.nan, np.nan
    return tuple(
        rec_clock.nwb_time(np.array([epoch_slice.start, epoch_slice.stop - 1]))
    )


def _get_no_camera_dio_timing(
    camera_filepath: Path | str, n_frames: int, *, epoch_span: tuple[float, float]
) -> CameraTiming:
    """Timing of a camera file without PTP or a camera DIO channel: none.

    By their arrival at the recording computer, its frames would be 40-100 ms
    late.

    Parameters
    ----------
    camera_filepath : Path or str
        The .cameraHWSync file, named in the warning.
    n_frames : int
        Number of frames in the file.
    epoch_span : tuple[float, float]
        NWB time (seconds) of the epoch's first and last .rec packet
        (:func:`_epoch_span`).

    Returns
    -------
    CameraTiming
        Action ``"untimed"`` with one row (also for a file without frames) of
        reason ``"no_camera_dio"``, logged as a warning.
    """
    start_time, stop_time = epoch_span
    camera_timing = CameraTiming(
        frame_timestamps=np.full(n_frames, np.nan),
        fallback_runs=pd.DataFrame(
            {
                "start_frame": 0,
                "stop_frame": n_frames - 1,
                "start_time": start_time,
                "stop_time": stop_time,
                "reason": "no_camera_dio",
                "method": "untimed",
                "latency": np.nan,
            },
            index=[0],
        ),
        action="untimed",
    )
    logging.getLogger("convert").warning(
        camera_timing_message(camera_filepath, camera_timing)
    )
    return camera_timing


def _get_camera_timing(
    camera_filepath: Path | str,
    camera_data: np.ndarray,
    *,
    rec_clock: RecClock,
    epoch_slice: slice | None,
    offset_window: tuple[float, float],
) -> CameraTiming:
    """Check every frame of a PTP camera file against the .rec clock and time it.

    Parameters
    ----------
    camera_filepath : Path or str
        The .cameraHWSync file, named in warnings and errors.
    camera_data : np.ndarray
        The file's data (:func:`read_trodes_datafile`).
    rec_clock : RecClock
        The session's packets.
    epoch_slice : slice or None
        The camera's epoch's packets (:meth:`RecClock.epoch_slice`), or None
        if the epoch has no .rec file.
    offset_window : tuple[float, float]
        Valid ``(min, max)`` camera minus .rec clock offset in seconds.

    Returns
    -------
    CameraTiming
        Per-frame times (:func:`_get_ptp_frame_timestamps`) and the first
        frame after the timing pause, found on the arrival times
        (:func:`compute_ptp_offsets`). If the epoch has no .rec file
        (reason ``"outside_rec"``) or the .rec counter restarts within one of
        its .rec files (``"counter_restart"``), no frame can be checked: action
        ``"not_checked"`` (or ``"untimed"``, if every frame is in 1970), logged as
        a warning, with the pause found on the camera clock.
    """
    hw_timestamps = _hw_timestamps_s(camera_data)
    if not len(hw_timestamps):
        return CameraTiming(
            frame_timestamps=hw_timestamps,
            fallback_runs=pd.DataFrame(columns=_FALLBACK_RUN_COLUMNS),
            action="none",
        )
    pos_timestamps = np.asarray(camera_data["PosTimestamp"]).reshape(-1)
    frame_count = _frame_count(camera_data)
    summary, unchecked_reason = None, "outside_rec"
    if epoch_slice is not None:
        try:
            summary = compute_ptp_offsets(
                hw_timestamps,
                pos_timestamps,
                frame_count,
                camera_filepath=camera_filepath,
                rec_clock=rec_clock,
                epoch_slice=epoch_slice,
                offset_window=offset_window,
            )
        except CounterRestartError:
            unchecked_reason = "counter_restart"
    if summary is None:
        summary = _unchecked_offsets(hw_timestamps, pos_timestamps, frame_count)
    return _get_ptp_frame_timestamps(
        camera_filepath,
        summary,
        hw_timestamps,
        epoch_span=_epoch_span(rec_clock, epoch_slice),
        unchecked_reason=unchecked_reason,
    )


def raise_on_ptp_mismatch(camera_timing: dict[str, CameraTiming]) -> None:
    """Raise if any camera file has frames whose camera clock is not on PTP time.

    Parameters
    ----------
    camera_timing : dict[str, CameraTiming]
        Timing of each PTP camera file of the session, keyed by path.

    Raises
    ------
    ValueError
        Listing every such camera file with its summary line, whether its
        frames would be timed from the .rec clock or untimed.
    """
    lines = [
        camera_timing_message(path, timing)
        for path, timing in camera_timing.items()
        if timing.has_fallback or timing.has_untimed_frames
    ]
    if lines:
        listing = "\n".join(f"  {line}" for line in lines)
        raise ValueError(
            f"Camera clock not on PTP time in {len(lines)} camera file(s). With "
            "on_ptp_mismatch='fallback' (the default) they would be timed as "
            f"follows:\n{listing}\nConvert with on_ptp_mismatch='fallback' to "
            "use these times, or with disable_ptp=True to align all cameras "
            "with the camera DIO ticks instead of PTP time (without a camera "
            "DIO channel, they get no times). No files were written."
        )


def report_camera_timing(
    camera_timing: dict[str, CameraTiming], logger: logging.Logger
) -> None:
    """Log the session's camera timing summary.

    Parameters
    ----------
    camera_timing : dict[str, CameraTiming]
        Timing of each PTP camera file of the session, keyed by path.
    logger : logging.Logger
        Logger for the summary: one warning line per camera file with a row
        in the fallback table (not on PTP time, unchecked or untimed) or a
        suspect clock, or one info line if there are none.
    """
    lines = [
        camera_timing_message(path, timing)
        for path, timing in camera_timing.items()
        if timing.needs_report
    ]
    for line in lines:
        logger.warning(f"Camera timing summary: {line}")
    if not lines:
        logger.info("Camera timing summary: All camera clocks on PTP time")


def _get_epoch_filepaths(
    session_df: pd.DataFrame, epoch: int, file_extension: str
) -> list[str]:
    """The files of an epoch with this extension; empty if it has none."""
    return session_df[
        (session_df.epoch == epoch) & (session_df.file_extension == file_extension)
    ].full_path.to_list()


def _get_camera_hw_sync_filepaths(
    session_df: pd.DataFrame, epoch: int, video_filepath: str
) -> list[str]:
    """The .cameraHWSync files of an epoch for a video or position tracking file.

    They have the same camera number in their name, e.g.
    ``name.1.videoTimeStamps.cameraHWSync`` for ``name.1.h264``.
    """
    camera = video_filepath.split(".")[-2]
    return [
        filepath
        for filepath in _get_epoch_filepaths(session_df, epoch, ".cameraHWSync")
        if filepath.split(".")[-3] == camera
    ]


def _get_position_filepaths(
    session_df: pd.DataFrame, epoch: int
) -> tuple[str, str] | None:
    """The position tracking file of an epoch and its camera's .cameraHWSync file.

    Returns
    -------
    tuple[str, str] or None
        ``(position_tracking_filepath, position_timestamps_filepath)``, or None
        if the epoch has no position tracking file or no matching
        .cameraHWSync file.
    """
    tracking = _get_epoch_filepaths(session_df, epoch, ".videoPositionTracking")
    if not tracking:
        return None
    hw_sync = _get_camera_hw_sync_filepaths(session_df, epoch, tracking[0])
    return (tracking[0], hw_sync[0]) if hw_sync else None


def _get_video_filepaths(
    video_metadata: dict[str, Any], session_df: pd.DataFrame
) -> tuple[str, str]:
    """A video file of the metadata and its camera's .cameraHWSync file.

    Parameters
    ----------
    video_metadata : dict
        An item of the metadata's ``associated_video_files``.
    session_df : pd.DataFrame
        The session's files.

    Returns
    -------
    video_path, video_timestamps_filepath : str

    Raises
    ------
    FileNotFoundError
        If the video file is not in ``session_df``.
    ValueError
        If no .cameraHWSync file of the video's epoch matches the video.
    """
    epoch = video_metadata["task_epochs"][0]
    # get the video file path
    video_path = None
    for file in session_df[
        np.logical_or(
            session_df.file_extension == ".h264",
            session_df.file_extension == ".mp4",
        )
    ].full_path:
        if video_metadata["name"].rsplit(".", 1)[0] in file:
            video_path = file
            break
    if video_path is None:
        raise FileNotFoundError(
            f"Could not find video file {video_metadata['name']} in session_df"
        )

    video_timestamps_filepaths = _get_camera_hw_sync_filepaths(
        session_df, epoch, video_path
    )
    if not video_timestamps_filepaths:
        raise ValueError(
            f"No .cameraHWSync file found for video {video_path} (epoch "
            f"{epoch}). Video timestamps are read from the matching "
            f"'.{video_path.split('.')[-2]}.videoTimeStamps.cameraHWSync' file; sessions "
            "without it (e.g. only .videoTimeStamps) are not supported."
        )
    return video_path, video_timestamps_filepaths[0]


def get_camera_timing(
    metadata: dict[str, Any],
    session_df: pd.DataFrame,
    rec_clock: RecClock,
    offset_window: tuple[float, float] = DEFAULT_PTP_OFFSET_WINDOW_S,
    *,
    ptp: bool = True,
    nwb_file: NWBFile | None = None,
) -> dict[str, CameraTiming]:
    """Time every frame of the session's camera files.

    Each camera file used for position (:func:`add_position`) or video
    (:func:`add_associated_video_files`) is timed once; position and video
    then use these times. With PTP, each is checked against the .rec clock
    of its epoch (see :func:`compute_ptp_offsets`): frames whose camera
    clock is on PTP time keep it; the others are timed from the .rec clock
    (see :func:`_get_ptp_frame_timestamps`). Without PTP (``ptp=False``),
    each frame gets the time of its own camera DIO pulse (see
    :func:`_get_camera_dio_timing`) if ``nwb_file`` has a camera DIO channel
    (:func:`has_camera_dio`), or else no frame is timed: the cameras'
    position is not written, and their video files are copied but not added.

    Parameters
    ----------
    metadata : dict
        The session's metadata, with ``associated_video_files``.
    session_df : pd.DataFrame
        The session's files.
    rec_clock : RecClock
        The session's packets:
        ``RecClock(rec_dci.neo_io, sample_count, rec_dci.timestamps)``.
    offset_window : tuple[float, float], optional
        Valid ``(min, max)`` PTP camera time minus .rec time, in seconds, by
        default ``DEFAULT_PTP_OFFSET_WINDOW_S``. Only used with PTP.
    ptp : bool, optional
        Whether the cameras are PTP cameras, by default True.
    nwb_file : NWBFile, optional
        The NWB file with its epochs and DIO channels added. Required without
        PTP.

    Returns
    -------
    dict[str, CameraTiming]
        Timing of each camera file, keyed by .cameraHWSync path: first the
        position files in epoch order, then the other video files in metadata
        order.

    Raises
    ------
    FileNotFoundError
        If a video file of the metadata is not in ``session_df``.
    ValueError
        If no .cameraHWSync file matches a video, ``nwb_file`` is not given
        or has no epochs without PTP, or frames cannot be timed (see
        :func:`_get_ptp_frame_timestamps`, :func:`compute_ptp_offsets` and
        :func:`_get_camera_dio_timing`). A PTP camera file whose epoch has no
        .rec file keeps its camera clock unchecked (see
        :func:`_get_camera_timing`).
    """
    if not ptp and (nwb_file is None or not len(nwb_file.epochs)):
        raise ValueError(
            "add_epochs() must be run before get_camera_timing() for non-ptp "
            "data, and the NWB file given as nwb_file"
        )
    use_camera_dio = not ptp and has_camera_dio(nwb_file)
    if use_camera_dio:
        epoch_df = nwb_file.epochs.to_dataframe()
    camera_timing = {}

    def add_timing(camera_filepath: str, epoch: int) -> None:
        if camera_filepath in camera_timing:
            return
        if use_camera_dio:
            epoch_interval, pulses = _get_epoch_interval_and_camera_dio(
                nwb_file,
                epoch_df,
                epoch,
                camera_filepath,
                rec_dci_timestamps=rec_clock.nwb_timestamps,
                sample_count=rec_clock.sample_count,
                rec_clock=rec_clock,
            )
            camera_timing[camera_filepath] = _get_camera_dio_timing(
                camera_filepath,
                pulses=pulses,
                rec_dci_timestamps=rec_clock.nwb_timestamps,
                sample_count=rec_clock.sample_count,
                epoch_interval=epoch_interval,
                rec_clock=rec_clock,
            )
        else:
            rec_filepaths = _get_epoch_filepaths(session_df, epoch, ".rec")
            epoch_slice = (
                rec_clock.epoch_slice(rec_filepaths) if rec_filepaths else None
            )
            camera_data = read_trodes_datafile(camera_filepath)["data"]
            if ptp:
                timing = _get_camera_timing(
                    camera_filepath,
                    camera_data,
                    rec_clock=rec_clock,
                    epoch_slice=epoch_slice,
                    offset_window=offset_window,
                )
            else:
                timing = _get_no_camera_dio_timing(
                    camera_filepath,
                    len(camera_data),
                    epoch_span=_epoch_span(rec_clock, epoch_slice),
                )
            camera_timing[camera_filepath] = timing

    for epoch in session_df.epoch.unique():
        filepaths = _get_position_filepaths(session_df, epoch)
        if filepaths is not None:
            add_timing(filepaths[1], epoch)
    for video_metadata in metadata["associated_video_files"]:
        _, video_timestamps_filepath = _get_video_filepaths(video_metadata, session_df)
        add_timing(video_timestamps_filepath, video_metadata["task_epochs"][0])
    return camera_timing


def _get_file_camera_timing(
    camera_timing: dict[str, CameraTiming] | None, camera_filepath: Path | str
) -> CameraTiming:
    """The timing of a camera file from :func:`get_camera_timing`.

    Raises
    ------
    ValueError
        If ``camera_timing`` has no timing for the file.
    """
    timing = (camera_timing or {}).get(str(camera_filepath))
    if timing is None:
        raise ValueError(
            f"No camera timing for {camera_filepath}: compute it with "
            "get_camera_timing() and pass it as camera_timing"
        )
    return timing


def get_position_timestamps(
    position_timestamps_filepath: Path,
    position_tracking_filepath: Path | None = None,
    *,
    camera_timing: dict[str, CameraTiming] | None = None,
):
    """Get the timestamps for a position data file. Includes protocols for both ptp and non-ptp data.

    The frame times come from ``camera_timing`` (:func:`get_camera_timing`).
    With PTP, every frame of the camera file is checked against the host
    clock time of its arrival, per camera clock segment (see
    :func:`compute_ptp_offsets`). Frames whose camera clock is on PTP time keep
    it; the others are timed from the .rec clock (see
    :func:`_get_ptp_frame_timestamps`). Without PTP, each frame gets the time
    of its own camera DIO pulse (see
    :func:`_match_frames_to_dio_pulses`); without camera DIO, no frame has a
    time (:func:`_get_no_camera_dio_timing`), and this raises.
    Position drops the frames before the acquisition timing pause and frames
    without times; video (:func:`add_associated_video_files`) uses the same
    times for every frame.

    Parameters
    ----------
    position_timestamps_filepath : Path
        path to the position timestamps file
    position_tracking_filepath : Path, optional
        path to the position tracking file, by default None
    camera_timing : dict[str, CameraTiming]
        Timing of the session's camera files, keyed by .cameraHWSync path
        (:func:`get_camera_timing`).

    Returns
    -------
    pd.DataFrame
        position data indexed by time (seconds).

    Raises
    ------
    ValueError
        If ``camera_timing`` has no timing for the camera file, the camera
        file is untimed, or there is no timing pause.
    """
    logger = logging.getLogger("convert")

    # Get video timestamps
    datafile = read_trodes_datafile(position_timestamps_filepath)
    video_timestamps = (
        convert_datafile_to_pandas(datafile)
        .set_index("PosTimestamp")
        .rename(columns={"frameCount": "HWframeCount"})
    )

    video_timestamps["HWframeCount"] = _unwrap_frame_count(
        video_timestamps["HWframeCount"]
    )
    # Keep track of video frames
    video_timestamps["video_frame_ind"] = np.arange(len(video_timestamps))

    # Disconnects manifest as repeats in the trodes time index
    (
        non_repeat_timestamp_labels,
        non_repeat_timestamp_labels_id,
    ) = detect_trodes_time_repeats_or_frame_jumps(
        video_timestamps.index, video_timestamps.HWframeCount
    )
    logger.info(f"\tnon_repeat_timestamp_labels = {non_repeat_timestamp_labels_id}")
    video_timestamps["non_repeat_timestamp_labels"] = non_repeat_timestamp_labels
    video_timestamps = video_timestamps.loc[
        video_timestamps.non_repeat_timestamp_labels > 0
    ]

    # Get position tracking information
    try:
        position_tracking = pd.DataFrame(
            convert_datafile_to_pandas(read_trodes_datafile(position_tracking_filepath))
        ).set_index("time")
        is_repeat_timestamp = detect_repeat_timestamps(position_tracking.index)
        position_tracking = position_tracking.iloc[~is_repeat_timestamp]

        # Match the camera frames to the position tracking
        # Number of video frames can be different from online tracking because
        # online tracking can be started or stopped before video is stopped.
        # Additionally, for offline tracking, frames can be skipped if the
        # frame is labeled as bad.
        video_timestamps = pd.merge(
            video_timestamps,
            position_tracking,
            right_index=True,
            left_index=True,
            how="left",
        )
    except (FileNotFoundError, TypeError):
        pass

    # position and video both use these times
    return _get_position_timestamps_ptp(
        video_timestamps,
        _get_file_camera_timing(camera_timing, position_timestamps_filepath),
        position_timestamps_filepath,
        logger,
    )


def _camera_dio_names(nwb_file: NWBFile) -> list[str]:
    """Names of the camera DIO channels: those that contain "camera ticks"."""
    return [
        name
        for name in nwb_file.processing["behavior"]["behavioral_events"].time_series
        if "camera ticks" in name
    ]


def has_camera_dio(nwb_file: NWBFile) -> bool:
    """Whether the NWB file has a camera DIO channel ("camera ticks" in its name).

    Parameters
    ----------
    nwb_file : NWBFile
        The NWBFile, with its DIO channels added.

    Returns
    -------
    bool
        True if any DIO channel's name contains "camera ticks".
    """
    return bool(_camera_dio_names(nwb_file))


def _camera_dio_channels_per_epoch(
    nwb_file: NWBFile, epoch_start: float, epoch_end: float
) -> dict[str, np.ndarray]:
    """The camera DIO channels active in an epoch, and their pulses there.

    Searches through DIO channels with "camera ticks" in the name, and keeps
    those with more than 100 state changes within the epoch interval.

    Parameters
    ----------
    nwb_file : NWBFile
        The NWBFile to find the DIO channels in.
    epoch_start : float
        Timestamp (seconds) of the start of the epoch.
    epoch_end : float
        Timestamp (seconds) of the end of the epoch.

    Returns
    -------
    dict[str, np.ndarray]
        For each such channel, in the order of the NWB file's
        behavioral_events, its rising edge times (seconds) within the epoch,
        shape (n_pulses,): one per camera exposure (the channel also holds
        the falling edges).

    Raises
    ------
    ValueError
        If no DIO channel's name contains "camera ticks", or none has more
        than 100 state changes in the epoch.
    KeyError
        If the 'behavior' processing module or 'behavioral_events' interface is missing.
    """
    dio_camera_list = _camera_dio_names(nwb_file)
    if not dio_camera_list:
        raise ValueError(
            "No camera dio channel found by name. Check metadata YAML. Name must contain 'camera ticks'"
        )
    channels = {}
    for camera in dio_camera_list:
        series = nwb_file.processing["behavior"]["behavioral_events"].time_series[
            camera
        ]
        dio_camera_timestamps = np.asarray(series.timestamps)
        epoch_ind = np.logical_and(
            dio_camera_timestamps >= epoch_start, dio_camera_timestamps <= epoch_end
        )
        if np.sum(epoch_ind) > 100:
            channels[camera] = dio_camera_timestamps[
                epoch_ind & (np.asarray(series.data) == 1)
            ]
    if not channels:
        raise ValueError("No camera dio has sufficient ticks for this epoch")
    return channels


def find_camera_dio_channel_per_epoch(
    nwb_file: NWBFile, epoch_start: float, epoch_end: float
):
    """
    Find the camera DIO pulses of a given epoch.
    Searches through DIO channels with "camera ticks" in the name.
    Selects the one with more than 100 state changes within the epoch
    interval, and returns its rising edges there (one per camera exposure;
    the channel also holds the falling edges).

    Parameters
    ----------
    nwb_file : NWBFile
        The NWBFile to find the DIO channel in.
    epoch_start : float
        Timestamp (seconds) of the start of the epoch.
    epoch_end : float
        Timestamp (seconds) of the end of the epoch.

    Returns
    -------
    dio_camera_timestamps : np.ndarray, shape (n_pulses,)
        The rising edge times (seconds) of the selected camera channel,
        restricted to the epoch.

    Raises
    ------
    ValueError
        If no suitable camera DIO channel is found (none with "camera ticks",
        or none with enough ticks), or more than one has enough ticks: which
        one is a camera's can only be told by matching the camera's frames to
        their pulses (the converter does, see :func:`_select_camera_dio_channel`).
    KeyError
        If the 'behavior' processing module or 'behavioral_events' interface is missing.
    """
    channels = _camera_dio_channels_per_epoch(nwb_file, epoch_start, epoch_end)
    if len(channels) > 1:
        raise ValueError(
            f"{len(channels)} camera DIO channels have more than 100 ticks in the "
            f"epoch ({epoch_start:.3f} to {epoch_end:.3f} s): {list(channels)}. "
            "Which one belongs to a camera can only be told from that camera's "
            "frames."
        )
    return next(iter(channels.values()))


def _select_camera_dio_channel(
    channels: dict[str, np.ndarray],
    match: Callable[[np.ndarray], "DioMatch"],
    *,
    epoch: int,
    camera_filepath: Path | str,
) -> np.ndarray:
    """Pick the camera DIO channel that triggers a camera.

    A session with several cameras can have a camera DIO channel per camera,
    all pulsing during an epoch. Each one is tried by matching the camera's
    frames to its pulses (``match``, which raises a ``ValueError`` if they
    do not match, see :func:`_match_frames_to_dio_pulses`); the one channel
    whose pulses match is the camera's. If several match, it is the one whose
    pulses agree best with the camera clock across the acquisition timing
    pause (``pause_offset``), by at least ``MIN_PAUSE_OFFSET_MARGIN_S``.

    Parameters
    ----------
    channels : dict[str, np.ndarray]
        Rising edge times (seconds), shape (n_pulses,), of each camera DIO
        channel active in the epoch, by name
        (:func:`_camera_dio_channels_per_epoch`).
    match : Callable[[np.ndarray], DioMatch]
        Matches the camera's frames to a channel's pulses; raises
        ``ValueError`` if they do not match. Not called for a single channel.
    epoch : int
        The epoch, for errors.
    camera_filepath : Path or str
        The camera's .cameraHWSync file, for errors.

    Returns
    -------
    np.ndarray, shape (n_pulses,)
        The pulses of the only channel, or of the channel whose pulses match
        the camera's frames (best).

    Raises
    ------
    ValueError
        If there are several channels and the frames match the pulses of
        none of them, or of more than one equally well.
    """
    if len(channels) == 1:
        return next(iter(channels.values()))
    errors = {}
    offsets = {}
    for name, pulses in channels.items():
        try:
            offsets[name] = abs(match(pulses).pause_offset)
        except ValueError as err:
            errors[name] = err
    # the closest first (an unknown offset, NaN, is last)
    matching = sorted(
        offsets, key=lambda name: np.nan_to_num(offsets[name], nan=np.inf)
    )
    if len(matching) == 1 or (
        len(matching) > 1
        and offsets[matching[1]] - offsets[matching[0]] >= MIN_PAUSE_OFFSET_MARGIN_S
    ):
        return channels[matching[0]]
    cannot = (
        f"Epoch {epoch}: {len(channels)} camera DIO channels ('camera ticks') have "
        f"more than 100 ticks in the epoch: {list(channels)}. The converter cannot "
        "tell which channel triggers the camera of "
        f"{Path(camera_filepath).name}"
    )
    if matching:
        raise ValueError(
            f"{cannot}: its frames match the pulses of {len(matching)} of them "
            f"({matching})."
        )
    reasons = "; ".join(f"{name!r}: {err}" for name, err in errors.items())
    raise ValueError(
        f"{cannot}: its frames match the pulses of none of them ({reasons})."
    )


def _get_epoch_interval_and_camera_dio(
    nwb_file: NWBFile,
    epoch_df: pd.DataFrame,
    epoch: int,
    camera_filepath: Path | str,
    *,
    rec_dci_timestamps: np.ndarray,
    sample_count: np.ndarray,
    rec_clock: RecClock | None = None,
) -> tuple[list[float], np.ndarray]:
    """Get an epoch's interval and a camera's DIO pulses for non-PTP alignment.

    If several camera DIO channels are active in the epoch, the camera's is
    the one whose pulses its frames match (:func:`_select_camera_dio_channel`).

    Parameters
    ----------
    nwb_file : NWBFile
        The NWBFile holding the camera DIO channels.
    epoch_df : pd.DataFrame
        The NWB epochs table as a DataFrame; row ``epoch - 1`` is the epoch.
    epoch : int
        The epoch number.
    camera_filepath : Path or str
        The camera's .cameraHWSync file.
    rec_dci_timestamps : np.ndarray, shape (n_samples,)
        NWB time (seconds) of each .rec packet of the session.
    sample_count : np.ndarray, shape (n_samples,)
        Trodes timestamp of each .rec packet of the session.
    rec_clock : RecClock, optional
        The session's .rec packets, to match across time base steps (see
        :func:`_match_camera_file_to_dio_pulses`).

    Returns
    -------
    epoch_interval : list[float]
        ``[start_time, stop_time]`` of the epoch in seconds.
    dio_camera_timestamps : np.ndarray, shape (n_pulses,)
        Camera DIO rising edge times (seconds) within the epoch.
    """
    epoch_start = epoch_df[epoch_df.index == epoch - 1]["start_time"].iloc[0]
    epoch_end = epoch_df[epoch_df.index == epoch - 1]["stop_time"].iloc[0]
    epoch_interval = [epoch_start, epoch_end]
    channels = _camera_dio_channels_per_epoch(nwb_file, epoch_start, epoch_end)
    camera_data = (
        read_trodes_datafile(camera_filepath)["data"] if len(channels) > 1 else None
    )
    dio_camera_timestamps = _select_camera_dio_channel(
        channels,
        lambda pulses: _match_camera_file_to_dio_pulses(
            camera_filepath,
            camera_data,
            pulses=pulses,
            rec_dci_timestamps=rec_dci_timestamps,
            sample_count=sample_count,
            epoch_interval=epoch_interval,
            rec_clock=rec_clock,
        )[1],
        epoch=epoch,
        camera_filepath=camera_filepath,
    )
    return epoch_interval, dio_camera_timestamps


class PulseOffLineError(ValueError):
    """A camera DIO pulse is more than a quarter of a frame period off the
    camera clock line (:func:`_match_frames_to_dio_pulses`).

    Attributes
    ----------
    where : str
        The camera file, the frame, how far its pulse is off the line, and
        how many frames are off.
    frames : tuple[int, int] or None
        The last frame before it whose pulse is on the line, and the frame;
        None if no frame before it has a pulse on the line.
    pulse_times : tuple[float, float] or None
        Those two frames' pulse times (seconds, on the pulses' time base).
    frame_period : float
        The camera's frame period (seconds).
    counted : tuple[int, int, np.ndarray] or None
        The first frame's pulse and the frame's (indices into the pulses), and
        how far the camera clock advances (seconds) from the first frame to
        each later frame before the camera restarts or its clock steps, shape
        (n_later_frames,), to count frames between the pulses by; None if no
        frame before it has a pulse on the line, or the camera restarts or its
        clock steps right after that frame.
    """

    def __init__(
        self,
        where: str,
        frames: tuple[int, int] | None,
        pulse_times: tuple[float, float] | None,
        frame_period: float,
        counted: tuple[int, int, np.ndarray] | None,
    ):
        super().__init__(
            f"{where}: the camera clock and the pulses disagree, so the frames "
            f"cannot be matched to the pulses. {UNEXPECTED_DIO_TIMING}"
        )
        self.where = where
        self.frames = frames
        self.pulse_times = pulse_times
        self.frame_period = frame_period
        self.counted = counted


class OtherCameraPulsesError(ValueError):
    """The camera DIO pulses are not those of the camera whose frames are
    matched to them (:func:`_match_frames_to_dio_pulses`)."""

    def __init__(self, name: str, why: str):
        super().__init__(
            f"{name}: the camera DIO pulses are not this camera's: {why}. Check "
            "that the 'camera ticks' channels of the metadata's behavioral_events "
            "include the channel this camera is wired to. If it has none, remove "
            "'camera ticks' from the other cameras' channel names: the cameras "
            "then get no times."
        )


class DioMatch(NamedTuple):
    """Camera frames matched to their own camera DIO pulses.

    Attributes
    ----------
    frame_timestamps : np.ndarray, shape (n_frames,)
        Time of each frame in seconds, on the time base of the pulses: its
        pulse's time if it has one, else the line through the pulse times
        of the frames around it against the camera clock.
    pulse_ind : np.ndarray of int, shape (n_frames,)
        Index into the pulses of each frame's pulse; -1 if it has none.
    run : np.ndarray of int, shape (n_frames,)
        Frame counter run of each frame, numbered from 0; a new run starts
        where the camera restarts acquisition (its frame counter restarts).
        Run 0 is before the acquisition timing pause and is not matched,
        unless it is the only run (the camera started after the pause).
    residual : np.ndarray, shape (n_frames,)
        Pulse time minus the time predicted for the frame from its camera
        clock (seconds); NaN if it has no pulse.
    frame_period : float
        Camera clock time (seconds) per frame count.
    latency : float
        Median arrival time minus pulse time (seconds) of the matched
        frames whose arrival time is known.
    is_untrusted : np.ndarray of bool, shape (n_frames,)
        Frames of a short stretch beside a .rec pause whose pulses disagree
        with the camera clock line; they are not matched.
    notes : tuple[str, ...]
        How runs that could not be anchored by counting pulses from a gap
        were anchored, one sentence each.
    pause_offset : float
        How far (seconds) the pulses before the acquisition timing pause are
        from the camera clock line of the frames after it
        (:func:`_offset_across_pause`); NaN if not known.
    lost_pulse_warning : str
        A sentence if the first pulses of a run may be missing, so that its
        frames may be a whole number of frames late, or "".
    """

    frame_timestamps: np.ndarray
    pulse_ind: np.ndarray
    run: np.ndarray
    residual: np.ndarray
    frame_period: float
    latency: float
    is_untrusted: np.ndarray
    notes: tuple[str, ...]
    pause_offset: float
    lost_pulse_warning: str


class TimeBaseStep(NamedTuple):
    """A sub-second step of the .rec time base against SysClock (issue #279).

    The converter's timestamps are linear in the Trodes counter. Where the
    counter jumps but SysClock does not, the camera DIO pulses after the
    jump shift against the camera clock, which runs on.

    Attributes
    ----------
    size : float
        How far (seconds) the time base steps forward: against SysClock, as
        found by :func:`_time_base_step`, or against the camera clock, once
        the frames are matched across it.
    counter_s, sys_clock_s : float
        How far (seconds) the time base and SysClock advance between the two
        pulses it was found between.
    filename : str
        The .rec file of the packet.
    packet : int
        The packet's index in that file.
    time : float
        The packet's time (seconds) on the .rec time base: pulses from then
        on are after the step.
    """

    size: float
    counter_s: float
    sys_clock_s: float
    filename: str
    packet: int
    time: float

    @property
    def description(self) -> str:
        """How far each clock advances between the pulses, and where."""
        return (
            "the .rec time base (the Trodes counter) advances "
            f"{self.counter_s * 1e3:.1f} ms but SysClock "
            f"{self.sys_clock_s * 1e3:.1f} ms, a step of "
            f"{(self.counter_s - self.sys_clock_s) * 1e3:+.1f} ms near packet "
            f"{self.packet} of {self.filename}"
        )


# On PvAPI cameras HWframeCount is a 16-bit counter in a 32-bit field: it
# wraps from 65535 to 1.
FRAME_COUNT_PERIOD = 65535
# When the camera restarts acquisition, it stops sending pulses, so its DIO
# pulse train has a gap: 0.5-0.6 s at the acquisition timing pause on lab data,
# and at least 0.54 s (median 0.72 s) at the mid-file restarts seen on lab
# data. The timing blink after a Trodes Pause leaves such a gap; a camera
# restart by Trodes' frame-stall watchdog or after a queue error has no
# minimum gap. A gap this long
# (seconds) between pulses can start a counter run (see
# `_match_frames_to_dio_pulses`).
DIO_RESTART_GAP_S = DEFAULT_MIN_PTP_PAUSE_S
# A frame anchoring a counter run must arrive at most this long (seconds)
# after its pulse. Frames arrive 50-119 ms after exposure on most lab data
# (22 ms on RS64 20260627 drinking, a behavior-only file), up to 0.27 s more
# after a delivery stall; a run anchored after the wrong gap is
# off by at least that gap.
MAX_ANCHOR_LATENCY_S = 1.0
# A run is anchored on its first frame whose arrival time minus camera clock
# is within this long (seconds) of the median over the run's first DIO_FIT_S
# of camera clock. On 200 lab camera files (15.9M frames), arrival time minus
# camera clock stays within -2.9 to +8.6 ms of its running median (p0.1 to
# p99.9, median file), and within 12 ms at 298 of 301 run starts after a
# restart; a stale arrival at a restart is 0.4-0.6 s off (RS64 20260627
# drinking, frame 7: 0.63 s before its camera clock says).
MAX_ARRIVAL_DEVIATION_S = 0.1
# Frames are matched to pulses DIO_BLOCK_S (seconds of camera clock) at a
# time, on the line through the pulse times of the last DIO_FIT_S of matched
# frames against their camera clock (see `_match_frames_to_dio_pulses`).
DIO_FIT_S = 60.0
DIO_BLOCK_S = 10.0
# A run that cannot be anchored by counting pulses from a gap is anchored on
# the camera clock line of the matched frames before it, carried across the
# restart (the camera clock does not step there) for at most this long
# (seconds of camera clock). A line through less than MIN_FIT_SECONDS of
# frames keeps slope 1, so it drifts off at the camera clock's rate against
# the .rec clock: carried 10 s on SC104 20250628 01_s1 it lands 0.2-0.4 ms
# from the pulses (20-40 ppm), which over 60 s is 1.2-2.4 ms, under a quarter
# of the 15.2 ms frame period of the fastest non-PTP camera on lab data. The
# anchored frames' pulses must be within that quarter period of the line.
MAX_LINE_CARRY_S = 60.0
# Across the acquisition timing pause, a camera's own pulses agree with its
# clock to within this long (seconds; `_offset_across_pause`): at most 0.51 ms
# on 1,164 non-PTP lab recordings with one channel pulsing. Another camera's
# channel is off by any fraction of a frame period, as its camera pauses for
# another time: by more than this in 180 of 188 lab recordings with two.
MAX_PAUSE_OFFSET_S = 1e-3
# Plus this much per second of camera clock across the pause: most camera
# clocks run within 30 ppm of the .rec clock, but DSA01's 370 ppm fast.
MAX_CLOCK_DRIFT = 5e-4
# It is measured on the frames up to this long (seconds) before the pause and
# after it. Not on more: the .rec time base can step by a few ms at a time
# soon after the pause (by 8.9 ms in 30 s on SC127 20250924 14_r7), and a line
# fitted across the steps is off before the pause (3 ms there).
PAUSE_OFFSET_SPAN_S = 1.0
# If several channels agree with the camera's clock that well, the camera's is
# the closest, if the next is at least this much (seconds) further off: on lab
# data the camera's own channel is within 0.04 ms, and the other camera's at
# least 0.17 ms further.
MIN_PAUSE_OFFSET_MARGIN_S = 1e-4
# A camera's own pulses are as far apart as its frames to within this fraction
# (0.12% at most on lab data, over about 1 s).
MAX_PULSE_PERIOD_DEVIATION = 0.01
# Consecutive .rec packets further apart than this (seconds) are a gap in the
# .rec file, in which a camera DIO pulse can be lost.
MAX_PACKET_INTERVAL_S = 0.005
# The frame period is fitted over camera clock steps of at most this many
# frame counts (see `_frame_count_runs`).
MAX_PERIOD_FIT_COUNT_STEP = 10
# A stretch of the pulse train (between gaps) with fewer matched frames than
# this has its arrival latency median left out of the latency-shift check
# (see `_match_frames_to_dio_pulses`): over fewer frames it is too noisy.
MIN_TRUSTED_STRETCH_FRAMES = 50
# A stretch of the pulse train (between gaps) beside a .rec pause or the end
# of an acquisition run, away from the anchored frames, whose pulses disagree
# with the camera clock line is timed on the line with a warning, rather than
# raising, if it has at most this many frames and spans at most this many
# seconds of camera clock. The one such stretch on lab data (SC100 20250529
# 08_r4) is 6 frames (0.21 s), where the pulse train is irregular as the .rec
# file resumes.
MAX_UNTRUSTED_STRETCH_FRAMES = 10
MAX_UNTRUSTED_STRETCH_S = 1.0


def _nearest(sorted_values: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Index of the nearest element of a sorted array to each value.

    Parameters
    ----------
    sorted_values : np.ndarray, shape (n,)
        Increasing values, at least one.
    values : np.ndarray, shape (m,)
        Values to look up.

    Returns
    -------
    np.ndarray of int, shape (m,)
        Index into ``sorted_values`` of the element nearest each value.
    """
    after = np.clip(np.searchsorted(sorted_values, values), 0, len(sorted_values) - 1)
    before = np.maximum(after - 1, 0)
    is_before = np.abs(values - sorted_values[before]) < np.abs(
        sorted_values[after] - values
    )
    return np.where(is_before, before, after)


def _pulse_line(
    hw: np.ndarray, pulse_time: np.ndarray, at: np.ndarray | float
) -> np.ndarray | float:
    """Pulse times predicted by the least-squares line on camera clock time.

    Fewer than ``MIN_FIT_FRAMES`` frames, or less than ``MIN_FIT_SECONDS``
    of camera clock, keep slope 1: the clocks' rates differ by parts per
    million, so a fitted slope would be less accurate.

    Parameters
    ----------
    hw : np.ndarray, shape (n,)
        Camera clock time (seconds) of matched frames, increasing.
    pulse_time : np.ndarray, shape (n,)
        Their pulse times (seconds).
    at : np.ndarray, shape (m,), or float
        Camera clock times (seconds) to predict the pulse times at.

    Returns
    -------
    np.ndarray, shape (m,), or float
        The line's pulse time (seconds) at each.
    """
    x = hw - hw[0]
    y = pulse_time - pulse_time[0]
    if len(x) >= MIN_FIT_FRAMES and x[-1] >= MIN_FIT_SECONDS:
        slope, intercept = np.polyfit(x, y, 1)
    else:
        slope, intercept = 1.0, float(np.median(y - x))
    return float(pulse_time[0] + intercept) + float(slope) * (at - float(hw[0]))


def _frame_count_runs(
    frame_count: np.ndarray, hw_timestamps: np.ndarray, name: str
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Split a camera file's frames where the camera restarts acquisition.

    The frame counter restarts at 1 when the camera restarts acquisition (at
    the acquisition timing pause, and mid-file on lab data). It also wraps
    from 65535 to 1, but then the camera clock advances by the wrapped
    count step times the frame period, while across a restart it advances
    by the gap (at least 0.54 s on lab data) instead.

    The frame period is fitted to the camera clock against the frame count
    over steps of at most ``MAX_PERIOD_FIT_COUNT_STEP`` frames that agree
    with the median one-frame step, not taken as that median: the camera
    clock is quantized, so the median can be off by microseconds, which over
    a delivery gap of thousands of frames adds up to more than half a frame
    period (32.8779 ms against 32.885 ms over 3,029 frames on SC127
    20250923). Within a run, the camera clock steps where it advances by more
    than half a frame period more or less than the frame count says.

    Parameters
    ----------
    frame_count : np.ndarray, shape (n_frames,)
        ``HWframeCount`` of each frame.
    hw_timestamps : np.ndarray, shape (n_frames,)
        Camera clock time (seconds) of each frame.
    name : str
        The .cameraHWSync file's name, for errors.

    Returns
    -------
    run : np.ndarray of int, shape (n_frames,)
        Counter run of each frame, numbered from 0.
    count : np.ndarray of int64, shape (n_frames,)
        Frame count, unwrapped within each run.
    frame_period : float
        Camera clock time (seconds) per frame count.
    is_clock_step : np.ndarray of bool, shape (n_frames,)
        True for a frame whose camera clock steps against the frame count
        since the previous frame of its run.

    Raises
    ------
    ValueError
        If no two consecutive frames are one count apart, or the camera clock
        does not advance between them.
    """
    count = np.asarray(frame_count).astype(np.int64)
    count_step = np.diff(count)
    hw_step = np.diff(hw_timestamps)
    is_one_frame = count_step == 1
    if not is_one_frame.any():
        raise ValueError(
            f"{name}: no two consecutive frames have consecutive frame counts, "
            "so the camera's frame period is unknown and its frames cannot be "
            f"matched to the camera DIO pulses. {UNEXPECTED_DIO_TIMING}"
        )
    median_period = float(np.median(hw_step[is_one_frame]))
    if median_period <= 0:
        raise ValueError(
            f"{name}: the camera clock does not advance from frame to frame, so "
            "its frames cannot be matched to the camera DIO pulses. "
            f"{UNEXPECTED_DIO_TIMING}"
        )
    wrapped_step = count_step + FRAME_COUNT_PERIOD
    is_wrap = (count_step <= 0) & (
        np.abs(hw_step - wrapped_step * median_period) <= median_period / 2
    )
    is_restart = (count_step <= 0) & ~is_wrap
    run = _segment_of(is_restart)
    n_wraps = np.append(0, np.cumsum(is_wrap))
    run_start = np.flatnonzero(np.concatenate(([True], is_restart)))
    count += FRAME_COUNT_PERIOD * (n_wraps - n_wraps[run_start][run])
    # within a run, the camera clock advances by the frame count step times
    # the frame period (frames dropped on the way to the computer included)
    count_step = np.diff(count)
    is_fit = (
        ~is_restart
        & (count_step >= 1)
        & (count_step <= MAX_PERIOD_FIT_COUNT_STEP)
        & (np.abs(hw_step - count_step * median_period) <= median_period / 2)
    )
    frame_period = float(
        np.sum(hw_step[is_fit] * count_step[is_fit]) / np.sum(count_step[is_fit] ** 2)
    )
    is_step = ~is_restart & (
        np.abs(hw_step - count_step * frame_period) > frame_period / 2
    )
    return run, count, frame_period, np.concatenate(([False], is_step))


def _match_clock_segment(
    hw: np.ndarray,
    count: np.ndarray,
    pulses: np.ndarray,
    is_irregular_after: np.ndarray,
    *,
    pulse_range: slice,
    frame_period: float,
    base: tuple[int, int] | None = None,
    carried: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match one camera clock segment's frames to the camera DIO pulses.

    The segment is anchored in one of two ways. With ``base``, its first
    frames are paired with pulses by count: frame count ``c`` goes with
    pulse ``base_pulse + c - base_count``, up to the first missing or extra
    pulse after ``base_pulse`` and for ``DIO_FIT_S`` of camera clock. With
    ``carried``, the line through the pulse times of matched frames before
    the segment against their camera clock is carried onto it, for at most
    ``MAX_LINE_CARRY_S`` of camera clock after the last of them: from the
    first frame with a pulse within half a frame period of it, the frames
    within ``MIN_FIT_SECONDS`` of camera clock get the nearest such pulse.
    The later frames are matched
    ``DIO_BLOCK_S`` of camera clock at a time to the nearest pulse within
    half a frame period of the line through the pulse times of the last
    ``DIO_FIT_S`` of matched frames (those within a quarter of a frame period
    of their own line) against their camera clock.

    Parameters
    ----------
    hw : np.ndarray, shape (n_frames,)
        Camera clock time (seconds) of the segment's frames, increasing.
    count : np.ndarray of int, shape (n_frames,)
        Their unwrapped frame counts.
    pulses : np.ndarray, shape (n_pulses,)
        Rising edge times (seconds) of the camera DIO channel.
    is_irregular_after : np.ndarray of bool, shape (n_pulses,)
        True for a pulse not followed by the next one a frame period later: a
        pulse is missing, or there is an extra one (or it is the last pulse).
    pulse_range : slice
        The pulses the segment's frames can be matched to (their run's).
    frame_period : float
        Camera clock time (seconds) per frame count.
    base : tuple[int, int], optional
        A pulse and the frame count it goes with.
    carried : tuple[np.ndarray, np.ndarray], optional
        Camera clock times (seconds), increasing, and pulse times of matched
        frames before the segment, each shape (n_carried,). Exactly one of
        ``base`` and ``carried`` is given.

    Returns
    -------
    pulse_ind : np.ndarray of int, shape (n_frames,)
        Index into ``pulses`` of each frame's pulse; -1 if none.
    residual : np.ndarray, shape (n_frames,)
        Pulse time minus the line's time for the frame; NaN if no pulse.
    is_anchored : np.ndarray of bool, shape (n_frames,)
        The frames anchored as above; none if the first frame's pulse is
        past a missing pulse (``base``), or no pulse is near the carried
        line (``carried``), and then no frame is matched.
    """
    pulse_ind = np.full(len(hw), -1)
    residual = np.full(len(hw), np.nan)
    is_anchored = np.zeros(len(hw), dtype=bool)
    first = 0
    if base is not None:
        base_pulse, base_count = base
        anchored_pulse = base_pulse + count - base_count
        last_anchored = base_pulse + int(np.argmax(is_irregular_after[base_pulse:]))
        first = int(
            np.argmin(
                np.append(
                    (anchored_pulse <= last_anchored) & (hw <= hw[0] + DIO_FIT_S),
                    False,
                )
            )
        )
        if not first:
            return pulse_ind, residual, is_anchored
        is_anchored[:first] = True
        pulse_ind[:first] = anchored_pulse[:first]
        anchored_time = pulses[pulse_ind[:first]]
        residual[:first] = anchored_time - _pulse_line(
            hw[:first], anchored_time, hw[:first]
        )
    segment_pulses = pulses[pulse_range]
    if not len(segment_pulses):
        return pulse_ind, residual, is_anchored
    if carried is not None:
        carry_stop = int(
            np.searchsorted(hw, carried[0][-1] + MAX_LINE_CARRY_S, side="right")
        )
        predicted = _pulse_line(*carried, hw[:carry_stop])
        nearest = _nearest(segment_pulses, predicted)
        difference = segment_pulses[nearest] - predicted
        is_match = np.abs(difference) <= frame_period / 2
        if not is_match.any():
            return pulse_ind, residual, is_anchored
        first = min(
            int(
                np.searchsorted(
                    hw, hw[np.argmax(is_match)] + MIN_FIT_SECONDS, side="right"
                )
            ),
            carry_stop,
        )
        is_anchored[:first] = is_match[:first]
        pulse_ind[is_anchored] = pulse_range.start + nearest[is_anchored[:carry_stop]]
        residual[is_anchored] = difference[is_anchored[:carry_stop]]
    while first < len(hw):
        block_stop = max(int(np.searchsorted(hw, hw[first] + DIO_BLOCK_S)), first + 1)
        # frames off their line (in a stretch that will be left unmatched,
        # or that raises) do not move it
        is_good = (pulse_ind[:first] >= 0) & (
            np.abs(residual[:first]) <= frame_period / 4
        )
        # (if none is, the anchored frames disagree with their own line, and
        # the residual check raises)
        good = np.flatnonzero(is_good if is_good.any() else pulse_ind[:first] >= 0)
        fit = good[hw[good] >= hw[good[-1]] - DIO_FIT_S]
        predicted = _pulse_line(hw[fit], pulses[pulse_ind[fit]], hw[first:block_stop])
        nearest = _nearest(segment_pulses, predicted)
        difference = segment_pulses[nearest] - predicted
        is_match = np.abs(difference) <= frame_period / 2
        pulse_ind[first:block_stop][is_match] = pulse_range.start + nearest[is_match]
        residual[first:block_stop][is_match] = difference[is_match]
        first = block_stop
    return pulse_ind, residual, is_anchored


def _check_carried_anchor(
    pulse_ind: np.ndarray,
    residual: np.ndarray,
    count: np.ndarray,
    pulse_step: np.ndarray,
    is_gap_after: np.ndarray,
    *,
    frame_period: float,
    frames: np.ndarray,
    cannot: str,
) -> None:
    """Check the frames anchored on a camera clock line carried onto their run.

    Each frame's pulse must be within a quarter of a frame period of the
    line, and between consecutive anchored frames whose pulses lie in one
    regular stretch of the pulse train (no missing pulse, and no extra edge
    less than half a frame period after another), the pulse index must step
    by as much as the frame count.

    Parameters
    ----------
    pulse_ind : np.ndarray of int, shape (n_anchored,)
        Index of each anchored frame's pulse, increasing.
    residual : np.ndarray, shape (n_anchored,)
        Their pulse times minus the carried line's (seconds).
    count : np.ndarray of int, shape (n_anchored,)
        Their unwrapped frame counts.
    pulse_step : np.ndarray, shape (n_pulses - 1,)
        Time (seconds) from each pulse to the next.
    is_gap_after : np.ndarray of bool, shape (n_pulses,)
        True for a pulse followed by a missing pulse (or the last pulse).
    frame_period : float
        Camera clock time (seconds) per frame count.
    frames : np.ndarray of int, shape (n_anchored,)
        The anchored frames' indices in the camera file, for errors.
    cannot : str
        What cannot be anchored, starting the error message.

    Raises
    ------
    ValueError
        If a check fails.
    """
    is_off = np.abs(residual) >= frame_period / 4
    if is_off.any():
        i = int(np.argmax(is_off))
        raise ValueError(
            f"{cannot}: frame {frames[i]}'s pulse is {residual[i] * 1e3:+.1f} ms "
            f"off it, not within a quarter of the {frame_period * 1e3:.1f} ms "
            f"frame period. {UNEXPECTED_DIO_TIMING}"
        )
    is_irregular_after = is_gap_after | np.append(pulse_step < frame_period / 2, False)
    n_irregular = np.concatenate(([0], np.cumsum(is_irregular_after)))
    is_regular = n_irregular[pulse_ind[1:]] == n_irregular[pulse_ind[:-1]]
    is_miscounted = is_regular & (np.diff(pulse_ind) != np.diff(count))
    if is_miscounted.any():
        i = int(np.argmax(is_miscounted))
        raise ValueError(
            f"{cannot}: frames {frames[i]} and {frames[i + 1]} are "
            f"{count[i + 1] - count[i]} frame count(s) apart, but their pulses "
            f"{pulse_ind[i + 1] - pulse_ind[i]} pulse(s) of a regular stretch of "
            f"the pulse train. {UNEXPECTED_DIO_TIMING}"
        )


def _n_pulses_lost_before(
    first_pulse: float, frame_period: float, is_recorded: Callable[[float], bool]
) -> int:
    """How many pulses right before a run's first one the .rec file can lack.

    Parameters
    ----------
    first_pulse : float
        Time (seconds) of the first pulse after a gap in the pulse train.
    frame_period : float
        Camera clock time (seconds) per frame count.
    is_recorded : Callable[[float], bool]
        Whether the .rec file has packets at a time (seconds).

    Returns
    -------
    int
        The frame periods before the first pulse at which the .rec file has no
        packets, up to the first at which it has: 0 if no pulse is lost. At
        most as many as fit in ``MAX_ANCHOR_LATENCY_S``.
    """
    for n_lost in range(int(MAX_ANCHOR_LATENCY_S / frame_period)):
        if is_recorded(first_pulse - (n_lost + 1) * frame_period):
            return n_lost
    return int(MAX_ANCHOR_LATENCY_S / frame_period)


def _count_off_carried_line(
    before: tuple[np.ndarray, np.ndarray],
    latency_before: float,
    run: tuple[np.ndarray, np.ndarray],
    anchor_hw: float,
    anchor_pulse: float,
    frame_period: float,
) -> int:
    """How many frame periods a run's counted pulses are off, if it is clear.

    Parameters
    ----------
    before : tuple of np.ndarray, each shape (n_before,)
        Camera clock and pulse times (seconds) of the last matched frames
        before the camera restarted.
    latency_before : float
        Median arrival time minus pulse time (seconds) of all the matched
        frames before it: the last ones can be on wrong pulses (after a step
        of the .rec time base in a .rec gap; too few to tell).
    run : tuple of np.ndarray, each shape (n_frames,)
        Camera clock and arrival times (seconds) of the run's frames.
    anchor_hw, anchor_pulse : float
        Camera clock time of one of the run's frames, and the time of its
        pulse counted from the gap in the pulse train (seconds).
    frame_period : float
        Camera clock time (seconds) per frame count.

    Returns
    -------
    int
        Frame periods the counted pulse is after the one the camera clock line
        of the frames before gives. 0 if it is not a whole number of periods
        off, or the frames do not arrive that much sooner after their pulses
        than those before did: the .rec time base then stepped (issue #260),
        with the pulses and the arrival times, and the count is right.
    """
    hw, arrival = run
    offset = anchor_pulse - _pulse_line(*before, anchor_hw)
    n_off = round(offset / frame_period)
    if not n_off or abs(offset - n_off * frame_period) > frame_period / 4:
        return 0
    latency = (arrival - (anchor_pulse + hw - anchor_hw))[hw <= hw[0] + DIO_FIT_S]
    if np.isnan(latency_before) or np.isnan(latency).all():
        return 0
    sooner = latency_before - np.nanmedian(latency)
    return n_off if abs(sooner - offset) <= frame_period / 2 else 0


def _offset_across_pause(
    hw_before: np.ndarray,
    pulses_before: np.ndarray,
    hw_after: np.ndarray,
    pulses_after: np.ndarray,
    frame_period: float,
) -> float:
    """How far the pulses before the timing pause are off the camera clock.

    The camera clock runs on through the pause, so its line through the first
    ``PAUSE_OFFSET_SPAN_S`` of frames after the pause, extended back, meets the
    pulses before it, if they are the camera's own. Which pulse is whose does not matter (it cannot be told: the
    last frames before the pause can be missing from the camera file), only
    how far each frame's time on the line is from the nearest pulse.

    Parameters
    ----------
    hw_before : np.ndarray, shape (n_before,)
        Camera clock time (seconds) of the frames before the pause.
    pulses_before : np.ndarray, shape (n_pulses,)
        Times (seconds) of the pulses before the pause, at least one.
    hw_after, pulses_after : np.ndarray, shape (n_after,)
        Camera clock and pulse times (seconds) of matched frames after it.
    frame_period : float
        Camera clock time (seconds) per frame count.

    Returns
    -------
    float
        Median of the nearest pulse time minus the line, over the frames in the
        last ``PAUSE_OFFSET_SPAN_S`` before the pause whose time on the line is
        within the pulses; NaN if there is none, or the
        pause is longer than ``MAX_LINE_CARRY_S``.
    """
    if hw_after[0] - hw_before[-1] > MAX_LINE_CARRY_S:
        return np.nan
    hw_before = hw_before[hw_before >= hw_before[-1] - PAUSE_OFFSET_SPAN_S]
    is_near = hw_after <= hw_after[0] + PAUSE_OFFSET_SPAN_S
    hw_after, pulses_after = hw_after[is_near], pulses_after[is_near]
    line = _pulse_line(hw_after, pulses_after, hw_before)
    line = line[
        (line >= pulses_before[0] - frame_period / 2)
        & (line <= pulses_before[-1] + frame_period / 2)
    ]
    if not len(line):
        return np.nan
    return float(np.median(pulses_before[_nearest(pulses_before, line)] - line))


def _times_between_matched(hw: np.ndarray, pulse_time: np.ndarray) -> np.ndarray:
    """Time the frames without a pulse on the line of the frames around them.

    Parameters
    ----------
    hw : np.ndarray, shape (n_frames,)
        Camera clock time (seconds) of the frames, increasing.
    pulse_time : np.ndarray, shape (n_frames,)
        Their pulse times (seconds), NaN if none; at least one is known.

    Returns
    -------
    np.ndarray, shape (n_frames,)
        For each frame without a pulse, the time on the line through the pulse
        times of the last ``DIO_FIT_S`` of matched frames before its stretch
        of such frames and the first ``DIO_FIT_S`` after it; NaN for the
        others.
    """
    is_matched = ~np.isnan(pulse_time)
    times = np.full(len(hw), np.nan)
    for first, last in zip(*_true_runs(~is_matched), strict=True):
        # (the frames next to the stretch are matched)
        is_near = np.zeros(len(hw), dtype=bool)
        if first > 0:
            is_near |= (hw >= hw[first - 1] - DIO_FIT_S) & (hw <= hw[first - 1])
        if last < len(hw) - 1:
            is_near |= (hw >= hw[last + 1]) & (hw <= hw[last + 1] + DIO_FIT_S)
        near = is_near & is_matched
        stretch = slice(first, last + 1)
        times[stretch] = _pulse_line(hw[near], pulse_time[near], hw[stretch])
    return times


def _match_frames_to_dio_pulses(
    hw_timestamps: np.ndarray,
    frame_count: np.ndarray,
    arrival_time: np.ndarray,
    pulses: np.ndarray,
    *,
    camera_filepath: Path | str,
    recording_start: float,
    pulse_shifts: tuple[tuple[int, float], ...] = (),
    is_recorded: Callable[[float], bool] = lambda time: True,
) -> DioMatch:
    """Match a non-PTP camera's frames to their own camera DIO pulses.

    Each exposure sends one pulse on the camera DIO channel, recorded on the
    .rec clock. Frames are matched to pulses in three steps.

    1. **Counter runs.** The frames are split where the camera restarts
       acquisition: its frame counter restarts at 1 right after a gap in the
       pulse train (:func:`_frame_count_runs`). Run 0, before the
       acquisition timing pause, is not matched. If the frame counter never
       restarts, the camera started during the recording, after the pause
       (or it never paused): its only run is then matched like the runs
       after a pause. A run is split further into camera clock segments
       where its camera clock steps against the frame count.
    2. **Anchor.** Each run after the pause is anchored once: frame count
       ``c`` goes with pulse ``g + c - 1``, where ``g`` is the first pulse
       after the last gap of at least ``DIO_RESTART_GAP_S`` in the pulse
       train before the run's first frame with a known arrival time that
       agrees with the run's: within ``MAX_ARRIVAL_DEVIATION_S`` of the
       median arrival time minus camera clock of the run's first
       ``DIO_FIT_S`` (a stale arrival time, as at a restart on lab data, is
       not used; such a frame is matched like the others). For a
       camera whose counter never restarts, the start of the pulse train
       counts as such a gap if the .rec file recorded for at least
       ``DIO_RESTART_GAP_S`` before it. Only the frames up
       to the first missing pulse after ``g`` (a stall drops the pulses of
       the frames the camera exposes during it), and in the run's first
       ``DIO_FIT_S`` of camera clock, are anchored this way. Arrival times
       are not used to pair frames with pulses: the camera's latency
       (50-119 ms on most lab data, 22 ms on one behavior-only file) is often
       more than a frame period, and differs between cameras and recordings.
       A later camera clock segment is anchored the same way from the last
       matched frame before it: frame count ``c`` goes with that
       frame's pulse plus ``c`` minus its count. A run whose pulses cannot
       be counted from a gap (none before it, no frame whose arrival agrees,
       a pulse missing, the anchor
       frame's latency outside 0 to ``MAX_ANCHOR_LATENCY_S``, or the gap the
       run before it was anchored after) is anchored on the camera clock line
       of the last ``DIO_FIT_S`` of matched frames before it, carried across
       the restart (the camera clock does not step there) for at most
       ``MAX_LINE_CARRY_S``: the frames in ``MIN_FIT_SECONDS`` from the first
       one with a pulse within half a frame period of it get the nearest
       such pulse, which must be within a quarter of a frame period, and
       between those frames the pulse index must step as the frame count
       does over a regular stretch of the pulse train
       (:func:`_check_carried_anchor`). Run 0 is never matched, so a line
       is never carried from it: the last frames exposed before the timing
       pause can be missing from the camera file (two on each camera of the
       ginny sample), so its pulses cannot be counted back from the pause.
       A pulse missing or extra right after the gap would put the count,
       and every frame of the run, a whole number of frame periods off with
       no residual. If the camera clock line of the frames before the restart,
       carried across it for at most ``MAX_LINE_CARRY_S``, and the frames'
       arrival times both say so, the run is anchored on that line instead
       (:func:`_count_off_carried_line`). If there is no such line (as for the
       run after the timing pause, whose frames before it are not matched) and
       the .rec file has no packets where the pulse before the first would be,
       the run is counted from the gap, with ``lost_pulse_warning``.
    3. **Camera clock line.** Pulses are never counted after that. The
       later frames are matched ``DIO_BLOCK_S`` of camera clock at a time:
       the line through the pulse times of the last ``DIO_FIT_S`` of
       matched frames against their camera clock predicts each frame's
       pulse time, and the nearest pulse within half a frame period is its
       pulse (:func:`_match_clock_segment`). The line carries straight
       across any .rec gap; frames exposed while the .rec file has no
       packets (a stall) have no pulse.
       A free-running camera clock drifts
       against the .rec clock by parts per million, and its rate wanders
       (by about 2 ms against one line over 15 min on lab data), so a line
       through the last minute predicts the next 10 s to within
       microseconds, where one line through a long file could be off by
       more than a quarter of a frame period.

    The pulses must be the camera's own: as far apart as its frames, and, as
    the camera clock does not step at the acquisition timing pause, those
    before the pause a whole number of frame periods from the camera clock
    line of the frames after it (:func:`_offset_across_pause`). Another
    camera's lie on a line too, but its pause has another length.

    A pulse more than a quarter of a frame period off the line is an error,
    except in a stretch of the pulse train (between gaps) with no anchored
    frames and at most ``MAX_UNTRUSTED_STRETCH_FRAMES`` matched frames over
    at most ``MAX_UNTRUSTED_STRETCH_S`` of camera clock: such a stretch
    follows a .rec pause, where the pulse train can be irregular, so none of
    its frames are matched (``is_untrusted``).

    A frame with a pulse gets its pulse's time. Every other frame gets the
    line through the pulse times of the matched frames within ``DIO_FIT_S``
    of camera clock before and after its stretch of unmatched frames, in its
    camera clock segment; run 0 gets that of the first ``DIO_FIT_S`` of run
    1's matched frames,
    extrapolated on its camera clock, which does not step when the camera
    restarts acquisition.

    Parameters
    ----------
    hw_timestamps : np.ndarray, shape (n_frames,)
        Camera clock time (``HWTimestamp``, seconds) of each frame.
    frame_count : np.ndarray, shape (n_frames,)
        ``HWframeCount`` of each frame.
    arrival_time : np.ndarray, shape (n_frames,)
        Time (seconds, on the pulses' time base) of each frame's arrival at
        the recording computer, the time of the packet whose Trodes
        timestamp is its ``PosTimestamp``; NaN if not known (no such
        packet, or the ``PosTimestamp`` repeats a neighbouring frame's).
    pulses : np.ndarray, shape (n_pulses,)
        Rising edge times (seconds) of the camera DIO channel, increasing.
    camera_filepath : Path or str
        The .cameraHWSync file, named in errors.
    recording_start : float
        Time (seconds, on the pulses' time base) the .rec file started
        recording the camera's epoch.
    pulse_shifts : tuple[tuple[int, float], ...], optional
        Steps of the pulses' time base, linear in the Trodes counter,
        against SysClock and the camera clock (issue #279), in order: the
        index of the first pulse after each, and its size (seconds). The
        frames are matched on pulse times with the steps taken out, so the
        camera clock line carries across them; the frames keep their pulses'
        own times, on the ephys time base, which steps with them.
    is_recorded : Callable[[float], bool], optional
        Whether the .rec file has packets at a time (seconds, on the pulses'
        time base), so that a pulse then is recorded. By default, always.

    Returns
    -------
    DioMatch
        The frames' pulses and times.

    Raises
    ------
    OtherCameraPulsesError
        If the pulses are another camera's (as above).
    ValueError
        If a run cannot be anchored by counting pulses from a gap (as
        above), nor on a carried camera clock line (no matched frame before
        it, no pulse near the line within ``MAX_LINE_CARRY_S``, or a check
        fails); the camera clock steps
        before the timing pause, or within a run with a pulse missing between
        the step and the last matched frame before it; a matched pulse is
        more than a quarter of a frame period from the time predicted for its
        frame (the camera clock and the pulses disagree; a
        :class:`PulseOffLineError`), other than in a short stretch as above (a
        longer one raises); after a gap in the pulse train, the median
        arrival time minus pulse time of a stretch of at least
        ``MIN_TRUSTED_STRETCH_FRAMES`` of a run's frames differs from that of
        its anchored frames by more than half a frame period (the line
        carried across the gap onto the wrong pulses, e.g. the .rec time base
        stepped there by whole frame periods); or the frame times do not
        increase.
    """
    name = Path(camera_filepath).name
    hw = np.asarray(hw_timestamps, dtype=np.float64)
    arrival_time = np.asarray(arrival_time, dtype=np.float64)
    pulses = np.asarray(pulses, dtype=np.float64)
    # the pulse times on a time base that does not step against the camera
    # clock, to match the frames on
    clock_pulses = pulses.copy()
    for first_pulse, size in pulse_shifts:
        clock_pulses[first_pulse:] -= size
    # where each step is on that time base: halfway between its pulses
    clock_step_time = [
        (clock_pulses[first_pulse - 1] + clock_pulses[first_pulse]) / 2
        for first_pulse, _ in pulse_shifts
    ]
    n_frames = len(hw)
    run, count, frame_period, is_clock_step = _frame_count_runs(frame_count, hw, name)
    run_start = np.flatnonzero(np.diff(run, prepend=-1))
    run_stop = np.append(run_start[1:], n_frames)
    # the first run after the acquisition timing pause: run 0, if the frame
    # counter never restarts (the camera started after the pause)
    first_run = min(1, len(run_start) - 1)
    if first_run and is_clock_step[: run_start[1]].any():
        frame = int(np.flatnonzero(is_clock_step[: run_start[1]])[0])
        raise ValueError(
            f"{name}: before the acquisition timing pause, from frame {frame - 1} "
            f"to {frame} the camera clock advances "
            f"{hw[frame] - hw[frame - 1]:.4f} s but the frame count "
            f"{count[frame] - count[frame - 1]} frame(s) of "
            f"{frame_period * 1e3:.1f} ms: the camera clock steps, so the frames "
            "before the pause cannot be timed on the camera clock line of those "
            f"after it. {UNEXPECTED_DIO_TIMING}"
        )
    pulse_step = np.diff(clock_pulses)
    pulse_period = float(np.median(pulse_step))
    if abs(pulse_period / frame_period - 1) > MAX_PULSE_PERIOD_DEVIATION:
        raise OtherCameraPulsesError(
            name,
            f"they are {pulse_period * 1e3:.1f} ms apart, but its frames "
            f"{frame_period * 1e3:.1f} ms",
        )
    # a pulse is missing after this one (a .rec gap or camera restart)
    is_gap_after = np.append(pulse_step > 1.5 * frame_period, True)
    # a pulse is missing, or there is an extra edge, after this one
    is_irregular_after = np.append(
        np.abs(pulse_step - frame_period) > frame_period / 4, True
    )
    train_start = np.flatnonzero(pulse_step > DIO_RESTART_GAP_S) + 1
    if not first_run and pulses[0] - recording_start >= DIO_RESTART_GAP_S:
        train_start = np.insert(train_start, 0, 0)

    # 2. anchor each run after the timing pause by counting pulses from the
    # gap where it started, if that checks out
    anchor = {}  # run: the first pulse after its gap
    anchor_frame = {}  # run: the frame it was anchored on
    cannot_count = {}  # run: why its pulses cannot be counted from a gap
    for r in range(first_run, len(run_start)):
        start, stop = run_start[r], run_stop[r]
        if count[start] < 1:
            raise ValueError(
                f"{name}: frames {start} to {stop - 1} cannot be anchored to the "
                f"camera DIO pulses: their frame count starts at {count[start]}, "
                f"not at 1 or more. {UNEXPECTED_DIO_TIMING}"
            )
        known = start + np.flatnonzero(~np.isnan(arrival_time[start:stop]))
        if not len(known):
            cannot_count[r] = "none of them has a known arrival time on the .rec clock"
            continue
        # anchor on the first frame whose arrival agrees with the run's: a
        # stale arrival time is not used to find the gap the run started at
        is_early = hw[known] <= hw[known[0]] + DIO_FIT_S
        arrival_minus_clock = arrival_time[known] - hw[known]
        is_agreeing = (
            np.abs(arrival_minus_clock - np.median(arrival_minus_clock[is_early]))
            <= MAX_ARRIVAL_DEVIATION_S
        )
        if not is_agreeing.any():
            cannot_count[r] = (
                "none of them arrives within "
                f"{MAX_ARRIVAL_DEVIATION_S} s of the median arrival time minus "
                f"camera clock of their first {DIO_FIT_S:.0f} s"
            )
            continue
        first = int(known[np.argmax(is_agreeing)])
        before = train_start[pulses[train_start] <= arrival_time[first]]
        if not len(before):
            cannot_count[r] = (
                f"the pulses have no gap of at least {DIO_RESTART_GAP_S} s "
                f"before frame {first} arrived"
            )
            if r:
                cannot_count[r] = (
                    f"the camera restarts acquisition at frame {start} (its "
                    f"frame counter restarts), but {cannot_count[r]}"
                )
            continue
        train = int(before[-1])
        # frame `first` goes with the pulse count[first] - 1 after the gap
        pulse = train + int(count[first]) - 1
        if pulse >= len(pulses) or is_irregular_after[train:pulse].any():
            cannot_count[r] = (
                "a pulse is missing or extra (or the pulses end) between the gap in the "
                f"pulse train at {pulses[train]:.3f} s and frame {first} (frame "
                f"count {count[first]}), so its pulse cannot be counted from the "
                "gap"
            )
            continue
        lag = arrival_time[first] - pulses[pulse]
        if not 0 <= lag <= MAX_ANCHOR_LATENCY_S:
            cannot_count[r] = (
                f"frame {first} (frame count {count[first]}) arrived {lag:+.3f} s "
                f"after the pulse it would go with, {count[first] - 1} pulses "
                "after the last gap in the pulse train before it (at "
                f"{pulses[train]:.3f} s), not within 0 to {MAX_ANCHOR_LATENCY_S} "
                "s: the pulse train has no gap where the camera restarted"
            )
            continue
        if anchor and train <= max(anchor.values()):
            cannot_count[r] = (
                "they would be anchored after the same gap in the pulse train as "
                "the run before them"
            )
            continue
        anchor[r] = train
        anchor_frame[r] = first

    pulse_ind = np.full(n_frames, -1)
    residual = np.full(n_frames, np.nan)
    is_anchored = np.zeros(n_frames, dtype=bool)

    # 3. match each camera clock segment (a run, split where the camera
    # clock steps) on its camera clock line, within its run's pulses
    is_segment_start = (np.diff(run, prepend=-1) != 0) | is_clock_step
    carried_from = {}  # run: the frames whose line it was anchored on
    notes = []
    maybe_late = {}  # run: how many frames late its times may be
    for r in range(first_run, len(run_start)):
        start, stop = run_start[r], run_stop[r]
        later = [train for q, train in anchor.items() if q > r]
        pulse_stop = min(later) if later else len(pulses)
        # the matched frames before the run, whose camera clock line can be
        # carried across the restart: the last DIO_FIT_S of them
        good = np.flatnonzero(
            (pulse_ind[:start] >= 0) & (np.abs(residual[:start]) <= frame_period / 4)
        )
        fit = good[hw[good] >= hw[good[-1]] - DIO_FIT_S] if len(good) else good
        # whether that line may be late itself (and by how many pulses)
        n_line_late = maybe_late.get(r - 1, 0)
        if r in anchor:
            n_lost = _n_pulses_lost_before(pulses[anchor[r]], frame_period, is_recorded)
            is_carried = len(fit) > 0 and hw[start] - hw[fit[-1]] <= MAX_LINE_CARRY_S
            n_off = 0
            # (a run whose first pulse was recorded is not put on a line that
            # may be late)
            if is_carried and (n_lost or not n_line_late):
                n_off = _count_off_carried_line(
                    (hw[fit], clock_pulses[pulse_ind[fit]]),
                    float(np.nanmedian(arrival_time[good] - pulses[pulse_ind[good]])),
                    (hw[start:stop], arrival_time[start:stop]),
                    hw[anchor_frame[r]],
                    clock_pulses[anchor[r] + count[anchor_frame[r]] - 1],
                    frame_period,
                )
            if n_off:
                gap_time = pulses[anchor.pop(r)]
                cannot_count[r] = (
                    f"their pulses counted from the gap at {gap_time:.3f} s are "
                    f"{abs(n_off)} frame period(s) {'late' if n_off > 0 else 'early'} "
                    "against the camera clock and the arrival times (a pulse "
                    "is missing or extra at the restart)"
                )
            elif n_lost and (n_line_late or not is_carried):
                maybe_late[r] = n_lost
        if r not in anchor and n_line_late:
            maybe_late[r] = n_line_late
        segment_start = start + np.flatnonzero(is_segment_start[start:stop])
        segment_stop = np.append(segment_start[1:], stop)
        cannot = (
            f"{name}: frames {start} to {stop - 1} cannot be anchored to the "
            "camera DIO pulses"
        )
        for first, last in zip(segment_start, segment_stop, strict=True):
            if first > start:
                # after a camera clock step, count on from the last matched
                # frame: the frame count still says which pulse is whose
                base = start + int(np.flatnonzero(pulse_ind[start:first] >= 0)[-1])
                kwargs = {"base": (int(pulse_ind[base]), int(count[base]))}
            elif r in anchor:
                pulse_range = slice(anchor[r], pulse_stop)
                kwargs = {"base": (anchor[r], 1)}
            else:
                # carry the camera clock line of the frames before the run
                # across the restart
                if not len(fit):
                    why = (
                        " (the frames before the acquisition timing pause are "
                        "not matched: the last frames exposed before it can be "
                        "missing from the camera file, so their pulses cannot "
                        "be counted back from it)"
                        if r == 1
                        else ""
                    )
                    raise ValueError(
                        f"{cannot}: {cannot_count[r]}, and no frame before them "
                        "is matched to a pulse to carry the camera clock line "
                        f"from{why}. {UNEXPECTED_DIO_TIMING}"
                    )
                carried_from[r] = fit
                pulse_range = slice(int(pulse_ind[fit[-1]]) + 1, pulse_stop)
                kwargs = {"carried": (hw[fit], clock_pulses[pulse_ind[fit]])}
            ind, res, anchored = _match_clock_segment(
                hw[first:last],
                count[first:last],
                clock_pulses,
                is_irregular_after,
                pulse_range=pulse_range,
                frame_period=frame_period,
                **kwargs,
            )
            if not anchored.any() and first > start:
                step = (
                    hw[first]
                    - hw[first - 1]
                    - (count[first] - count[first - 1]) * frame_period
                )
                raise ValueError(
                    f"{name}: the camera clock steps from frame {first - 1} to "
                    f"{first} ({step:+.3f} s against the frame count), and a "
                    f"camera DIO pulse is missing between frame {base}, the last "
                    "frame matched to a pulse before it, and the step (a .rec "
                    "pause), so the frames after it can be matched to pulses "
                    "neither by counting pulses nor on the camera clock line. "
                    f"{UNEXPECTED_DIO_TIMING}"
                )
            if "carried" in kwargs:
                fit = carried_from[r]
                line = (
                    f"{cannot}: {cannot_count[r]}, nor on the camera clock line of "
                    f"frames {fit[0]} to {fit[-1]}"
                )
                if not anchored.any():
                    raise ValueError(
                        f"{line}: no pulse is within half the "
                        f"{frame_period * 1e3:.1f} ms frame period of it in the "
                        f"{MAX_LINE_CARRY_S:.0f} s of camera clock after frame "
                        f"{fit[-1]}. {UNEXPECTED_DIO_TIMING}"
                    )
                _check_carried_anchor(
                    ind[anchored],
                    res[anchored],
                    count[first:last][anchored],
                    pulse_step,
                    is_gap_after,
                    frame_period=frame_period,
                    frames=first + np.flatnonzero(anchored),
                    cannot=line,
                )
                notes.append(
                    f"{name}: frames {start} to {stop - 1} are anchored to the "
                    f"camera DIO pulses on the camera clock line of frames "
                    f"{fit[0]} to {fit[-1]}, carried "
                    f"{hw[first + int(np.argmax(anchored))] - hw[fit[-1]]:.1f} s "
                    f"across the camera's restart, because {cannot_count[r]}"
                )
            pulse_ind[first:last] = ind
            residual[first:last] = res
            is_anchored[first:last] = anchored

    pause_offset = np.nan
    if first_run:
        # the frames counted from the gap, before any step of the camera clock
        after_pause = run_start[1]
        segment_stop = np.append(np.flatnonzero(is_segment_start), n_frames)
        stop = segment_stop[segment_stop > after_pause][0]
        after = after_pause + np.flatnonzero(is_anchored[after_pause:stop])
        pause_offset = _offset_across_pause(
            hw[:after_pause],
            clock_pulses[: anchor[1]],
            hw[after],
            clock_pulses[pulse_ind[after]],
            frame_period,
        )
        pause_s = hw[after_pause] - hw[after_pause - 1]
        if abs(pause_offset) > MAX_PAUSE_OFFSET_S + MAX_CLOCK_DRIFT * pause_s:
            raise OtherCameraPulsesError(
                name,
                "across the acquisition timing pause, they are "
                f"{pause_offset * 1e3:+.1f} ms from the times its camera clock gives "
                "(at most 0.5 ms for a camera's own pulses on lab data)",
            )

    # A pulse more than a quarter of a frame period off the line: the camera
    # clock and the pulses disagree. In a short stretch of the pulse train
    # (between gaps, so beside a .rec pause, and ending at the next pause or
    # the end of the run or camera clock segment) away from the anchored
    # frames, the pulse train can be irregular where the .rec file resumes
    # (an extra edge 22 ms after the first pulse on lab data), so none of the
    # stretch's frames are trusted: they are left unmatched, if the stretch
    # has at most MAX_UNTRUSTED_STRETCH_FRAMES frames over at most
    # MAX_UNTRUSTED_STRETCH_S. A longer stretch, or anywhere else, raises.
    segment = np.cumsum(is_segment_start) - 1
    stretch = _segment_of(is_gap_after[:-1])
    is_matched = pulse_ind >= 0
    frame_stretch = stretch[np.maximum(pulse_ind, 0)]
    is_off = is_matched & (np.abs(residual) > frame_period / 4)
    groups = (
        pd.DataFrame(
            {
                "segment": segment,
                "stretch": frame_stretch,
                "is_anchored": is_anchored,
                "is_off": is_off,
                "hw": hw,
            }
        )[is_matched]
        .groupby(["segment", "stretch"])
        .agg(
            n=("is_off", "size"),
            is_anchored=("is_anchored", "any"),
            is_off=("is_off", "any"),
            hw_first=("hw", "min"),
            hw_last=("hw", "max"),
        )
    )
    span_s = groups.hw_last - groups.hw_first + frame_period
    untrusted = groups.index[
        groups.is_off
        & ~groups.is_anchored
        & (groups.n <= MAX_UNTRUSTED_STRETCH_FRAMES)
        & (span_s <= MAX_UNTRUSTED_STRETCH_S)
    ]
    is_untrusted = is_matched & pd.MultiIndex.from_arrays(
        [segment, frame_stretch]
    ).isin(untrusted)
    is_on_line = is_matched & ~is_off
    is_off &= ~is_untrusted
    if is_off.any():
        frame = int(np.flatnonzero(is_off)[0])
        before = np.flatnonzero(is_on_line[:frame])
        frames = pulse_times = counted = None
        if len(before):
            frames = (int(before[-1]), frame)
            pulse_times = tuple(float(pulses[pulse_ind[i]]) for i in frames)
            # the camera clock's advance from the last frame on the line to
            # each later frame, until the camera restarts or its clock steps
            base = frames[0]
            is_same = (run[base + 1 :] == run[base]) & ~is_clock_step[base + 1 :]
            n_same = len(is_same) if is_same.all() else int(np.argmin(is_same))
            if n_same:
                counted = (
                    int(pulse_ind[base]),
                    int(pulse_ind[frame]),
                    hw[base + 1 : base + 1 + n_same] - hw[base],
                )
        raise PulseOffLineError(
            f"{name}: frame {frame}'s camera DIO pulse is "
            f"{residual[frame] * 1e3:+.1f} ms from the time its camera clock "
            f"predicts, more than a quarter of the {frame_period * 1e3:.1f} ms "
            f"frame period ({int(is_off.sum())} frame(s))",
            frames,
            pulse_times,
            frame_period,
            counted,
        )
    pulse_ind[is_untrusted] = -1
    residual[is_untrusted] = np.nan

    # The line can carry across a gap in the pulse train onto the wrong
    # pulses only by whole frame periods (else the residuals are off), which
    # shifts the frames' arrival time minus pulse time by as much. The median
    # of a short stretch is too noisy to tell (+-3 ms over 11-14 frames on
    # lab data, against half a period of 7.6 ms at 65.6 Hz, the fastest
    # non-PTP camera), so only stretches of at least
    # MIN_TRUSTED_STRETCH_FRAMES frames are compared, with the anchor's
    # stretch, or for a run anchored on a carried line, with the frames the
    # line was carried from.
    is_matched = pulse_ind >= 0
    latency_s = np.where(is_matched, arrival_time - pulses[pulse_ind], np.nan)
    for r in range(first_run, len(run_start)):
        start, stop = run_start[r], run_stop[r]
        frames = pd.DataFrame(
            {
                "stretch": stretch[pulse_ind[start:stop]],
                "frame": np.arange(start, stop),
                "latency": latency_s[start:stop],
            }
        )[is_matched[start:stop] & ~np.isnan(latency_s[start:stop])]
        medians = frames.groupby("stretch").agg(
            n=("latency", "size"),
            latency=("latency", "median"),
            first=("frame", "min"),
        )
        if r in anchor:
            reference = medians.latency.loc[stretch[anchor[r]]]
        else:
            reference = np.nanmedian(latency_s[carried_from[r]])
        shift = medians.latency - reference
        is_shifted = (medians.n >= MIN_TRUSTED_STRETCH_FRAMES) & (
            shift.abs() > frame_period / 2
        )
        if is_shifted.any():
            first = medians[is_shifted].iloc[0]
            raise ValueError(
                f"{name}: from frame {int(first['first'])}, after a gap in the "
                "camera DIO pulse train, the frames arrive "
                f"{shift[is_shifted].iloc[0] * 1e3:+.1f} ms later after their "
                "matched pulses than at the start of their acquisition run, "
                f"more than half the {frame_period * 1e3:.1f} ms frame period: "
                "the camera clock line was carried across the gap onto the "
                "wrong pulses, e.g. because the .rec time base stepped there "
                "(its SysClock and Trodes counter disagree, issue #260). "
                f"{UNEXPECTED_DIO_TIMING}"
            )

    # times: the pulse, or the line through the matched frames around, per
    # camera clock segment; run 0 before the pause continues run 1's first
    # segment, and a run anchored on a carried line the segment it was
    # carried from
    continuing = list(carried_from) + ([1] if first_run else [])
    is_group_start = is_segment_start.copy()
    is_group_start[run_start[continuing]] = False
    group_start = np.flatnonzero(is_group_start)
    line_time = np.full(n_frames, np.nan)
    for group in map(slice, group_start, np.append(group_start[1:], n_frames)):
        line_time[group] = _times_between_matched(
            hw[group],
            np.where(is_matched[group], clock_pulses[pulse_ind[group]], np.nan),
        )
    # back on the pulses' time base, past the steps before each frame
    for (_, size), clock_time in zip(pulse_shifts, clock_step_time):
        line_time[line_time >= clock_time] += size
    frame_timestamps = np.where(is_matched, pulses[pulse_ind], line_time)

    is_backwards = np.diff(frame_timestamps) <= 0
    if is_backwards.any():
        frame = int(np.flatnonzero(is_backwards)[0])
        raise ValueError(
            f"{name}: matching the frames to the camera DIO pulses makes the "
            f"frame times go backwards at {int(is_backwards.sum())} frame(s), "
            f"first from frame {frame} to {frame + 1} "
            f"({frame_timestamps[frame]:.3f} s then "
            f"{frame_timestamps[frame + 1]:.3f} s). {UNEXPECTED_DIO_TIMING}"
        )
    lost_pulse_warning = ""
    if maybe_late:
        where = "; ".join(
            f"frames {run_start[r]} to {run_stop[r] - 1}, {n_lost} pulse(s) or "
            f"{n_lost * frame_period * 1e3:.0f} ms at most"
            for r, n_lost in maybe_late.items()
        )
        lost_pulse_warning = (
            "The .rec file had no packets just before the first camera DIO pulse "
            "after the camera (re)started, so earlier pulses may be missing, and "
            "the times of its frames may be late by a whole number of frames "
            f"({where})."
        )
    return DioMatch(
        frame_timestamps=frame_timestamps,
        pulse_ind=pulse_ind,
        run=run,
        residual=residual,
        frame_period=frame_period,
        latency=float(np.nanmedian(latency_s)),
        is_untrusted=is_untrusted,
        notes=tuple(notes),
        pause_offset=pause_offset,
        lost_pulse_warning=lost_pulse_warning,
    )


# Packets in the running median of the .rec time base minus SysClock that
# places a time base step (`_time_base_step`): odd, so it is centred, and
# wide enough to ignore a .rec pause that shows in SysClock one packet before
# the counter.
TIME_BASE_STEP_WINDOW = 33


def _time_base_step(
    rec_clock: RecClock, pulse_times: tuple[float, float], frame_period: float
) -> TimeBaseStep | None:
    """How the .rec time base steps against SysClock between two pulses.

    The pulses are timed on the .rec time base, the converter's timestamps,
    which are linear in the Trodes counter. Where the counter steps but
    SysClock does not (issue #260, by less than the 1 s it checks), the
    pulses after the step shift against the camera clock, which runs on.
    SysClock minus the time base is taken as its median over one frame
    period before the first pulse and one after the second, because SysClock
    has a few ms of block jitter. The step is placed where the running
    median of the time base minus SysClock over ``TIME_BASE_STEP_WINDOW``
    packets changes most between the pulses: a .rec pause can show as
    SysClock jumping one packet before the counter jumps as much (both
    0.03-0.39 s on SC127 20250922 07_s4), which nets to nothing, and the
    median ignores that one packet.

    Parameters
    ----------
    rec_clock : RecClock
        The session's .rec packets.
    pulse_times : tuple[float, float]
        Two pulse times (seconds, on the .rec time base), increasing.
    frame_period : float
        The camera's frame period (seconds).

    Returns
    -------
    TimeBaseStep or None
        The step, its size against SysClock; None if the recording has no
        SysClock, or the two clocks advance by the same to within a quarter
        of a frame period.
    """
    if not rec_clock.has_sys_clock:
        return None
    lo, first, last, hi = np.searchsorted(
        rec_clock._timestamps,
        [
            pulse_times[0] - frame_period,
            pulse_times[0],
            pulse_times[1],
            pulse_times[1] + frame_period,
        ],
    )
    packets = np.arange(lo, hi)
    time_base = rec_clock.nwb_time(packets)
    sys_clock_minus_time_base = rec_clock.host_time(packets) - time_base
    counter_s = pulse_times[1] - pulse_times[0]
    sys_clock_s = (
        counter_s
        + np.median(sys_clock_minus_time_base[last - lo :])
        - np.median(sys_clock_minus_time_base[: first - lo + 1])
    )
    step_s = counter_s - sys_clock_s
    if abs(step_s) <= frame_period / 4:
        return None
    running = (
        pd.Series(-sys_clock_minus_time_base)
        .rolling(TIME_BASE_STEP_WINDOW, center=True, min_periods=1)
        .median()
        .to_numpy()
    )
    change = np.sign(step_s) * np.diff(running[first - lo : last - lo + 1])
    packet = first + int(np.argmax(change)) + 1
    filename, packet_in_file = rec_clock.file_packet(packet)
    return TimeBaseStep(
        size=float(step_s),
        counter_s=float(counter_s),
        sys_clock_s=float(sys_clock_s),
        filename=filename,
        packet=packet_in_file,
        time=float(rec_clock.nwb_time(np.array([packet]))[0]),
    )


def _dio_arrival_times(
    pos_timestamps: np.ndarray,
    rec_dci_timestamps: np.ndarray,
    sample_count: np.ndarray,
    epoch_interval: list[float],
) -> np.ndarray:
    """Arrival time of each frame at the recording computer, on the NWB time base.

    Parameters
    ----------
    pos_timestamps : np.ndarray, shape (n_frames,)
        Trodes timestamp (``PosTimestamp``) of each frame.
    rec_dci_timestamps : np.ndarray, shape (n_samples,)
        NWB time (seconds) of each .rec packet of the session.
    sample_count : np.ndarray, shape (n_samples,)
        Trodes timestamp of each .rec packet of the session.
    epoch_interval : list[float]
        ``[start, stop]`` (seconds) of the camera's epoch.

    Returns
    -------
    np.ndarray, shape (n_frames,)
        NWB time of the epoch's packet whose Trodes timestamp is the frame's
        ``PosTimestamp``; NaN if there is none, or if the frame's
        ``PosTimestamp`` repeats the previous or next frame's (the counter
        was frozen, so it may be stale).

    Raises
    ------
    CounterRestartError
        If the epoch's Trodes counter decreases other than by one wrap (an
        epoch split across .rec files whose counter starts over): a
        ``PosTimestamp`` could then be either file's.
    ValueError
        If `rec_dci_timestamps` go backwards somewhere, so the epoch's packets
        cannot be found by time.
    """
    pos_timestamps = np.asarray(pos_timestamps)
    try:
        start, stop = np.digitize(epoch_interval, rec_dci_timestamps)
    except ValueError as err:
        # np.digitize: "bins must be monotonically increasing or decreasing"
        raise ValueError(
            "the session's .rec timestamps go backwards somewhere (issue #172), "
            "so the epoch's .rec packets cannot be found by time"
        ) from err
    epoch_samples = np.asarray(sample_count[start:stop])
    _find_counter_wrap(epoch_samples)
    ind = np.clip(
        wrapped_digitize(pos_timestamps, epoch_samples), 0, len(epoch_samples) - 1
    )
    is_known = (epoch_samples[ind] == pos_timestamps) & ~_repeats_neighbour(
        pos_timestamps
    )
    return np.where(is_known, np.asarray(rec_dci_timestamps)[start + ind], np.nan)


def _match_camera_file_to_dio_pulses(
    camera_filepath: Path | str,
    camera_data: np.ndarray | None,
    *,
    pulses: np.ndarray,
    rec_dci_timestamps: np.ndarray,
    sample_count: np.ndarray,
    epoch_interval: list[float],
    rec_clock: RecClock | None = None,
) -> tuple[np.ndarray, DioMatch, tuple[TimeBaseStep, ...]]:
    """Match a non-PTP camera file's frames to camera DIO pulses.

    A pulse off the camera clock line can be shifted by a sub-second step of
    the .rec time base (issue #279): the Trodes counter, which the pulse
    times are linear in, jumps while SysClock and the camera clock run on
    (SC127 20250922 07_s4: +28.1 ms; 20250923 04_r2: +21.9 ms). If the
    recording has SysClock, and the time base advances more than SysClock
    from the last frame on the line's pulse to the off pulse
    (:func:`_time_base_step`), the off pulse's frame is the later frame whose
    camera clock advance from the frame on the line matches SysClock's (to
    within a quarter of a frame period; pulses missing in between, as on the
    two SC127 files, do not matter). SysClock is independent of the counter,
    so this count does not depend on the pulses or the arrival times, which
    later check it. The step is the time between the two pulses minus that
    camera clock advance; it starts at the packet where the time base steps
    against SysClock (:class:`TimeBaseStep`), so the pulses from then on are
    after it. The frames are
    matched again with it taken out of the pulse times after it (see
    :func:`_match_frames_to_dio_pulses`); each frame keeps its own pulse
    time, on the ephys time base, which steps with the pulses. This repeats
    for each later step.

    Parameters
    ----------
    camera_filepath : Path or str
        The .cameraHWSync file.
    camera_data : np.ndarray or None
        The file's data, if already read with :func:`read_trodes_datafile`.
    pulses : np.ndarray, shape (n_pulses,)
        Rising edge times (seconds) of a camera DIO channel in the epoch.
    rec_dci_timestamps : np.ndarray, shape (n_samples,)
        NWB time (seconds) of each .rec packet of the session.
    sample_count : np.ndarray, shape (n_samples,)
        Trodes timestamp of each .rec packet of the session.
    epoch_interval : list[float]
        ``[start, stop]`` (seconds) of the camera's epoch.
    rec_clock : RecClock, optional
        The session's .rec packets, to match across time base steps. Without
        it, or without SysClock, a pulse off the camera clock line raises.

    Returns
    -------
    hw_timestamps : np.ndarray, shape (n_frames,)
        Camera clock time (seconds) of each frame.
    match : DioMatch
        The frames' pulses and times (:func:`_match_frames_to_dio_pulses`).
    steps : tuple[TimeBaseStep, ...]
        The time base steps the frames were matched across, with their size
        against the camera clock.

    Raises
    ------
    ValueError
        If the frames cannot be matched to the pulses (see
        :func:`_match_frames_to_dio_pulses`; for a pulse off the camera clock
        line that cannot be matched across a time base step, saying whether
        the .rec time base steps against SysClock there), or the epoch's
        Trodes counter starts over (an epoch split across .rec files whose
        counter restarts), so the frames' arrival times are unknown.
    """
    name = Path(camera_filepath).name
    if camera_data is None:
        camera_data = read_trodes_datafile(camera_filepath)["data"]
    hw_timestamps = _hw_timestamps_s(camera_data)
    pos_timestamps = np.asarray(camera_data["PosTimestamp"]).reshape(-1)
    try:
        arrival_time = _dio_arrival_times(
            pos_timestamps, rec_dci_timestamps, sample_count, epoch_interval
        )
    except CounterRestartError as err:
        raise ValueError(
            f"{name}: {err} (an epoch split across .rec files whose counter "
            "starts over), so the frames cannot be matched to .rec packets for "
            "the arrival times that anchor them to the camera DIO pulses. "
            f"{UNEXPECTED_DIO_TIMING}"
        ) from err
    except ValueError as err:
        raise ValueError(
            f"{name}: {err}, so the frames cannot be matched to .rec packets for "
            "the arrival times that anchor them to the camera DIO pulses."
        ) from err

    def is_recorded(time: float) -> bool:
        after = int(np.searchsorted(rec_dci_timestamps, time))
        return (
            0 < after < len(rec_dci_timestamps)
            and rec_dci_timestamps[after] - rec_dci_timestamps[after - 1]
            <= MAX_PACKET_INTERVAL_S
        )

    steps = []
    shifts = []  # (first pulse after each step, its size)
    while True:
        try:
            match = _match_frames_to_dio_pulses(
                hw_timestamps,
                _frame_count(camera_data),
                arrival_time,
                pulses,
                camera_filepath=camera_filepath,
                recording_start=epoch_interval[0],
                pulse_shifts=tuple(shifts),
                is_recorded=is_recorded,
            )
            return hw_timestamps, match, tuple(steps)
        except PulseOffLineError as err:
            step = None
            if rec_clock is not None and err.counted is not None:
                base_pulse, off_pulse, camera_advance = err.counted
                step = _time_base_step(
                    rec_clock,
                    (pulses[base_pulse], pulses[off_pulse]),
                    err.frame_period,
                )
            if step is not None:
                # the off pulse's frame: the one whose camera clock advance
                # from the frame on the line matches SysClock's advance
                camera_s = camera_advance[
                    np.argmin(np.abs(camera_advance - step.sys_clock_s))
                ]
                # after the step: pulses from its packet on, and at least the
                # off pulse (the median places the step to within a few
                # packets); a pulse on the wrong side is off the line again
                first_pulse = int(
                    np.clip(
                        np.searchsorted(pulses, step.time), base_pulse + 1, off_pulse
                    )
                )
            if (
                step is None
                or abs(step.sys_clock_s - camera_s) > err.frame_period / 4
                or (shifts and base_pulse < shifts[-1][0])
            ):
                error = _pulse_off_line_error(err, rec_clock)
                if error is err:
                    raise
                raise error from err
            steps.append(
                step._replace(size=pulses[off_pulse] - pulses[base_pulse] - camera_s)
            )
            shifts.append((first_pulse, steps[-1].size))


def _pulse_off_line_error(
    err: PulseOffLineError, rec_clock: RecClock | None
) -> ValueError:
    """The error for a pulse off the camera clock line that is not matched.

    Parameters
    ----------
    err : PulseOffLineError
        The pulse off the line.
    rec_clock : RecClock or None
        The session's .rec packets, if known.

    Returns
    -------
    ValueError
        ``err`` itself, or, if the .rec time base steps against SysClock
        between the pulse and the last one on the line, an error saying so.
    """
    if rec_clock is None or err.pulse_times is None:
        return err
    step = _time_base_step(rec_clock, err.pulse_times, err.frame_period)
    if step is None:
        return err
    before, frame = err.frames
    return ValueError(
        f"{err.where}. From frame {before}'s pulse, the last on the line before "
        f"it, to frame {frame}'s, {step.description}: the Trodes counter steps "
        "against SysClock (issue #260) while the camera clock runs on, so the "
        "pulses after the step are shifted against the frames, and they cannot "
        "be counted across it: no frame's camera clock advance from frame "
        f"{before} matches SysClock's to within a quarter of a frame period "
        "(the camera restarts or its clock steps between them, or SysClock is "
        "off there)."
    )


def _get_camera_dio_timing(
    camera_filepath: Path | str,
    *,
    pulses: np.ndarray,
    rec_dci_timestamps: np.ndarray,
    sample_count: np.ndarray,
    epoch_interval: list[float],
    camera_data: np.ndarray | None = None,
    rec_clock: RecClock | None = None,
) -> CameraTiming:
    """Time a non-PTP camera file's frames by its camera DIO pulses.

    See :func:`_match_frames_to_dio_pulses`. Frames after the acquisition
    timing pause without a pulse (exposed while the .rec file had no
    packets, as in a stall, or outside the recording) are listed in the
    fallback rows, with reason ``"no_dio_pulse"`` and method
    ``"dio_pulse_line"``; those of a short stretch beside a .rec pause whose
    pulses disagree with the camera clock line, with reason
    ``"dio_pulse_off_line"``. A camera file with any is logged as one
    warning. Frames before the pause, which position drops, are timed on the
    line of the frames after it, as before, and not listed. A camera file
    whose frame counter never restarts started after the pause: all its
    frames are after it.

    Parameters
    ----------
    camera_filepath : Path or str
        The .cameraHWSync file.
    pulses : np.ndarray, shape (n_pulses,)
        Rising edge times (seconds) of the epoch's camera DIO channel.
    rec_dci_timestamps : np.ndarray, shape (n_samples,)
        NWB time (seconds) of each .rec packet of the session.
    sample_count : np.ndarray, shape (n_samples,)
        Trodes timestamp of each .rec packet of the session.
    epoch_interval : list[float]
        ``[start, stop]`` (seconds) of the camera's epoch.
    camera_data : np.ndarray, optional
        The file's data, if already read with :func:`read_trodes_datafile`.
    rec_clock : RecClock, optional
        The session's .rec packets. If given, frames are matched across
        sub-second steps of the .rec time base against SysClock, logged as a
        warning (see :func:`_match_camera_file_to_dio_pulses`), and an error
        for a pulse off the camera clock line says whether the time base
        steps against SysClock there.

    Returns
    -------
    CameraTiming
        Per-frame times, with action ``"camera_dio"``, and the first frame
        after the acquisition timing pause (where the frame counter restarts;
        0 if it never restarts).

    Raises
    ------
    ValueError
        If the frames cannot be matched to the pulses (see
        :func:`_match_frames_to_dio_pulses`; for a pulse off the camera clock
        line, saying whether the .rec time base steps against SysClock there),
        or the epoch's Trodes counter starts over (an epoch split across .rec
        files whose counter restarts), so the frames' arrival times are
        unknown.
    """
    logger = logging.getLogger("convert")
    name = Path(camera_filepath).name
    hw_timestamps, match, steps = _match_camera_file_to_dio_pulses(
        camera_filepath,
        camera_data,
        pulses=pulses,
        rec_dci_timestamps=rec_dci_timestamps,
        sample_count=sample_count,
        epoch_interval=epoch_interval,
        rec_clock=rec_clock,
    )
    # without a counter restart, the camera started after the timing pause
    has_pause = match.run[-1] > 0
    first_frame_after_pause = int(np.argmax(match.run > 0))
    is_fallback = (match.pulse_ind < 0) & (
        np.arange(len(hw_timestamps)) >= first_frame_after_pause
    )
    frame_interval = np.full(len(hw_timestamps), np.median(np.diff(hw_timestamps)))
    fallback_seconds, n_stretches = _fallback_extent(
        match.frame_timestamps, frame_interval, is_fallback
    )
    fallback_runs = _fallback_runs(
        match.frame_timestamps,
        frame_interval,
        is_fallback,
        match.run,
        # no_dio_pulse, or dio_pulse_off_line for an untrusted short stretch
        reason=np.where(
            match.is_untrusted,
            "dio_pulse_off_line",
            np.where(is_fallback, "no_dio_pulse", ""),
        ),
        method="dio_pulse_line",
        latency=np.full(len(hw_timestamps), np.nan),
    )
    camera_timing = CameraTiming(
        frame_timestamps=match.frame_timestamps,
        fallback_runs=fallback_runs,
        action="camera_dio",
        n_bad=int(is_fallback.sum()),
        fallback_seconds=fallback_seconds,
        n_stretches=n_stretches,
        first_frame_after_pause=first_frame_after_pause,
        offset_warning=match.lost_pulse_warning,
    )
    runs = (
        f"{int(match.run[-1])} acquisition run(s) after the timing pause "
        f"({first_frame_after_pause} frames before it)"
        if has_pause
        else "1 acquisition run (the frame counter never restarts: the camera "
        "started after the timing pause)"
    )
    logger.info(
        f"\t{name}: {int((match.pulse_ind >= 0).sum())} of {len(hw_timestamps)} "
        f"frames matched to camera DIO pulses in {runs}; pulse minus camera "
        f"clock line up to {np.nanmax(np.abs(match.residual)) * 1e6:.0f} us; "
        f"frames arrive a median {match.latency * 1e3:.1f} ms after their pulse"
    )
    for note in match.notes:
        logger.info(f"\t{note}")
    if steps:
        where = "; ".join(
            f"{step.size * 1e3:+.1f} ms near packet {step.packet} of "
            f"{step.filename}"
            for step in steps
        )
        logger.warning(
            f"{name}: the .rec time base (the Trodes counter) steps against "
            f"SysClock and the camera clock ({where}; issue #279), so the "
            "camera DIO pulses after it are shifted against the camera clock. "
            "Frames were counted across the step by SysClock: each frame keeps "
            "its own pulse time, on the ephys time base, which steps with them. "
            "Frames without a pulse in a .rec gap at a step can be off by up "
            "to the step's size."
        )
    if camera_timing.needs_report:
        logger.warning(camera_timing_message(camera_filepath, camera_timing))
    return camera_timing


def add_position(
    nwb_file: NWBFile,
    metadata: dict,
    session_df: pd.DataFrame,
    *,
    camera_timing: dict[str, CameraTiming] | None = None,
) -> None:
    """Add position data to an NWBFile.

    Parameters
    ----------
    nwb_file : NWBFile
        The NWBFile to add the position data to.
    metadata : dict
        Metadata about the experiment.
    session_df : pd.DataFrame
        A DataFrame containing information about the session.
    camera_timing : dict[str, CameraTiming]
        Timing of the session's camera files, keyed by .cameraHWSync path
        (:func:`get_camera_timing`; without PTP, from the camera DIO pulses
        or, without camera DIO, untimed).

    Raises
    ------
    ValueError
        If ``camera_timing`` has no timing for a position camera file or there
        is no timing pause (see :func:`get_position_timestamps`).

    Notes
    -----
    An epoch whose camera file is untimed (``CameraTiming.is_untimed``) gets
    no position series; ``camera_timing_fallback`` lists it.
    """
    logger = logging.getLogger("convert")

    LED_POS_NAMES = [
        [
            "xloc",
            "yloc",
        ],  # led 0
        [
            "xloc2",
            "yloc2",
        ],
    ]  # led 1

    camera_id_to_meters_per_pixel = {
        camera["id"]: camera["meters_per_pixel"] for camera in metadata["cameras"]
    }

    df = []
    for task in metadata["tasks"]:
        df.append(
            pd.DataFrame(
                [(task["camera_id"], epoch) for epoch in task["task_epochs"]],
                columns=["camera_id", "epoch"],
            )
        )

    epoch_to_camera_ids = pd.concat(df).set_index("epoch").sort_index()

    # Make a processing module for behavior and add to the nwbfile
    if "behavior" not in nwb_file.processing:
        nwb_file.create_processing_module(
            name="behavior", description="Contains all behavior-related data"
        )

    # created with its first series: an empty Position is not valid NWB
    position = nwb_file.processing["behavior"].data_interfaces.get("position")

    for epoch in session_df.epoch.unique():
        filepaths = _get_position_filepaths(session_df, epoch)
        if filepaths is None:
            logging.warning(f"No position tracking data found for epoch {epoch}")
            continue
        position_tracking_filepath, position_timestamps_filepath = filepaths

        logger.info(epoch)
        logger.info(f"\tposition_timestamps_filepath: {position_timestamps_filepath}")
        logger.info(f"\tposition_tracking_filepath: {position_tracking_filepath}")

        timing = _get_file_camera_timing(camera_timing, position_timestamps_filepath)
        if timing.is_untimed:
            logger.info(
                f"\tNo position for epoch {epoch}: its camera's frames have no "
                f"times (see {_FALLBACK_TABLE_PATH})"
            )
            continue

        position_df = get_position_timestamps(
            position_timestamps_filepath,
            position_tracking_filepath,
            camera_timing=camera_timing,
        )

        # TODO: Doesn't handle multiple cameras currently
        camera_id = epoch_to_camera_ids.loc[epoch].camera_id[0]
        meters_per_pixel = camera_id_to_meters_per_pixel[camera_id]

        if position_tracking_filepath is not None:
            for led_number, valid_keys in enumerate(LED_POS_NAMES):
                key_set = [
                    key for key in position_df.columns.tolist() if key in valid_keys
                ]
                if len(key_set) > 0:
                    if position is None:
                        position = Position(name="position")
                        nwb_file.processing["behavior"].add(position)
                    position.create_spatial_series(
                        name=f"led_{led_number}_series_{epoch}",
                        description=_describe(", ".join(["xloc", "yloc"]), timing),
                        data=np.asarray(position_df[key_set]),
                        conversion=meters_per_pixel,
                        reference_frame="Upper left corner of video frame",
                        timestamps=np.asarray(position_df.index),
                    )
        else:
            logging.warning(f"No position tracking data found for epoch {epoch}")

        # add the video frame index as a new processing module
        if "position_frame_index" not in nwb_file.processing:
            nwb_file.create_processing_module(
                name="position_frame_index",
                description="stores video frame index for each position timestep",
            )
        # add timeseries for each frame index set (once per series because led's share timestamps)
        nwb_file.processing["position_frame_index"].add(
            TimeSeries(
                name=f"series_{epoch}",
                data=np.asarray(position_df["video_frame_ind"]),
                unit="N/A",
                timestamps=np.asarray(position_df.index),
            )
        )
        # add the video non-repeat timestamp labels as a new processing module
        if "non_repeat_timestamp_labels" not in nwb_file.processing:
            nwb_file.create_processing_module(
                name="non_repeat_timestamp_labels",
                description="stores non_repeat_labels for each position timestep",
            )
        # add timeseries for each non-repeat timestamp labels set (once per series because led's share timestamps)
        nwb_file.processing["non_repeat_timestamp_labels"].add(
            TimeSeries(
                name=f"series_{epoch}",
                data=np.asarray(position_df["non_repeat_timestamp_labels"]),
                unit="N/A",
                timestamps=np.asarray(position_df.index),
            )
        )


def convert_h264_to_mp4(file: str, video_directory: str) -> str:
    """
    Converts an H.264 file to MP4 format using ffmpeg.
    Assumes ffmpeg is installed and accessible in the system path.

    Parameters
    ----------
    input_file : str
        The path to the input H.264 file.
    video_directory : str
        The directory where the output MP4 file should be saved.

    Returns
    -------
    str
        The path to the output MP4 file.

    Raises
    ------
    subprocess.CalledProcessError
        If the ffmpeg command fails.
    OSError
        If the video directory cannot be created.
    """
    new_file_name = Path(video_directory) / Path(file.replace(".h264", ".mp4")).name

    logger = logging.getLogger("convert")
    if new_file_name.exists():
        logger.info(f"Video file {new_file_name} already exists. Skipping conversion.")
        return str(new_file_name)
    else:
        new_file_name = str(new_file_name)

    try:
        # Construct the ffmpeg command
        subprocess.run(["ffmpeg", "-i", file, new_file_name], check=True)
        logger.info(
            f"Video conversion completed. {file} has been converted to {new_file_name}"
        )
        return new_file_name
    except subprocess.CalledProcessError as e:
        logger.error(
            f"Video conversion FAILED. {file} has NOT been converted to {new_file_name}"
        )
        raise e


def copy_video_to_directory(file: str, video_directory: str) -> str:
    """
    Copies a video file to the specified directory using system's copy command.

    Parameters
    ----------
    input_file : str
        The path to the input video file.
    video_directory : str
        The directory where the video file should be copied.

    Returns
    -------
    str
        The path to the copied video file in the target directory.

    Raises
    ------
    subprocess.CalledProcessError
        If the copy command fails.
    OSError
        If the video directory cannot be created.
    """
    new_file_name = Path(video_directory) / Path(file).name
    logger = logging.getLogger("convert")
    if new_file_name.exists():
        return str(new_file_name)
    else:
        new_file_name = str(new_file_name)

    try:
        # Construct the ffmpeg command
        subprocess.run(["cp", file, new_file_name], check=True)
        logger.info(f"Video copy completed. {file} has been copied to {new_file_name}")
        return new_file_name
    except subprocess.CalledProcessError as e:
        logger.error(
            f"Video copy FAILED. {file} has NOT been copied to {new_file_name}"
        )
        raise e


def add_associated_video_files(
    nwb_file: NWBFile,
    metadata: dict[str, Any],
    session_df: pd.DataFrame,
    video_directory: str,
    convert_video: bool = False,
    *,
    camera_timing: dict[str, CameraTiming] | None = None,
) -> None:
    """
    Adds associated video files mentioned in metadata as ImageSeries to the NWB file.
    Copies or converts video files to the specified video directory.

    Video timestamps are the same per-frame times as the position, from
    ``camera_timing`` (:func:`get_camera_timing`): with PTP the camera clock,
    checked against the .rec clock; without PTP the camera DIO pulses. A
    video whose camera file has frames without times
    (``CameraTiming.has_untimed_frames``, e.g. every camera of a session
    without PTP or a camera DIO channel, "camera ticks") is copied or
    converted but not added. All timing is found before any video is copied
    or converted.

    Parameters
    ----------
    nwb_file : NWBFile
        The NWBFile object to add video data to.
    metadata : dict
        Metadata dictionary containing 'associated_video_files' list.
        Each item in the list should be a dict with 'name', 'camera_id', 'task_epochs'.
    session_df : pd.DataFrame
        DataFrame linking files to epochs, used to find video file paths and HWSync paths.
    video_directory : str
        Directory where video files will be copied or converted to.
    convert_video : bool, optional
        If True, convert H.264 videos to MP4 using ffmpeg.
        If False (default), copy original video files.
    camera_timing : dict[str, CameraTiming]
        Timing of the session's camera files, keyed by .cameraHWSync path
        (:func:`get_camera_timing`).

    Raises
    ------
    FileNotFoundError
        If a video file cannot be found in session_df.
    ValueError
        If no .cameraHWSync file matches a video, or ``camera_timing`` has no
        timing for a video's camera file.
    """
    # find every video and its timing before copying or converting any
    videos = []
    for video_metadata in metadata["associated_video_files"]:
        video_path, video_timestamps_filepath = _get_video_filepaths(
            video_metadata, session_df
        )
        # get the timestamps
        timing = _get_file_camera_timing(camera_timing, video_timestamps_filepath)
        # None: no ImageSeries, since some frames have no times
        video_timestamps = (
            None if timing.has_untimed_frames else timing.frame_timestamps
        )
        videos.append((video_metadata, video_path, video_timestamps, timing))

    image_series = []
    for video_metadata, video_path, video_timestamps, timing in videos:
        if convert_video:
            video_file_name = convert_h264_to_mp4(video_path, video_directory)
        else:
            video_file_name = copy_video_to_directory(video_path, video_directory)
        if video_timestamps is None:
            logging.getLogger("convert").info(
                f"Video {video_metadata['name']} copied to {video_directory} but "
                "not added to the NWB file: frames of its camera have no times "
                f"(see {_FALLBACK_TABLE_PATH})"
            )
            continue
        image_series.append(
            ImageSeries(
                device=nwb_file.devices[
                    "camera_device " + str(video_metadata["camera_id"])
                ],
                name=video_metadata["name"],
                timestamps=video_timestamps,
                external_file=[video_file_name.split("/")[-1]],
                format="external",
                starting_frame=[0],
                description=_describe("video of animal behavior from epoch", timing),
            )
        )
    if not image_series:
        # an empty BehavioralEvents is not valid NWB
        return
    nwb_file.create_processing_module(
        name="video_files", description="Contains all associated video files data"
    )
    video = BehavioralEvents(name="video")
    for series in image_series:
        video.add_timeseries(series)
    nwb_file.processing["video_files"].add(video)
