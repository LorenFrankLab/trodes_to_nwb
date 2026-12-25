"""Handles the conversion of position tracking data (from .videoPositionTracking,
.cameraHWSync files) and associated video files (.h264) into NWB Position spatial series
and ImageSeries. Includes logic for PTP and non-PTP timestamp alignment.
"""

import datetime
import logging
import re
import subprocess
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from pynwb import NWBFile, TimeSeries
from pynwb.behavior import BehavioralEvents, Position
from pynwb.epoch import TimeIntervals
from pynwb.image import ImageSeries
from scipy.ndimage import label, median_filter
from scipy.stats import linregress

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
# or after the camera stopped or restarted ("late_arrival"; see `_late_segments`)
FALLBACK_REASONS = (
    "clock_1970",
    "clock_offset",
    "outside_rec",
    "counter_restart",
    "late_arrival",
    "no_camera_dio",
)
# Consecutive frames whose times are more than this many frame intervals apart
# have a gap between them (the camera made no frames): a fallback row ends at it,
# and it is not counted as fallback time.
FRAME_GAP_INTERVALS = 1.5
# How it is timed: "untimed" frames get no time (the camera file's video is
# copied but not added to the NWB file, and its position leaves them out);
# "ptp_unchecked" frames keep their camera clock unchecked
FALLBACK_METHODS = ("rec_time_plus_latency", "untimed", "ptp_unchecked")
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
# Ends the errors raised for PTP camera files whose frames cannot be timed
UNEXPECTED_CAMERA_TIMING = (
    "This is unexpected; please report it as an issue at "
    "https://github.com/LorenFrankLab/trodes_to_nwb/issues with this message. "
    "As a last resort only, disable_ptp=True converts the whole session "
    "without PTP, aligning all its cameras with the camera DIO ticks (without a "
    "camera DIO channel, they get no times)."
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


def get_framerate(timestamps: np.ndarray) -> float:
    """Calculates the framerate of a video based on the timestamps of each frame.

    Parameters
    ----------
    timestamps : np.ndarray, shape (n_frames,)
        An array of timestamps for each frame in the video, units = nanoseconds.

    Returns
    -------
    frame_rate : float
        The framerate of the video in frames per second.
    """
    timestamps = np.asarray(timestamps)
    return NANOSECONDS_PER_SECOND / np.median(np.diff(timestamps))


def find_acquisition_timing_pause(
    timestamps: np.ndarray,
    min_duration: float = DEFAULT_MIN_PTP_PAUSE_S,
    max_duration: float = DEFAULT_MAX_PTP_PAUSE_S,
    n_search: int = 100,
) -> float:
    """Find the midpoint time of a timing pause in the video stream.

    Parameters
    ----------
    timestamps : np.ndarray, shape (n_frames,)
        An array of timestamps for each frame in the video. Expects units=nanoseconds.
    min_duration : float, optional
        The minimum duration of the pause in seconds, by default 0.4.
    max_duration : float, optional
        The maximum duration of the pause in seconds, by default 1.0.
    n_search : int, optional
        The number of frames to search for the pause, by default 100.

    Returns
    -------
    pause_mid_time : float
        The midpoint time of the timing pause in nanoseconds.

    Raises
    ------
    IndexError
        If no valid timing pause is found within the search window.
    """
    timestamps = np.asarray(timestamps)
    pause_end_ind = _first_frame_after_pause(
        timestamps[:n_search] / NANOSECONDS_PER_SECOND,
        min_duration=min_duration,
        max_duration=max_duration,
        n_search=n_search,
    )
    if pause_end_ind is None:
        raise IndexError(f"no timing pause in the first {n_search} timestamps")
    pause_start_ind = pause_end_ind - 1
    pause_mid_time = (
        timestamps[pause_start_ind]
        + (timestamps[pause_end_ind] - timestamps[pause_start_ind]) // 2
    )

    return pause_mid_time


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
    times: np.ndarray, pos_timestamps: np.ndarray, hw_timestamps: np.ndarray
) -> int | None:
    """Find a camera file's first frame after the acquisition timing pause.

    The pause is looked for (:func:`_first_frame_after_pause`) among the
    frames whose ``PosTimestamp`` differs from the previous frame's: a
    repeated ``PosTimestamp`` (the stream stopped or stalled) gives no
    new arrival time. If they show no pause, as when all the frames before it
    have the same old ``PosTimestamp``, it is looked for on the camera clock
    of all frames.

    Parameters
    ----------
    times : np.ndarray, shape (n_frames,)
        Time of each frame of the camera file, in seconds: its arrival time
        on the .rec clock or, if that is unknown, its camera clock time.
    pos_timestamps : np.ndarray, shape (n_frames,)
        Trodes timestamp (``PosTimestamp``) of each frame.
    hw_timestamps : np.ndarray, shape (n_frames,)
        Camera ``HWTimestamp`` of each frame, in seconds.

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
    if pause is None:
        return _first_frame_after_pause(np.asarray(hw_timestamps))
    return int(new_time_frames[pause])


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


def estimate_camera_time_from_mcu_time(
    position_timestamps: np.ndarray, mcu_timestamps: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate camera timing from MCU timing.

    Parameters
    ----------
    position_timestamps : pd.DataFrame
        Position timestamps dataframe.
    mcu_timestamps : pd.DataFrame
        MCU timestamps dataframe.

    Returns
    -------
    camera_systime : np.ndarray, shape (n_frames_within_neural_time,)
        Camera system time array.
    is_valid_camera_time : np.ndarray, shape (n_frames,)
        Boolean mask for valid camera times.
    """
    is_valid_camera_time = np.isin(position_timestamps.index, mcu_timestamps.index)
    camera_systime = np.asarray(
        mcu_timestamps.loc[position_timestamps.index[is_valid_camera_time]]
    )

    return camera_systime, is_valid_camera_time


def estimate_camera_to_mcu_lag(
    camera_systime: np.ndarray, dio_systime: np.ndarray, n_breaks: int = 0
) -> float:
    """Estimate lag between camera frame system time and DIO trigger system time.

    Parameters
    ----------
    camera_systime : np.ndarray, shape (n_frames,)
        System timestamps (nanoseconds) of camera frames.
    dio_systime : np.ndarray, shape (n_frames,)
        System timestamps (nanoseconds) of corresponding DIO events.
    n_breaks : int, optional
        Number of detected breaks/discontinuities in the data. If 0, uses median lag.
        If > 0, uses lag from the first pair of points (less robust). Default is 0.

    Returns
    -------
    float
        Estimated lag in nanoseconds. Positive means camera time is later than DIO time.
    """
    logger = logging.getLogger("convert")
    if n_breaks == 0:
        dio_systime = dio_systime[: len(camera_systime)]
        camera_to_mcu_lag = np.median(camera_systime - dio_systime)
    else:
        camera_to_mcu_lag = camera_systime[0] - dio_systime[0]

    logger.info(
        "estimated trodes to camera lag: "
        f"{camera_to_mcu_lag / NANOSECONDS_PER_SECOND:0.3f} s"
    )
    return camera_to_mcu_lag


def remove_acquisition_timing_pause_non_ptp(
    dio_systime: np.ndarray,
    frame_count: np.ndarray,
    camera_systime: np.ndarray,
    is_valid_camera_time: np.ndarray,
    pause_mid_time: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Removes data points occurring before a detected acquisition timing pause.
    Used in non-PTP alignment. Operates on timestamps in seconds.

    Parameters
    ----------
    dio_systime : np.ndarray
        Digital I/O system time (seconds).
    frame_count : np.ndarray
        Frame count corresponding to `camera_systime` entries.
    camera_systime : np.ndarray
        Camera system time (seconds) corresponding to valid position frames.
    is_valid_camera_time : np.ndarray
        Boolean array indicating which *original* position frames correspond to `camera_systime`.
    pause_mid_time : float
        Midpoint time of the pause (seconds). Data before this time is removed.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Filtered versions of the input arrays:
        - dio_systime : np.ndarray (seconds)
        - frame_count : np.ndarray (frames)
        - is_valid_camera_time : np.ndarray (boolean mask relative to original position data)
        - camera_systime : np.ndarray (seconds)
    """
    dio_systime = dio_systime[dio_systime > pause_mid_time]
    frame_count = frame_count[is_valid_camera_time][camera_systime > pause_mid_time]
    is_valid_camera_time[is_valid_camera_time] = camera_systime > pause_mid_time
    camera_systime = camera_systime[camera_systime > pause_mid_time]

    return dio_systime, frame_count, is_valid_camera_time, camera_systime


def correct_timestamps_for_camera_to_mcu_lag(
    frame_count: np.ndarray,  # units = frames
    camera_systime: np.ndarray,  # units = nanoseconds
    camera_to_mcu_lag: float,  # units = nanoseconds
) -> np.ndarray:  # returns units = nanoseconds
    """
    Corrects camera system timestamps using linear regression against frame counts,
    accounting for estimated lag relative to DIO triggers.

    Parameters
    ----------
    frame_count : np.ndarray
        Hardware frame counts corresponding to `camera_systime`.
    camera_systime : np.ndarray
        Estimated camera system timestamps (nanoseconds) before final correction.
    camera_to_mcu_lag : float
        Estimated lag (nanoseconds) between camera frame time and DIO trigger time.

    Returns
    -------
    np.ndarray
        Corrected camera system timestamps (nanoseconds) based on linear fit.
    """
    regression_result = linregress(frame_count, camera_systime - camera_to_mcu_lag)
    corrected_camera_systime = (
        regression_result.intercept + frame_count * regression_result.slope
    )

    return corrected_camera_systime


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


def get_video_timestamps(video_timestamps_filepath: Path) -> np.ndarray:
    """Reads hardware timestamps from a .cameraHWSync file and returns them in seconds.

    Parameters
    ----------
    video_timestamps_filepath : Path
        Path to the .cameraHWSync file.

    Returns
    -------
    np.ndarray, shape (n_timestamps,)
        An array of video timestamps in seconds. Returns empty array if file reading fails.

    Raises
    ------
    KeyError
        If the expected 'HWTimestamp' field is missing in the data file.
    """
    video_timestamps = read_trodes_datafile(video_timestamps_filepath)["data"]
    try:
        return np.squeeze(_hw_timestamps_s(video_timestamps))
    except KeyError as err:
        raise KeyError(
            "'HWTimestamp' field missing in the data file. Ensure the file is formatted correctly."
        ) from err


def _get_position_timestamps_ptp(
    video_timestamps: pd.DataFrame,
    camera_timing: "CameraTiming",
    camera_filepath: Path,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Processes video timestamps using PTP logic. Sets index to the frame times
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

    # Ignore positions before the timing pause. It is found on the frames'
    # arrival times at the recording computer, not the camera clock: a camera
    # that locks to PTP time at the pause jumps from 1970 there, which hides
    # the pause in its clock. (The camera clock is the fallback, where the arrival
    # times do not show the pause.)
    first_frame = camera_timing.first_frame_after_pause
    if first_frame is None:
        raise ValueError(
            f"{Path(camera_filepath).name}: no acquisition timing pause (a "
            f"{DEFAULT_MIN_PTP_PAUSE_S}-{DEFAULT_MAX_PTP_PAUSE_S} s gap between "
            "frame arrival times on the .rec clock, or on the camera clock) in the "
            "first 100 frames, so "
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
            f"Camera frame rate estimated from PTP timestamps (after pause removal):"
            f" {frame_rate:.1f} frames/s"
        )
    else:
        logger.warning(
            "Less than 2 timestamps remain after PTP pause removal; cannot estimate frame rate."
        )

    return video_timestamps


def _get_position_timestamps_no_ptp(
    rec_dci_timestamps: np.ndarray,
    video_timestamps: pd.DataFrame,
    logger: logging.Logger,
    dio_camera_timestamps: np.ndarray,
    sample_count: np.ndarray,
    epoch_interval: list[float],
    non_repeat_timestamp_labels_id: np.ndarray,
) -> pd.DataFrame:
    """Processes video timestamps using non-PTP logic (alignment via DIO triggers).

    Parameters
    ----------
    rec_dci_timestamps : np.ndarray, shape (n_samples,)
        System clock times from the rec file used for non-PTP data.
    video_timestamps : pd.DataFrame
        DataFrame containing 'HWTimestamp' (nanoseconds) and other columns like 'HWframeCount'.
    logger : logging.Logger
        Logger instance.
    dio_camera_timestamps : np.ndarray, shape (n_dio_events,)
        Timestamps of the dio camera ticks used for non-PTP data.
    sample_count : np.ndarray, shape (n_samples,)
        Trodes timestamps from the rec file used for non-PTP data.
    epoch_interval : list[float]
        The time interval for the epoch used for non-PTP data.
    non_repeat_timestamp_labels_id : np.ndarray, shape (n_unique_labels,)
        Array of unique IDs for non-repeating timestamps.

    Returns
    -------
    pd.DataFrame
        Processed DataFrame indexed by camera system time in seconds, with initial pause frames removed.

    Raises
    ------
    KeyError
        If 'HWTimestamp' column is missing from the input DataFrame.
    IndexError
        If no valid timing pause is found within the search window.
    ValueError
        If the length of dio_camera_timestamps does not match the length of video_timestamps.
    """
    try:
        # dio_camera_timestamps are in units of seconds
        dio_camera_timestamps_ns = dio_camera_timestamps * NANOSECONDS_PER_SECOND
        pause_mid_time = (
            find_acquisition_timing_pause(dio_camera_timestamps_ns)
            / NANOSECONDS_PER_SECOND  # convert to seconds
        )
        frame_rate_from_dio = get_framerate(
            dio_camera_timestamps_ns[dio_camera_timestamps > pause_mid_time]
        )
        logger.info(
            "Camera frame rate estimated from DIO camera ticks:"
            f" {frame_rate_from_dio:0.1f} frames/s"
        )
    except IndexError:
        pause_mid_time = -1

    frame_count = np.asarray(video_timestamps.HWframeCount)

    epoch_start_ind = np.digitize(epoch_interval[0], rec_dci_timestamps)
    epoch_end_ind = np.digitize(epoch_interval[1], rec_dci_timestamps)
    is_valid_camera_time = np.isin(
        video_timestamps.index, sample_count[epoch_start_ind:epoch_end_ind]
    )

    camera_systime = rec_dci_timestamps[
        wrapped_digitize(
            video_timestamps.index[is_valid_camera_time],
            sample_count[epoch_start_ind:epoch_end_ind],
        )
        + epoch_start_ind
    ]
    (
        dio_camera_timestamps,
        frame_count,
        is_valid_camera_time,
        camera_systime,
    ) = remove_acquisition_timing_pause_non_ptp(
        dio_camera_timestamps,
        frame_count,
        camera_systime,
        is_valid_camera_time,
        pause_mid_time,
    )
    video_timestamps = video_timestamps.iloc[is_valid_camera_time]
    frame_rate_from_camera_systime = get_framerate(camera_systime)
    logger.info(
        "Camera frame rate estimated from camera sys time:"
        f" {frame_rate_from_camera_systime:0.1f} frames/s"
    )
    camera_to_mcu_lag = estimate_camera_to_mcu_lag(
        camera_systime, dio_camera_timestamps, len(non_repeat_timestamp_labels_id)
    )
    corrected_camera_systime = []
    for id in non_repeat_timestamp_labels_id:
        is_chunk = video_timestamps.non_repeat_timestamp_labels == id
        corrected_camera_systime.append(
            correct_timestamps_for_camera_to_mcu_lag(
                frame_count[is_chunk],
                camera_systime[is_chunk],
                camera_to_mcu_lag,
            )
        )
    corrected_camera_systime = np.concatenate(corrected_camera_systime)

    video_timestamps = video_timestamps.set_index(
        pd.Index(corrected_camera_systime, name="time")
    )
    return video_timestamps.groupby(
        video_timestamps.index
    ).first()  # TODO: Figure out why duplicate timesteps make it to this point and why this line is necessary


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
        found on ``rec_time`` or, if that shows no pause, on the camera clock
        (:func:`_first_frame_after_timing_pause`); None if there is no pause.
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
    is_repeat = pos_timestamps[1:] == pos_timestamps[:-1]
    is_frozen = np.concatenate(([False], is_repeat)) | np.concatenate(
        (is_repeat, [False])
    )
    is_comparable = ~is_frozen & ~is_arrival_unknown
    # the timing pause, found on the arrival times if they show it; position
    # drops the frames before it
    first_frame_after_pause = _first_frame_after_timing_pause(
        rec_time, pos_timestamps, hw_timestamps
    )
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
        is not written, nor its video added) or
        ``"not_checked"`` (no frame has a .rec arrival time: the epoch has no
        .rec file or the .rec counter restarts within it; the camera clock is
        used unchecked). Unchecked frames of a checked file are only in
        ``fallback_runs``.
    n_bad : int
        Number of frames whose camera clock is not on PTP time.
    fallback_seconds : float
        Total time (seconds) of the frames timed from the .rec clock, each
        counted until the next frame, but at most one frame interval (a gap
        without frames does not count).
    n_stretches : int
        Number of stretches of consecutive frames timed from the .rec clock.
    first_frame_after_pause : int or None
        Frame index in the camera file of the first frame after the
        acquisition timing pause (:func:`_first_frame_after_timing_pause`),
        found on the frames' arrival times or, if they show none or no frame
        has one (``"not_checked"``), on the camera clock; None if there is no
        pause or no frame. Position drops the frames before it.
    offset_warning : str
        Sentences on a camera clock that is suspect although it is within the
        window (:func:`_offset_warning`), or "". The frame times are kept.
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
        """Whether any frame is timed from the .rec clock."""
        return self.action == "partial_fallback"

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
            hw_timestamps, pos_timestamps, hw_timestamps
        ),
    )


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
    edges = np.diff(np.concatenate(([0], is_untimed.astype(np.int8), [0])))
    run_first = np.flatnonzero(edges == 1)
    run_last = np.flatnonzero(edges == -1) - 1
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
        (so with one reason), split where the camera has no frames; see
        ``CameraTiming.fallback_runs``.
    """
    # runs of consecutive fallback frames within one segment, split where the
    # camera has no frames (the frame times are more than FRAME_GAP_INTERVALS
    # frame intervals apart), so a row does not cover a gap
    frame_step = np.diff(frame_timestamps)
    is_gap_before = np.concatenate(
        ([False], frame_step > FRAME_GAP_INTERVALS * frame_interval[:-1])
    )
    is_new_segment = np.diff(segment, prepend=-1) != 0
    is_first = is_fallback & (
        is_new_segment | is_gap_before | ~np.concatenate(([False], is_fallback[:-1]))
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
    frame_seconds = np.fmin(np.diff(frame_timestamps, append=np.inf), frame_interval)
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
        fallback_seconds=float(np.sum(frame_seconds[is_fallback])),
        n_stretches=label(is_fallback)[1],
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
        Timing of the file (:func:`_get_camera_timing`), with
        ``needs_report``.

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
        Output of :func:`_get_ptp_frame_timestamps`.

    Returns
    -------
    str
        The sentences, or "" if every frame is on PTP time and the camera clock
        is not suspect.
    """
    clauses = []
    if camera_timing.has_fallback:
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
    """Add the frames timed from the .rec clock to the NWB file.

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
            "times. Each "
            "camera file's frames are split into "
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
            "not in this file."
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
            "ticks') to align the camera with"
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
            "'ptp_unchecked' = the camera clock, unchecked"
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
        frame after the timing pause, found on the arrival times or, if they
        do not show it, on the camera clock (:func:`compute_ptp_offsets`). If the epoch has no .rec file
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
) -> dict[str, CameraTiming]:
    """Check and time every frame of the session's PTP camera files.

    Each camera file used for position (:func:`add_position`) or video
    (:func:`add_associated_video_files`) is checked once against the .rec
    clock of its epoch (see :func:`compute_ptp_offsets`): frames whose camera
    clock is on PTP time keep it; the others are timed from the .rec clock
    (see :func:`_get_ptp_frame_timestamps`). Position and video then use
    these times. Without PTP (``ptp=False``, for a session without a camera
    DIO channel to align its cameras with), no frame is timed: the cameras'
    position is not written, and their video files are copied but not added.

    Parameters
    ----------
    metadata : dict
        The session's metadata. Videos listed in ``associated_video_files``
        (which may be missing) are timed too.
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
        If no .cameraHWSync file matches a video, or frames cannot be timed
        (see :func:`_get_ptp_frame_timestamps` and
        :func:`compute_ptp_offsets`). A camera file whose epoch has no .rec
        file keeps its camera clock unchecked (see
        :func:`_get_camera_timing`).
    """
    camera_timing = {}

    def add_timing(camera_filepath: str, epoch: int) -> None:
        if camera_filepath not in camera_timing:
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
    for video_metadata in metadata.get("associated_video_files") or []:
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
    rec_dci_timestamps: np.ndarray | None = None,  # units = seconds
    dio_camera_timestamps: np.ndarray | None = None,  # units = seconds
    sample_count: np.ndarray | None = None,  # units = samples
    ptp_enabled: bool = True,
    epoch_interval: list[float] | None = None,  # units = seconds
    *,
    camera_timing: dict[str, CameraTiming] | None = None,
):
    """Get the timestamps for a position data file. Includes protocols for both ptp and non-ptp data.

    With PTP, the frame times come from ``camera_timing``
    (:func:`get_camera_timing`): every frame of the camera file is checked
    against the host clock time of its arrival, per camera clock segment (see
    :func:`compute_ptp_offsets`). Frames whose camera clock is on PTP time keep
    it; the others are timed from the .rec clock (see
    :func:`_get_ptp_frame_timestamps`). Frames before the acquisition timing
    pause are dropped.

    Parameters
    ----------
    position_timestamps_filepath : Path
        path to the position timestamps file
    position_tracking_filepath : Path, optional
        path to the position tracking file, by default None
    rec_dci_timestamps : np.ndarray, shape (n_samples,)
        system clock times (seconds) from the rec file. Required without PTP.
    dio_camera_timestamps : np.ndarray, optional
        Timestamps of the dio camera ticks used for non-ptp data, by default None
    sample_count : np.ndarray, shape (n_samples,)
        trodes timestamps from the rec file. Required without PTP.
    ptp_enabled : bool, optional
        whether ptp was enabled for position tracking, by default True
    epoch_interval : list[float]
        the time interval (seconds) of the camera's epoch. Required without PTP.
    camera_timing : dict[str, CameraTiming], optional
        Timing of the session's PTP camera files, keyed by .cameraHWSync path
        (:func:`get_camera_timing`). Required with PTP.

    Returns
    -------
    pd.DataFrame
        position data indexed by time (seconds).

    Raises
    ------
    ValueError
        With PTP, if ``camera_timing`` has no timing for the camera file or
        there is no timing pause.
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

    if ptp_enabled:
        # position and video both use these times
        return _get_position_timestamps_ptp(
            video_timestamps,
            _get_file_camera_timing(camera_timing, position_timestamps_filepath),
            position_timestamps_filepath,
            logger,
        )
    else:
        return _get_position_timestamps_no_ptp(
            rec_dci_timestamps,
            video_timestamps,
            logger,
            dio_camera_timestamps,
            sample_count,
            epoch_interval,
            non_repeat_timestamp_labels_id,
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


def find_camera_dio_channel_per_epoch(
    nwb_file: NWBFile, epoch_start: float, epoch_end: float
):
    """
    Find the camera DIO channel timestamps relevant for a given epoch.
    Searches through DIO channels with "camera ticks" in the name.
    Selects first one with at least 100 ticks within the epoch interval.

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
    dio_camera_timestamps : np.ndarray
        The DIO timestamps (seconds) for the selected camera channel, restricted to the epoch.

    Raises
    ------
    ValueError
        If no suitable camera DIO channel is found (either missing, multiple with insufficient ticks, or none with "camera ticks").
    KeyError
        If the 'behavior' processing module or 'behavioral_events' interface is missing.
    """
    dio_camera_list = _camera_dio_names(nwb_file)
    if not dio_camera_list:
        raise ValueError(
            "No camera dio channel found by name. Check metadata YAML. Name must contain 'camera ticks'"
        )
    for camera in dio_camera_list:
        dio_camera_timestamps = (
            nwb_file.processing["behavior"]["behavioral_events"]
            .time_series[camera]
            .timestamps
        )
        epoch_ind = np.logical_and(
            dio_camera_timestamps >= epoch_start, dio_camera_timestamps <= epoch_end
        )
        if np.sum(epoch_ind) > 100:
            return dio_camera_timestamps[epoch_ind]
    raise ValueError("No camera dio has sufficient ticks for this epoch")


def _get_epoch_interval_and_camera_dio(
    nwb_file: NWBFile, epoch_df: pd.DataFrame, epoch: int
) -> tuple[list[float], np.ndarray]:
    """Get an epoch's interval and its camera DIO ticks for non-PTP alignment.

    Parameters
    ----------
    nwb_file : NWBFile
        The NWBFile holding the camera DIO channels.
    epoch_df : pd.DataFrame
        The NWB epochs table as a DataFrame; row ``epoch - 1`` is the epoch.
    epoch : int
        The epoch number.

    Returns
    -------
    epoch_interval : list[float]
        ``[start_time, stop_time]`` of the epoch in seconds.
    dio_camera_timestamps : np.ndarray, shape (n_ticks,)
        Camera DIO tick times (seconds) within the epoch.
    """
    epoch_start = epoch_df[epoch_df.index == epoch - 1]["start_time"].iloc[0]
    epoch_end = epoch_df[epoch_df.index == epoch - 1]["stop_time"].iloc[0]
    dio_camera_timestamps = find_camera_dio_channel_per_epoch(
        nwb_file=nwb_file, epoch_start=epoch_start, epoch_end=epoch_end
    )
    return [epoch_start, epoch_end], dio_camera_timestamps


# A line has two parameters; a third aligned frame is needed for the fit
# residual check in get_video_timestamps_no_ptp to test anything.
MIN_ALIGNED_FRAMES = 3


def get_video_timestamps_no_ptp(
    video_timestamps_filepath: Path,
    nwb_file: NWBFile,
    epoch: int,
    rec_dci_timestamps: np.ndarray,
    sample_count: np.ndarray,
) -> np.ndarray:
    """Get per-frame video timestamps on the system clock for a non-PTP session.

    Without PTP, the camera's ``HWTimestamp`` is never taken as system time.
    Some cameras count from their own power-on (times shortly after 1970);
    others are set to wall time but are seconds off the system clock and
    drift against it. Either way it is a smooth clock with an unknown offset
    and rate, so it is always mapped onto system time.

    The frames that arrived during the epoch are aligned to system time
    exactly as the non-PTP position timestamps are
    (:func:`get_position_timestamps`):
    ``PosTimestamp`` is looked up in the rec files' own sample count -> system
    time table (never divided by the header sampling rate), then fit against
    ``HWframeCount`` and corrected for the camera-to-MCU lag. A least-squares
    line ``time = intercept + slope * HWTimestamp`` through those aligned
    frames (the intercept removes the offset, the slope the drift) then gives
    every frame a time, so frames that alignment drops (before the acquisition
    timing pause, outside the recording, in Trodes-time repeats) get times
    extrapolated on the camera clock instead of NaN. The aligned frames keep
    their position timestamps to within the fit residual.

    Parameters
    ----------
    video_timestamps_filepath : Path
        Path to the video's ``.cameraHWSync`` file, one row per video frame.
    nwb_file : NWBFile
        NWBFile with the epochs table and the camera DIO channels.
    epoch : int
        The video's epoch.
    rec_dci_timestamps : np.ndarray, shape (n_samples,)
        System clock time (seconds) of each sample in the rec files.
    sample_count : np.ndarray, shape (n_samples,)
        Trodes sample count of each sample in the rec files.

    Returns
    -------
    np.ndarray, shape (n_frames,)
        Timestamp of each video frame in seconds; ``n_frames`` is the number of
        rows in the ``.cameraHWSync`` file.

    Raises
    ------
    ValueError
        If no frame of the video arrived during the epoch's recording, if
        fewer than ``MIN_ALIGNED_FRAMES`` frames could be aligned to system
        time, or if the camera clock does not fit the aligned frame times to
        within one frame period.
    """
    logger = logging.getLogger("convert")
    hw_timestamps = np.squeeze(get_video_timestamps(video_timestamps_filepath))
    epoch_interval, dio_camera_timestamps = _get_epoch_interval_and_camera_dio(
        nwb_file, nwb_file.epochs.to_dataframe(), epoch
    )
    epoch_samples = sample_count[
        np.digitize(epoch_interval[0], rec_dci_timestamps) : np.digitize(
            epoch_interval[1], rec_dci_timestamps
        )
    ]
    pos_timestamps = read_trodes_datafile(video_timestamps_filepath)["data"][
        "PosTimestamp"
    ]
    # Not a tolerance check: frames just outside the recording (e.g. the last
    # frame a few tens of ms after the last sample) get times from the camera
    # clock below. Raise only if no frame at all arrived during the
    # epoch, when the camera clock can be neither checked nor aligned.
    if not np.isin(pos_timestamps, epoch_samples).any():
        raise ValueError(
            f"No video frame in {video_timestamps_filepath} arrived during "
            f"epoch {epoch}'s recording (no PosTimestamp matches the epoch's "
            "sample counts); cannot place the video in time."
        )
    frame_df = get_position_timestamps(
        video_timestamps_filepath,
        ptp_enabled=False,
        rec_dci_timestamps=rec_dci_timestamps,
        dio_camera_timestamps=dio_camera_timestamps,
        sample_count=sample_count,
        epoch_interval=epoch_interval,
    )
    frame_ind = frame_df["video_frame_ind"].to_numpy()
    if len(frame_ind) < MIN_ALIGNED_FRAMES:
        raise ValueError(
            f"Only {len(frame_ind)} frame(s) of {video_timestamps_filepath} could "
            f"be aligned to epoch {epoch}'s system time; at least "
            f"{MIN_ALIGNED_FRAMES} are needed to map the camera clock onto it."
        )

    aligned_hw = hw_timestamps[frame_ind]
    aligned_time = frame_df.index.to_numpy()
    # centre the camera clock so the fit is well conditioned
    fit = linregress(aligned_hw - aligned_hw[0], aligned_time)
    video_timestamps = fit.intercept + fit.slope * (hw_timestamps - aligned_hw[0])
    max_residual = np.max(np.abs(video_timestamps[frame_ind] - aligned_time))
    # Both clocks are linear in frame count, so the residual should be far below
    # a frame (sub-microsecond on the test data). A residual of a frame period
    # or more means the camera clock jumped or the alignment failed, and frame
    # times would be off by whole frames.
    frame_period = np.median(np.diff(aligned_time))
    if max_residual > frame_period:
        raise ValueError(
            f"Camera HWTimestamp in {video_timestamps_filepath} does not fit the "
            f"epoch {epoch} frame times aligned from PosTimestamp: max residual "
            f"{max_residual:.4f} s exceeds one frame period ({frame_period:.4f} s)."
        )
    logger.info(
        f"{video_timestamps_filepath}: camera HWTimestamp mapped to system time "
        f"by a linear fit to {len(frame_ind)} aligned frames of epoch {epoch} "
        f"(offset {video_timestamps[0] - hw_timestamps[0]:.3f} s at the first "
        f"frame, slope {fit.slope:.9f}, max residual {max_residual * 1e6:.3f} us)"
    )
    return video_timestamps


def add_position(
    nwb_file: NWBFile,
    metadata: dict,
    session_df: pd.DataFrame,
    ptp_enabled: bool = True,
    rec_dci_timestamps: np.ndarray | None = None,
    sample_count: np.ndarray | None = None,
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
    ptp_enabled : bool, optional
        Whether PTP was enabled, by default True.
    rec_dci_timestamps : np.ndarray, shape (n_samples,)
        The recording timestamps (seconds). Required without PTP.
    sample_count : np.ndarray, shape (n_samples,)
        The trodes sample count. Required without PTP.
    camera_timing : dict[str, CameraTiming], optional
        Timing of the session's camera files, keyed by .cameraHWSync path
        (:func:`get_camera_timing`). Required with PTP, and without PTP if the
        session has no camera DIO channel ("camera ticks"): its cameras are
        then untimed (``ptp=False``).

    Raises
    ------
    ValueError
        With PTP or without camera DIO, if ``camera_timing`` has no timing for
        a position camera file, or with PTP if there is no timing pause (see
        :func:`get_position_timestamps`).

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

    # get epoch data to seperate dio timestamps into epochs
    if (not ptp_enabled) and (not len(nwb_file.epochs)):
        raise ValueError(
            "add_epochs() must be run before add_position() for non-ptp data"
        )
    use_camera_dio = not ptp_enabled and has_camera_dio(nwb_file)
    if use_camera_dio:
        epoch_df = nwb_file.epochs.to_dataframe()

    for epoch in session_df.epoch.unique():
        filepaths = _get_position_filepaths(session_df, epoch)
        if filepaths is None:
            logging.warning(f"No position tracking data found for epoch {epoch}")
            continue
        position_tracking_filepath, position_timestamps_filepath = filepaths

        logger.info(epoch)
        logger.info(f"\tposition_timestamps_filepath: {position_timestamps_filepath}")
        logger.info(f"\tposition_tracking_filepath: {position_tracking_filepath}")

        # restrict dio camera timestamps to the current epoch
        timing = epoch_interval = dio_camera_timestamps_epoch = None
        if use_camera_dio:
            epoch_interval, dio_camera_timestamps_epoch = (
                _get_epoch_interval_and_camera_dio(nwb_file, epoch_df, epoch)
            )
        else:
            timing = _get_file_camera_timing(
                camera_timing, position_timestamps_filepath
            )
            if timing.is_untimed:
                logger.info(
                    f"\tNo position for epoch {epoch}: its camera's frames have no "
                    f"times (see {_FALLBACK_TABLE_PATH})"
                )
                continue

        position_df = get_position_timestamps(
            position_timestamps_filepath,
            position_tracking_filepath,
            ptp_enabled=ptp_enabled,
            rec_dci_timestamps=rec_dci_timestamps,
            dio_camera_timestamps=dio_camera_timestamps_epoch,
            sample_count=sample_count,
            epoch_interval=epoch_interval,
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
    ptp_enabled: bool = True,
    rec_dci_timestamps: np.ndarray | None = None,
    sample_count: np.ndarray | None = None,
    camera_timing: dict[str, CameraTiming] | None = None,
) -> None:
    """
    Adds associated video files mentioned in metadata as ImageSeries to the NWB file.
    Copies or converts video files to the specified video directory.

    Without PTP, video timestamps come from :func:`get_video_timestamps_no_ptp`,
    which maps the camera clock onto system time with a linear fit to the
    frames aligned as the non-PTP position timestamps are. Non-PTP sessions
    therefore need the epochs and DIO channels added first. With PTP, or
    without PTP if the session has no camera DIO channel ("camera ticks"),
    they are the same per-frame times as the position, from ``camera_timing``
    (:func:`get_camera_timing`); a video whose camera file has frames
    without times (``CameraTiming.has_untimed_frames``, e.g. every camera
    without PTP or camera DIO) is copied or converted but not added. All
    timing is
    found before any video is copied or converted.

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
    ptp_enabled : bool, optional
        Whether PTP was enabled, by default True.
    rec_dci_timestamps : np.ndarray, shape (n_samples,), optional
        System clock time (seconds) of each rec sample. Only used if PTP is not
        enabled.
    sample_count : np.ndarray, shape (n_samples,), optional
        Trodes sample count of each rec sample. Only used if PTP is not enabled.
    camera_timing : dict[str, CameraTiming], optional
        Timing of the session's camera files, keyed by .cameraHWSync path
        (:func:`get_camera_timing`). Required with PTP or without camera DIO.

    Raises
    ------
    FileNotFoundError
        If a video file cannot be found in session_df.
    ValueError
        If no .cameraHWSync file matches a video, if (with camera DIO
        ticks) a video cannot be placed in time (see
        :func:`get_video_timestamps_no_ptp`), or, with PTP or without camera
        DIO, if ``camera_timing`` has no timing for a video's camera file.
    """
    if not ptp_enabled and not nwb_file.epochs:
        raise ValueError(
            "add_epochs() must be run before add_associated_video_files() for "
            "non-ptp data"
        )
    use_camera_dio = not ptp_enabled and has_camera_dio(nwb_file)
    # find every video and its timing before copying or converting any
    videos = []
    for video_metadata in metadata["associated_video_files"]:
        epoch = video_metadata["task_epochs"][0]
        video_path, video_timestamps_filepath = _get_video_filepaths(
            video_metadata, session_df
        )
        # get the timestamps
        timing = None
        if use_camera_dio:
            video_timestamps = get_video_timestamps_no_ptp(
                video_timestamps_filepath,
                nwb_file,
                epoch,
                rec_dci_timestamps,
                sample_count,
            )
        else:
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
