"""Check PTP camera timing of recordings without converting them.

Runs the same per-frame check as :func:`trodes_to_nwb.convert.create_nwbs` on
each epoch's .rec and .cameraHWSync files and reports, per camera file, which
frames conversion would time from the .rec clock. Optionally compares the
result with the video timestamps of an already converted NWB file.
"""

import logging
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from trodes_to_nwb.convert import check_file_timing
from trodes_to_nwb.convert_position import (
    DEFAULT_PTP_OFFSET_WINDOW_S,
    CameraTiming,
    RecClock,
    _get_camera_timing,
    _get_epoch_filepaths,
    get_position_timestamps,
    read_trodes_datafile,
)
from trodes_to_nwb.convert_rec_header import detect_ptp_from_header, read_header
from trodes_to_nwb.data_scanner import get_file_info
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO

CAMERA_TIMING_CHECK_COLUMNS = [
    "epoch",
    "camera_file",
    "n_frames",
    "n_bad",
    "bad_seconds",
    "n_stretches",
    "latency",
    "latency_vs_session_median",
    "reason",
    "action",
    "max_abs_offset",
    "error",
]
NWB_DIFFERENCE_COLUMNS = ["nwb_max_abs_difference", "nwb_max_abs_difference_video"]


def _stored_video_timestamps(nwb_path: Path) -> dict[str, np.ndarray]:
    """Video timestamps of a converted NWB file, keyed by video series name.

    Read with h5py, not pynwb: an NWB file written with newer versions of its
    extensions than the ones installed cannot be read with pynwb, and only
    the timestamps are needed.
    """
    with h5py.File(nwb_path, "r") as nwb_file:
        videos = nwb_file.get("processing/video_files/video")
        if videos is None:
            return {}
        return {name: videos[name]["timestamps"][:] for name in videos}


def _rec_clock(rec_filepaths: list[str]) -> RecClock:
    """The .rec clock of .rec files, as conversion builds it for a session.

    Only the packets' Trodes timestamps and SysClock are read, so this works
    for .rec files with and without ephys alike.

    Parameters
    ----------
    rec_filepaths : list[str]
        The .rec files (e.g. an epoch's) in session order.

    Returns
    -------
    RecClock
    """
    neo_io = [
        SpikeGadgetsRawIO(filename=filepath, interpolate_dropped_packets=False)
        for filepath in rec_filepaths
    ]
    for io in neo_io:
        io.parse_header()
    # as add_sample_count does for conversion; this reads every packet
    sample_count = np.concatenate(
        [io.get_analogsignal_timestamps(0, None) for io in neo_io]
    )
    # the converter's timestamps (RecFileDataChunkIterator): SysClock regressed
    # on the Trodes counter per file, or without SysClock the counter at the
    # header sampling rate; this reads SysClock of every packet too
    rec_timestamps = np.concatenate(
        [
            (
                io.get_regressed_systime(0, None)
                if io.sysClock_byte
                else io.get_systime_from_trodes_timestamps(0, None)
            )
            for io in neo_io
        ]
    )
    return RecClock(neo_io, sample_count, rec_timestamps)


def _nwb_differences(
    camera_file: str,
    timing: CameraTiming | None,
    position_frames: np.ndarray | None,
    stored_timestamps: dict[str, np.ndarray] | None,
) -> dict[str, float]:
    """Largest |stored - new| video timestamp of a camera file.

    The video series is matched by name: ``{stem}.videoTimeStamps.cameraHWSync``
    goes with ``{stem}.h264`` or ``{stem}.mp4``, as conversion names them.

    Parameters
    ----------
    camera_file : str
        The .cameraHWSync file name.
    timing : CameraTiming or None
        The file's timing; None if its frames cannot be timed.
    position_frames : np.ndarray of int, shape (n_position_frames,), or None
        The frames position uses; None if unknown.
    stored_timestamps : dict[str, np.ndarray] or None
        The NWB file's video timestamps, keyed by video series name; None
        without an NWB file.

    Returns
    -------
    dict[str, float]
        Empty without an NWB file; otherwise keyed by
        ``NWB_DIFFERENCE_COLUMNS``: ``nwb_max_abs_difference``, over
        the frames position uses (after the timing pause), NaN if those are
        unknown; ``nwb_max_abs_difference_video``, over all frames. Both are
        NaN without timing or if there is no single matching video series of
        the same length.
    """
    if stored_timestamps is None:
        return {}
    differences = dict.fromkeys(NWB_DIFFERENCE_COLUMNS, np.nan)
    if timing is None:
        return differences
    frame_timestamps = timing.frame_timestamps
    logger = logging.getLogger("convert")
    stem = camera_file.split(".videoTimeStamps", maxsplit=1)[0]
    matches = [name for name in stored_timestamps if name.rsplit(".", 1)[0] == stem]
    if len(matches) != 1:
        logger.warning(
            f"{camera_file}: no single video series in the NWB file to compare"
        )
        return differences
    stored = stored_timestamps[matches[0]]
    if len(stored) != len(frame_timestamps):
        logger.warning(
            f"{camera_file}: the NWB file's video {matches[0]} has {len(stored)} "
            f"timestamps, but the camera file has {len(frame_timestamps)} frames"
        )
        return differences
    difference = np.abs(stored - frame_timestamps)
    if len(difference):
        differences["nwb_max_abs_difference_video"] = float(difference.max())
    if position_frames is not None and len(position_frames):
        differences["nwb_max_abs_difference"] = float(difference[position_frames].max())
    return differences


def check_camera_timing(
    path: Path | str,
    query_expression: str | None = None,
    ptp_offset_window: tuple[float, float] = DEFAULT_PTP_OFFSET_WINDOW_S,
    nwb_path: Path | str | None = None,
) -> pd.DataFrame:
    """Check the PTP camera timing of recordings without converting them.

    Finds the recordings in ``path`` as :func:`trodes_to_nwb.convert.create_nwbs`
    does and, for each epoch with a .rec file whose header enables PTP, checks
    every frame of each .cameraHWSync file against its arrival time (the .rec
    raw SysClock), per camera clock segment and de-jittered, and finds the
    timing pause, exactly as conversion does.
    Nothing is written. Sessions without PTP are skipped: conversion aligns
    their cameras to the camera DIO ticks. .rec files with and without ephys
    are both read.

    Only the .rec files of epochs with a .cameraHWSync file are read, but each
    of those is read in full (the Trodes timestamp and SysClock of every
    packet, in two passes), which takes about as long as copying it once, or
    twice that if the file does not fit in free memory. For large sessions, or slow
    network storage, select epochs with ``query_expression``, e.g.
    ``"animal == 'beans' and date == 20230622 and epoch in [2, 4]"``.

    Parameters
    ----------
    path : Path or str
        Folder with the recordings, as for ``create_nwbs``.
    query_expression : str, optional
        Pandas query on the files found, as for ``create_nwbs``, e.g.
        ``"animal == 'sample' and epoch == 1"``.
    ptp_offset_window : tuple[float, float], optional
        The ``(min, max)`` de-jittered camera clock minus arrival time in
        seconds of a frame on PTP time, as for ``create_nwbs``; by default
        ``(-0.25, 0.10)``.
    nwb_path : Path or str, optional
        An NWB file already converted from these recordings (one session).
        Adds the columns ``nwb_max_abs_difference`` and
        ``nwb_max_abs_difference_video``, see Returns. Only its video
        timestamps are read (with h5py).

    Returns
    -------
    pd.DataFrame, shape (n_camera_files, 11 or 13)
        One row per camera file:

        - ``epoch``, ``camera_file`` (.cameraHWSync file name);
        - ``n_frames``: frames in the file;
        - ``n_bad``: frames whose camera clock is not on PTP time;
        - ``bad_seconds``: total duration of the stretches of frames
          conversion times from the .rec clock;
        - ``n_stretches``: number of those stretches;
        - ``latency``: median de-jittered offset (seconds; see
          ``max_abs_offset``) of the comparable frames on PTP time, NaN if
          none;
        - ``latency_vs_session_median``: ``latency`` minus the median
          ``latency`` of the session's camera files (seconds), NaN if fewer
          than two of them have one. The window is wide (latencies across the
          lab span about 0 to -200 ms), so a camera whose clock is off by a
          fraction of it passes the check; within a session the cameras
          usually agree to a few ms, so such a file stands out here;
        - ``reason``: ``"clock_1970"``, ``"clock_offset"``, both
          (comma-separated) or ``""``;
        - ``action``: ``"none"``, ``"partial_fallback"`` (those frames get
          their fitted arrival time plus the latency), ``"untimed"`` (no
          frame gets a time: too few frames on PTP time to estimate the
          latency, or every frame in 1970 without an arrival time; conversion
          writes no position for the file and copies its video without
          adding it), ``"not_checked"`` (no frame has a .rec arrival time,
          e.g. the epoch has no .rec file; the camera clock is kept
          unchecked) or ``"error"`` (the frames cannot be timed; see
          ``error``);
        - ``max_abs_offset``: largest absolute de-jittered offset (seconds)
          over all frames: the camera clock minus the line fitted to its camera
          clock segment's arrival times (see
          :func:`trodes_to_nwb.convert_position.compute_ptp_offsets`), not the
          raw camera clock minus each frame's arrival time, so late deliveries
          and frames in a .rec gap do not raise it;
        - ``error``: the error conversion would raise for this camera file
          (e.g. no timing pause) or for the session's .rec files of epochs
          with a camera file (e.g. out of order, or some without SysClock;
          then the frames are not timed), or ``""``;
        - ``nwb_max_abs_difference``: only with ``nwb_path``; the largest
          absolute difference in seconds between the NWB file's video
          timestamps and the times conversion writes now, over the frames
          position uses (those after the timing pause, without Trodes
          timestamp repeats); NaN if the pause is not found;
        - ``nwb_max_abs_difference_video``: the same over all frames of the
          video.

    Raises
    ------
    ValueError
        If ``nwb_path`` is given and the files found are from more than one
        session.
    """
    file_info = get_file_info(Path(path))
    if query_expression is not None:
        file_info = file_info.query(query_expression)
    sessions = list(file_info.groupby(["date", "animal"]))
    if nwb_path is not None and len(sessions) != 1:
        raise ValueError(
            f"nwb_path is one NWB file, but {len(sessions)} sessions were found in "
            f"{path}; select one with query_expression"
        )
    stored_timestamps = (
        _stored_video_timestamps(Path(nwb_path)) if nwb_path is not None else None
    )

    logger = logging.getLogger("convert")
    rows, row_session = [], []
    for session_ind, (session, session_df) in enumerate(sessions):
        is_rec = session_df.file_extension == ".rec"
        if not is_rec.any():
            continue
        if not detect_ptp_from_header(
            read_header(session_df[is_rec].full_path.iloc[0])
        ):
            logger.info(f"{session}: PTP not enabled in the .rec header; skipped")
            continue
        camera_files = session_df[session_df.file_extension == ".cameraHWSync"]
        # only the .rec files of epochs with cameras, in session order; as
        # conversion, first check their order and SysClock (if that raises,
        # every camera file's row gets the error)
        session_error = ""
        try:
            check_file_timing(
                session_df[
                    is_rec & session_df.epoch.isin(camera_files.epoch)
                ].full_path.to_list(),
                logger,
            )
        except ValueError as timing_error:
            session_error = str(timing_error)

        # one epoch's .rec clock at a time
        rec_clock, clock_epoch = None, None
        for camera in camera_files.sort_values("full_path").itertuples():
            camera_file = Path(camera.full_path).name
            timing, error, position_frames = None, session_error, None
            if not session_error:
                try:
                    epoch_rec_filepaths = _get_epoch_filepaths(
                        session_df, camera.epoch, ".rec"
                    )
                    if epoch_rec_filepaths and camera.epoch != clock_epoch:
                        # free the previous epoch's clock before reading the next
                        rec_clock = clock_epoch = None
                        rec_clock = _rec_clock(epoch_rec_filepaths)
                        clock_epoch = camera.epoch
                    # the same steps as conversion: time the frames (raises if
                    # they cannot be timed, e.g. times go backwards; an epoch
                    # without a .rec file keeps the camera clock unchecked) ...
                    timing = _get_camera_timing(
                        camera.full_path,
                        read_trodes_datafile(camera.full_path)["data"],
                        rec_clock=rec_clock,
                        epoch_slice=(
                            rec_clock.epoch_slice(epoch_rec_filepaths)
                            if epoch_rec_filepaths
                            else None
                        ),
                        offset_window=ptp_offset_window,
                    )
                    # ... then position, including the timing pause (raises if
                    # it is not found; the frames are timed anyway), unless no
                    # frame has a time: conversion writes no position then
                    if not timing.is_untimed:
                        position_df = get_position_timestamps(
                            camera.full_path,
                            ptp_enabled=True,
                            camera_timing={camera.full_path: timing},
                        )
                        position_frames = position_df["video_frame_ind"].to_numpy()
                except ValueError as conversion_error:
                    error = str(conversion_error)
            row = {
                "epoch": camera.epoch,
                "camera_file": camera_file,
                **(
                    {
                        "n_frames": len(timing.frame_timestamps),
                        "n_bad": timing.n_bad,
                        "bad_seconds": timing.fallback_seconds,
                        "n_stretches": timing.n_stretches,
                        "latency": timing.latency,
                        "reason": ",".join(sorted(set(timing.fallback_runs.reason))),
                        "action": timing.action,
                        "max_abs_offset": timing.max_abs_offset,
                    }
                    if timing is not None
                    else {
                        "n_frames": np.nan,
                        "n_bad": np.nan,
                        "bad_seconds": np.nan,
                        "n_stretches": np.nan,
                        "latency": np.nan,
                        "reason": "",
                        "action": "error",
                        "max_abs_offset": np.nan,
                    }
                ),
                "error": error,
            }
            row |= _nwb_differences(
                camera_file, timing, position_frames, stored_timestamps
            )
            rows.append(row)
            row_session.append(session_ind)
    columns = CAMERA_TIMING_CHECK_COLUMNS + (
        NWB_DIFFERENCE_COLUMNS if nwb_path is not None else []
    )
    report = pd.DataFrame(rows, columns=columns)
    session_latency = report.latency.groupby(np.array(row_session, dtype=int))
    report["latency_vs_session_median"] = report.latency - session_latency.transform(
        "median"
    ).where(session_latency.transform("count") >= 2)
    return report
