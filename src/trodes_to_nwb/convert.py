"""Main module for orchestrating the conversion of Trodes sessions to NWB format.

Handles file discovery, session grouping, parallel processing setup (optional),
calling conversion functions for different data types (ephys, position, DIOs, etc.),
and final NWB file writing and validation.
"""

import logging
from pathlib import Path
from typing import Literal

import nwbinspector
import pandas as pd
from dask.distributed import Client
from pynwb import NWBHDF5IO
from datetime import datetime

from trodes_to_nwb.convert_analog import add_analog_data
from trodes_to_nwb.convert_dios import add_dios
from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator, add_raw_ephys
from trodes_to_nwb.convert_intervals import add_epochs, add_sample_count
from trodes_to_nwb.convert_optogenetics import add_optogenetic_epochs, add_optogenetics
from trodes_to_nwb.convert_position import (
    DEFAULT_PTP_OFFSET_WINDOW_S,
    RecClock,
    add_associated_video_files,
    add_camera_timing_fallback_intervals,
    add_position,
    get_camera_timing,
    has_camera_dio,
    raise_on_ptp_mismatch,
    report_camera_timing,
)
from trodes_to_nwb.convert_rec_header import (
    add_header_device,
    detect_ptp_from_header,
    make_hw_channel_map,
    make_ref_electrode_map,
    read_header,
    validate_yaml_header_electrode_map,
)
from trodes_to_nwb.convert_yaml import (
    add_acquisition_devices,
    add_associated_files,
    add_cameras,
    add_electrode_groups,
    add_subject,
    add_tasks,
    initialize_nwb,
    load_metadata,
)
from trodes_to_nwb.data_scanner import get_file_info
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO

NANOSECONDS_PER_SECOND = 1e9
MILLISECONDS_PER_SECOND = 1e3


def setup_logger(name_logfile: str, path_logfile: str) -> logging.Logger:
    """Sets up a logger for each function that outputs
    to the console and to a file

    Parameters
    ----------
    name_logfile : str
        Name of the logfile
    path_logfile : str
        Path to the logfile

    Returns
    -------
    logger : logging.Logger
        Logger object
    """
    logger = logging.getLogger(name_logfile)
    formatter = logging.Formatter(
        "%(asctime)s %(message)s", datefmt="%d-%b-%y %H:%M:%S"
    )
    fileHandler = logging.FileHandler(path_logfile, mode="w")
    fileHandler.setFormatter(formatter)
    streamHandler = logging.StreamHandler()
    streamHandler.setFormatter(formatter)

    logger.setLevel(logging.INFO)
    logger.addHandler(fileHandler)
    logger.addHandler(streamHandler)

    return logger


def get_included_device_metadata_paths() -> list[Path]:
    """Get the included probe metadata paths
    Returns
    -------
    device_metadata_paths : list[Path]
        List of probe metadata paths
    """
    package_dir = Path(__file__).parent.resolve()
    device_folder = package_dir / "device_metadata"
    return device_folder.rglob("*.yml")


def _get_file_paths(df: pd.DataFrame, file_extension: str) -> list[str]:
    """Get the file paths for a given file extension

    Parameters
    ----------
    df : pd.DataFrame
        File info for a given epoch
    file_extension : str
        File extension to get file paths for

    Returns
    -------
    file_paths : list[s
        File paths for the given file extension
    """
    return df.loc[df.file_extension == file_extension].full_path.to_list()


def check_file_timing(filepaths: list[str], logger: logging.Logger):
    """Check that the timing of the given files is consistent

    Parameters
    ----------
    filepaths : list[str]
        List of file paths to check
    logger : logging.Logger
        Logger object to log warnings and errors

    Raises
    ------
    ValueError
        If the timing of the files is not consistent or if files cannot be correctly parsed
    """
    if len(filepaths) == 0:
        return
    io_list = []
    for file in filepaths:
        io = SpikeGadgetsRawIO(
            file,
        )
        io.parse_header()
        io_list.append(io)
    sys_clock = [bool(io.sysClock_byte) for io in io_list]
    if not all(sys_clock) and any(sys_clock):
        raise ValueError(
            "Some files have sysClock_byte set in header and some do not. "
            + "Cannot determine timing consistency."
        )
    sys_clock = sys_clock[0]  # all values are the same so just take the first one
    start_times = []
    end_times = []
    for i, io in enumerate(io_list):
        st_time = (
            io.get_sys_clock(0, 1)[0] / NANOSECONDS_PER_SECOND
            if sys_clock
            else float(io.system_time_at_creation) / MILLISECONDS_PER_SECOND
        )
        if len(start_times) > 0 and st_time <= start_times[-1]:
            relation = "equal to" if st_time == start_times[-1] else "before"
            raise ValueError(
                f"Files are out of order: \n"
                + f"File {io._raw_memmap.filename} has start time "
                + f"({datetime.fromtimestamp(st_time)})"
                + f" that is {relation} the start time of"
                + f" {io_list[i-1]._raw_memmap.filename} "
                + f"({datetime.fromtimestamp(start_times[-1])})"
            )
        if len(end_times) > 0 and st_time < end_times[-1]:
            raise ValueError(
                "File times overlap: \n"
                + f"File {io._raw_memmap.filename} has start time "
                + f"({datetime.fromtimestamp(st_time)}) that is before the end time of "
                + f"{io_list[i-1]._raw_memmap.filename} "
                + f"({datetime.fromtimestamp(end_times[-1])})"
            )

        start_times.append(st_time)
        if not sys_clock:
            logger.warning(
                f"File {io._raw_memmap.filename} does not have sysClock_byte set in header."
            )
            continue
        en_time = (
            io.get_sys_clock(io._raw_memmap.shape[0] - 1, None)[0]
            / NANOSECONDS_PER_SECOND
        )
        if en_time - st_time < 0:
            raise ValueError(
                f"File {io._raw_memmap.filename} has inconsistent timing: \n"
                + f"start time ({datetime.fromtimestamp(st_time)}) is after "
                + f"end time ({datetime.fromtimestamp(en_time)})"
            )
        end_times.append(en_time)


def create_nwbs(
    path: Path,
    header_reconfig_path: Path | None = None,
    device_metadata_paths: list[Path] | None = None,
    output_dir: str = "/stelmo/nwb/raw",
    video_directory: str = "",
    convert_video: bool = False,
    fs_gui_dir: str = "",
    n_workers: int = 1,
    query_expression: str | None = None,
    disable_ptp: bool = False,
    behavior_only: bool = False,
    *,
    ptp_offset_window: tuple[float, float] = DEFAULT_PTP_OFFSET_WINDOW_S,
    on_ptp_mismatch: Literal["fallback", "raise"] = "fallback",
):
    """
    Convert SpikeGadgets data to NWB format.

    Parameters
    ----------
    path : Path
        Path to the SpikeGadgets data file.
    header_reconfig_path : Path, optional
        Path to the header reconfiguration file, by default None.
    device_metadata_paths : list[Path], optional
        List of paths to the device metadata files, by default None.
    output_dir : str, optional
        Output directory for the NWB files, by default "/stelmo/nwb/raw".
    video_directory : str, optional
        Directory containing the video files, by default "".
    convert_video : bool, optional
        Whether to convert the video files, by default False.
    fs_gui_dir : str, optional
        Optional alternative directory to find optogenetic files, by default "".
    n_workers : int, optional
        Number of workers to use for parallel processing, by default 1.
    query_expression : str, optional
        Pandas query expression to filter the data, by default None.
        e.g. "animal == 'sample' and epoch == 1"
        See https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.query.html.
    disable_ptp : bool, optional
        Blocks use of ptp timestamps regardless of rec header, by default False.
        Without PTP, camera frames are aligned with the camera DIO channel
        (a ``behavioral_events`` entry whose name contains "camera ticks"). A
        session without one cannot time its cameras to within 1 ms (by their
        arrival at the recording computer they would be 40-100 ms late), so
        their position is not written and their video files are copied (or
        converted) but not added to the NWB file. Each such camera file is
        logged as one warning and listed in
        ``nwbfile.intervals["camera_timing_fallback"]`` with reason
        ``"no_camera_dio"`` and method ``"untimed"``.
    behavior_only : bool, optional
        Flag to indicate only behaviorsl data (no ephys) was collected in the rec
        files, by default False.
    ptp_offset_window : tuple[float, float], optional
        With PTP, the ``(min, max)`` difference in seconds between a camera
        frame's camera clock time and its arrival time at the recording
        computer (the .rec file's raw SysClock at the frame's packet, on the
        same host clock as PTP camera time) for the camera clock to count as
        on PTP time, by default ``(-0.25, 0.10)``. The header's PTP flag does
        not mean the camera clock was on PTP time, so every frame is checked.
        The arrival time compared is de-jittered: each camera file is split
        into camera clock segments where its camera clock is discontinuous
        (PTP lock or unlock steps the clock, so the state can only change
        there), or where the difference steps by more than 30 ms and stays
        there for more than 5 s (a clock step hidden by an acquisition stall,
        or a step of the .rec time base), and the difference is taken from a
        straight line fitted to each segment's arrival times against its camera
        clock, robust to late arrivals. Frames delivered late to the computer, or whose arrival
        time is unknown because the stream stopped or stalled (every frame of a
        run sharing one PosTimestamp, the first included), therefore do not
        count as off PTP time. Frames with no known arrival time (outside
        the .rec recording) keep their camera clock times unchecked, or, in
        1970, get no times; so do frames that arrive late for up to 60 s until
        the camera stops, or from its start. Frames that are not on PTP time (camera clock
        in 1970 or outside this window) are timed from the .rec clock: their
        segment's line plus the camera's latency (the median difference of
        the frames on PTP time in the nearest segment), typically within 1 ms and up to about
        5 ms where the camera's latency drifts. A camera file with too few
        frames on PTP time to estimate its latency is untimed: by the line
        alone its frames would be 40-100 ms late, so its position is not
        written and its video file is copied (or converted) but not added to
        the NWB file. These frames are listed in
        ``nwbfile.intervals["camera_timing_fallback"]`` and noted in the
        descriptions of the camera's position and video series. On
        2,733 lab camera files with a steady offset, 2,615 form one band from
        0 to -200 ms (frame-arrival lag; peak -40 to -60 ms, median spread
        within a file 3 ms); no file falls between -200 and -300 ms, and the
        rest are 0.5 s to hours off (91) or more than +20 ms ahead (23). The
        upper bound leaves room for jitter above zero; a positive offset of
        more than a few tens of ms is physically impossible as latency.
    on_ptp_mismatch : {"fallback", "raise"}, optional
        What to do with PTP camera files whose camera clock is not on PTP time
        for some frames, by default ``"fallback"``: time those frames from the
        .rec clock as described above and log one warning per camera file.
        ``"raise"`` checks all camera files of a session and then raises one
        error listing every affected file, before copying any video or writing
        the NWB file.
    """

    if on_ptp_mismatch not in ("fallback", "raise"):
        raise ValueError(
            f"on_ptp_mismatch must be 'fallback' or 'raise', not {on_ptp_mismatch!r}"
        )
    if not isinstance(path, Path):
        path = Path(path)

    # provide the included probe metadata files if none are provided
    if device_metadata_paths is None:
        device_metadata_paths = get_included_device_metadata_paths()

    file_info = get_file_info(path)

    if query_expression is not None:
        file_info = file_info.query(query_expression)

    if n_workers > 1:

        def pass_func(args):
            session, session_df = args
            try:
                _create_nwb(
                    session,
                    session_df,
                    header_reconfig_path,
                    device_metadata_paths,
                    output_dir,
                    video_directory,
                    convert_video,
                    fs_gui_dir,
                    disable_ptp,
                    behavior_only=behavior_only,
                    ptp_offset_window=ptp_offset_window,
                    on_ptp_mismatch=on_ptp_mismatch,
                )
                return True
            except Exception as e:
                print(session, e)
                return e

        # initialize the workers
        client = Client(threads_per_worker=20, n_workers=n_workers)
        # run conversion for each animal and date
        argument_list = list(file_info.groupby(["date", "animal"]))
        futures = client.map(pass_func, argument_list)
        # print out error results
        for args, future in zip(argument_list, futures, strict=True):
            result = future.result()
            if result is not True:
                print(args, result)

    else:
        for session, session_df in file_info.groupby(["date", "animal"]):
            _create_nwb(
                session,
                session_df,
                header_reconfig_path,
                device_metadata_paths,
                output_dir,
                video_directory,
                convert_video,
                fs_gui_dir,
                disable_ptp,
                behavior_only=behavior_only,
                ptp_offset_window=ptp_offset_window,
                on_ptp_mismatch=on_ptp_mismatch,
            )


def _create_nwb(
    session: tuple[str, str, str],
    session_df: pd.DataFrame,
    header_reconfig_path: Path | None = None,
    device_metadata_paths: list[Path] | None = None,
    output_dir: str = "/stelmo/nwb/raw",
    video_directory: str = "",
    convert_video: bool = False,
    fs_gui_dir: str = "",
    disable_ptp: bool = False,
    behavior_only: bool = False,
    *,
    ptp_offset_window: tuple[float, float] = DEFAULT_PTP_OFFSET_WINDOW_S,
    on_ptp_mismatch: Literal["fallback", "raise"] = "fallback",
):
    # create loggers
    logger = setup_logger("convert", f"{session[1]}{session[0]}_convert.log")

    logger.info(f"Creating NWB file for session: {session}")
    rec_filepaths = _get_file_paths(session_df, ".rec")
    logger.info(f"\trec_filepaths: {rec_filepaths}")
    check_file_timing(rec_filepaths, logger)

    logger.info("CREATING REC DATA ITERATORS")
    # make generic rec file data chunk iterator to pass to functions
    rec_dci = RecFileDataChunkIterator(
        rec_filepaths,
        interpolate_dropped_packets=False,
        stream_id="ECU_analog" if behavior_only else "trodes",
        behavior_only=behavior_only,
    )
    rec_dci_timestamps = (
        rec_dci.timestamps
    )  # pass these when creating other non-interpolated rec iterators to save time

    rec_header = read_header(rec_filepaths[0])
    reconfig_header = rec_header
    if header_reconfig_path is not None:
        reconfig_header = read_header(header_reconfig_path)

    metadata_filepaths = _get_file_paths(session_df, ".yml")
    if len(metadata_filepaths) != 1:
        try:
            raise ValueError("There must be exactly one metadata file per session")
        except ValueError as e:
            logger.exception("ERROR:")
            raise e
    else:
        metadata_filepaths = metadata_filepaths[0]
    logger.info(f"\tmetadata_filepath: {metadata_filepaths}")

    metadata, device_metadata = load_metadata(
        metadata_filepaths, device_metadata_paths=device_metadata_paths
    )

    logger.info("CREATING HARDWARE MAPS")
    # test that yaml and headder are compatible hardware maps
    validate_yaml_header_electrode_map(
        metadata, reconfig_header.find("SpikeConfiguration")
    )
    # make necessary maps for ephys channels
    hw_channel_map = make_hw_channel_map(
        metadata, reconfig_header.find("SpikeConfiguration")
    )
    ref_electrode_map = make_ref_electrode_map(
        metadata, reconfig_header.find("SpikeConfiguration")
    )
    logger.info("CREATING METADATA ENTRIES")
    # make the nwbfile with the basic entries
    nwb_file = initialize_nwb(metadata, first_epoch_config=rec_header)
    add_subject(nwb_file, metadata)
    add_cameras(nwb_file, metadata)
    add_acquisition_devices(nwb_file, metadata)
    add_tasks(nwb_file, metadata)
    add_associated_files(nwb_file, metadata)
    add_header_device(nwb_file, rec_header)
    add_optogenetics(nwb_file, metadata, device_metadata)

    if not behavior_only:
        add_electrode_groups(
            nwb_file, metadata, device_metadata, hw_channel_map, ref_electrode_map
        )
        logger.info("ADDING EPHYS DATA")
        # add rec file data
        map_row_ephys_data_to_row_electrodes_table = list(
            range(len(nwb_file.electrodes))
        )  # TODO: Double check this
        add_raw_ephys(
            nwb_file,
            rec_filepaths,
            map_row_ephys_data_to_row_electrodes_table,
            metadata,
        )
    logger.info("ADDING DIO DATA")
    add_dios(nwb_file, rec_filepaths, metadata)
    logger.info("ADDING ANALOG DATA")
    add_analog_data(
        nwb_file,
        rec_filepaths,
        timestamps=rec_dci_timestamps,
        behavior_only=behavior_only,
    )
    logger.info("ADDING SAMPLE COUNTS")
    add_sample_count(nwb_file, rec_dci)
    logger.info("ADDING EPOCHS")
    add_epochs(
        nwbfile=nwb_file,
        session_df=session_df,
        neo_io=rec_dci.neo_io,
    )
    add_optogenetic_epochs(nwb_file, metadata, fs_gui_dir)
    logger.info("ADDING POSITION")
    # add position
    ptp_enabled = False if disable_ptp else detect_ptp_from_header(rec_header)
    sample_count = (
        nwb_file.processing["sample_count"].data_interfaces["sample_count"].data
    )
    camera_timing = None
    if ptp_enabled or not has_camera_dio(nwb_file):
        # position and video use these frame times of each camera file; without
        # PTP or camera DIO, no frame has a time
        camera_timing = get_camera_timing(
            metadata,
            session_df,
            RecClock(rec_dci.neo_io, sample_count, rec_dci_timestamps),
            ptp_offset_window,
            ptp=ptp_enabled,
        )
        # strict mode raises here, before any position or video is added or
        # any video is copied
        if ptp_enabled and on_ptp_mismatch == "raise":
            raise_on_ptp_mismatch(camera_timing)
    add_position(
        nwb_file,
        metadata,
        session_df,
        ptp_enabled=ptp_enabled,
        rec_dci_timestamps=rec_dci_timestamps,
        sample_count=sample_count,
        camera_timing=camera_timing,
    )
    # without PTP, video timestamps are aligned with the epochs and camera DIO
    # above, if any
    add_associated_video_files(
        nwb_file,
        metadata,
        session_df,
        video_directory,
        convert_video,
        ptp_enabled=ptp_enabled,
        rec_dci_timestamps=rec_dci_timestamps,
        sample_count=sample_count,
        camera_timing=camera_timing,
    )
    if camera_timing is not None:
        add_camera_timing_fallback_intervals(nwb_file, camera_timing, ptp_offset_window)
    if ptp_enabled:
        report_camera_timing(camera_timing, logger)

    # write file
    output_path = Path(f"{output_dir}/{session[1]}{session[0]}.nwb")
    logger.info(f"WRITING: {output_path}")
    with NWBHDF5IO(output_path, "w") as io:
        io.write(nwb_file)

    # run NWB Inspector to validate file for best practices before upload to DANDI
    logger.info("RUNNING NWB INSPECTOR")
    _inspect_nwb(output_path, logger)

    logger.info("DONE")

    return output_path


def _inspect_nwb(nwbfile_path: Path, logger: logging.Logger):
    """Run the resulting NWB file through the NWB Inspector to ensure it passes validation checks
    required for upload to the DANDI archive."""
    # this may take some time
    messages = list(
        nwbinspector.inspect_nwbfile(
            nwbfile_path=nwbfile_path, config=nwbinspector.load_config("dandi")
        )
    )
    logger.info("NWB Inspector output:")
    logger.info(messages)
    formatted_messages = nwbinspector.format_messages(messages=messages)
    report_file_path = (
        nwbfile_path.parent / f"{nwbfile_path.stem}_nwbinspector_report.txt"
    )
    nwbinspector.save_report(
        report_file_path=report_file_path,
        formatted_messages=formatted_messages,
        overwrite=True,
    )
    logger.info(
        f"NWB Inspector report saved to {str(Path(report_file_path).absolute())}!"
    )

    flagged_error_levels = [
        nwbinspector.Importance.ERROR,
        nwbinspector.Importance.BEST_PRACTICE_VIOLATION,
        nwbinspector.Importance.CRITICAL,
    ]
    critical_errors = list(
        filter(lambda x: x.importance in flagged_error_levels, messages)
    )
    if critical_errors:
        print(
            f"NWB Inspector found the following {len(critical_errors)} critical errors:"
        )
        formatted_critical_errors = nwbinspector.format_messages(
            messages=critical_errors
        )
        nwbinspector.print_to_console(formatted_messages=formatted_critical_errors)
    else:
        print("NWB Inspector found 0 critical errors")

    best_practice_violations = list(
        filter(
            lambda x: x.importance == nwbinspector.Importance.BEST_PRACTICE_VIOLATION,
            messages,
        )
    )
    print(
        f"NWB Inspector found {len(best_practice_violations)} best practice violations"
    )

    best_practice_suggestions = list(
        filter(
            lambda x: x.importance == nwbinspector.Importance.BEST_PRACTICE_SUGGESTION,
            messages,
        )
    )
    print(
        f"NWB Inspector found {len(best_practice_suggestions)} best practice suggestions"
    )

    print(
        f"Please see {str(Path(report_file_path).absolute())} for the full NWB Inspector report"
    )
