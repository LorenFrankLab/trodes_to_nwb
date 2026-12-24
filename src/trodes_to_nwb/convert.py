"""Main module for orchestrating the conversion of Trodes sessions to NWB format.

Handles file discovery, session grouping, parallel processing setup (optional),
calling conversion functions for different data types (ephys, position, DIOs, etc.),
and final NWB file writing and validation.
"""

import logging
from pathlib import Path

import nwbinspector
import pandas as pd
import yaml
from dask.distributed import Client
from hdmf.common.table import DynamicTable
from pynwb import NWBHDF5IO, NWBFile
from datetime import datetime

from trodes_to_nwb.convert_analog import add_analog_data
from trodes_to_nwb.convert_dios import add_dios
from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator, add_raw_ephys
from trodes_to_nwb.convert_intervals import add_epochs, add_sample_count
from trodes_to_nwb.convert_optogenetics import add_optogenetic_epochs, add_optogenetics
from trodes_to_nwb.convert_position import (
    add_associated_video_files,
    add_position,
    check_trodes_datafile,
    find_associated_video,
    find_camera_hw_sync,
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
    check_associated_files,
    initialize_nwb,
    load_metadata,
    prepare_associated_files,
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


# files read per epoch and placed on the time line of that epoch's .rec files
EPOCH_VIDEO_EXTENSIONS = [".videoPositionTracking", ".cameraHWSync", ".h264", ".mp4"]


def find_video_only_epochs(
    session: tuple[int, str], session_df: pd.DataFrame, all_files: pd.DataFrame
) -> pd.DataFrame:
    """Find the camera files of epochs that have no .rec file.

    Cameras may run without the .rec, so such an epoch is normal, but it has
    no interval or time base for its camera files, which are not converted.

    A misdated .rec is not normal: it is a .rec in the same folder as one of
    the epoch's camera files, with the same epoch and tag but another date or
    animal, whose own session has no camera files for that epoch and tag.

    Parameters
    ----------
    session : tuple[int, str]
        The session's (date, animal).
    session_df : pd.DataFrame
        The session's rows of the `get_file_info` table.
    all_files : pd.DataFrame
        Every row of the `get_file_info` table, before any ``query_expression``,
        searched for a misdated .rec.

    Returns
    -------
    pd.DataFrame
        The rows of ``session_df`` for camera files of epochs without a .rec,
        with a ``reason`` column.

    Raises
    ------
    ValueError
        If a misdated .rec is found for one of these epochs.
    """
    rec_epochs = session_df.epoch[session_df.file_extension == ".rec"]
    orphans = session_df[
        session_df.file_extension.isin(EPOCH_VIDEO_EXTENSIONS)
        & ~session_df.epoch.isin(rec_epochs)
    ]
    orphans = orphans.assign(reason="epoch has no .rec file")
    if orphans.empty:
        return orphans

    orphan_keys = set(zip(orphans.epoch, orphans.tag, orphans.full_path.map(_folder)))
    other = all_files[(all_files.date != session[0]) | (all_files.animal != session[1])]
    other_cameras = other[other.file_extension.isin(EPOCH_VIDEO_EXTENSIONS)]
    other_camera_keys = set(
        zip(
            other_cameras.date,
            other_cameras.animal,
            other_cameras.epoch,
            other_cameras.tag,
        )
    )
    misdated = [
        rec.full_path
        for rec in other[other.file_extension == ".rec"].itertuples()
        if (rec.epoch, rec.tag, _folder(rec.full_path)) in orphan_keys
        and (rec.date, rec.animal, rec.epoch, rec.tag) not in other_camera_keys
    ]
    if misdated:
        raise ValueError(
            f"Session {session}: epoch(s) "
            f"{sorted({int(epoch) for epoch in orphans.epoch})} have position or "
            "video files but no .rec file, and a .rec beside them has the same "
            "epoch and tag but a different date or animal. Rename it to match "
            "the session, or move it to another folder if it is not this "
            "session's:\n"
            + "\n".join(f"  {path}" for path in misdated)
            + "\nFiles without a .rec:\n"
            + "\n".join(f"  {path}" for path in orphans.full_path)
        )
    return orphans


def find_unconverted_camera_files(
    session_df: pd.DataFrame, metadata: dict
) -> pd.DataFrame:
    """Find camera files that would be converted but cannot be read or timed.

    A ``.videoPositionTracking`` file, or a video that the metadata lists, gets
    its times from its ``.cameraHWSync`` file and cannot be converted without
    it. Neither can be converted if the file that holds the tracking or the
    times cannot be read, e.g. because it was cut short while copying. Tracking
    files after an epoch's first are not converted either; they are left out
    here so that a second camera's tracking does not take the place of a first
    one that cannot be converted.

    Parameters
    ----------
    session_df : pd.DataFrame
        The session's rows of the `get_file_info` table, without the files of
        epochs that have no ``.rec`` file (see `find_video_only_epochs`).
    metadata : dict
        Session metadata; only ``associated_video_files`` is used.

    Returns
    -------
    pd.DataFrame
        The rows of ``session_df`` for these files, with a ``reason`` column.

    Raises
    ------
    FileNotFoundError
        If a listed video is not in ``session_df``.
    ValueError
        If more than one ``.cameraHWSync`` file matches.
    OSError
        If one of these files cannot be opened, which is for the user to fix.
    """
    tracking = session_df[session_df.file_extension == ".videoPositionTracking"]
    is_first = ~tracking.epoch.duplicated()
    reasons = {
        path: "position is converted from one .videoPositionTracking file per epoch"
        for path in tracking.full_path[~is_first]
    }
    videos = [
        find_associated_video(session_df, video["name"])
        for video in metadata.get("associated_video_files") or []
    ]
    for path in [*tracking.full_path[is_first], *videos]:
        try:
            hw_sync = find_camera_hw_sync(session_df, path)
        except FileNotFoundError:
            reasons[path] = "no matching .cameraHWSync file"
            continue
        if problem := _why_unreadable(hw_sync, ("PosTimestamp", "HWTimestamp")):
            reasons[hw_sync] = problem
            reasons[path] = f"no frame times: {Path(hw_sync).name} is unreadable"
    for path in tracking.full_path[is_first]:
        if problem := _why_unreadable(path, ("time", "xloc", "yloc")):
            reasons[path] = problem
    rows = session_df[session_df.full_path.isin(reasons.keys())]
    return rows.assign(reason=rows.full_path.map(reasons))


def _why_unreadable(path: str, fields: tuple[str, ...]) -> str | None:
    """Return why a camera file cannot be read, or None if it can."""
    try:
        check_trodes_datafile(path, fields)
    except ValueError as err:  # includes UnicodeDecodeError
        return f"unreadable: {err}".replace(path, Path(path).name)
    return None


def _drop_listed_videos(
    metadata: dict, session_df: pd.DataFrame, skipped_files: pd.DataFrame
) -> None:
    """Remove the videos in ``skipped_files`` from ``associated_video_files``.

    Each video is looked up in all of the session's files, ``session_df``, as it
    is when it is converted; among the skipped files alone, camera 1's name also
    matches camera 10's file.
    """
    skipped_paths = set(skipped_files.full_path)
    metadata["associated_video_files"] = [
        video
        for video in metadata.get("associated_video_files") or []
        if find_associated_video(session_df, video["name"]) not in skipped_paths
    ]


def _warn_task_epochs_without_rec(
    metadata: dict,
    session_df: pd.DataFrame,
    video_only: pd.DataFrame,
    logger: logging.Logger,
) -> None:
    """Warn if the metadata's tasks list epochs that have no .rec file.

    Epochs in ``video_only`` are left out: `add_skipped_files` names them.
    """
    task_epochs = {
        epoch for task in metadata.get("tasks") or [] for epoch in task["task_epochs"]
    }
    rec_epochs = set(session_df.epoch[session_df.file_extension == ".rec"])
    if missing := sorted(task_epochs - rec_epochs - set(video_only.epoch)):
        logger.warning(
            f"The metadata's tasks list epochs {missing}, which have no .rec file "
            "in this conversion, so the NWB file has no data for them. If they "
            "were recorded, check their file names."
        )


def _folder(path: str) -> str:
    return str(Path(path).parent)


def add_skipped_files(nwb_file: NWBFile, skipped_files: pd.DataFrame) -> None:
    """Record session files that were not converted, and warn.

    Writes ``processing/skipped_inputs/skipped_files``, a table with one row
    per file (``file_name``, ``epoch``, ``reason``).

    Parameters
    ----------
    nwb_file : NWBFile
        The NWB file being built.
    skipped_files : pd.DataFrame
        Rows of the `get_file_info` table for the files not converted, with a
        ``reason`` column.
    """
    if skipped_files.empty:
        return
    table = DynamicTable(
        name="skipped_files",
        description="Session files that were not converted, and why.",
    )
    table.add_column(name="file_name", description="Name of the file.")
    table.add_column(name="epoch", description="Epoch number in the file name.")
    table.add_column(name="reason", description="Why the file was not converted.")
    for row in skipped_files.itertuples():
        table.add_row(
            file_name=Path(row.full_path).name, epoch=int(row.epoch), reason=row.reason
        )
    nwb_file.create_processing_module(
        name="skipped_inputs", description="Session files that were not converted"
    ).add(table)
    logging.getLogger("convert").warning(
        "Not converting these files; they are listed in "
        "processing/skipped_inputs/skipped_files:\n"
        + "\n".join(
            f"  {row.full_path} ({row.reason})" for row in skipped_files.itertuples()
        )
    )


def check_session_inputs(session: tuple[int, str], session_df: pd.DataFrame) -> None:
    """Raise if a session lacks an input that its files or metadata require.

    Checks that the session has a ``.rec`` file and exactly one metadata file,
    and that the files in its ``associated_files`` exist.

    Parameters
    ----------
    session : tuple[int, str]
        The session's (date, animal).
    session_df : pd.DataFrame
        The session's rows of the `get_file_info` table.

    Raises
    ------
    ValueError
        If the session has no ``.rec`` file or does not have exactly one
        metadata file.
    FileNotFoundError
        If an associated file is missing.
    """
    if not (session_df.file_extension == ".rec").any():
        raise ValueError(
            f"Session {session} has no .rec file, so there is nothing to convert. "
            "If its .rec files are named with a different date or animal, rename "
            "them to match; otherwise leave the session out with "
            "`query_expression` or move its files out of `path`. Files:\n"
            + "\n".join(f"  {path}" for path in session_df.full_path)
        )

    metadata_paths = _get_file_paths(session_df, ".yml")
    if len(metadata_paths) != 1:
        raise ValueError(
            "There must be exactly one metadata file per session. Session "
            f"{session} has {len(metadata_paths)}. Files:\n"
            + "\n".join(f"  {path}" for path in session_df.full_path)
        )
    # read the file directly: load_metadata's schema validation runs later,
    # in _create_nwb, with the caller's device metadata
    with open(metadata_paths[0]) as stream:
        metadata = yaml.safe_load(stream)
    prepare_associated_files(metadata, metadata_paths[0])
    check_associated_files(metadata, metadata_paths[0])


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
    behavior_only : bool, optional
        Flag to indicate only behaviorsl data (no ephys) was collected in the rec
        files, by default False.

    """

    if not isinstance(path, Path):
        path = Path(path)

    # provide the included probe metadata files if none are provided
    if device_metadata_paths is None:
        device_metadata_paths = get_included_device_metadata_paths()

    if not path.exists():
        raise FileNotFoundError(f"Data path {path} does not exist")
    all_files = get_file_info(path)
    if all_files.empty:
        raise ValueError(f"No Trodes session files found in {path}")
    file_info = all_files

    if query_expression is not None:
        n_files = len(file_info)
        file_info = file_info.query(query_expression)
        if file_info.empty:
            raise ValueError(
                f"query_expression {query_expression!r} matched none of the "
                f"{n_files} session files found in {path}"
            )

    if n_workers > 1:

        def pass_func(args):
            session, session_df = args
            try:
                _create_nwb(
                    session,
                    session_df,
                    all_files,
                    header_reconfig_path,
                    device_metadata_paths,
                    output_dir,
                    video_directory,
                    convert_video,
                    fs_gui_dir,
                    disable_ptp,
                    behavior_only=behavior_only,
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
                all_files,
                header_reconfig_path,
                device_metadata_paths,
                output_dir,
                video_directory,
                convert_video,
                fs_gui_dir,
                disable_ptp,
                behavior_only=behavior_only,
            )


def _create_nwb(
    session: tuple[str, str, str],
    session_df: pd.DataFrame,
    all_files: pd.DataFrame,
    header_reconfig_path: Path | None = None,
    device_metadata_paths: list[Path] | None = None,
    output_dir: str = "/stelmo/nwb/raw",
    video_directory: str = "",
    convert_video: bool = False,
    fs_gui_dir: str = "",
    disable_ptp: bool = False,
    behavior_only: bool = False,
):
    # first, so a session with bad inputs fails before any .rec file is read
    video_only = find_video_only_epochs(session, session_df, all_files)
    check_session_inputs(session, session_df)
    session_files = session_df
    session_df = session_df[~session_df.full_path.isin(video_only.full_path)]

    # create loggers
    logger = setup_logger("convert", f"{session[1]}{session[0]}_convert.log")

    logger.info(f"Creating NWB file for session: {session}")
    rec_filepaths = _get_file_paths(session_df, ".rec")
    logger.info(f"\trec_filepaths: {rec_filepaths}")

    # check_session_inputs has checked there is exactly one
    metadata_filepath = _get_file_paths(session_df, ".yml")[0]
    logger.info(f"\tmetadata_filepath: {metadata_filepath}")
    metadata, device_metadata = load_metadata(
        metadata_filepath, device_metadata_paths=device_metadata_paths
    )
    _warn_task_epochs_without_rec(metadata, session_df, video_only, logger)
    _drop_listed_videos(metadata, session_files, video_only)
    unconverted = find_unconverted_camera_files(session_df, metadata)
    _drop_listed_videos(metadata, session_df, unconverted)
    session_df = session_df[~session_df.full_path.isin(unconverted.full_path)]
    skipped_files = pd.concat([video_only, unconverted])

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
    add_skipped_files(nwb_file, skipped_files)
    add_header_device(nwb_file, rec_header)
    # empty when every listed video is in a skipped epoch
    if metadata["associated_video_files"]:
        add_associated_video_files(
            nwb_file, metadata, session_df, video_directory, convert_video
        )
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
    if ptp_enabled:
        add_position(
            nwb_file,
            metadata,
            session_df,
        )
    else:
        add_position(
            nwb_file,
            metadata,
            session_df,
            ptp_enabled=ptp_enabled,
            rec_dci_timestamps=rec_dci_timestamps,
            sample_count=nwb_file.processing["sample_count"]
            .data_interfaces["sample_count"]
            .data,
        )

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
