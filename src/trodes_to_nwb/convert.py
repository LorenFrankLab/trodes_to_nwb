"""Main module for orchestrating the conversion of Trodes sessions to NWB format.

Handles file discovery, session grouping, parallel processing setup (optional),
calling conversion functions for different data types (ephys, position, DIOs, etc.),
and final NWB file writing and validation.
"""

import functools
import logging
import os
import tempfile
import uuid
import warnings
from pathlib import Path

import nwbinspector
import pandas as pd
from dask.distributed import Client
from pynwb import NWBHDF5IO, NWBFile
from datetime import datetime

from trodes_to_nwb.convert_analog import add_analog_data
from trodes_to_nwb.convert_dios import add_dios
from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator, add_raw_ephys
from trodes_to_nwb.convert_intervals import add_epochs, add_sample_count
from trodes_to_nwb.convert_optogenetics import add_optogenetic_epochs, add_optogenetics
from trodes_to_nwb.convert_position import add_associated_video_files, add_position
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
    # Return a list, not the rglob generator: callers reuse it across sessions
    # (a generator is exhausted after the first) and dask must pickle it for
    # n_workers > 1 (issue #141).
    return list(device_folder.rglob("*.yml"))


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
    overwrite: bool = False,
    strict: bool = True,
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
    overwrite : bool, optional
        Replace existing output ``.nwb`` files, by default False.
    strict : bool, optional
        If True (default), stop the conversion of a session when its metadata
        fails schema validation or when NWB Inspector reports DANDI-blocking
        issues (ERROR/CRITICAL/pynwb-validation). If False, log those problems and write
        the file anyway (the previous behavior).

    Raises
    ------
    NotADirectoryError
        If ``output_dir`` exists but is not a directory.
    PermissionError
        If ``output_dir`` cannot be created or written to. Checked before any
        session is converted.
    FileExistsError
        If any session's output ``.nwb`` file already exists and ``overwrite``
        is False. Checked before any session is converted; lists every
        existing file.
    RuntimeError
        If any session fails to convert. Successful sessions are still written;
        the error summarizes every failed session (it does not abort on the
        first failure). A failed session leaves no ``.nwb`` file behind. If a
        session's output file is created by someone else while it converts and
        ``overwrite`` is False, that session fails with a chained
        ``FileExistsError`` instead of replacing the file.

    Notes
    -----
    Each session is written to a hidden temporary file in ``output_dir``
    (``.<name>.nwb.<id>.partial``) and moved to its final name only once the
    write has succeeded. A temporary file can remain only if the process is
    killed mid-write; it is safe to delete.

    """

    if not isinstance(path, Path):
        path = Path(path)

    # provide the included probe metadata files if none are provided, and
    # materialize to a list so it can be reused across sessions and pickled for
    # dask workers (a generator would be exhausted / unpicklable -- issue #141).
    if device_metadata_paths is None:
        device_metadata_paths = get_included_device_metadata_paths()
    device_metadata_paths = list(device_metadata_paths)

    file_info = get_file_info(path)

    if query_expression is not None:
        file_info = file_info.query(query_expression)

    logger = logging.getLogger("convert")
    sessions = list(file_info.groupby(["date", "animal"]))

    # Fail before a (possibly hours-long) conversion, not after it. mkdir alone
    # succeeds on an existing read-only directory, so probe with a real file.
    if Path(output_dir).exists() and not Path(output_dir).is_dir():
        raise NotADirectoryError(f"Output directory is not a directory: {output_dir}")
    try:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output_dir, prefix=".write_probe_"):
            pass
    except OSError as e:
        raise PermissionError(f"Output directory is not writable: {output_dir}") from e

    if not overwrite:
        existing = [
            output_path
            for session, _ in sessions
            if (output_path := _output_path(output_dir, session)).exists()
        ]
        if existing:
            raise FileExistsError(
                "Output file(s) already exist; pass overwrite=True to create_nwbs "
                "to replace them:\n" + "\n".join(f"  - {p}" for p in existing)
            )
    session_kwargs = dict(
        header_reconfig_path=header_reconfig_path,
        device_metadata_paths=device_metadata_paths,
        output_dir=output_dir,
        video_directory=video_directory,
        convert_video=convert_video,
        fs_gui_dir=fs_gui_dir,
        disable_ptp=disable_ptp,
        behavior_only=behavior_only,
        overwrite=overwrite,
        strict=strict,
    )

    if n_workers > 1:
        # _convert_session is a module-level function (not a closure) so dask can
        # serialize it; a closure defined here "cannot be deterministically
        # hashed" by recent distributed, so n_workers > 1 failed outright (#141).
        # Use the Client as a context manager so the implicit LocalCluster is torn
        # down and a teardown error can't mask a real failure.
        with Client(threads_per_worker=20, n_workers=n_workers) as client:
            convert = functools.partial(_convert_session, **session_kwargs)
            futures = client.map(convert, sessions)
            # Resolve each future individually. A worker that dies hard (OOM kill,
            # segfault in the Neo/HDF5 C stack) never returns a tuple and makes
            # `.result()` raise; catch it so that session becomes an explicit
            # failure entry instead of a gather-level exception that would discard
            # every other session's result.
            results = []
            for session_item, future in zip(sessions, futures, strict=True):
                session = session_item[0]
                try:
                    results.append(future.result())
                except Exception as e:
                    logger.exception(f"Worker died for session {session}")
                    # Also reached if the session's exception could not be
                    # unpickled on the client.
                    died = RuntimeError(
                        "worker died or its result could not be unpickled: "
                        f"{type(e).__name__}: {e}"
                    )
                    died.__cause__ = e
                    results.append((session, died))
    else:
        results = [
            _convert_session(session_item, **session_kwargs)
            for session_item in sessions
        ]

    # Aggregate per-session outcomes. A failed session yields (session, error)
    # rather than (parallel) being swallowed by a print or (serial) aborting the
    # whole batch -- surface every failure together and fail loudly.
    failures = [result for result in results if result is not None]
    if failures:
        n_succeeded = len(sessions) - len(failures)
        summary = "\n".join(
            f"  - {session}: {type(error).__name__}: {error}"
            for session, error in failures
        )
        message = (
            f"{len(failures)} of {len(sessions)} session(s) failed to convert "
            f"({n_succeeded} succeeded and were written to {output_dir}):\n{summary}"
        )
        logger.error(message)
        # Chain the first failure so its type and traceback stay reachable via
        # __cause__; every failure is listed in the message and logged with its
        # traceback.
        raise RuntimeError(message) from failures[0][1]


def _output_path(output_dir: str, session: tuple) -> Path:
    """Path of the NWB file written for a ``(date, animal)`` session."""
    date, animal = session
    return Path(output_dir) / f"{animal}{date}.nwb"


def _convert_session(session_item, **kwargs):
    """Convert a single ``(date, animal)`` session for :func:`create_nwbs`.

    Defined at module level (not as a closure inside ``create_nwbs``) so
    dask/distributed can serialize it for ``n_workers > 1`` -- a local closure
    "cannot be deterministically hashed" by recent ``distributed``, which made
    parallel conversion fail outright (issue #141). Used by both the serial and
    parallel paths so per-session failures are handled identically.

    Parameters
    ----------
    session_item : tuple
        A ``(session, session_df)`` pair from ``DataFrame.groupby``.
    **kwargs
        Forwarded to :func:`_create_nwb`.

    Returns
    -------
    tuple or None
        ``None`` if the session converted successfully, otherwise
        ``(session, exception)`` with the exception that stopped it.
    """
    session, session_df = session_item
    logger = logging.getLogger("convert")
    try:
        _create_nwb(session, session_df, **kwargs)
        return None
    except Exception as e:
        logger.exception(f"Conversion FAILED for session {session}")
        return (session, e)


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
    overwrite: bool = False,
    strict: bool = True,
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
        metadata_filepaths,
        device_metadata_paths=device_metadata_paths,
        strict=strict,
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
    output_path = _output_path(output_dir, session)
    logger.info(f"WRITING: {output_path}")
    _write_nwb(nwb_file, output_path, overwrite)

    # run NWB Inspector to validate file for best practices before upload to DANDI
    logger.info("RUNNING NWB INSPECTOR")
    _inspect_nwb(output_path, logger, strict=strict)

    logger.info("DONE")

    return output_path


def _write_nwb(nwb_file: NWBFile, output_path: Path, overwrite: bool) -> None:
    """Write ``nwb_file`` so that ``output_path`` only ever holds a complete file.

    The file is written to a hidden ``.partial`` file next to ``output_path`` and
    moved into place with :func:`os.replace` (atomic: same directory, so same
    filesystem) only after the write succeeds. On any failure the temporary
    file is removed and ``output_path`` is left as it was.

    Parameters
    ----------
    nwb_file : NWBFile
        The in-memory NWB file to write.
    output_path : Path
        Final location of the NWB file.
    overwrite : bool
        Whether to replace ``output_path`` if it exists when the write finishes.

    Raises
    ------
    FileExistsError
        If ``overwrite`` is False and ``output_path`` was created (e.g. by
        another job) while this file was being written.
    """
    # Not ".nwb"-suffixed and hidden, so neither users nor the existence check
    # mistake it for a finished file; unique so concurrent writers don't collide.
    temp_path = output_path.with_name(
        f".{output_path.name}.{uuid.uuid4().hex[:8]}.partial"
    )
    try:
        with warnings.catch_warnings():
            # The temporary name deliberately lacks the ".nwb" extension.
            warnings.filterwarnings(
                "ignore", message=r".*does not end in '\.nwb'", category=UserWarning
            )
            io = NWBHDF5IO(temp_path, "x")
        with io:
            io.write(nwb_file)
        if not overwrite and output_path.exists():
            raise FileExistsError(
                f"Output file was created while converting: {output_path}; "
                "pass overwrite=True to create_nwbs to replace it"
            )
        os.replace(temp_path, output_path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def _inspect_nwb(nwbfile_path: Path, logger: logging.Logger, strict: bool = True):
    """Run the resulting NWB file through the NWB Inspector to ensure it passes validation checks
    required for upload to the DANDI archive.

    If ``strict`` is True (default), raise a ``ValueError`` when the inspector
    reports any DANDI-blocking issue (ERROR, CRITICAL, or pynwb-validation), so the
    session is marked failed rather than silently producing an invalid file.
    Best-practice violations and suggestions are always reported but never
    raise."""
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

    # PYNWB_VALIDATION was added in newer nwbinspector; include it if present so
    # the console summary below and the DANDI-blocking gate further down agree on
    # what counts as a blocking issue.
    pynwb_validation = getattr(nwbinspector.Importance, "PYNWB_VALIDATION", None)

    flagged_error_levels = [
        nwbinspector.Importance.ERROR,
        nwbinspector.Importance.BEST_PRACTICE_VIOLATION,
        nwbinspector.Importance.CRITICAL,
    ]
    if pynwb_validation is not None:
        flagged_error_levels.append(pynwb_validation)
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

    # Gate the conversion on DANDI-blocking issues. ERROR and CRITICAL
    # importances prevent DANDI upload, as does PYNWB_VALIDATION (an actual pynwb
    # schema-validation failure, which inspect_nwbfile runs by default and which
    # sits between ERROR and CRITICAL in severity). Best-practice
    # violations/suggestions are reported above but never block. By default fail
    # the session rather than silently reporting success on an invalid file.
    gating_levels = [
        nwbinspector.Importance.ERROR,
        nwbinspector.Importance.CRITICAL,
    ]
    if pynwb_validation is not None:
        gating_levels.append(pynwb_validation)
    gating_messages = [m for m in messages if m.importance in gating_levels]
    if gating_messages and strict:
        raise ValueError(
            f"NWB Inspector found {len(gating_messages)} issue(s) that block "
            f"DANDI upload (ERROR/CRITICAL/pynwb-validation). See the report at "
            f"{Path(report_file_path).absolute()}. Pass strict=False to "
            "create_nwbs to write the file anyway."
        )
