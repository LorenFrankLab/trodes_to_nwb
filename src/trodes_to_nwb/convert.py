"""Main module for orchestrating the conversion of Trodes sessions to NWB format.

Handles file discovery, session grouping, parallel processing setup (optional),
calling conversion functions for different data types (ephys, position, DIOs, etc.),
and final NWB file writing and validation.
"""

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

logger = logging.getLogger("convert")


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
    *,
    output_dir: str,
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
    output_dir : str
        Output directory for the NWB files. Required, and keyword-only like
        every argument after it: there is no default, so a call that leaves it
        out fails instead of writing to a shared folder.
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
        If True (default), fail a session when its metadata does not match the
        metadata schema (before any conversion work), or when NWB Inspector
        reports a problem that blocks DANDI upload in the written file: an
        ``ERROR`` (an inspector check crashed or the file could not be read),
        ``PYNWB_VALIDATION`` or ``CRITICAL`` importance. The one exception is
        ``check_image_series_external_file_valid``: videos are stored by file
        name and found in ``video_directory``, not next to the NWB file, so that
        check is reported but never fails the session. If False, these problems
        are only reported and the file is written anyway.

    Raises
    ------
    NotADirectoryError
        If ``output_dir`` exists but is not a directory.
    PermissionError
        If ``output_dir`` cannot be created or written to. Checked before any
        session is converted.
    RuntimeError
        If any session fails to convert. Successful sessions are still written;
        the error summarizes every failed session (it does not abort on the
        first failure). A failed session leaves no ``.nwb`` file behind. If
        ``overwrite`` is False, a session whose output ``.nwb`` file already
        exists fails with ``FileExistsError`` before any of its conversion
        work, and so does one whose output is created by someone else while it
        converts; the existing file is kept and the other sessions still
        convert. A session that fails ``strict`` validation fails with a
        chained ``ValueError`` listing the problems.

    Notes
    -----
    Each session is written to a hidden temporary file in ``output_dir``
    (``.<name>.nwb.<id>.partial``), checked with NWB Inspector, and moved to its
    final name only once the write and (with ``strict``) the inspection have
    succeeded. A temporary file can remain only if the process is killed
    mid-write; it is safe to delete. With ``overwrite=True`` the old file stays
    until the new one replaces it, so ``output_dir`` needs room for both while
    a session is written. If the ``strict`` inspection fails, the inspected
    file is kept for debugging as ``<name>.nwb.invalid`` (replacing any earlier
    one), and no ``<name>.nwb`` is created or replaced. The inspector report is
    saved as ``<name>_nwbinspector_report.txt`` in ``output_dir``.

    """

    if not isinstance(path, Path):
        path = Path(path)

    # provide the included probe metadata files if none are provided
    if device_metadata_paths is None:
        device_metadata_paths = get_included_device_metadata_paths()
    # Materialize to a list: a generator (e.g. from Path.rglob) is exhausted after
    # the first session, and with n_workers > 1 dask cannot deterministically
    # tokenize it, so client.map failed with "cannot be deterministically hashed"
    # before any session converted (issue #141).
    device_metadata_paths = list(device_metadata_paths)

    # Fail before scanning the input folder or converting (possibly for
    # hours), not after. mkdir alone succeeds on an existing read-only
    # directory, so probe with a real file.
    output_dir_path = Path(output_dir)
    if output_dir_path.exists() and not output_dir_path.is_dir():
        raise NotADirectoryError(f"Output directory is not a directory: {output_dir}")
    try:
        output_dir_path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output_dir, prefix=".write_probe_"):
            pass
    except OSError as e:
        raise PermissionError(f"Output directory is not writable: {output_dir}") from e

    file_info = get_file_info(path)

    if query_expression is not None:
        file_info = file_info.query(query_expression)

    # plain Python keys, so messages say (20230101, 'rat'), not np.int64(...)
    sessions = [
        (tuple(key.item() if hasattr(key, "item") else key for key in session), df)
        for session, df in file_info.groupby(["date", "animal"])
    ]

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
        # Use the Client as a context manager so the implicit LocalCluster is torn
        # down and a teardown error can't mask a real failure.
        with Client(threads_per_worker=20, n_workers=n_workers) as client:
            futures = client.map(_convert_session, sessions, **session_kwargs)
            # Resolve each future individually. A worker that dies hard (OOM kill,
            # segfault in the Neo/HDF5 C stack) never returns a tuple and makes
            # `.result()` raise; catch it so that session becomes an explicit
            # failure entry instead of a gather-level exception that would discard
            # every other session's result.
            results = []
            for (session, _), future in zip(sessions, futures, strict=True):
                try:
                    results.append(future.result())
                except Exception as e:
                    # Also reached if the session's exception could not be
                    # unpickled on the client.
                    logger.exception(f"Worker died for session {session}")
                    results.append((session, e))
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
        # Chain the first failure so its type stays reachable via __cause__. Every
        # failure is listed in the message; tracebacks were logged per session.
        raise RuntimeError(message) from failures[0][1]


def _session_stem(session: tuple) -> str:
    """File name stem, ``{animal}{date}``, of a ``(date, animal)`` session."""
    date, animal = session
    return f"{animal}{date}"


def _output_path(output_dir: str, session: tuple) -> Path:
    """Path of the NWB file written for a ``(date, animal)`` session."""
    return Path(output_dir) / f"{_session_stem(session)}.nwb"


def _convert_session(session_item, **kwargs):
    """Convert a single ``(date, animal)`` session for :func:`create_nwbs`.

    Used by both the serial and parallel paths so per-session failures are
    handled identically.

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
        ``(session, exception)`` with the exception that stopped it. The
        exception's traceback (and those of its chained causes) is logged, then
        removed.
    """
    session, session_df = session_item
    try:
        _create_nwb(session, session_df, **kwargs)
        return None
    except Exception as e:
        logger.exception(f"Conversion FAILED for session {session}")
        # Drop the logged tracebacks: they keep every _create_nwb frame (the rec
        # iterator, full timestamps, the NWBFile) alive until the batch ends.
        # Chained exceptions hold the same frames, so clear the whole chain.
        pending = [e]
        while pending:
            exc = pending.pop()
            if exc is not None and exc.__traceback__ is not None:
                exc.__traceback__ = None
                pending += [exc.__cause__, exc.__context__]
        return (session, e)


def _create_nwb(
    session: tuple[str, str, str],
    session_df: pd.DataFrame,
    header_reconfig_path: Path | None = None,
    device_metadata_paths: list[Path] | None = None,
    *,
    output_dir: str,
    video_directory: str = "",
    convert_video: bool = False,
    fs_gui_dir: str = "",
    disable_ptp: bool = False,
    behavior_only: bool = False,
    overwrite: bool = False,
    strict: bool,
):
    # Before any conversion work, and before the log of the earlier conversion is
    # opened anew; _write_nwb checks again in case another job creates the file
    # while this session converts.
    output_path = _output_path(output_dir, session)
    if not overwrite and output_path.exists():
        raise FileExistsError(
            f"Output file already exists: {output_path}; "
            "pass overwrite=True to create_nwbs to replace it"
        )

    # create loggers
    logger = setup_logger("convert", f"{_session_stem(session)}_convert.log")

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

    # write file, checked with NWB Inspector before it gets its final name
    logger.info(f"WRITING: {output_path}")
    _write_nwb(nwb_file, output_path, overwrite, logger, strict=strict)

    logger.info("DONE")

    return output_path


# NWB Inspector importances that block DANDI upload. ERROR means an inspector
# check crashed or pynwb could not read the file; PYNWB_VALIDATION (newer
# nwbinspector only) is a pynwb schema-validation failure.
_BLOCKING_IMPORTANCES = tuple(
    importance
    for importance in nwbinspector.Importance
    if importance.name in ("ERROR", "PYNWB_VALIDATION", "CRITICAL")
)

# Checks that are reported but never block, even at a blocking importance.
# check_image_series_external_file_valid looks for each video next to the NWB
# file, but videos are stored by bare file name (convert_position.add_position)
# and live in video_directory, where Spyglass resolves them by name. It
# therefore fires on every conversion whose video_directory differs from
# output_dir, which is the normal setup.
_NON_BLOCKING_CHECKS = frozenset({"check_image_series_external_file_valid"})

# How many blocking problems a strict failure lists before summarizing the rest.
_MAX_LISTED_PROBLEMS = 20


def _write_nwb(
    nwb_file: NWBFile,
    output_path: Path,
    overwrite: bool,
    logger: logging.Logger,
    strict: bool,
) -> None:
    """Write and inspect ``nwb_file`` so ``output_path`` only holds a complete file.

    The file is written to a hidden ``.partial`` file next to ``output_path`` and
    checked with NWB Inspector. Only then is it moved into place with
    :func:`os.replace` (atomic: same directory, so same filesystem). If
    ``strict`` is True and the inspector reports a blocking problem (see
    :func:`_is_blocking`), ``output_path`` is not created or replaced: the
    inspected file is kept as ``<name>.nwb.invalid`` for debugging and a
    ``ValueError`` is raised.
    If the inspection itself fails, the file is kept too: as ``.invalid`` if
    ``strict`` is True or the inspection was interrupted, else under its final name.
    A successful write removes any ``.invalid`` left by an earlier failure.
    On any other failure the temporary file is removed and ``output_path`` is
    left as it was.

    Parameters
    ----------
    nwb_file : NWBFile
        The in-memory NWB file to write.
    output_path : Path
        Final location of the NWB file.
    overwrite : bool
        Whether to replace ``output_path`` if it exists when the write finishes.
    logger : logging.Logger
        Logger for the inspection results.
    strict : bool
        Whether a blocking NWB Inspector problem fails the write.

    Raises
    ------
    ValueError
        If ``strict`` is True and NWB Inspector reports a blocking problem.
    RuntimeError
        If ``strict`` is True and NWB Inspector itself fails.
    FileExistsError
        If ``overwrite`` is False and ``output_path`` was created (e.g. by
        another job) while this file was being written.
    """
    # Not ".nwb"-suffixed and hidden, so neither users nor the existence check
    # mistake it for a finished file; unique so concurrent writers don't collide.
    temp_path = output_path.with_name(
        f".{output_path.name}.{uuid.uuid4().hex[:8]}.partial"
    )
    invalid_path = output_path.with_name(f"{output_path.name}.invalid")
    report_file_path = (
        output_path.parent / f"{output_path.stem}_nwbinspector_report.txt"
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

        # Inspect before the file gets its final name, so a strict failure never
        # leaves a .nwb behind.
        logger.info("RUNNING NWB INSPECTOR")
        blocking, rejected = [], False
        try:
            messages = list(
                nwbinspector.inspect_nwbfile(
                    nwbfile_path=temp_path,
                    config=nwbinspector.load_config("dandi"),
                    # Only the temporary name lacks ".nwb"; the final name has it.
                    ignore=["check_file_extension"],
                )
            )
            blocking = [message for message in messages if _is_blocking(message)]
            rejected = strict and bool(blocking)
            _inspect_nwb(
                messages,
                blocking,
                invalid_path if rejected else output_path,
                report_file_path,
                logger,
            )
        except BaseException as e:
            # The file is complete, only its check is not: never delete it.
            if strict or not isinstance(e, Exception):
                os.replace(temp_path, invalid_path)
            if not isinstance(e, Exception):  # e.g. KeyboardInterrupt
                raise
            if strict:
                raise RuntimeError(
                    f"NWB Inspector itself failed on {output_path.name} "
                    f"({type(e).__name__}: {e}), so the file could not be checked. "
                    f"It was kept as {invalid_path}. To use it anyway, rename it to "
                    f"{output_path}, or rerun this session with strict=False."
                ) from e
            logger.exception(
                f"NWB Inspector itself failed; writing {output_path} without a "
                "complete check (strict=False)"
            )
        if rejected:
            os.replace(temp_path, invalid_path)
            raise ValueError(
                _strict_failure_message(
                    blocking, output_path, invalid_path, report_file_path
                )
            )
        if blocking:
            logger.warning(
                f"Writing {output_path} despite {len(blocking)} NWB Inspector "
                "problem(s) that block DANDI upload (strict=False)"
            )

        if not overwrite and output_path.exists():
            raise FileExistsError(
                f"Output file was created while converting: {output_path}; "
                "pass overwrite=True to create_nwbs to replace it"
            )
        os.replace(temp_path, output_path)
        # A .invalid left by an earlier strict failure is now stale.
        invalid_path.unlink(missing_ok=True)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def _is_blocking(message: nwbinspector.InspectorMessage) -> bool:
    """Whether an NWB Inspector message fails a ``strict`` conversion.

    Blocking means a DANDI-blocking importance (``ERROR``, ``PYNWB_VALIDATION``
    or ``CRITICAL``) from a check not in ``_NON_BLOCKING_CHECKS``.
    """
    return (
        message.importance in _BLOCKING_IMPORTANCES
        and message.check_function_name not in _NON_BLOCKING_CHECKS
    )


def _strict_failure_message(
    blocking: list[nwbinspector.InspectorMessage],
    output_path: Path,
    invalid_path: Path,
    report_file_path: Path,
) -> str:
    """Describe a ``strict`` NWB Inspector failure, listing each problem.

    Lists at most ``_MAX_LISTED_PROBLEMS`` problems. The error may be the only
    output a user sees: dask workers' console output is not shown.
    """
    lines = [
        f"NWB Inspector found {len(blocking)} issue(s) in {output_path.name} "
        "that block DANDI upload:"
    ]
    for message in blocking[:_MAX_LISTED_PROBLEMS]:
        details = str(message.message).strip().replace("\n", "\n      ")
        lines.append(
            f"  - {message.importance.name} {message.check_function_name} "
            f"at {message.location}: {details}"
        )
    n_unlisted = len(blocking) - _MAX_LISTED_PROBLEMS
    if n_unlisted > 0:
        lines.append(f"  ... and {n_unlisted} more")
    if output_path.exists():  # overwrite=True
        outcome = f"The existing {output_path.name} was kept"
        rerun = "strict=False and overwrite=True"
    else:
        outcome = f"{output_path.name} was not created"
        rerun = "strict=False (overwrite=True is not needed)"
    lines.append(
        f"{outcome}; the inspected file was kept for debugging as {invalid_path}. "
        f"Full report: {report_file_path}. To use it anyway, rename {invalid_path} "
        f"to {output_path} (no reconversion needed), or rerun this session with "
        f"{rerun}."
    )
    return "\n".join(lines)


def _inspect_nwb(
    messages: list[nwbinspector.InspectorMessage],
    blocking: list[nwbinspector.InspectorMessage],
    nwbfile_path: Path,
    report_file_path: Path,
    logger: logging.Logger,
) -> None:
    """Report NWB Inspector results: log, save to a report file and summarize.

    The console summary uses the same classification as the ``strict``
    decision: ``blocking`` is passed in, and the other messages at a blocking
    importance are those from ``_NON_BLOCKING_CHECKS``.

    Parameters
    ----------
    messages : list of nwbinspector.InspectorMessage
        Results of inspecting the file. Their ``file_path`` is set to
        ``nwbfile_path``.
    blocking : list of nwbinspector.InspectorMessage
        The messages in ``messages`` that block (see :func:`_is_blocking`).
    nwbfile_path : Path
        Where the inspected file ends up (it was inspected under a temporary
        name).
    report_file_path : Path
        Where to save the full report; replaced if it exists.
    logger : logging.Logger
        Logger for the full results.
    """
    for message in messages:
        message.file_path = str(nwbfile_path)
    logger.info("NWB Inspector output:")
    logger.info(messages)
    formatted_messages = nwbinspector.format_messages(messages=messages)
    nwbinspector.save_report(
        report_file_path=report_file_path,
        formatted_messages=formatted_messages,
        overwrite=True,
    )
    logger.info(
        f"NWB Inspector report saved to {str(Path(report_file_path).absolute())}!"
    )

    not_blocking = [
        message
        for message in messages
        if message.importance in _BLOCKING_IMPORTANCES
        and message.check_function_name in _NON_BLOCKING_CHECKS
    ]
    violations = [
        message
        for message in messages
        if message.importance == nwbinspector.Importance.BEST_PRACTICE_VIOLATION
    ]
    suggestions = [
        message
        for message in messages
        if message.importance == nwbinspector.Importance.BEST_PRACTICE_SUGGESTION
    ]
    _print_inspector_messages(
        f"NWB Inspector found {len(blocking)} issue(s) that block DANDI upload",
        blocking,
    )
    if not_blocking:
        _print_inspector_messages(
            f"NWB Inspector found {len(not_blocking)} issue(s) not treated as "
            "blocking (videos are referenced by file name and kept in the video "
            "directory, so they are not found next to the NWB file)",
            not_blocking,
        )
    _print_inspector_messages(
        f"NWB Inspector found {len(violations)} best practice violations",
        violations,
    )
    print(f"NWB Inspector found {len(suggestions)} best practice suggestions")
    print(
        f"Please see {str(Path(report_file_path).absolute())} for the full NWB Inspector report"
    )


def _print_inspector_messages(
    header: str, messages: list[nwbinspector.InspectorMessage]
) -> None:
    """Print ``header``, followed by the formatted ``messages`` if any."""
    if not messages:
        print(header)
        return
    print(f"{header}:")
    nwbinspector.print_to_console(
        formatted_messages=nwbinspector.format_messages(messages=messages)
    )
