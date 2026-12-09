"""Scans a directory for Trodes-related data files based on naming conventions
and valid extensions. Organizes file paths into a pandas DataFrame grouped by
session information (date, animal, epoch).
"""

import logging
from pathlib import Path

import pandas as pd

VALID_FILE_EXTENSIONS = [
    "rec",  # binary file containing the ephys recording, accelerometer, gyroscope, magnetometer, DIO data, header
    "videoPositionTracking",  # trodes tracked position
    "h264",  # video file
    "mp4",  # video file
    "cameraHWSync",  # position timestamps
    "stateScriptLog",  # state script controls the experimenter parameters
    "yml",  # metadata file
    "videoTimeStamps",  # not used
    "trackgeometry",  # used if using Trodes linearization
]


def _process_path(path: Path) -> tuple[str, str, str, str, str, str, str]:
    """Process a file path into its components

    Parameters
    ----------
    path : Path
        Filename to process

    Returns
    -------
    date : str
    animal_name : str
    epoch : str
    tag : str
    tag_index : str
    extension : str
    full_path : str

    """
    logger = logging.getLogger("convert")
    try:
        if path.suffix == ".yml":
            date, animal_name, _ = path.stem.split("_")
            epoch = 1
            tag = "NA"
            tag_index = 1

            try:
                # check if date is an integer
                date = int(date)
            except ValueError:
                logger.info(f"Invalid file name: {path.stem}. Skipping...")
                return None, None, None, None, None, None, None
        else:
            date, animal_name, epoch, tag = path.stem.split("_")
            tag = tag.split(".")
            tag_index = tag[1] if len(tag) > 1 else 1
            tag = tag[0]
            try:
                # check if date, epoch, and tag_index are integers
                date = int(date)
                epoch = int(epoch)
                tag_index = int(tag_index)
            except ValueError:
                logger.info(f"Invalid file name: {path.stem}. Skipping...")

        full_path = str(path.absolute())
        extension = path.suffix

        return date, animal_name, epoch, tag, tag_index, extension, full_path
    except ValueError:
        logger.info(f"Invalid file name: {path.stem}. Skipping...")
        return None, None, None, None, None, None, None


def get_file_info(path: Path) -> pd.DataFrame:
    """Get information about the files in a directory for grouping

    Parameters
    ----------
    path : Path
        Path to folder containing files

    Returns
    -------
    file_info : pd.DataFrame
        DataFrame containing information about the files in the folder

    """
    COLUMN_NAMES = [
        "date",
        "animal",
        "epoch",
        "tag",
        "tag_index",
        "file_extension",
        "full_path",
    ]

    return (
        pd.concat(
            [
                pd.DataFrame(
                    [_process_path(files) for files in path.glob(f"**/*.{ext}")],
                    columns=COLUMN_NAMES,
                )
                for ext in VALID_FILE_EXTENSIONS
            ]
        )
        .sort_values(by=["date", "animal", "epoch", "tag_index"])
        .dropna(how="all")
        .astype({"date": int, "epoch": int, "tag_index": int})
    )


# columns that identify a session file; two files with the same values are
# indistinguishable to the converters
SESSION_FILE_KEY = ["date", "animal", "epoch", "tag", "tag_index", "file_extension"]


def drop_same_file_duplicates(file_info: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that are links to a file already listed.

    A symlink to a session file (e.g. in a DeepLabCut project's video folder)
    is found by the recursive scan under the same name as its target, but it
    is the same data, not a conflicting copy. The non-link path is kept.

    Parameters
    ----------
    file_info : pd.DataFrame
        Output of `get_file_info`.

    Returns
    -------
    pd.DataFrame
        `file_info` with one row per distinct file, in the original order.
    """
    # only rows sharing a session-file key can be links to each other; checking
    # just those avoids a filesystem lookup per file (slow on network storage)
    candidates = file_info.duplicated(SESSION_FILE_KEY, keep=False).to_numpy()
    paths = [Path(path) for path in file_info.full_path[candidates]]
    is_link = pd.Series([path.is_symlink() for path in paths], dtype=bool)
    target = pd.Series([str(path.resolve()) for path in paths], dtype=object)
    redundant = is_link & (target.isin(target[~is_link]) | target.duplicated())
    drop = candidates.copy()
    drop[candidates] = redundant.to_numpy()
    return file_info[~drop]


# extensions whose files the converter never looks up by session key
_NOT_CHECKED_FOR_DUPLICATES = [".yml", ".trackgeometry"]


def check_for_duplicate_files(file_info: pd.DataFrame) -> None:
    """Raise if more than one file maps to the same session file.

    Because the data directory is scanned recursively, a copy of a file in a
    subdirectory (e.g. an aborted recording attempt) is indistinguishable from
    the original by name, as are names that parse to the same values (e.g.
    epoch ``1`` and ``01``). The converters would then silently mix files from
    both. Metadata ``.yml`` files are excluded; their names do not encode a
    unique key, and exactly one per session is required during conversion.
    ``.trackgeometry`` files are excluded too: the converter never reads them
    from the session file list (optogenetics opens the geometry file named in
    the metadata), and Trodes can leave both ``X.trackgeometry`` and
    ``X.trackgeometry.trackgeometry``, which parse to the same key.

    Parameters
    ----------
    file_info : pd.DataFrame
        Output of `get_file_info`, possibly filtered (e.g. by `query_expression`).

    Raises
    ------
    ValueError
        If two or more files share the same date, animal, epoch, tag,
        tag index and file extension. The message lists their paths.
    """
    data_files = file_info[
        ~file_info.file_extension.isin(_NOT_CHECKED_FOR_DUPLICATES)
    ]
    duplicates = data_files[data_files.duplicated(SESSION_FILE_KEY, keep=False)]
    if duplicates.empty:
        return
    groups = "\n\n".join(
        "\n".join(f"  {path}" for path in group.full_path)
        for _, group in duplicates.groupby(SESSION_FILE_KEY)
    )
    raise ValueError(
        "Found multiple files that map to the same session file (same date, "
        "animal, epoch, tag, tag index and extension). The data folder is "
        "scanned recursively, including subfolders. Move or remove the extra "
        "copies. If a copy is a video from an earlier conversion, set "
        "`video_directory` to a folder outside the data folder.\n" + groups
    )


def get_session_files(path: Path, query_expression: str | None = None) -> pd.DataFrame:
    """Find the files a conversion of `path` would use.

    Scans `path` recursively, applies `query_expression`, drops links to files
    already listed and raises if several files map to the same session file.
    `create_nwbs` and `describe_sessions` both use this, so they agree.

    Parameters
    ----------
    path : Path
        Data folder.
    query_expression : str, optional
        Pandas query expression to filter the files, e.g. ``"animal == 'rat'"``.

    Returns
    -------
    pd.DataFrame
        Output of `get_file_info`, filtered and with one row per distinct file.

    Raises
    ------
    ValueError
        If two or more files map to the same session file; see
        `check_for_duplicate_files`.
    """
    file_info = get_file_info(path)
    if query_expression is not None:
        file_info = file_info.query(query_expression)
    file_info = drop_same_file_duplicates(file_info)
    check_for_duplicate_files(file_info)
    return file_info
