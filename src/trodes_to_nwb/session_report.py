"""Report which files a conversion would find, without converting."""

import os
from pathlib import Path

import pandas as pd

from trodes_to_nwb.data_scanner import (
    check_for_duplicate_files,
    drop_same_file_duplicates,
    get_file_info,
)


def describe_sessions(
    path: Path | str, query_expression: str | None = None
) -> pd.DataFrame:
    """Summarize the files `create_nwbs` would find, per session epoch.

    Check the result before converting, for example for a stray or aborted
    recording in a subfolder: the data folder is searched recursively, and an
    epoch spans all of its `.rec` files. Files are found as in `create_nwbs`:
    links to a file already listed are dropped, and files that map to the same
    session file raise the same error, here for every session at once. A listed
    file is not necessarily used by the conversion, and files whose names do not
    follow the naming convention are not listed.

    Parameters
    ----------
    path : Path or str
        Data folder, as passed to `create_nwbs`.
    query_expression : str, optional
        Same as in `create_nwbs`, e.g. ``"animal == 'rat' and date == 20250618"``.

    Returns
    -------
    pd.DataFrame
        One row per (date, animal, epoch); a session that has only metadata
        files has one row, which lists them. Columns:

        - ``tags``: tags in the epoch's file names
        - ``n_rec``: number of the epoch's `.rec` files
        - ``n_folders``: number of folders the epoch's files are in
        - ``files``: the epoch's files, relative to `path`
        - ``metadata``: the session's metadata `.yml` files, relative to `path`
        - ``notes``: what to check before converting, or ``""``.
          ``"combines N .rec files"``, ``"files in N folders"`` and
          ``"N tags"`` are expected for a recording split across files;
          otherwise they are a sign of a stray recording. An epoch with
          ``"no .rec file"`` is left out of the epochs table, and
          `create_nwbs` stops if a session has no `.rec` file at all or does
          not have exactly one metadata file (``"N metadata files"``).

    Raises
    ------
    FileNotFoundError
        If `path` is not an existing folder.
    ValueError
        If two or more files map to the same session file, as in `create_nwbs`.
    """
    root = Path(path).absolute()
    if not root.is_dir():
        raise FileNotFoundError(f"No such folder: {root}")
    file_info = get_file_info(root)
    if query_expression is not None:
        file_info = file_info.query(query_expression)
    file_info = drop_same_file_duplicates(file_info)
    check_for_duplicate_files(file_info)
    prefix = os.path.join(root, "")
    file_info = file_info.assign(
        file=[full_path[len(prefix) :] for full_path in file_info.full_path],
        folder=[os.path.dirname(full_path) for full_path in file_info.full_path],
        is_metadata=file_info.file_extension == ".yml",
        is_rec=file_info.file_extension == ".rec",
    )

    session = ["date", "animal"]
    metadata = file_info[file_info.is_metadata].groupby(session).file.agg(sorted)
    only_metadata = file_info.groupby(session).is_metadata.transform("all")
    report = (
        file_info[~file_info.is_metadata | only_metadata]
        .groupby([*session, "epoch"])
        .agg(
            tags=("tag", lambda tags: sorted(set(tags))),
            n_rec=("is_rec", "sum"),
            n_folders=("folder", "nunique"),
            files=("file", sorted),
        )
        .reset_index()
    )
    report["metadata"] = [
        metadata.get(key, []) for key in zip(report.date, report.animal)
    ]
    report["notes"] = [_notes(row) for row in report.itertuples()]
    return report


def _notes(row) -> str:
    """What to check before converting the epoch of one row of the report."""
    notes = []
    if row.n_rec == 0:
        notes.append("no .rec file")
    if row.n_rec > 1:
        notes.append(f"combines {row.n_rec} .rec files")
    if row.n_folders > 1:
        notes.append(f"files in {row.n_folders} folders")
    if len(row.tags) > 1:
        notes.append(f"{len(row.tags)} tags")
    if len(row.metadata) != 1:
        notes.append(f"{len(row.metadata)} metadata files")
    return "; ".join(notes)
