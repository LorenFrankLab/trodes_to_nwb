"""Report which files a conversion would use, without converting."""

from pathlib import Path

import pandas as pd

from trodes_to_nwb.data_scanner import get_session_files


def describe_sessions(
    path: Path | str, query_expression: str | None = None
) -> pd.DataFrame:
    """Summarize the files `create_nwbs` would use, per session epoch.

    The data folder is searched recursively and every file whose name
    matches a session epoch is used for that epoch; every `.rec` file of the
    session is added to its recording, and an epoch spans all of its `.rec`
    files. Check the result before converting, for example for a stray or
    aborted recording in a subfolder. Files are found exactly as in
    `create_nwbs`: links to a file already listed are dropped, and the same
    error is raised for files that map to the same session file.

    Parameters
    ----------
    path : Path or str
        Data folder, as passed to `create_nwbs`.
    query_expression : str, optional
        Same as in `create_nwbs`, e.g. ``"animal == 'rat' and date == 20250618"``.

    Returns
    -------
    pd.DataFrame
        One row per (date, animal, epoch), with columns:

        - ``tags``: tags in the epoch's file names
        - ``n_rec``: number of the epoch's `.rec` files
        - ``n_folders``: number of folders the epoch's files are in
        - ``files``: the epoch's files, relative to `path`
        - ``metadata``: the session's metadata `.yml` files, relative to `path`
        - ``notes``: ``"combines N .rec files"`` and ``"files in N folders"``
          when N > 1. Expected for a recording split across files; otherwise
          a sign of a stray recording.

    Raises
    ------
    ValueError
        If two or more files map to the same session file, as in `create_nwbs`.
    """
    root = Path(path).absolute()
    file_info = get_session_files(root, query_expression)
    file_info = file_info.assign(
        file=[str(Path(p).relative_to(root)) for p in file_info.full_path],
        folder=[str(Path(p).parent) for p in file_info.full_path],
    )

    is_metadata = file_info.file_extension == ".yml"
    metadata = file_info[is_metadata].groupby(["date", "animal"]).file.agg(sorted)
    report = (
        file_info[~is_metadata]
        .groupby(["date", "animal", "epoch"])
        .agg(
            tags=("tag", lambda tags: sorted(set(tags))),
            n_rec=("file_extension", lambda ext: int((ext == ".rec").sum())),
            n_folders=("folder", "nunique"),
            files=("file", sorted),
        )
        .reset_index()
    )
    report["metadata"] = [
        metadata.get((date, animal), [])
        for date, animal in zip(report.date, report.animal)
    ]
    notes = [
        report.n_rec.map(lambda n: f"combines {n} .rec files" if n > 1 else ""),
        report.n_folders.map(lambda n: f"files in {n} folders" if n > 1 else ""),
    ]
    report["notes"] = ["; ".join(note for note in row if note) for row in zip(*notes)]
    return report
