"""Scans a directory for Trodes-related data files based on naming conventions
and valid extensions. Organizes file paths into a pandas DataFrame grouped by
session information (date, animal, epoch).
"""

import logging
import re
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

# Extensions that other files share: probe and device metadata yamls, fsgui
# track geometry, and .mp4 videos written by other tools (e.g. DeepLabCut).
# Those files do not follow the session naming convention, so a non-conforming
# file with one of these extensions is skipped and logged.
SHARED_FILE_EXTENSIONS = {"yml", "trackgeometry", "mp4"}

# Every other valid extension is written by Trodes for one session epoch. A
# non-conforming file with one of these would silently drop that epoch's data,
# so the scan raises. New extensions default to raising.
TRODES_FILE_EXTENSIONS = set(VALID_FILE_EXTENSIONS) - SHARED_FILE_EXTENSIONS

# Trodes splits a long recording into "<base>.rec", "<base>.part2.rec",
# "<base>.part3.rec", ... (it numbers the second file 2 and never writes
# ".part1" or zero-padded numbers). The part number is the .rec tag_index; the
# plain "<base>.rec" is part 1. The pattern matches the tag token of a .rec.
REC_PART_PATTERN = re.compile(r"(?P<base>[^.]+)\.part(?P<part>[2-9]|[1-9][0-9]+)")


def _process_path(
    path: Path,
) -> tuple[int, str, int, str, int, str, str] | None:
    """Process a file path into its components.

    Parameters
    ----------
    path : Path
        File path to process.

    Returns
    -------
    date, animal_name, epoch, tag, tag_index, extension, full_path : tuple
        None if the file name does not match the naming convention.

    """
    parts = path.stem.split("_")
    try:
        if path.suffix == ".yml":
            # {date}_{animal}_metadata.yml -- exactly three underscore-separated
            # tokens (animal names may not contain "_").
            date, animal_name, _ = parts
            date = int(date)
            epoch = 1
            tag = "NA"
            tag_index = 1
        else:
            # {date}_{animal}_{epoch}_{tag}.{ext} -- exactly four tokens (animal
            # names may not contain "_"); the tag may carry a ".{cameraN}"
            # suffix, or for a .rec a ".part{N}" suffix.
            date, animal_name, epoch, tag = parts
            date = int(date)
            epoch = int(epoch)
            rec_part = (
                REC_PART_PATTERN.fullmatch(tag) if path.suffix == ".rec" else None
            )
            if rec_part:
                # A later part of a Trodes split recording: its part number
                # orders it after the plain .rec (part 1) of the same tag.
                tag = rec_part["base"]
                tag_index = int(rec_part["part"])
            else:
                # The tag itself (e.g. "s1", "r3") is a string; only an optional
                # trailing ".{cameraN}" suffix becomes the integer tag_index.
                tag, *camera = tag.split(".")
                tag_index = int(camera[0]) if camera else 1
        if not animal_name.strip():
            # "20230622__01_a1" has four tokens, but no animal
            raise ValueError("empty animal name")
    except ValueError:
        # Wrong token count, empty animal name, or non-integer date, epoch or
        # tag_index
        return None

    return (
        date,
        animal_name,
        epoch,
        tag,
        tag_index,
        path.suffix,
        str(path.absolute()),
    )


def _missing_rec_parts(rec_paths: list[Path]) -> dict[str, list[str]]:
    """Find the absent files of Trodes split recordings.

    Parameters
    ----------
    rec_paths : list[Path]
        The ``.rec`` files of a scan.

    Returns
    -------
    missing : dict[str, list[str]]
        For each recording with a ``<base>.part{N}.rec`` file, keyed by
        ``<base>``, the names of the parts 1 (``<base>.rec``) to its highest
        ``N`` that are not in ``rec_paths``. Recordings with every part present
        are left out.

    """
    names = {p.name for p in rec_paths}
    last_part = {}
    for name in names:
        session, _, tag = name.removesuffix(".rec").rpartition("_")
        rec_part = REC_PART_PATTERN.fullmatch(tag)
        if rec_part:
            base = f"{session}_{rec_part['base']}"
            last_part[base] = max(last_part.get(base, 0), int(rec_part["part"]))
    missing = {}
    for base, last in sorted(last_part.items()):
        expected = [f"{base}.rec"] + [f"{base}.part{n}.rec" for n in range(2, last + 1)]
        absent = [name for name in expected if name not in names]
        if absent:
            missing[base] = absent
    return missing


def get_file_info(path: Path) -> pd.DataFrame:
    """Get information about the files in a directory for grouping.

    Parameters
    ----------
    path : Path
        Path to the folder containing files.

    Returns
    -------
    file_info : pd.DataFrame
        DataFrame containing information about the files in the folder.

    Raises
    ------
    ValueError
        If a file with a Trodes extension (``.rec``, ``.h264``, position, sync,
        statescript, ``.videoTimeStamps``) does not match the naming
        convention. Converting would silently drop that epoch's data, so the
        scan stops and lists every such file. Non-conforming ``.yml``,
        ``.trackgeometry`` and ``.mp4`` files are skipped and logged instead.
    ValueError
        If a Trodes split recording (``<base>.rec``, ``<base>.part2.rec``,
        ``<base>.part3.rec``, ...) lacks a part up to its highest part number,
        e.g. a ``.part2.rec`` without its ``<base>.rec``. Converting would
        leave a gap in that epoch, so the scan names each missing file.

    Notes
    -----
    The rows are sorted by date, animal, epoch and tag_index, so the parts of
    a split recording follow each other in part order.

    """
    logger = logging.getLogger("convert")
    COLUMN_NAMES = [
        "date",
        "animal",
        "epoch",
        "tag",
        "tag_index",
        "file_extension",
        "full_path",
    ]

    # Walk the tree once. A link to a missing file (as on a disk that is not mounted)
    # is kept: opening it fails, whereas leaving it out would drop its epoch without
    # a word.
    paths = [
        p
        for p in path.rglob("*")
        if p.suffix[1:] in VALID_FILE_EXTENSIONS and not p.is_dir()
    ]

    parsed = []
    misnamed = []  # non-conforming Trodes files -> raise (would drop data)
    skipped = []  # non-conforming files of shared extensions -> log and ignore
    for p in paths:
        row = _process_path(p)
        if row is not None:
            parsed.append(row)
        elif p.suffix[1:] in TRODES_FILE_EXTENSIONS:
            misnamed.append(p)
        else:
            # Log each skipped file individually (in addition to the summary
            # warning below) so a dropped file can be traced after conversion.
            logger.info(
                f"Skipping '{p.name}': does not match the session naming convention."
            )
            skipped.append(p)

    if misnamed:
        listing = "\n".join(f"  - {p}" for p in sorted(misnamed))
        advice = ""
        if any(
            re.search(r"\.part\d+\.", p.name) for p in misnamed if p.suffix != ".rec"
        ):
            advice = (
                " Do not rename files with '.part2', '.part3', ... in their name: "
                "only the .rec files can be read in parts, and under another camera "
                "number their position would be left out without a warning. Move "
                "them out; the NWB file will not have the video and position of "
                "these parts."
            )
        raise ValueError(
            f"{len(misnamed)} Trodes file(s) do not match the naming convention "
            "'{date}_{animal}_{epoch}_{tag}.{ext}' (date YYYYMMDD, animal without "
            "'_', epoch an integer; the later parts of a split recording end in "
            "'.part2.rec', '.part3.rec', ...), so their recording, video or position "
            f"data would be left out. Rename them, or move them out of {path}."
            f"{advice} Every file there is checked before `query_expression` is "
            "applied, so to convert only some sessions, point `path` at a folder "
            f"holding just those:\n{listing}"
        )

    # Every .rec left here parsed (a misnamed one raised above).
    missing_parts = _missing_rec_parts([p for p in paths if p.suffix == ".rec"])
    if missing_parts:
        listing = "\n".join(
            f"  - {base} (epoch {base.split('_')[2]}): missing {', '.join(absent)}"
            for base, absent in missing_parts.items()
        )
        raise ValueError(
            f"{len(missing_parts)} Trodes split recording(s) under {path} lack "
            "a part. Trodes writes a long recording as <base>.rec, "
            "<base>.part2.rec, <base>.part3.rec, ... and the parts are read "
            "as one epoch in that order, so a missing part would leave a gap "
            f"in the epoch. Add the missing file(s) under {path} (subfolders "
            "are scanned too), or move the recording's parts out of it. Every "
            f"file under {path} is checked, before `query_expression` is "
            f"applied:\n{listing}"
        )

    if skipped:
        listing = ", ".join(sorted(p.name for p in skipped))
        logger.warning(
            f"{len(skipped)} file(s) did not match the session naming convention "
            f"and were ignored (not treated as session data): {listing}"
        )

    return (
        pd.DataFrame(parsed, columns=COLUMN_NAMES)
        .sort_values(by=["date", "animal", "epoch", "tag_index"])
        .astype({"date": int, "epoch": int, "tag_index": int})
    )
