"""Record which trodes_to_nwb code wrote, or later patched, an NWB file.

The record is ``key: value`` lines in ``general/source_script``: one block from
the conversion, then one per in-place update. ``docs/provenance.md`` describes
the format; keep it in step with this module.
"""

import logging
import os
import subprocess
from datetime import datetime
from pathlib import Path

import h5py

from trodes_to_nwb import __version__

PROVENANCE_HEADER = "trodes_to_nwb provenance record"
PROVENANCE_FORMAT = 1
SOURCE_SCRIPT_PATH = "general/source_script"

_PACKAGE_DIR = Path(__file__).resolve().parent

logger = logging.getLogger("convert")


def _run_git(directory: Path, *arguments: str) -> str | None:
    """Run a git command in ``directory``; return its output, or None if it fails."""
    # The messages in English, for the check below, and the repository that holds
    # `directory`, not one that the environment names.
    env = {**os.environ, "LC_ALL": "C"}
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(name, None)
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), *arguments],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        # git refuses to read a checkout owned by another user, which is how a
        # shared install looks. Say so: otherwise the record silently falls
        # back to the installed version, which does not identify the code.
        if "dubious ownership" in result.stderr:
            logger.warning(
                "The NWB provenance record will not name a git commit, because "
                "git refused to read the trodes_to_nwb checkout at %s:\n%s",
                directory,
                result.stderr.strip(),
            )
        return None
    return result.stdout.strip()


def describe_git_checkout(package_dir: Path) -> dict[str, str]:
    """Describe the git checkout that holds a package.

    Parameters
    ----------
    package_dir : Path
        Directory holding the package's ``__init__.py``.

    Returns
    -------
    dict[str, str]
        ``commit`` (full sha), ``commit_date`` (ISO 8601) and ``working_tree``
        (``clean`` or ``modified``). Empty when the package is not a tracked
        part of a git checkout: an install from PyPI, or one that only sits
        inside some other repository, such as a virtual environment in a
        project folder. Also empty, with a logged warning, when git refuses to
        read a checkout that another user owns.
    """
    # A package that merely sits inside a repository is not that repository's
    # code, so require the package's own __init__.py to be tracked.
    tracked = _run_git(package_dir, "ls-files", "--error-unmatch", "__init__.py")
    if tracked is None:
        return {}
    # without --no-show-signature, a user's settings can add who signed the commit
    head = _run_git(
        package_dir, "show", "-s", "--no-show-signature", "--format=%H %cI", "HEAD"
    )
    if head is None:
        return {}
    commit, commit_date = head.split()
    keys = {"commit": commit, "commit_date": commit_date}
    # Untracked files are left out: they include the outputs a conversion writes.
    status = _run_git(package_dir, "status", "--porcelain", "--untracked-files=no")
    if status is not None:
        keys["working_tree"] = "modified" if status else "clean"
    return keys


# The code that is running: installed version, plus git state. Read at import, as
# the checkout can move (git pull) while a notebook keeps running the old code.
_CODE = {"version": __version__, **describe_git_checkout(_PACKAGE_DIR)}


def _render(keys: dict[str, str]) -> str:
    return "\n".join(f"{key}: {value}" for key, value in keys.items())


def conversion_record() -> str:
    """Build the record a conversion writes to ``general/source_script``.

    Returns
    -------
    str
        The header line, ``version``, the keys of :func:`describe_git_checkout`,
        then ``provenance_format``.
    """
    keys = {**_CODE, "provenance_format": str(PROVENANCE_FORMAT)}
    return f"{PROVENANCE_HEADER}\n{_render(keys)}"


def append_update_record(
    nwb_file: h5py.File,
    function_name: str,
    input_paths: list[str | Path],
) -> None:
    """Append a record of an in-place change to an open NWB file.

    Parameters
    ----------
    nwb_file : h5py.File
        The NWB file, open for writing.
    function_name : str
        Name of the function that changed the file.
    input_paths : list[str | Path]
        The files the change was computed from. Only their names are recorded,
        never their directories.
    """
    keys = {
        "update": function_name,
        "update_date": datetime.now().astimezone().isoformat(timespec="seconds"),
        **{f"update_{key}": value for key, value in _CODE.items()},
        "update_inputs": ", ".join(Path(path).name for path in input_paths),
    }
    block = _render(keys)
    if SOURCE_SCRIPT_PATH in nwb_file:
        dataset = nwb_file[SOURCE_SCRIPT_PATH]
        dataset[()] = f"{dataset.asstr('utf-8')[()]}\n{block}"
    else:
        # A file from another converter has no record to extend. NWB requires
        # the dataset to name a file, so name the package.
        dataset = nwb_file.create_dataset(
            SOURCE_SCRIPT_PATH,
            data=f"{PROVENANCE_HEADER}\n{block}",
            dtype=h5py.string_dtype(),
        )
        dataset.attrs["file_name"] = "trodes_to_nwb"
