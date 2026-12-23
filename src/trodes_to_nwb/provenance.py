"""Record which trodes_to_nwb code wrote, or later patched, an NWB file.

The record lives in ``general/source_script``. Its first line names it and
every line after that is a ``key: value`` pair::

    trodes_to_nwb provenance record
    version: 0.1.10
    commit: 49c7155b4d1f0c6a8e3b2a7c5d9e0f1a2b3c4d5e
    commit_date: 2026-12-08T10:15:42-08:00
    working_tree: clean
    provenance_format: 1

``commit``, ``commit_date`` and ``working_tree`` are written only when the
package runs from a git checkout (an editable install, or a checkout on
``PYTHONPATH``). They are read once, when the package is imported, so they name
the code that ran, even if the checkout has moved since. ``version`` is the version the package was installed with: an
editable install keeps reporting the version from when it was set up, however
far the checkout has moved since, so for a checkout ``commit`` is what
identifies the code. ``working_tree`` is ``modified`` when any tracked file
differs from ``commit``.

A function that changes an existing NWB file in place appends one block per
call, after everything already there::

    update: update_analog_data
    update_date: 2026-12-18T15:40:02-08:00
    update_version: 0.1.10
    update_commit: 49c7155b4d1f0c6a8e3b2a7c5d9e0f1a2b3c4d5e
    update_commit_date: 2026-12-08T10:15:42-08:00
    update_working_tree: clean
    update_inputs: 20230622_sample_01_a1.rec, 20230622_sample_02_a1.rec

To read a record, split it on newlines and keep the lines matching
``^([a-z_]+): (.*)$``. An absent key means not known. Files written before this
record existed carry the single line ``trodes_to_nwb <version>`` instead.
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
    commit = _run_git(package_dir, "rev-parse", "HEAD")
    if commit is None:
        return {}
    keys = {"commit": commit}
    # without --no-show-signature, a user's settings can add who signed the commit
    commit_date = _run_git(
        package_dir, "show", "-s", "--no-show-signature", "--format=%cI", "HEAD"
    )
    if commit_date is not None:
        keys["commit_date"] = commit_date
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
        existing = dataset[()]
        if isinstance(existing, bytes):
            existing = existing.decode()
        dataset[()] = f"{existing}\n{block}"
    else:
        # A file from another converter has no record to extend. NWB requires
        # the dataset to name a file, so name the package.
        dataset = nwb_file.create_dataset(
            SOURCE_SCRIPT_PATH,
            data=f"{PROVENANCE_HEADER}\n{block}",
            dtype=h5py.string_dtype(),
        )
        dataset.attrs["file_name"] = "trodes_to_nwb"
