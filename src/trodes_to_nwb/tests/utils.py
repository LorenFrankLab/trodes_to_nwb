"""Set the path to the bulk test data dir and copies the yaml/config files there"""

from contextlib import contextmanager
import os
from pathlib import Path
import shutil

import pytest

yaml_path = Path(__file__).resolve().parent / "test_data"

data_path = os.environ.get("DOWNLOAD_DIR", None)
if data_path is not None:
    # running from the GitHub Action workflow
    data_path = Path(data_path)
    shutil.copytree(
        yaml_path,
        data_path,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(*os.listdir(data_path)),  # ignore existing
    )
else:
    # running locally -- bulk test data is the same directory as the test yaml files
    data_path = yaml_path

del yaml_path


def sample_session_dir(tmp_path: Path, rename: dict[str, str] | None = None) -> Path:
    """Link the sample session's files into ``tmp_path / "data"``.

    The metadata and its associated files are copied, so a test can edit or
    delete them.

    Parameters
    ----------
    tmp_path : Path
        Directory to create the session folder in.
    rename : dict[str, str], optional
        Link a file under a different name.

    Returns
    -------
    Path
        The session folder.
    """
    rename = rename or {}
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for file in data_path.glob("20230622_sample_0*"):
        (data_dir / rename.get(file.name, file.name)).symlink_to(file.resolve())
    for name in ["20230622_sample_metadata.yml", "associated1.txt", "associated2.txt"]:
        shutil.copy(data_path / name, data_dir / name)
    return data_dir


@contextmanager
def no_read_permission(path: Path):
    """Take the read permission from ``path``; skip the test if it has no effect."""
    path.chmod(0)
    try:
        if os.access(path, os.R_OK):
            pytest.skip("file permissions are not enforced (root, or the file system)")
        yield
    finally:
        path.chmod(0o644)
