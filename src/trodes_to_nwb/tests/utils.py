"""Set the path to the bulk test data dir and copies the yaml/config files there"""

import os
from pathlib import Path
import shutil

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
