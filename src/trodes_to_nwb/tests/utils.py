"""Set the path to the bulk test data dir and copies the yaml/config files there"""

import filecmp
import os
from pathlib import Path
import shutil


def sync_tracked_files(source: Path, destination: Path) -> None:
    """Copy each file under `source` into `destination` unless an identical
    copy is already there.

    Compares content, not modification time, so a cached `destination` picks
    up edits to the tracked files.

    Parameters
    ----------
    source : Path
        Directory of tracked test files.
    destination : Path
        Directory to copy them into.
    """
    for source_file in source.rglob("*"):
        if "__pycache__" in source_file.parts or not source_file.is_file():
            continue
        destination_file = destination / source_file.relative_to(source)
        if destination_file.is_file() and filecmp.cmp(
            source_file, destination_file, shallow=False
        ):
            continue
        destination_file.parent.mkdir(parents=True, exist_ok=True)
        # replace, rather than write through, a symlink to shared data
        destination_file.unlink(missing_ok=True)
        shutil.copy2(source_file, destination_file)


yaml_path = Path(__file__).resolve().parent / "test_data"

data_path = os.environ.get("DOWNLOAD_DIR", None)
if data_path is not None:
    # running from the GitHub Action workflow
    data_path = Path(data_path)
    sync_tracked_files(yaml_path, data_path)
else:
    # running locally -- bulk test data is the same directory as the test yaml files
    data_path = yaml_path

del yaml_path
