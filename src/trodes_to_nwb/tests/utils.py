"""Set the path to the bulk test data dir and copies the yaml/config files there"""

import os
from pathlib import Path
import shutil
import tempfile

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

# The bulk data also holds behavior_only.rec, whose name does not follow the
# session naming convention, so get_file_info rejects data_path as a whole.
# Tests that scan a folder scan this view of it instead: a temporary folder of
# symlinks to every entry of data_path except that file. It is removed at exit.
_session_data_dir = tempfile.TemporaryDirectory()
session_data_path = Path(_session_data_dir.name)
for _entry in data_path.iterdir():
    if _entry.name != "behavior_only.rec":
        (session_data_path / _entry.name).symlink_to(_entry)
