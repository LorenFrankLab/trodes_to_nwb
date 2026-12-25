"""Set the path to the bulk test data dir and copies the yaml/config files there"""

import os
from pathlib import Path
import shutil

import pandas as pd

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


def session_file_info(dates, animal="rat"):
    """Fake ``get_file_info`` table: one ``.rec`` file per ``(date, animal)`` session."""
    n = len(dates)
    return pd.DataFrame(
        {
            "date": list(dates),
            "animal": [animal] * n,
            "epoch": [1] * n,
            "tag": ["a1"] * n,
            "tag_index": [1] * n,
            "file_extension": [".rec"] * n,
            "full_path": [f"{d}.rec" for d in dates],
        }
    )
