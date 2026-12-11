"""Set the path to the bulk test data dir and copies the yaml/config files there"""

import os
from pathlib import Path
import shutil

import yaml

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

SAMPLE_METADATA = "20230622_sample_metadata.yml"


def load_test_metadata(filename: str = SAMPLE_METADATA) -> dict:
    """Load a metadata yaml from the test data directory."""
    with open(data_path / filename) as stream:
        return yaml.safe_load(stream)


def write_sample_metadata(tmp_path: Path, modify) -> Path:
    """Write the sample metadata, changed in place by ``modify``, to ``tmp_path``."""
    metadata = load_test_metadata()
    modify(metadata)
    metadata_path = tmp_path / SAMPLE_METADATA
    metadata_path.write_text(yaml.safe_dump(metadata))
    return metadata_path
