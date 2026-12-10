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

# Probe metadata for the sample session's tetrodes (device_type "tetrode_12.5").
TETRODE_PROBE_PATHS = [data_path / "tetrode_12.5.yml"]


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


def convert_sample(output_dir, **kwargs):
    """Convert the sample session (without the probe-reconfig metadata) serially."""
    # Not a module-level import: convert imports this module (via
    # convert_optogenetics), so importing convert here at load time is circular.
    from trodes_to_nwb.convert import create_nwbs

    exclude_reconfig_yaml = data_path / "20230622_sample_metadataProbeReconfig.yml"
    create_nwbs(
        path=data_path,
        output_dir=str(output_dir),
        fs_gui_dir=data_path,
        n_workers=1,
        query_expression=(
            f"animal == 'sample' and full_path != '{exclude_reconfig_yaml}'"
        ),
        **kwargs,
    )


def assert_no_partial_files(output_dir):
    """Assert that no hidden (e.g. temporary ``.partial``) file is in ``output_dir``."""
    leftovers = [p.name for p in output_dir.iterdir() if p.name.startswith(".")]
    assert leftovers == []
