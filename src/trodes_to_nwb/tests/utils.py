"""Set the path to the bulk test data dir and copies the yaml/config files there"""

import os
from pathlib import Path
import shutil

from trodes_to_nwb.convert_ephys import COMPRESSION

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

# HDF5 paths of the datasets that ``compress`` applies to
LARGE_DATASETS = [
    "acquisition/e-series/data",
    "acquisition/e-series/timestamps",
    "processing/analog/analog/analog/data",
    "processing/analog/analog/analog/timestamps",
    "processing/sample_count/sample_count/data",
    "processing/sample_count/sample_count/timestamps",
]


def hdf5_filters(dataset) -> dict[int, tuple]:
    """Return the HDF5 filters of an h5py dataset as ``{filter id: options}``."""
    plist = dataset.id.get_create_plist()
    filters = [plist.get_filter(i) for i in range(plist.get_nfilters())]
    return {filter_id: options for filter_id, _, options, _ in filters}


def empty_blosc2_dataset(file, shape, dtype, chunks, name: str = "d"):
    """Create a dataset compressed with ``convert_ephys.COMPRESSION``, no chunk written."""
    return file.create_dataset(
        name, shape=shape, dtype=dtype, chunks=chunks, **COMPRESSION
    )
