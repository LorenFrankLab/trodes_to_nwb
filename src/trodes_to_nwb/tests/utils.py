"""Set the path to the bulk test data dir and copies the yaml/config files there"""

import os
from pathlib import Path
import shutil
from types import ModuleType

from trodes_to_nwb.convert_ephys import MAX_READ_THREADS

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


# above the default's cap, so that it cannot be the default on any machine
NOT_THE_DEFAULT_THREADS = MAX_READ_THREADS + 1


class StopAfterIterator(Exception):
    """Raised with the `n_read_threads` of the iterator just built."""


def stop_after_iterator(monkeypatch, module: ModuleType) -> None:
    """Make `module.RecFileDataChunkIterator` build the iterator, then stop.

    The real iterator is built, then StopAfterIterator is raised with its
    `n_read_threads`, so a test sees the thread count a caller passed on
    without the conversion going further.
    """
    real_iterator_class = module.RecFileDataChunkIterator

    def build_then_stop(*args, **kwargs):
        raise StopAfterIterator(real_iterator_class(*args, **kwargs).n_read_threads)

    monkeypatch.setattr(module, "RecFileDataChunkIterator", build_then_stop)
