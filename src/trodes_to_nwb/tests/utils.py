"""Set the path to the bulk test data dir and copies the yaml/config files there"""

import os
from pathlib import Path
import shutil
from types import ModuleType

from trodes_to_nwb.convert_ephys import COMPRESSION
from trodes_to_nwb.parallel_compression import MAX_READ_THREADS
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO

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


def open_rec(path: Path | str) -> SpikeGadgetsRawIO:
    """A reader of a .rec file, with its header parsed."""
    reader = SpikeGadgetsRawIO(filename=str(path))
    reader.parse_header()
    return reader


def remove_system_clock(monkeypatch, file_name: str | None = None) -> None:
    """Read `file_name`, or every rec file, as if it had no system clock column."""
    parse_header = SpikeGadgetsRawIO._parse_header

    def parse_header_without_system_clock(self):
        parse_header(self)
        if file_name is None or Path(self.filename).name == file_name:
            self.sysClock_byte = False

    monkeypatch.setattr(
        SpikeGadgetsRawIO, "_parse_header", parse_header_without_system_clock
    )
