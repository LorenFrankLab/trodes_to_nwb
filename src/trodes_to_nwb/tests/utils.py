"""Set the path to the bulk test data dir and copies the yaml/config files there"""

import os
from pathlib import Path
import shutil
from types import ModuleType

import numpy as np

from trodes_to_nwb.convert_ephys import MAX_READ_THREADS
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


def write_rec_with_clocks(
    path: Path, sample_rec: Path, counter: np.ndarray, sys_clock: np.ndarray
) -> None:
    """Write a .rec with the header and packets of another, but the clocks given.

    Parameters
    ----------
    path : Path
        The .rec to write.
    sample_rec : Path
        The .rec to take the header and the first ``len(counter)`` packets from.
    counter : np.ndarray of int, shape (n_packets,)
        Trodes counter of each packet; its lowest 32 bits are written.
    sys_clock : np.ndarray of int64, shape (n_packets,)
        System clock of each packet in ns.
    """
    io = open_rec(sample_rec)
    packets = np.array(io._raw_memmap[: len(counter)])
    assert len(packets) == len(counter)
    for byte, values in [
        (io._timestamp_byte, counter.astype(np.uint32)),
        (io.sysClock_byte, sys_clock.astype(np.int64)),
    ]:
        values = values.view(np.uint8).reshape(len(packets), -1)
        packets[:, byte : byte + values.shape[1]] = values
    header = Path(sample_rec).read_bytes()[: io._raw_memmap.offset]
    path.write_bytes(header + packets.tobytes())
