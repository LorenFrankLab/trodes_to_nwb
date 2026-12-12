"""Set the path to the bulk test data dir and copies the yaml/config files there"""

import os
from pathlib import Path
import shutil

import numpy as np

from trodes_to_nwb.spike_gadgets_raw_io import UINT32_WRAP, SpikeGadgetsRawIO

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


def make_array_backed_io(
    counter: np.ndarray,
    sys_clock_ns: np.ndarray,
    global_offset: int = 0,
    params: dict | None = None,
    sampling_rate: float = 30000.0,
) -> SpikeGadgetsRawIO:
    """Build a bare SpikeGadgetsRawIO wired to fixed timestamp/sysclock arrays.

    Parameters
    ----------
    counter : np.ndarray, shape (n_packets,)
        Trodes counter of each packet.
    sys_clock_ns : np.ndarray, shape (n_packets,)
        SysClock of each packet in nanoseconds.
    global_offset : int, optional
        Row of the first packet in the full recording, as for a partial reader.
    params : dict, optional
        Fitted SysClock parameters to inherit; None to fit.
    sampling_rate : float, optional
        Trodes counter ticks per second.

    Returns
    -------
    SpikeGadgetsRawIO
        A reader whose `get_analogsignal_timestamps` and `get_sys_clock` slice
        the arrays given.
    """
    io = SpikeGadgetsRawIO.__new__(SpikeGadgetsRawIO)
    io.filename = "array-backed.rec"
    io._sampling_rate = sampling_rate
    io.regressed_systime_parameters = {} if params is None else params
    io._global_sample_offset = global_offset

    def _ts(i_start, i_stop):
        stop = len(counter) if i_stop is None else i_stop
        return counter[i_start:stop]

    def _sys(i_start, i_stop):
        stop = len(sys_clock_ns) if i_stop is None else i_stop
        return sys_clock_ns[i_start:stop]

    io.get_analogsignal_timestamps = _ts
    io.get_sys_clock = _sys
    return io


def write_rec_with_clocks(
    path: Path, sample_rec: Path, counter: np.ndarray, sys_clock_ns: np.ndarray
) -> None:
    """Write a .rec with a sample's header and packets but the clocks given.

    Copies the header and first ``len(counter)`` packets of `sample_rec` to
    `path`, overwriting each packet's uint32 Trodes timestamp with
    ``counter % 2**32`` and its int64 SysClock with `sys_clock_ns`.

    Parameters
    ----------
    path : Path
        The .rec to write.
    sample_rec : Path
        The .rec to take the header and packets from; it must have at least
        ``len(counter)`` packets.
    counter : np.ndarray, shape (n_packets,)
        Trodes counter of each packet.
    sys_clock_ns : np.ndarray, shape (n_packets,)
        SysClock of each packet in nanoseconds.
    """
    io = SpikeGadgetsRawIO(filename=str(sample_rec))
    io.parse_header()
    packet_size = io._raw_memmap.shape[1]
    n_packets = counter.size
    with open(sample_rec, "rb") as f:
        while b"</Configuration>" not in f.readline():
            pass
        header_size = f.tell()
        f.seek(0)
        content = bytearray(f.read(header_size + n_packets * packet_size))
    packets = np.frombuffer(content, dtype=np.uint8, offset=header_size).reshape(
        n_packets, packet_size
    )
    ts_byte, sys_byte = io._timestamp_byte, io.sysClock_byte
    packets[:, ts_byte : ts_byte + 4] = (
        (counter % UINT32_WRAP).astype("<u4").view(np.uint8).reshape(-1, 4)
    )
    packets[:, sys_byte : sys_byte + 8] = (
        np.asarray(sys_clock_ns).astype("<i8").view(np.uint8).reshape(-1, 8)
    )
    path.write_bytes(content)
