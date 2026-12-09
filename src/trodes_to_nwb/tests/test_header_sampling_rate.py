"""Header ``samplingRate`` checked against the SysClock-measured counter rate (#237).

Some real .rec files state ``samplingRate="20000"`` while the Trodes counter
and the packets run at 30 kHz, or the reverse. These tests write small
synthetic .rec files whose counter runs at a chosen rate and check that
``check_file_timing`` raises on such files before conversion starts, without
false alarms on counter wraps, pauses, counter resets or garbage tails.
"""

from pathlib import Path
import re

import numpy as np
import pytest

from trodes_to_nwb.convert import (
    check_file_timing,
    check_header_sampling_rate,
    setup_logger,
)
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO

UINT32_PERIOD = 2**32
START_NS = 1_700_000_000 * 10**9  # 2023-11-14, in SysClock ns
N_PACKETS = 60_000


def _header(sampling_rate: int, sys_clock: bool) -> bytes:
    """Minimal .rec XML header: one DIO byte, optional SysClock, two ephys channels."""
    sys_clock_device = (
        '  <Device numBytes="8" available="1" name="SysClock"/>\n' if sys_clock else ""
    )
    return (
        '<?xml version="1.0"?>\n'
        "<Configuration>\n"
        f' <GlobalConfiguration systemTimeAtCreation="{START_NS // 10**6}"'
        ' timestampAtCreation="0"/>\n'
        f' <HardwareConfiguration numChannels="2" samplingRate="{sampling_rate}">\n'
        '  <Device numBytes="1" available="1" name="MCU_IO">\n'
        '   <Channel startByte="0" dataType="digital" input="1" bit="0"'
        ' id="MCU_Din1"/>\n'
        "  </Device>\n"
        f"{sys_clock_device}"
        " </HardwareConfiguration>\n"
        ' <SpikeConfiguration chanPerChip="2">\n'
        '  <SpikeNTrode id="1"><SpikeChannel hwChan="0"/>'
        '<SpikeChannel hwChan="1"/></SpikeNTrode>\n'
        " </SpikeConfiguration>\n"
        "</Configuration>\n"
    ).encode()


def _write_rec(
    path: Path,
    header_rate: int,
    counter: np.ndarray,
    sys_clock_ns: np.ndarray | None,
    garbage_tail: np.ndarray | None = None,
) -> str:
    """Write a synthetic .rec file.

    Parameters
    ----------
    path : Path
        File to write.
    header_rate : int
        ``samplingRate`` written in the header.
    counter : np.ndarray, shape (n_packets,)
        Trodes timestamp of each packet; written as uint32 (so it wraps).
    sys_clock_ns : np.ndarray or None, shape (n_packets,)
        SysClock of each packet in ns, or None for a file without SysClock.
    garbage_tail : np.ndarray or None, shape (n_garbage, packet_size)
        Raw bytes appended after the valid packets.

    Returns
    -------
    str
        The path written.
    """
    sys_clock = sys_clock_ns is not None
    n_packets = len(counter)
    fields = [
        ("sync", "u1"),
        ("dio", "u1"),
        *([("sys_clock", "<i8")] if sys_clock else []),
        ("timestamp", "<u4"),
        ("ephys", "<i2", (2,)),
    ]
    packets = np.zeros(n_packets, dtype=np.dtype(fields))
    packets["sync"] = 0x55
    packets["timestamp"] = (np.asarray(counter) % UINT32_PERIOD).astype(np.uint32)
    if sys_clock:
        packets["sys_clock"] = sys_clock_ns
    with open(path, "wb") as f:
        f.write(_header(header_rate, sys_clock))
        f.write(packets.tobytes())
        if garbage_tail is not None:
            assert garbage_tail.shape[1] == packets.dtype.itemsize
            f.write(garbage_tail.astype(np.uint8).tobytes())
    return str(path)


def _clocks(
    counter_rate: float,
    n_packets: int = N_PACKETS,
    first_counter: int = 1_000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Counter and SysClock of a recording whose counter runs at `counter_rate`.

    SysClock is stamped by the host as packets are read in blocks of 64, so
    packets in one block share a stamp that lags the true time by 0-2 ms.

    Returns
    -------
    counter : np.ndarray, shape (n_packets,)
    sys_clock_ns : np.ndarray, shape (n_packets,)
    """
    rng = np.random.default_rng(seed)
    counter = first_counter + np.arange(n_packets, dtype=np.int64)
    true_ns = START_NS + (counter - first_counter) * (1e9 / counter_rate)
    block_end = np.minimum((np.arange(n_packets) // 64 + 1) * 64 - 1, n_packets - 1)
    latency_ns = rng.uniform(0, 2e6, size=n_packets)[block_end]
    sys_clock_ns = (true_ns[block_end] + latency_ns).astype(np.int64)
    return counter, sys_clock_ns


def _io(path: str) -> SpikeGadgetsRawIO:
    io = SpikeGadgetsRawIO(path)
    io.parse_header()
    return io


@pytest.mark.parametrize(
    "header_rate, counter_rate", [(20000, 30000.0), (30000, 20000.0)]
)
def test_wrong_header_rate_raises_with_both_rates(tmp_path, header_rate, counter_rate):
    counter, sys_clock_ns = _clocks(counter_rate)
    path = _write_rec(tmp_path / "wrong_fs.rec", header_rate, counter, sys_clock_ns)

    with pytest.raises(ValueError) as err:
        check_file_timing([path], setup_logger("test", str(tmp_path / "test.log")))

    message = str(err.value)
    assert path in message
    assert f"samplingRate is {header_rate} Hz" in message
    measured = float(re.search(r"runs at ([\d.]+) counts", message).group(1))
    assert measured == pytest.approx(counter_rate, rel=0.01)
    assert "Reconfigure the .rec header" in message


@pytest.mark.parametrize("rate", [20000, 30000])
def test_correct_header_rate_passes(tmp_path, rate):
    counter, sys_clock_ns = _clocks(float(rate))
    path = _write_rec(tmp_path / "ok.rec", rate, counter, sys_clock_ns)

    check_file_timing([path], setup_logger("test", str(tmp_path / "test.log")))
    check_header_sampling_rate(_io(path))


def test_counter_wrap_passes(tmp_path):
    counter, sys_clock_ns = _clocks(
        30000.0, first_counter=UINT32_PERIOD - N_PACKETS // 2
    )
    path = _write_rec(tmp_path / "wrap.rec", 30000, counter, sys_clock_ns)
    raw = _io(path).get_analogsignal_timestamps(0, None)
    assert np.any(np.diff(raw.astype(np.int64)) < 0), "the counter must wrap"

    check_header_sampling_rate(_io(path))


def test_pause_passes(tmp_path):
    """A recording pause jumps both clocks by the same time."""
    counter, sys_clock_ns = _clocks(30000.0)
    half = N_PACKETS // 2
    counter[half:] += 30000 * 120  # 2 min pause
    sys_clock_ns[half:] += 120 * 10**9
    path = _write_rec(tmp_path / "pause.rec", 30000, counter, sys_clock_ns)

    check_header_sampling_rate(_io(path))


def test_counter_reset_passes(tmp_path):
    """A counter that restarts from 0 mid-file is not a rate mismatch."""
    counter, sys_clock_ns = _clocks(30000.0, first_counter=10**9)
    counter[N_PACKETS // 2 :] -= counter[N_PACKETS // 2]
    path = _write_rec(tmp_path / "reset.rec", 30000, counter, sys_clock_ns)

    check_header_sampling_rate(_io(path))


@pytest.mark.parametrize("garbage", ["zeros", "random"])
@pytest.mark.parametrize(
    "header_rate, counter_rate, raises",
    [(30000, 30000.0, False), (20000, 30000.0, True), (30000, 20000.0, True)],
)
def test_garbage_tail(tmp_path, garbage, header_rate, counter_rate, raises):
    """Garbage packets filling 75% of the file neither raise nor hide a mismatch.

    Real garbage tails reach 92% of a file (#235).
    """
    n_valid = int(N_PACKETS * 0.25)
    counter, sys_clock_ns = _clocks(counter_rate, n_packets=n_valid)
    packet_size = 1 + 1 + 8 + 4 + 2 * 2
    shape = (N_PACKETS - n_valid, packet_size)
    tail = (
        np.zeros(shape, dtype=np.uint8)
        if garbage == "zeros"
        else np.random.default_rng(1).integers(0, 256, size=shape, dtype=np.uint8)
    )
    path = _write_rec(
        tmp_path / "garbage.rec", header_rate, counter, sys_clock_ns, tail
    )

    if raises:
        with pytest.raises(ValueError, match="samplingRate"):
            check_header_sampling_rate(_io(path))
    else:
        check_header_sampling_rate(_io(path))


def test_no_sys_clock_is_not_checked(tmp_path):
    """Without SysClock the counter rate cannot be measured, so nothing raises."""
    counter, _ = _clocks(30000.0)
    path = _write_rec(tmp_path / "no_sysclock.rec", 20000, counter, None)

    check_file_timing([path], setup_logger("test", str(tmp_path / "test.log")))


def test_too_short_to_measure_is_not_flagged(tmp_path):
    """A file a few ms long cannot resolve the rate past SysClock stamping jitter."""
    counter, sys_clock_ns = _clocks(30000.0, n_packets=200)
    path = _write_rec(tmp_path / "short.rec", 30000, counter, sys_clock_ns)

    check_header_sampling_rate(_io(path))
