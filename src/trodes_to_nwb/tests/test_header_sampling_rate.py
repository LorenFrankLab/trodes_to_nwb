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
from trodes_to_nwb.spike_gadgets_raw_io import (
    SpikeGadgetsRawIO,
    SpikeGadgetsRawIOPartial,
)
from trodes_to_nwb.tests.utils import data_path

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


def _io(path: str, sampling_rate: float | None = None) -> SpikeGadgetsRawIO:
    io = SpikeGadgetsRawIO(path, sampling_rate=sampling_rate)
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
    assert f"sampling rate in use is {header_rate} Hz (from the .rec header)" in message
    measured = float(re.search(r"runs at ([\d.]+) counts", message).group(1))
    assert measured == pytest.approx(counter_rate, rel=0.01)
    assert "header_reconfig_path" in message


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


def test_long_pause_with_counter_reset_passes(tmp_path):
    """A long pause whose counter step is a few % off doesn't dominate the rate.

    SC1002 20231002 12_h1: one sampled interval spans a 15 h pause in which the
    counter also reset, giving that interval a rate 2.7% low. Inside a 10% inlier
    window it was pooled and, as the longest interval by far, pulled the file's
    rate 2.5% low.
    """
    counter, sys_clock_ns = _clocks(30000.0)
    half = N_PACKETS // 2
    pause_s = 54_759
    counter[half:] += round(29_189.9 * pause_s)
    sys_clock_ns[half:] += pause_s * 10**9
    path = _write_rec(tmp_path / "long_pause.rec", 30000, counter, sys_clock_ns)

    rate, _ = _io(path).estimate_timestamp_rate()
    assert rate == pytest.approx(30000.0, rel=0.01)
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


# --------------------------------------------------------------------------- #
# A sampling rate given to the reader (from a header reconfig file) replaces the
# .rec header's samplingRate.
# --------------------------------------------------------------------------- #
def test_reader_uses_given_sampling_rate_for_time(tmp_path):
    """Without SysClock, times come from the counter and the rate in use."""
    counter, _ = _clocks(30000.0)
    path = _write_rec(tmp_path / "no_sysclock.rec", 20000, counter, None)

    io = _io(path, sampling_rate=30000.0)

    assert io._sampling_rate == 30000.0
    assert io._header_sampling_rate == 20000.0
    assert set(io.header["signal_channels"]["sampling_rate"]) == {30000.0}
    assert io._segment_t_stop(0, 0) == pytest.approx(N_PACKETS / 30000.0)
    systime = io.get_systime_from_trodes_timestamps(0, None)
    assert systime[-1] - systime[0] == pytest.approx((N_PACKETS - 1) / 30000.0)


def test_partial_reader_keeps_given_sampling_rate():
    # the partial reader needs a Multiplexed device, so use the sample .rec (30000)
    io = _io(str(data_path / "20230622_sample_01_a1.rec"), sampling_rate=20000.0)

    partial = SpikeGadgetsRawIOPartial(io, start_index=1000, stop_index=2000)

    assert partial._sampling_rate == 20000.0
    assert partial._header_sampling_rate == 30000.0
    partial_systime = partial.get_systime_from_trodes_timestamps(0, None)
    assert partial_systime[-1] - partial_systime[0] == pytest.approx(
        999 / 20000.0, abs=1e-6
    )


def test_reader_without_given_rate_uses_header(tmp_path):
    counter, _ = _clocks(30000.0)
    path = _write_rec(tmp_path / "no_sysclock.rec", 20000, counter, None)

    io = _io(path)

    assert io._sampling_rate == io._header_sampling_rate == 20000.0
    systime = io.get_systime_from_trodes_timestamps(0, None)
    assert systime[-1] - systime[0] == pytest.approx((N_PACKETS - 1) / 20000.0)


def test_check_uses_given_sampling_rate(tmp_path):
    counter, sys_clock_ns = _clocks(30000.0)
    path = _write_rec(tmp_path / "wrong_fs.rec", 20000, counter, sys_clock_ns)
    logger = setup_logger("test", str(tmp_path / "test.log"))

    check_header_sampling_rate(_io(path, sampling_rate=30000.0))
    check_file_timing([path], logger, sampling_rate=30000.0)

    with pytest.raises(ValueError) as err:
        check_file_timing([path], logger, sampling_rate=25000.0)
    message = str(err.value)
    assert (
        "sampling rate in use is 25000 Hz (from the header reconfig file; "
        "the .rec header says 20000 Hz)" in message
    )
    assert "header_reconfig_path" in message


def test_given_rate_without_sys_clock_must_match_header(tmp_path):
    """Without SysClock a different given rate cannot be verified, so it raises."""
    counter, _ = _clocks(30000.0)
    path = _write_rec(tmp_path / "no_sysclock.rec", 20000, counter, None)
    logger = setup_logger("test", str(tmp_path / "test.log"))

    check_file_timing([path], logger, sampling_rate=20000.0)
    with pytest.raises(ValueError, match="without SysClock") as err:
        check_file_timing([path], logger, sampling_rate=30000.0)
    message = str(err.value)
    assert path in message
    assert "30000 Hz" in message and "20000 Hz" in message
