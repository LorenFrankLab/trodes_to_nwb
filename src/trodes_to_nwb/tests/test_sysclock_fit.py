"""The straight-line SysClock fit must raise when SysClock and the Trodes counter
disagree somewhere in a file (#260).

Each test copies a real sample .rec and edits its SysClock column in place, so the
reader, header and packet layout are those of real data.
"""

import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from trodes_to_nwb.spike_gadgets_raw_io import (
    SYSCLOCK_FIT_MAX_RESIDUAL_S,
    SYSCLOCK_SIZE_BYTES,
    SpikeGadgetsRawIO,
    _describe_clock_disagreement,
)
from trodes_to_nwb.tests.utils import data_path

SAMPLE_REC = Path(data_path) / "behavior_only.rec"
NANOSECONDS_PER_SECOND = 10**9


def _reader(path: Path) -> SpikeGadgetsRawIO:
    io = SpikeGadgetsRawIO(filename=str(path))
    io.parse_header()
    return io


def _copy_with_sys_clock(tmp_path: Path, edit) -> Path:
    """Copy the sample .rec and replace its SysClock (ns) with ``edit(sys_clock)``."""
    path = tmp_path / SAMPLE_REC.name
    shutil.copyfile(SAMPLE_REC, path)
    io = _reader(path)
    offset, sys_byte = io._raw_memmap.offset, io.sysClock_byte
    shape = io._raw_memmap.shape
    del io
    packets = np.memmap(path, mode="r+", offset=offset, dtype="<u1", shape=shape)
    sys_clock = (
        packets[:, sys_byte : sys_byte + SYSCLOCK_SIZE_BYTES]
        .copy()
        .view(np.int64)
        .reshape(-1)
    )
    new_sys_clock = np.asarray(edit(sys_clock), dtype=np.int64)
    packets[:, sys_byte : sys_byte + SYSCLOCK_SIZE_BYTES] = new_sys_clock.view(
        np.uint8
    ).reshape(-1, SYSCLOCK_SIZE_BYTES)
    packets.flush()
    del packets
    return path


def test_sample_file_fit_passes():
    io = _reader(SAMPLE_REC)
    times = io.get_regressed_systime(0, None)
    assert len(times) == io._raw_memmap.shape[0]


def test_unequal_jump_raises(tmp_path):
    """SysClock jumps 60 s in the middle while the counter steps by one tick, as
    at a pause where the two clocks jump by different amounts."""

    def jump(sys_clock):
        out = sys_clock.copy()
        out[len(out) // 2 :] += 60 * NANOSECONDS_PER_SECOND
        return out

    path = _copy_with_sys_clock(tmp_path, jump)
    with pytest.raises(ValueError) as excinfo:
        _reader(path).get_regressed_systime(0, None)
    message = str(excinfo.value)
    assert path.name in message
    assert "#260" in message
    # the fit splits the 60 s step: about 30 s off next to the step
    off_s = float(re.search(r"SysClock is ([0-9.]+) s off", message).group(1))
    assert off_s == pytest.approx(30, abs=1)
    # names the case: SysClock jumps, the counter does not
    match = re.search(r"SysClock jumps \+([0-9.]+) s after packet (\d+)", message)
    assert match is not None, message
    assert float(match.group(1)) == pytest.approx(60, abs=0.1)
    n_packets = _reader(SAMPLE_REC)._raw_memmap.shape[0]
    assert int(match.group(2)) == n_packets // 2 - 1
    assert "counter is continuous" in message


def test_rate_stretch_raises(tmp_path):
    """For 1% of the file SysClock runs 36x faster than the counter, as in the
    real files where SysClock advanced ~1.2 ms per packet instead of 33 us."""

    def stretch(sys_clock):
        step = np.diff(sys_clock)
        start = len(step) // 3
        stop = start + len(step) // 100
        step[start:stop] *= 36
        return np.concatenate(([sys_clock[0]], sys_clock[0] + np.cumsum(step)))

    path = _copy_with_sys_clock(tmp_path, stretch)
    with pytest.raises(ValueError, match="#260") as excinfo:
        _reader(path).get_regressed_systime(0, None)
    assert "ran at different rates over a stretch" in str(excinfo.value)


def test_small_disagreement_passes(tmp_path):
    """A step just under the bound is accepted: the fit is off by about half the
    step, so a step of 1.9x the bound leaves the residual below it."""
    step_ns = int(1.9 * SYSCLOCK_FIT_MAX_RESIDUAL_S * NANOSECONDS_PER_SECOND)

    def small_jump(sys_clock):
        out = sys_clock.copy()
        out[len(out) // 2 :] += step_ns
        return out

    path = _copy_with_sys_clock(tmp_path, small_jump)
    io = _reader(path)
    times = io.get_regressed_systime(0, None)
    assert len(times) == io._raw_memmap.shape[0]


def test_single_packets_far_off_pass(tmp_path):
    """At some .rec pauses the packet just before the pause carries the SysClock
    from after it, so that one packet is off the fit by the whole pause length.
    A few such packets, even next to each other, must not raise."""

    def spikes(sys_clock):
        out = sys_clock.copy()
        for index in (len(out) // 4, len(out) // 2, len(out) // 2 + 1):
            out[index] += 60 * NANOSECONDS_PER_SECOND
        return out

    path = _copy_with_sys_clock(tmp_path, spikes)
    io = _reader(path)
    times = io.get_regressed_systime(0, None)
    assert len(times) == io._raw_memmap.shape[0]


SAMPLING_RATE = 30_000.0
N_SYNTHETIC = 20 * 2**12  # 20 blocks


def _synthetic_clocks(counter_jump_s=0.0, sys_clock_jump_s=0.0, at=N_SYNTHETIC // 2):
    """Counter and SysClock advancing one packet each, with optional jumps after
    packet ``at - 1``, and the straight-line fit between them."""
    packet = np.arange(N_SYNTHETIC, dtype=np.float64)
    trodestime = packet + (packet >= at) * counter_jump_s * SAMPLING_RATE
    sys_clock_ns = 1.7e18 + packet / SAMPLING_RATE * NANOSECONDS_PER_SECOND
    sys_clock_ns = sys_clock_ns + (packet >= at) * sys_clock_jump_s * 1e9
    slope, intercept = np.polyfit(trodestime, sys_clock_ns, 1)
    return trodestime, sys_clock_ns, slope, intercept


@pytest.mark.parametrize(
    "counter_jump_s, sys_clock_jump_s, expected",
    [
        (
            0.0,
            60.0,
            r"SysClock jumps \+60\.0 s after packet 40959 .*counter is continuous",
        ),
        (
            60.0,
            0.0,
            r"Trodes counter jumps \+60\.0 s after packet 40959 while SysClock is continuous",
        ),
        (
            60.0,
            20.0,
            r"Both clocks jump after packet 40959, unequally: the Trodes counter by \+60\.0 s and SysClock by \+20\.0 s",
        ),
    ],
)
def test_describe_clock_disagreement_names_the_jump(
    counter_jump_s, sys_clock_jump_s, expected
):
    trodestime, sys_clock_ns, slope, intercept = _synthetic_clocks(
        counter_jump_s, sys_clock_jump_s
    )
    # a single packet far off, as before some pauses, must not be taken as the jump
    sys_clock_ns[N_SYNTHETIC // 4] += 300e9
    description = _describe_clock_disagreement(
        trodestime, sys_clock_ns, slope, intercept, SAMPLING_RATE, i_start=0
    )
    assert re.search(expected, description), description


def test_describe_clock_disagreement_pause_split_across_packets():
    """At a real pause (Marcus 20260727 10_s10) SysClock jumped 1.9 s after one
    packet and the counter 43.4 s after the next. Both jumps count."""
    trodestime, _, _, _ = _synthetic_clocks(counter_jump_s=43.4)
    _, sys_clock_ns, _, _ = _synthetic_clocks(
        sys_clock_jump_s=1.9, at=N_SYNTHETIC // 2 - 1
    )
    slope, intercept = np.polyfit(trodestime, sys_clock_ns, 1)
    description = _describe_clock_disagreement(
        trodestime, sys_clock_ns, slope, intercept, SAMPLING_RATE, i_start=0
    )
    assert re.search(
        r"Both clocks jump after packet 40959, unequally: the Trodes counter by \+43\.4 s and "
        r"SysClock by \+1\.9 s",
        description,
    ), description


def test_describe_clock_disagreement_rate_stretch():
    trodestime, sys_clock_ns, slope, intercept = _synthetic_clocks()
    step = np.diff(sys_clock_ns)
    step[N_SYNTHETIC // 3 : N_SYNTHETIC // 3 + 3 * 2**12] *= 36
    sys_clock_ns = np.concatenate(
        ([sys_clock_ns[0]], sys_clock_ns[0] + np.cumsum(step))
    )
    slope, intercept = np.polyfit(trodestime, sys_clock_ns, 1)
    description = _describe_clock_disagreement(
        trodestime, sys_clock_ns, slope, intercept, SAMPLING_RATE, i_start=0
    )
    assert "different rates over a stretch" in description
