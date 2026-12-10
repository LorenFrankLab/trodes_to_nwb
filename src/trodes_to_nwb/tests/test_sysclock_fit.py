"""The straight-line SysClock fit must raise when SysClock and the Trodes counter
disagree somewhere in a file (#260).

The tests on real clocks take the counter and SysClock of a sample .rec and edit
SysClock; one writes them back into a .rec to go through the reader, the others
fit the arrays directly.
"""

import re
from pathlib import Path

import numpy as np
import pytest

from trodes_to_nwb import spike_gadgets_raw_io
from trodes_to_nwb.spike_gadgets_raw_io import (
    SYSCLOCK_FIT_MAX_RESIDUAL_S,
    SYSCLOCK_RESIDUAL_BLOCK,
    SYSCLOCK_RESIDUAL_CHUNK_SIZE,
    SpikeGadgetsRawIO,
    _describe_clock_disagreement,
)
from trodes_to_nwb.tests.utils import (
    data_path,
    make_array_backed_io,
    write_rec_with_clocks,
)

SAMPLE_REC = Path(data_path) / "behavior_only.rec"
NANOSECONDS_PER_SECOND = 10**9


def _reader(path: Path) -> SpikeGadgetsRawIO:
    io = SpikeGadgetsRawIO(filename=str(path))
    io.parse_header()
    return io


@pytest.fixture(scope="module")
def sample_clocks() -> tuple[np.ndarray, np.ndarray]:
    """Trodes counter (as int64) and SysClock (ns) of each packet of the sample
    .rec."""
    io = _reader(SAMPLE_REC)
    return (
        np.array(io.get_analogsignal_timestamps(0, None), dtype=np.int64),
        np.array(io.get_sys_clock(0, None)),
    )


def _stretch(clock: np.ndarray, start: int, stop: int, factor: float) -> np.ndarray:
    """``clock`` advancing ``factor`` times as fast from packet ``start`` to
    ``stop``, and as before around it."""
    step = np.diff(clock)
    step[start:stop] *= factor
    return np.concatenate(([clock[0]], clock[0] + np.cumsum(step)))


def test_sample_file_fit_passes():
    io = _reader(SAMPLE_REC)
    times = io.get_regressed_systime(0, None)
    assert len(times) == io._raw_memmap.shape[0]


def test_unequal_jump_raises(tmp_path, sample_clocks):
    """SysClock jumps 60 s in the middle while the counter steps by one tick, as
    at a pause where the two clocks jump by different amounts."""
    counter, sys_clock = sample_clocks
    n_packets = len(sys_clock)
    jumped = sys_clock.copy()
    jumped[n_packets // 2 :] += 60 * NANOSECONDS_PER_SECOND
    path = tmp_path / SAMPLE_REC.name
    write_rec_with_clocks(path, SAMPLE_REC, counter, jumped)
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
    assert int(match.group(2)) == n_packets // 2 - 1
    assert "counter is continuous" in message


def test_rate_stretch_raises(sample_clocks):
    """For 1% of the file SysClock runs 36x faster than the counter, as in the
    real files where SysClock advanced ~1.2 ms per packet instead of 33 us."""
    counter, sys_clock = sample_clocks
    start = (len(sys_clock) - 1) // 3
    stretched = _stretch(sys_clock, start, start + (len(sys_clock) - 1) // 100, 36)
    with pytest.raises(ValueError, match="#260") as excinfo:
        make_array_backed_io(counter, stretched).get_regressed_systime(0, None)
    assert "ran at different rates over a stretch" in str(excinfo.value)


def _step_under_bound(sys_clock: np.ndarray) -> np.ndarray:
    """A step of 1.9x the bound: the fit is off by about half the step, so the
    residual stays below the bound."""
    out = sys_clock.copy()
    out[len(out) // 2 :] += int(
        1.9 * SYSCLOCK_FIT_MAX_RESIDUAL_S * NANOSECONDS_PER_SECOND
    )
    return out


def _single_packets_far_off(sys_clock: np.ndarray) -> np.ndarray:
    """At some .rec pauses the packet just before the pause carries the SysClock
    from after it, so that one packet is off the fit by the whole pause length.
    A few such packets, even next to each other."""
    out = sys_clock.copy()
    for index in (len(out) // 4, len(out) // 2, len(out) // 2 + 1):
        out[index] += 60 * NANOSECONDS_PER_SECOND
    return out


@pytest.mark.parametrize("edit", [_step_under_bound, _single_packets_far_off])
def test_disagreement_within_bound_passes(sample_clocks, edit):
    counter, sys_clock = sample_clocks
    io = make_array_backed_io(counter, edit(sys_clock))
    times = io.get_regressed_systime(0, None)
    assert len(times) == len(sys_clock)


SAMPLING_RATE = 30_000.0
N_SYNTHETIC = 20 * 2**12  # 20 blocks


def _synthetic_clocks(
    counter_jump_s=0.0, sys_clock_jump_s=0.0, at=None, n_packets=N_SYNTHETIC
):
    """Counter and SysClock advancing one packet each, with optional jumps after
    packet ``at - 1`` (default the middle), and the straight-line fit between
    them."""
    if at is None:
        at = n_packets // 2
    packet = np.arange(n_packets, dtype=np.float64)
    trodestime = packet + (packet >= at) * counter_jump_s * SAMPLING_RATE
    sys_clock_ns = 1.7e18 + packet / SAMPLING_RATE * NANOSECONDS_PER_SECOND
    sys_clock_ns = (
        sys_clock_ns + (packet >= at) * sys_clock_jump_s * NANOSECONDS_PER_SECOND
    )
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
    trodestime, sys_clock_ns, _, _ = _synthetic_clocks()
    sys_clock_ns = _stretch(
        sys_clock_ns, N_SYNTHETIC // 3, N_SYNTHETIC // 3 + 3 * 2**12, 36
    )
    slope, intercept = np.polyfit(trodestime, sys_clock_ns, 1)
    description = _describe_clock_disagreement(
        trodestime, sys_clock_ns, slope, intercept, SAMPLING_RATE, i_start=0
    )
    assert "different rates over a stretch" in description


@pytest.mark.parametrize(
    "chunk_size", [2 * SYSCLOCK_RESIDUAL_BLOCK, SYSCLOCK_RESIDUAL_CHUNK_SIZE]
)
def test_last_packets_far_off_pass_whatever_the_chunks(monkeypatch, chunk_size):
    """The packets after the last full block are judged over the last full-size
    block, not on their own, however the residual is chunked: two packets far
    off at the end count no more than two anywhere else."""
    monkeypatch.setattr(
        spike_gadgets_raw_io, "SYSCLOCK_RESIDUAL_CHUNK_SIZE", chunk_size
    )
    n_packets = 4 * SYSCLOCK_RESIDUAL_BLOCK + 2
    trodestime, sys_clock_ns, _, _ = _synthetic_clocks(n_packets=n_packets)
    sys_clock_ns[-2:] += 60 * NANOSECONDS_PER_SECOND
    io = make_array_backed_io(trodestime, sys_clock_ns)
    assert len(io.get_regressed_systime(0, None)) == n_packets


def test_step_after_last_full_block_is_described_where_it_raises():
    """A step after the last full block shows only in the block of the last
    packets. The error reports that block and names the step in it."""
    n_full = 20 * SYSCLOCK_RESIDUAL_BLOCK
    n_packets = n_full + 3000
    trodestime, sys_clock_ns, _, _ = _synthetic_clocks(
        sys_clock_jump_s=60.0, at=n_full + 100, n_packets=n_packets
    )
    io = make_array_backed_io(trodestime, sys_clock_ns)
    with pytest.raises(ValueError) as excinfo:
        io.get_regressed_systime(0, None)
    message = str(excinfo.value)
    assert f"from packet {n_packets - SYSCLOCK_RESIDUAL_BLOCK}," in message
    assert re.search(
        rf"SysClock jumps \+60\.0 s after packet {n_full + 99} ", message
    ), message
