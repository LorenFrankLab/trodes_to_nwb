"""Garbage tails at the end of .rec files are detected and dropped (#235)."""

import logging
import os
from pathlib import Path
import shutil

import numpy as np
from pynwb import NWBHDF5IO
import pytest

from trodes_to_nwb.convert import check_file_timing, create_nwbs
from trodes_to_nwb import data_end
from trodes_to_nwb.data_end import (
    FROZEN_BLOCK_PACKETS,
    MIN_VALID_RUN_PACKETS,
    find_valid_packet_count,
)
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO
from trodes_to_nwb.tests.utils import data_path

SAMPLING_RATE = 30000.0
CREATION_MS = 1_700_000_000_000  # header systemTimeAtCreation, Unix ms
FIRST_SYSCLOCK_NS = CREATION_MS * 10**6 + 2 * 10**9
NS_PER_TICK = 1e9 / SAMPLING_RATE
N_CLEAN = 20_437  # not on the grid that the search reads first
RNG_SEED = 235


def _header(with_sysclock: bool, n_channels: int = 0) -> bytes:
    device = (
        '<Device name="SysClock" numBytes="8" available="1"/>' if with_sysclock else ""
    )
    channels = "".join(f'<SpikeChannel hwChan="{i}"/>' for i in range(n_channels))
    ntrodes = f'<SpikeNTrode id="1">{channels}</SpikeNTrode>' if n_channels else ""
    return (
        '<?xml version="1.0"?>\n<Configuration>\n'
        f'<GlobalConfiguration systemTimeAtCreation="{CREATION_MS}" timestampAtCreation="0"/>\n'
        f'<HardwareConfiguration samplingRate="{SAMPLING_RATE:.0f}" '
        f'numChannels="{n_channels}">{device}</HardwareConfiguration>\n'
        f"<SpikeConfiguration>{ntrodes}</SpikeConfiguration>\n</Configuration>\n"
    ).encode()


def _packets(
    trodes_timestamp: np.ndarray,
    sysclock: np.ndarray | None = None,
    sync: np.ndarray | int = 0x55,
) -> np.ndarray:
    """Packets of a .rec file without channels: sync byte, [SysClock], counter."""
    fields = [("sync", "u1")]
    if sysclock is not None:
        fields.append(("sysclock", "<i8"))
    fields.append(("trodes_timestamp", "<u4"))
    packets = np.zeros(len(trodes_timestamp), dtype=np.dtype(fields))
    packets["sync"] = sync
    packets["trodes_timestamp"] = np.asarray(trodes_timestamp) % 2**32
    if sysclock is not None:
        packets["sysclock"] = sysclock
    return packets


def _clean_packets(
    n_packets: int = N_CLEAN, first_timestamp: int = 1_000_000, with_sysclock=True
) -> np.ndarray:
    """Contiguous valid packets; SysClock follows the counter with ms jitter."""
    ticks = np.arange(n_packets)
    sysclock = None
    if with_sysclock:
        jitter = np.random.default_rng(RNG_SEED).integers(0, 20_000, n_packets)
        sysclock = FIRST_SYSCLOCK_NS + (ticks * NS_PER_TICK).astype(np.int64) + jitter
        sysclock = np.maximum.accumulate(sysclock) + ticks  # strictly increasing
    return _packets(first_timestamp + ticks, sysclock)


def _write_rec(path: Path, packets: np.ndarray, garbage: bytes = b"") -> Path:
    """Write a .rec file: XML header, packets, then raw garbage bytes."""
    with open(path, "wb") as f:
        f.write(_header("sysclock" in packets.dtype.names))
        f.write(packets.tobytes())
        f.write(garbage)
    return path


def _read(path: Path) -> SpikeGadgetsRawIO:
    io = SpikeGadgetsRawIO(filename=str(path))
    io.parse_header()
    return io


def _sc157_tail(n_packets: int) -> np.ndarray:
    """Counters near 0 and near 2**32, SysClock in 1973 (as in SC157 20261011)."""
    rng = np.random.default_rng(RNG_SEED)
    near_zero = rng.integers(0, 1_000_000, n_packets)
    near_top = 2**32 - 1 - rng.integers(0, 1_000_000, n_packets)
    trodes_timestamp = np.where(rng.random(n_packets) < 0.5, near_zero, near_top)
    sysclock_1973 = 100_000_000 * 10**9 + rng.integers(0, 10**12, n_packets)
    return _packets(trodes_timestamp, sysclock_1973)


def _counter_steps_back_tail(clean: np.ndarray) -> np.ndarray:
    """11 packets: the counter steps back 11 ticks and goes on (as in SC92 20250218
    06_r3); SysClock, if any, keeps increasing."""
    last = clean[-1]
    ticks = np.arange(11)
    sysclock = None
    if "sysclock" in clean.dtype.names:
        sysclock = int(last["sysclock"]) + 10_000 + ticks * int(NS_PER_TICK)
    return _packets(int(last["trodes_timestamp"]) - 11 + ticks, sysclock)


@pytest.mark.parametrize(
    "tail_name, make_tail",
    [
        ("sc157", lambda clean: _sc157_tail(5_000).tobytes()),
        ("sc92", lambda clean: _counter_steps_back_tail(clean).tobytes()),
        ("zero bytes", lambda clean: bytes(3_000 * clean.dtype.itemsize)),
        # SC85 20241121 r2 style: framing intact, counter and SysClock zero
        (
            "zero fields",
            lambda clean: _packets(np.zeros(3_000), np.zeros(3_000)).tobytes(),
        ),
        (
            "random bytes",
            lambda clean: np.random.default_rng(RNG_SEED)
            .integers(0, 256, 3_000 * clean.dtype.itemsize, dtype=np.uint8)
            .tobytes(),
        ),
    ],
)
def test_garbage_tail_is_dropped(tmp_path, caplog, tail_name, make_tail):
    clean = _clean_packets()
    garbage = make_tail(clean)
    path = _write_rec(tmp_path / "tail.rec", clean, garbage)
    n_in_file = N_CLEAN + len(garbage) // clean.dtype.itemsize

    with caplog.at_level(logging.WARNING, logger="convert"):
        io = _read(path)

    assert io._raw_memmap.shape[0] == N_CLEAN
    tail = io.garbage_tail
    assert tail.n_packets_in_file == n_in_file
    assert tail.n_packets_kept == N_CLEAN
    assert tail.last_kept_trodes_timestamp == clean["trodes_timestamp"][-1]
    assert tail.last_kept_sysclock_ns == clean["sysclock"][-1]
    assert str(path) in caplog.text and f"of {n_in_file} packets" in caplog.text

    # every reader sees only the kept packets
    np.testing.assert_array_equal(
        io.get_analogsignal_timestamps(0, None), clean["trodes_timestamp"]
    )
    np.testing.assert_array_equal(io.get_sys_clock(0, None), clean["sysclock"])
    assert np.all(np.diff(io.get_regressed_systime(0, None)) > 0)


@pytest.mark.parametrize("with_sysclock", [True, False])
def test_counter_wrap_in_last_packets_is_kept(tmp_path, with_sysclock):
    """A uint32 counter wrap (#169) 300 packets before the end is data."""
    clean = _clean_packets(
        first_timestamp=2**32 - (N_CLEAN - 300), with_sysclock=with_sysclock
    )
    assert np.diff(clean["trodes_timestamp"].astype(np.int64)).min() < 0  # wraps
    io = _read(_write_rec(tmp_path / "wrap.rec", clean))
    assert io.garbage_tail is None
    assert io._raw_memmap.shape[0] == N_CLEAN


@pytest.mark.parametrize(
    "counter_jump_s, sysclock_jump_s",
    [
        (5.0, 5.0),  # pause: both clocks jump together
        (7.5, 5.0),  # header sampling rate off 1.5-fold
        (134.0, 72.0),  # SC127 20250923 r3: the two clocks jump different amounts
        (0.1, 0.0),  # counter-only jump of ~0.1 s
        (0.0, 0.5),  # SysClock-only step (late stamping)
        # Marcus 20260727 09_s9: heavy packet loss, the counter jumps ~125 s
        # between packets 1 ms apart in SysClock; real data, not garbage
        (125.0, 0.001),
    ],
)
def test_pause_in_last_packets_is_kept(tmp_path, counter_jump_s, sysclock_jump_s):
    clean = _clean_packets()
    after = slice(N_CLEAN - 400, None)
    clean["trodes_timestamp"][after] += np.uint32(round(counter_jump_s * SAMPLING_RATE))
    clean["sysclock"][after] += round(sysclock_jump_s * 1e9)
    io = _read(_write_rec(tmp_path / "pause.rec", clean))
    assert io.garbage_tail is None
    assert io._raw_memmap.shape[0] == N_CLEAN


def _pause(packets: np.ndarray, at: int, hours: float, clock_hours=None) -> None:
    """Makes both clocks jump before packet `at`, by default by the same time."""
    counts = round(hours * 3600 * SAMPLING_RATE)
    counter = packets["trodes_timestamp"].astype(np.int64)
    packets["trodes_timestamp"][at:] = (counter[at:] + counts) % 2**32
    if "sysclock" in packets.dtype.names:
        clock_hours = hours if clock_hours is None else clock_hours
        packets["sysclock"][at:] += round(clock_hours * 3600 * 1e9)


@pytest.mark.parametrize("n_after", [N_CLEAN // 2, 2_000, 300, 1])
@pytest.mark.parametrize("hours", [15, 25, 35, 45, 70])
@pytest.mark.parametrize("clock_is_early", [False, True])
def test_long_pause_is_kept(tmp_path, n_after, hours, clock_is_early):
    """Also one over which the counter goes round by more than half (19.9 h)."""
    clean = _clean_packets()
    pause = N_CLEAN - n_after
    # over a 15 h pause of a lab file the two clocks differed by 0.4 h
    _pause(clean, pause, hours, clock_hours=hours + 0.4)
    if clock_is_early:  # as at some pauses of lab files
        clean["sysclock"][pause - 1] = clean["sysclock"][pause] - 30_000
    io = _read(_write_rec(tmp_path / "pause.rec", clean))
    assert io.garbage_tail is None
    assert io._raw_memmap.shape[0] == N_CLEAN


@pytest.mark.parametrize("with_sysclock", [True, False])
@pytest.mark.parametrize("n_pauses", [2, 3, 4])
def test_pauses_that_add_up_are_kept(tmp_path, with_sysclock, n_pauses):
    """Each is short enough for the counter alone, but not all of them together."""
    clean = _clean_packets(with_sysclock=with_sysclock)
    for i in range(n_pauses):
        _pause(clean, N_CLEAN - 1_500 * (i + 1), hours=12)
    io = _read(_write_rec(tmp_path / "pauses.rec", clean))
    assert io.garbage_tail is None
    assert io._raw_memmap.shape[0] == N_CLEAN


@pytest.mark.parametrize("n_after", [N_CLEAN // 2, 300])
@pytest.mark.parametrize("hours", [25, 45])
def test_garbage_after_a_long_pause_is_dropped(tmp_path, n_after, hours):
    clean = _clean_packets()
    _pause(clean, N_CLEAN - n_after, hours)
    garbage = _sc157_tail(3_000).tobytes()
    io = _read(_write_rec(tmp_path / "both.rec", clean, garbage))
    assert io._raw_memmap.shape[0] == N_CLEAN
    assert io.garbage_tail.n_packets_in_file == N_CLEAN + 3_000


@pytest.mark.parametrize("n_packets", [N_CLEAN, 300])
@pytest.mark.parametrize("with_sysclock", [True, False])
def test_clean_file_is_unchanged(tmp_path, caplog, n_packets, with_sysclock):
    clean = _clean_packets(n_packets, with_sysclock=with_sysclock)
    with caplog.at_level(logging.WARNING, logger="convert"):
        io = _read(_write_rec(tmp_path / "clean.rec", clean))
    assert io.garbage_tail is None
    assert io._raw_memmap.shape[0] == n_packets
    assert "garbage" not in caplog.text


@pytest.mark.parametrize(
    "tail_name, make_tail",
    [
        ("counter steps back", _counter_steps_back_tail),
        (
            "random bytes",
            lambda clean: _packets(
                np.random.default_rng(RNG_SEED).integers(0, 2**32, 2_000),
                sync=np.random.default_rng(RNG_SEED + 1).integers(0, 256, 2_000),
            ),
        ),
    ],
)
def test_garbage_tail_without_sysclock(tmp_path, tail_name, make_tail):
    clean = _clean_packets(with_sysclock=False)
    tail = make_tail(clean)
    io = _read(_write_rec(tmp_path / "nosys.rec", clean, tail.tobytes()))
    assert io._raw_memmap.shape[0] == N_CLEAN
    assert io.garbage_tail.n_packets_in_file == N_CLEAN + len(tail)
    assert io.garbage_tail.last_kept_sysclock_ns is None
    np.testing.assert_array_equal(
        io.get_analogsignal_timestamps(0, None), clean["trodes_timestamp"]
    )


def test_replayed_old_packets_are_garbage(tmp_path):
    """Old packets replayed at the end are internally consistent but too early."""
    clean = _clean_packets()
    replay = clean[: 2 * MIN_VALID_RUN_PACKETS]
    io = _read(_write_rec(tmp_path / "replay.rec", clean, replay.tobytes()))
    assert io._raw_memmap.shape[0] == N_CLEAN


def test_short_valid_run_after_garbage_is_dropped(tmp_path):
    """Valid-looking packets after garbage count only if they form a long run."""
    # the counter ran on during the 100 garbage packets, so the resumed packets
    # pass every per-packet check
    clean = _clean_packets(N_CLEAN + 100 + MIN_VALID_RUN_PACKETS // 2)
    head, resumed = clean[:N_CLEAN], clean[N_CLEAN + 100 :]
    tail = np.concatenate([_sc157_tail(100), resumed])
    io = _read(_write_rec(tmp_path / "resume.rec", head, tail.tobytes()))
    assert io._raw_memmap.shape[0] == N_CLEAN


def _restarted_packets(head: np.ndarray, n_packets: int) -> np.ndarray:
    """Packets after a counter restart: the counter starts over, SysClock goes on."""
    ticks = np.arange(n_packets)
    sysclock = None
    if "sysclock" in head.dtype.names:
        sysclock = (
            int(head["sysclock"][-1]) + 10**9 + (ticks * NS_PER_TICK).astype(np.int64)
        )
    return _packets(100 + ticks, sysclock)


@pytest.mark.parametrize("restart_fraction", [0.3, 0.05])
@pytest.mark.parametrize("with_sysclock", [True, False])
def test_counter_restart_raises_instead_of_cutting(
    tmp_path, restart_fraction, with_sysclock
):
    """Well-formed packets on a restarted counter are data, not a garbage tail."""
    n_packets = 40_000
    n_restart = int(restart_fraction * n_packets)
    head = _clean_packets(n_packets - n_restart, with_sysclock=with_sysclock)
    path = _write_rec(
        tmp_path / "restart.rec",
        head,
        _restarted_packets(head, n_restart).tobytes(),
    )
    with pytest.raises(ValueError) as error:
        _read(path)
    message = str(error.value)
    assert str(path) in message
    assert (
        f"steps back from {head['trodes_timestamp'][-1]} to 100 at packet "
        f"{len(head)} (counted from 0)"
    ) in message
    assert f"first {MIN_VALID_RUN_PACKETS} of the {n_restart} packets" in message
    assert "counter restart" in message


def _wrong_sync(garbage, clean):
    garbage["sync"] = 0x54


def _clock_in_1973(garbage, clean):
    garbage["sysclock"] -= 50 * 365 * 86_400 * 10**9


def _clock_years_ahead(garbage, clean):
    garbage["sysclock"] += 5 * 365 * 86_400 * 10**9


def _old_clock(garbage, clean):
    garbage["sysclock"] -= 2 * 10**9


@pytest.mark.parametrize(
    "make_wrong",
    [_wrong_sync, _clock_in_1973, _clock_years_ahead, _old_clock],
)
def test_packets_wrong_in_one_field_are_garbage(tmp_path, make_wrong):
    """The other fields go on as in the data, so each check is needed."""
    # shorter than a run of valid packets, as old clocks go up like good ones
    packets = _clean_packets(N_CLEAN + MIN_VALID_RUN_PACKETS - 1)
    make_wrong(packets[N_CLEAN:], packets[:N_CLEAN].copy())
    io = _read(_write_rec(tmp_path / "one_field.rec", packets))
    assert io._raw_memmap.shape[0] == N_CLEAN


@pytest.mark.parametrize("with_sysclock", [True, False])
@pytest.mark.parametrize("is_stuck", [False, True])
def test_garbage_after_packet_loss_is_dropped(tmp_path, with_sysclock, is_stuck):
    """The counter is far ahead of the packet number, so only its steps are wrong."""
    clean = _clean_packets(with_sysclock=with_sysclock)
    clean["trodes_timestamp"][5_000:] += 5_000
    if with_sysclock:
        clean["sysclock"][5_000:] += int(5_000 * NS_PER_TICK)
    garbage = _counter_steps_back_tail(clean)
    if is_stuck:
        garbage = np.repeat(clean[-1:], 2_000)
        if with_sysclock:
            ticks = np.arange(1, 2_001)
            garbage["sysclock"] += (ticks * NS_PER_TICK).astype(np.int64)
    path = _write_rec(tmp_path / "loss.rec", clean, garbage.tobytes())
    assert _read(path)._raw_memmap.shape[0] == N_CLEAN


@pytest.mark.parametrize("n_head", [20_000, 20_001, 20_400, 20_500, 20_999])
@pytest.mark.parametrize("n_run", [MIN_VALID_RUN_PACKETS - 1, MIN_VALID_RUN_PACKETS])
def test_data_after_garbage_is_kept_from_the_minimum_run_on(tmp_path, n_head, n_run):
    packets = _clean_packets(n_head + 100 + n_run)
    packets[n_head : n_head + 100] = _sc157_tail(100)
    io = _read(_write_rec(tmp_path / "run.rec", packets))
    is_long_enough = n_run == MIN_VALID_RUN_PACKETS
    assert io._raw_memmap.shape[0] == (len(packets) if is_long_enough else n_head)


def test_file_without_valid_packets_raises(tmp_path):
    packets = _sc157_tail(5_000)
    packets["sync"][0] = 0
    with pytest.raises(ValueError, match="no run of"):
        _read(_write_rec(tmp_path / "all_garbage.rec", packets))


def _written_twice(packets: np.ndarray, at: int) -> np.ndarray:
    """The packets, with the one at `at` twice."""
    return np.insert(packets, at, packets[at])


@pytest.mark.parametrize("at", [N_CLEAN // 2, int(0.8 * N_CLEAN), N_CLEAN - 1_500])
@pytest.mark.parametrize("with_sysclock", [True, False])
def test_packet_written_twice_cuts_nothing(tmp_path, caplog, at, with_sysclock):
    packets = _written_twice(_clean_packets(with_sysclock=with_sysclock), at)
    io = _read(_write_rec(tmp_path / "twice.rec", packets))
    assert io._raw_memmap.shape[0] == N_CLEAN + 1
    assert io.garbage_tail is None
    assert not caplog.records


def test_garbage_after_a_packet_written_twice_is_dropped(tmp_path):
    packets = _written_twice(_clean_packets(), N_CLEAN // 2)
    path = _write_rec(tmp_path / "twice.rec", packets, _sc157_tail(2_000).tobytes())
    assert _read(path)._raw_memmap.shape[0] == N_CLEAN + 1


@pytest.mark.parametrize("hours", [25, 45])
def test_bad_packet_before_a_long_pause_cuts_nothing(tmp_path, hours):
    packets = _clean_packets()
    at = int(0.8 * N_CLEAN)
    _pause(packets, at, hours)
    packets["sysclock"][at - 500] = 0
    # as in lab files, the last clock before the pause can come from after it
    packets["sysclock"][at - 1] = packets["sysclock"][at] + 30_000
    io = _read(_write_rec(tmp_path / "pause.rec", packets))
    assert io._raw_memmap.shape[0] == N_CLEAN


@pytest.mark.parametrize("bad_packet", [0, 500])
@pytest.mark.parametrize("sysclock_shift_h", [0, -1])
def test_counter_restart_next_to_a_bad_packet_raises(
    tmp_path, bad_packet, sysclock_shift_h
):
    head = _clean_packets()
    restarted = _restarted_packets(head, 3_000)
    restarted["sysclock"] += sysclock_shift_h * 3_600 * 10**9
    restarted["sync"][bad_packet] = 0
    path = _write_rec(tmp_path / "restart.rec", head, restarted.tobytes())
    with pytest.raises(ValueError, match="counter restart"):
        _read(path)


def test_garbage_with_a_good_sysclock_ahead_of_the_counter_is_dropped(tmp_path):
    packets = _clean_packets(N_CLEAN + 3_000, first_timestamp=3_000_000_000)
    packets["trodes_timestamp"][N_CLEAN:] = 0
    io = _read(_write_rec(tmp_path / "ahead.rec", packets))
    assert io._raw_memmap.shape[0] == N_CLEAN


@pytest.mark.parametrize("make_counter", [np.zeros, None])
def test_garbage_ahead_of_the_counter_is_dropped_without_sysclock(
    tmp_path, make_counter
):
    """Garbage counters are ahead of a counter above 2**31, or by chance."""
    clean = _clean_packets(first_timestamp=3_000_000_000, with_sysclock=False)
    for seed in range(1 if make_counter else 20):
        counter = (
            make_counter(3_000)
            if make_counter
            else np.random.default_rng(seed).integers(0, 2**32, 3_000)
        )
        path = _write_rec(
            tmp_path / f"ahead_{seed}.rec", clean, _packets(counter).tobytes()
        )
        assert _read(path)._raw_memmap.shape[0] == N_CLEAN


def test_clock_with_a_resolution_of_1_ms_cuts_nothing(tmp_path):
    """Some 30 packets in a row share one SysClock."""
    packets = _clean_packets()
    packets["sysclock"] -= packets["sysclock"] % 10**6
    io = _read(_write_rec(tmp_path / "ms.rec", packets))
    assert io._raw_memmap.shape[0] == N_CLEAN


def test_stuck_sysclock_is_kept_while_the_counter_goes_on(tmp_path):
    packets = _clean_packets()
    packets["sysclock"][-5_000:] = packets["sysclock"][-5_000]
    io = _read(_write_rec(tmp_path / "stuck.rec", packets))
    assert io._raw_memmap.shape[0] == N_CLEAN


def test_packet_written_twice_and_clock_that_steps_back_cut_nothing(tmp_path):
    """SysClock steps back by less than a second when it is synchronized."""
    packets = _clean_packets()
    packets["sysclock"][-3_000:] -= 9 * 10**8
    packets = _written_twice(packets, N_CLEAN - 1_500)
    io = _read(_write_rec(tmp_path / "step.rec", packets))
    assert io._raw_memmap.shape[0] == N_CLEAN + 1


@pytest.mark.parametrize("with_sysclock", [True, False])
@pytest.mark.parametrize("n_after", [1_000, 8_000])
@pytest.mark.parametrize("n_garbage", [0, 2_000])
def test_one_packet_with_a_counter_ahead_cuts_no_data(
    tmp_path, with_sysclock, n_after, n_garbage
):
    packets = _clean_packets(with_sysclock=with_sysclock)
    at = N_CLEAN - n_after
    packets = np.insert(packets, at, packets[at])
    packets["trodes_timestamp"][at] += 10**9
    garbage = bytes(n_garbage * packets.dtype.itemsize)
    io = _read(_write_rec(tmp_path / "ahead.rec", packets, garbage))
    assert io._raw_memmap.shape[0] == N_CLEAN + 1


@pytest.mark.parametrize("n_bad", [1, 20])
def test_first_packets_with_a_bad_counter_raise(tmp_path, n_bad):
    """The error names the first packets and not a counter restart."""
    packets = _clean_packets()
    packets["trodes_timestamp"][:n_bad] = 2_000_000_000 + np.arange(n_bad)
    path = _write_rec(tmp_path / "first.rec", packets, _sc157_tail(500).tobytes())
    with pytest.raises(ValueError, match=rf"the first {n_bad} packet\(s\) do not go"):
        _read(path)


@pytest.mark.parametrize("n_garbage", [0, 2, 2_000])
@pytest.mark.parametrize("n_old, n_times", [(600, 1), (600, 2), (1_500, 1)])
def test_old_packets_before_data_cut_no_data(tmp_path, n_garbage, n_old, n_times):
    packets = _clean_packets()
    old = packets[5_000 : 5_000 + n_old]
    parts = [packets[: N_CLEAN - 1_200 * n_times]]
    for i in range(n_times, 0, -1):
        parts += [old, packets[N_CLEAN - 1_200 * i :][:1_200]]
    garbage = _sc157_tail(n_garbage).tobytes()
    io = _read(_write_rec(tmp_path / "old.rec", np.concatenate(parts), garbage))
    assert io._raw_memmap.shape[0] == N_CLEAN + n_old * n_times


def test_clock_that_steps_back_in_the_last_packets_cuts_nothing(tmp_path):
    packets = _clean_packets()
    packets["sysclock"][-500:] -= 9 * 10**8
    io = _read(_write_rec(tmp_path / "step.rec", packets))
    assert io._raw_memmap.shape[0] == N_CLEAN


@pytest.mark.parametrize("hours", [15, 45])
def test_old_packets_after_a_pause_with_unequal_clocks_are_garbage(tmp_path, hours):
    packets = _clean_packets()
    _pause(packets, 5_000, hours, clock_hours=hours + 0.4)
    old = packets[8_000:12_000]
    io = _read(_write_rec(tmp_path / "old.rec", packets, old.tobytes()))
    assert io._raw_memmap.shape[0] == N_CLEAN


def test_invalid_first_packets_with_a_counter_ahead_raise(tmp_path):
    packets = _clean_packets()
    packets["sync"][:50] = 0
    packets["trodes_timestamp"][:50] = 2_000_000_000
    with pytest.raises(ValueError, match=r"the first 50 packet\(s\) are not valid"):
        _read(_write_rec(tmp_path / "start.rec", packets))


@pytest.mark.parametrize("with_sysclock", [True, False])
def test_garbage_before_pauses_that_add_up_cuts_no_data(tmp_path, with_sysclock):
    """The last counter alone seems to be behind the one before the garbage."""
    packets = _clean_packets(with_sysclock=with_sysclock)
    for n_after in (2_000, 1_000):
        _pause(packets, N_CLEAN - n_after, hours=12)
    at = N_CLEAN - 2_700
    zeros = np.repeat(packets[at : at + 1], 1_200)
    zeros["sync"] = 0
    path = _write_rec(
        tmp_path / "pauses.rec", np.concatenate([packets[:at], zeros, packets[at:]])
    )
    assert _read(path)._raw_memmap.shape[0] == N_CLEAN + len(zeros)


@pytest.mark.parametrize("n_zero", [1, 500])
def test_data_after_old_packets_is_never_cut_silently(tmp_path, n_zero):
    """A counter of 0 is taken for a wrap, so the data after it seem to be behind."""
    n_before = N_CLEAN - 2_500
    packets = _clean_packets(first_timestamp=2**32 - n_before - 5_000)
    zeros = packets[n_before : n_before + n_zero].copy()
    zeros["trodes_timestamp"] = 0
    old = packets[n_before - 5_000 : n_before - 4_100]
    packets = np.concatenate([packets[:n_before], zeros, old, packets[n_before:]])
    path = _write_rec(tmp_path / "wrap.rec", packets, _sc157_tail(500).tobytes())
    if n_zero + len(old) < MIN_VALID_RUN_PACKETS:
        assert _read(path)._raw_memmap.shape[0] == len(packets)
    else:
        with pytest.raises(ValueError, match="counter restart"):
            _read(path)


@pytest.mark.parametrize("with_sysclock", [True, False])
def test_old_packets_in_a_file_with_packet_loss_are_not_kept(tmp_path, with_sysclock):
    """Their counter is ahead of the first one by more than their number.

    Without SysClock they look the same as data after a counter restart.
    """
    packets = _clean_packets(with_sysclock=with_sysclock)
    packets["trodes_timestamp"][2_000:] += 30_000
    if with_sysclock:
        packets["sysclock"][2_000:] += 10**9
    old = packets[N_CLEAN - 6_000 : N_CLEAN - 3_000]
    path = _write_rec(tmp_path / "loss.rec", packets, old.tobytes())
    if with_sysclock:
        assert _read(path)._raw_memmap.shape[0] == N_CLEAN
    else:
        with pytest.raises(ValueError, match="counter restart"):
            _read(path)


@pytest.mark.parametrize("n_after", [2, 300, 999])
def test_short_data_after_a_pause_is_kept_without_sysclock(tmp_path, n_after):
    """The packets after the pause count on by one, unlike the garbage after them."""
    packets = _clean_packets(with_sysclock=False)
    _pause(packets, N_CLEAN - 2_000, hours=5)
    _pause(packets, N_CLEAN - n_after, hours=5)
    garbage = _packets(np.zeros(2_000)).tobytes()
    io = _read(_write_rec(tmp_path / "pause.rec", packets, garbage))
    assert io._raw_memmap.shape[0] == N_CLEAN


@pytest.mark.parametrize("with_sysclock", [True, False])
def test_random_counters_that_happen_to_be_ahead_are_dropped(tmp_path, with_sysclock):
    clean = _clean_packets(with_sysclock=with_sysclock)
    counter = np.append([10**9, 2 * 10**9], np.zeros(1_000))
    clock = None
    if with_sysclock:
        clock = int(clean["sysclock"][-1]) + 33_333 * np.arange(1, 1_003)
    garbage = _packets(counter, clock)
    io = _read(_write_rec(tmp_path / "random.rec", clean, garbage.tobytes()))
    assert io._raw_memmap.shape[0] == N_CLEAN


def test_too_much_garbage_raises(tmp_path):
    clean = _clean_packets()
    path = _write_rec(
        tmp_path / "mostly_garbage.rec", clean, _sc157_tail(N_CLEAN).tobytes()
    )
    with pytest.raises(ValueError, match="mostly_garbage.rec"):
        _read(path)


N_CHANNELS = 32


def _frozen_session(
    *, n_frozen: int, clock_ratio: float = 35.0, with_sysclock: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Packets with channels, whose last ``n_frozen`` repeat one sample.

    As in 20260908_ST17_01: in the frozen packets the counter still goes up by one
    per packet, and SysClock ``clock_ratio`` times as fast.

    Returns the clean packets' counter and SysClock fields and all packets with
    their samples.
    """
    n_packets = N_CLEAN + n_frozen
    fields = _clean_packets(n_packets, with_sysclock=with_sysclock)
    if with_sysclock:
        ticks = np.arange(1, n_frozen + 1)
        fields["sysclock"][N_CLEAN:] = int(fields["sysclock"][N_CLEAN - 1]) + (
            ticks * NS_PER_TICK * clock_ratio
        ).astype(np.int64)
    packets = np.zeros(
        n_packets, dtype=fields.dtype.descr + [("ephys", "<i2", (N_CHANNELS,))]
    )
    for name in fields.dtype.names:
        packets[name] = fields[name]
    packets["ephys"] = np.random.default_rng(RNG_SEED).integers(
        -200, 200, (n_packets, N_CHANNELS)
    )
    packets["ephys"][N_CLEAN:] = packets["ephys"][N_CLEAN]
    return packets[:N_CLEAN], packets


def _write_with_channels(path: Path, packets: np.ndarray, garbage: bytes = b"") -> Path:
    header = _header("sysclock" in packets.dtype.names, N_CHANNELS)
    path.write_bytes(header + packets.tobytes() + garbage)
    return path


@pytest.mark.parametrize("n_garbage", [0, 1_000])
@pytest.mark.parametrize("n_frozen", [MIN_VALID_RUN_PACKETS, 4_321])
def test_frozen_end_is_dropped(tmp_path, caplog, n_frozen, n_garbage):
    clean, packets = _frozen_session(n_frozen=n_frozen)
    garbage = bytes(n_garbage * packets.dtype.itemsize)
    path = _write_with_channels(tmp_path / "frozen.rec", packets, garbage)
    with caplog.at_level(logging.WARNING, logger="convert"):
        io = _read(path)
    assert io._raw_memmap.shape[0] == N_CLEAN
    assert io.garbage_tail.n_packets_kept == N_CLEAN
    assert io.garbage_tail.n_packets_in_file == N_CLEAN + n_frozen + n_garbage
    assert io.garbage_tail.n_frozen_packets == n_frozen
    assert io.garbage_tail.last_kept_sysclock_ns == clean["sysclock"][-1]
    assert f"{n_frozen} of the dropped packets repeat one sample" in caplog.text
    # the times are those of the file without its frozen end
    alone = _read(_write_with_channels(tmp_path / "alone.rec", clean))
    assert alone.garbage_tail is None
    np.testing.assert_array_equal(
        io.get_regressed_systime(0, None), alone.get_regressed_systime(0, None)
    )


@pytest.mark.parametrize("n_garbage", [1, 300])
def test_garbage_before_a_frozen_end_is_dropped(tmp_path, n_garbage):
    _, packets = _frozen_session(n_frozen=4_000)
    packets["trodes_timestamp"][N_CLEAN - n_garbage : N_CLEAN] = 0
    io = _read(_write_with_channels(tmp_path / "between.rec", packets))
    assert io._raw_memmap.shape[0] == N_CLEAN - n_garbage
    assert io.garbage_tail.n_packets_in_file == len(packets)
    assert io.garbage_tail.n_frozen_packets == 4_000


def _no_change(packets):
    pass


def _one_live_byte(packets):
    """As in 20230915_SC1000_12_h1: the headstage stops, the inputs go on."""
    packets["ephys"][N_CLEAN + 1 :: 50, 0] += 1


@pytest.mark.parametrize(
    "kwargs, change",
    [
        # a silent or unplugged headstage, but the clocks agree
        (dict(n_frozen=4_000, clock_ratio=1.0), _no_change),
        # below the limit of MIN_FROZEN_CLOCK_RATIO
        (dict(n_frozen=4_000, clock_ratio=1.5), _no_change),
        (dict(n_frozen=4_000, with_sysclock=False), _no_change),
        (dict(n_frozen=MIN_VALID_RUN_PACKETS - 1), _no_change),
        (dict(n_frozen=4_000), _one_live_byte),
    ],
    ids=[
        "clocks agree",
        "slower drift",
        "no SysClock",
        "too short",
        "a channel is live",
    ],
)
def test_other_repeated_samples_are_kept(tmp_path, kwargs, change):
    _, packets = _frozen_session(**kwargs)
    change(packets)
    io = _read(_write_with_channels(tmp_path / "kept.rec", packets))
    assert io.garbage_tail is None
    assert io._raw_memmap.shape[0] == len(packets)


@pytest.mark.parametrize("channel", [0, -1])
@pytest.mark.parametrize("block_packets", [1, FROZEN_BLOCK_PACKETS])
def test_event_in_frozen_end_is_kept(tmp_path, monkeypatch, channel, block_packets):
    """The cut starts after the last packet that differs, even a single one."""
    monkeypatch.setattr(data_end, "FROZEN_BLOCK_PACKETS", block_packets)
    _, packets = _frozen_session(n_frozen=6_000)
    packets["ephys"][N_CLEAN + 2_345, channel] += 1
    io = _read(_write_with_channels(tmp_path / "event.rec", packets))
    assert io._raw_memmap.shape[0] == N_CLEAN + 2_346


def test_digital_event_in_frozen_end_is_kept(tmp_path):
    """The bytes before the clocks are compared too, not only the ephys."""
    _, packets = _frozen_session(n_frozen=6_000)
    sync, *others = packets.dtype.descr
    with_dio = np.zeros(len(packets), dtype=[sync, ("dio", "u1"), *others])
    for name in packets.dtype.names:
        with_dio[name] = packets[name]
    with_dio["dio"][N_CLEAN + 2_345] = 1
    clock_device = b'<Device name="SysClock"'
    header = _header(with_sysclock=True, n_channels=N_CHANNELS).replace(
        clock_device,
        b'<Device name="ECU_DIO" numBytes="1" available="1"/>' + clock_device,
    )
    path = tmp_path / "dio.rec"
    path.write_bytes(header + with_dio.tobytes())
    assert _read(path)._raw_memmap.shape[0] == N_CLEAN + 2_346


def test_counter_wrap_in_repeated_samples_cuts_nothing(tmp_path):
    _, packets = _frozen_session(n_frozen=4_000, clock_ratio=1.0)
    counter = np.arange(len(packets)) - (len(packets) - 500)
    packets["trodes_timestamp"] = counter % 2**32
    io = _read(_write_with_channels(tmp_path / "wrap.rec", packets))
    assert io.garbage_tail is None


def test_earlier_repeated_samples_are_kept(tmp_path):
    """Only the last stretch of repeated samples is cut, not one before live data
    that happens to repeat the same sample."""
    _, packets = _frozen_session(n_frozen=4_000)
    packets["ephys"][5_000:9_000] = packets["ephys"][-1]
    io = _read(_write_with_channels(tmp_path / "two.rec", packets))
    assert io._raw_memmap.shape[0] == N_CLEAN


def test_too_long_frozen_end_raises(tmp_path):
    _, packets = _frozen_session(n_frozen=N_CLEAN)
    path = _write_with_channels(tmp_path / "mostly_frozen.rec", packets)
    with pytest.raises(ValueError, match="mostly_frozen.rec.*repeat one sample"):
        _read(path)


def test_garbage_and_frozen_packets_count_together(tmp_path):
    """Neither is 25% of the file, but both together are."""
    _, packets = _frozen_session(n_frozen=5_000)
    garbage = bytes(5_000 * packets.dtype.itemsize)
    path = _write_with_channels(tmp_path / "both.rec", packets, garbage)
    with pytest.raises(ValueError, match="both.rec"):
        _read(path)


@pytest.mark.parametrize("n_after_jump", [400, 1_500])
def test_sysclock_jump_in_repeated_samples_cuts_nothing(tmp_path, n_after_jump):
    """One jump puts SysClock ahead on average, but the clocks agree around it."""
    _, packets = _frozen_session(n_frozen=4_000, clock_ratio=1.0)
    packets["sysclock"][-n_after_jump:] += 10**9
    io = _read(_write_with_channels(tmp_path / "jump.rec", packets))
    assert io.garbage_tail is None


def test_repeated_samples_are_kept_while_the_clocks_agree(tmp_path):
    n_agreeing, n_ahead = 3_000, 2_000
    _, packets = _frozen_session(n_frozen=n_agreeing + n_ahead, clock_ratio=1.0)
    ticks = np.arange(1, n_ahead + 1)
    packets["sysclock"][-n_ahead:] += (ticks * NS_PER_TICK * 34).astype(np.int64)
    io = _read(_write_with_channels(tmp_path / "agree.rec", packets))
    assert io._raw_memmap.shape[0] == N_CLEAN + n_agreeing


@pytest.mark.parametrize("pause_h", [0, 30])
def test_scan_reads_only_the_tail(tmp_path, pause_h):
    """A clean file is decided from about 2 * MIN_VALID_RUN_PACKETS packets."""

    class CountingPackets:
        def __init__(self, packets):
            self.packets, self.n_read, self.shape = packets, 0, packets.shape

        def __getitem__(self, key):
            block = self.packets[key]
            if key[1] == 0:  # the sync byte, read once for every packet read
                self.n_read += len(block)
            return block

    clean = _clean_packets(200_000)
    _pause(clean, 100_000, pause_h)
    raw = np.frombuffer(clean.tobytes(), dtype=np.uint8).reshape(len(clean), -1)
    packets = CountingPackets(raw)
    n_valid = find_valid_packet_count(
        packets,
        timestamp_byte=9,
        sysclock_byte=1,
        system_time_at_creation_ms=CREATION_MS,
        ns_per_count=NS_PER_TICK,
        filename="x.rec",
    )
    assert n_valid == len(clean)
    assert packets.n_read <= 2 * MIN_VALID_RUN_PACKETS + 5


def test_check_file_timing_uses_kept_packets(tmp_path):
    """The end time check reads the last kept packet, not the 1973 garbage."""
    clean = _clean_packets()
    path = _write_rec(tmp_path / "tail.rec", clean, _sc157_tail(5_000).tobytes())
    check_file_timing([str(path)], logging.getLogger("test"))


def test_create_nwbs_with_garbage_tail(tmp_path):
    """A session whose first rec file ends in garbage converts with its valid data."""
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    for name in [
        "20230622_sample_metadata.yml",
        *(
            f"20230622_sample_0{epoch}_a1{suffix}"
            for epoch in (1, 2)
            for suffix in (
                ".1.h264",
                ".1.trackgeometry",
                ".1.videoPositionTracking",
                ".1.videoTimeStamps",
                ".1.videoTimeStamps.cameraHWSync",
                ".stateScriptLog",
            )
        ),
    ]:
        os.symlink(data_path / name, session_dir / name)
    os.symlink(
        data_path / "20230622_sample_02_a1.rec",
        session_dir / "20230622_sample_02_a1.rec",
    )
    clean_rec = data_path / "20230622_sample_01_a1.rec"
    garbage_rec = session_dir / "20230622_sample_01_a1.rec"
    shutil.copyfile(clean_rec, garbage_rec)

    clean_io = [_read(clean_rec), _read(data_path / "20230622_sample_02_a1.rec")]
    packet_size = clean_io[0]._raw_memmap.shape[1]
    n_garbage = 3_000
    garbage = np.random.default_rng(RNG_SEED).integers(
        0, 256, (n_garbage, packet_size), dtype=np.uint8
    )
    garbage[:, 0] = 0x55
    tail = _sc157_tail(n_garbage)
    sysclock_byte, timestamp_byte = (
        clean_io[0].sysClock_byte,
        clean_io[0]._timestamp_byte,
    )
    for field, start in [
        ("sysclock", sysclock_byte),
        ("trodes_timestamp", timestamp_byte),
    ]:
        values = np.ascontiguousarray(tail[field])
        garbage[:, start : start + values.itemsize] = values.view(np.uint8).reshape(
            n_garbage, -1
        )
    with open(garbage_rec, "ab") as f:
        f.write(garbage.tobytes())

    output_dir = tmp_path / "out"
    output_dir.mkdir()
    create_nwbs(path=session_dir, output_dir=str(output_dir), fs_gui_dir=str(data_path))

    n_kept = [io._raw_memmap.shape[0] for io in clean_io]
    expected_timestamps = np.concatenate(
        [io.get_regressed_systime(0, None) for io in clean_io]
    )
    with NWBHDF5IO(output_dir / "sample20230622.nwb") as nwb_io:
        nwbfile = nwb_io.read()
        eseries = nwbfile.acquisition["e-series"]
        analog = nwbfile.processing["analog"]["analog"]["analog"]
        sample_count = nwbfile.processing["sample_count"]["sample_count"]

        assert (
            f"Garbage tail dropped from 20230622_sample_01_a1.rec: kept {n_kept[0]} of "
            f"{n_kept[0] + n_garbage} packets; last kept packet: Trodes timestamp "
            f"{clean_io[0].get_analogsignal_timestamps(n_kept[0] - 1, n_kept[0])[0]}, "
            f"SysClock {clean_io[0].get_sys_clock(n_kept[0] - 1, n_kept[0])[0]} ns."
        ) in sample_count.description
        assert "20230622_sample_02_a1.rec" not in sample_count.description

        assert eseries.data.shape[0] == analog.data.shape[0] == sum(n_kept)
        assert sample_count.data.shape[0] == sum(n_kept)
        timestamps = eseries.timestamps[:]
        assert np.all(np.diff(timestamps) > 0)
        np.testing.assert_array_equal(timestamps, expected_timestamps)
        np.testing.assert_array_equal(analog.timestamps[:], expected_timestamps)
        np.testing.assert_array_equal(sample_count.timestamps[:], expected_timestamps)
        for dio in nwbfile.processing["behavior"][
            "behavioral_events"
        ].time_series.values():
            assert np.isin(dio.timestamps[:], expected_timestamps).all()
