import numpy as np
import pytest
from scipy.stats import linregress

from trodes_to_nwb import packet_times
from trodes_to_nwb.packet_times import (
    MAX_SUMMED_VALUES,
    ClockBlock,
    CounterRuns,
    FitSums,
    LazyConcatenation,
    join_clock_blocks,
)

N_PACKETS = 5000
NS_PER_COUNT = 1e9 / 30_000
COUNTS_PER_HOUR = 30_000 * 3600


def make_clock(case: str) -> tuple[np.ndarray, np.ndarray]:
    """The counter before it is cut to 32 bits, and the system clock in ns, int64."""
    rng = np.random.default_rng(0)
    counter = np.arange(N_PACKETS, dtype=np.int64) + 123_456
    if case == "drops":
        # single drops, next to each other and on block edges, and larger gaps
        for packet, n_dropped in [(1, 1), (2, 1), (700, 1), (1400, 1), (3000, 40)]:
            counter[packet:] += n_dropped
    elif case == "backwards":
        counter[2000:] -= 10
    elif case == "repeated":
        counter[2000:] -= 1
    elif case == "last packet":
        counter[-1] += 1
    elif case == "wrap":
        counter += 2**32 - counter[1400]  # at a block edge
    elif case == "wrap at a drop":
        counter[1000:] += 1
        counter += 2**32 - counter[1000]
    elif case == "wrap at a gap":
        counter[1000:] += 5000
        counter += 2**32 + 40 - counter[1000]
    sys_clock = (1_700_000_000 * 10**9 + counter * 1e9 / 30_000).astype(np.int64)
    sys_clock += rng.integers(-50_000, 50_000, N_PACKETS)
    return counter, sys_clock


CASES = [
    "regular",
    "drops",
    "backwards",
    "repeated",
    "last packet",
    "wrap",
    "wrap at a drop",
    "wrap at a gap",
]


def join(counter, sys_clock=None, block_packets=700, ns_per_count=NS_PER_COUNT):
    timestamps = counter.astype(np.uint32)
    return join_clock_blocks(
        [
            ClockBlock(
                timestamps[i : i + block_packets],
                None if sys_clock is None else sys_clock[i : i + block_packets],
                ns_per_count,
            )
            for i in range(0, len(timestamps), block_packets)
        ]
    )


@pytest.mark.parametrize("block_packets", [10, 700, N_PACKETS])
@pytest.mark.parametrize("case", CASES)
def test_counter_runs_give_back_every_value(case, block_packets):
    expected, _ = make_clock(case)
    counter, _, _ = join(expected, block_packets=block_packets)

    assert len(counter) == N_PACKETS
    assert len(counter.starts) <= 6  # not one per block
    for rows in [
        slice(None),
        slice(0, 1),
        slice(1, 3),
        slice(699, 1401),
        slice(1999, 2001),
        slice(4000, 9999),
        slice(300, 300),
        np.array([4999, 0, 2000, 1, 1999, 0]),
        np.array([], dtype=int),
    ]:
        np.testing.assert_array_equal(counter[rows], expected[rows])


CORRUPT_PACKETS = {
    "one": [2000],
    "first": [0],
    "last": [N_PACKETS - 1],
    "adjacent": [2000, 2001],
    "at a block edge": [1399, 1400, 1401],
    "a whole block": range(1400, 2100),
    "tail": range(N_PACKETS - 200, N_PACKETS),
    "every third": range(0, N_PACKETS, 3),
}


@pytest.mark.parametrize("block_packets", [10, 700, N_PACKETS])
@pytest.mark.parametrize("packets", CORRUPT_PACKETS.values(), ids=CORRUPT_PACKETS)
@pytest.mark.parametrize("case", ["regular", "wrap"])
@pytest.mark.parametrize("has_clock", [False, True])
def test_corrupt_values_change_no_other_packet(case, packets, block_packets, has_clock):
    """However many there are, they do not count as wraps."""
    good, good_clock = make_clock(case)
    packets = np.array(packets)
    is_good = ~np.isin(np.arange(N_PACKETS), packets)
    for seed in range(1 if block_packets <= 10 else 4):  # many blocks are slow
        rng = np.random.default_rng(seed)
        corrupt = good.copy()
        corrupt[packets] = rng.integers(0, 2**32, len(packets))
        sys_clock = None
        if has_clock:
            sys_clock = good_clock.copy()
            sys_clock[packets] = rng.integers(-(2**63), 2**63 - 1, len(packets))
        counter, _, _ = join(corrupt, sys_clock, block_packets)

        np.testing.assert_array_equal(
            counter[:].astype(np.uint32), corrupt.astype(np.uint32)
        )
        assert_same_but_for_wraps(counter[:][is_good], good[is_good])
        if case == "regular":
            np.testing.assert_array_equal(counter[:][is_good], good[is_good])
            assert len(counter.wraps()) == 0


@pytest.mark.parametrize("has_clock", [False, True])
@pytest.mark.parametrize("packets", ["first", "every third"])
def test_corrupt_values_in_blocks_of_one_packet(packets, has_clock):
    """No block has two packets in a row: runs are found only by joining the blocks."""
    test_corrupt_values_change_no_other_packet(
        "regular", CORRUPT_PACKETS[packets], 1, has_clock
    )


@pytest.mark.parametrize(
    "case, packets",
    [
        ("regular", []),
        ("backwards", []),
        ("wrap", [1400]),
        ("wrap at a drop", [1000]),
        ("wrap at a gap", [1000]),
    ],
)
def test_wraps(case, packets):
    expected, _ = make_clock(case)
    counter, _, _ = join(expected)
    np.testing.assert_array_equal(counter.wraps(), packets)


def test_several_wraps_with_steps_back_over_one():
    counter = CounterRuns(
        np.array([0, 10, 12, 20]),
        np.array([2**32 - 5, 2**32 - 13, 2**32 - 5, 2**33 - 20]),
        30,
    )
    # past 2**32 at row 5, before it again for rows 10 and 11, past 2**33 at row 20
    np.testing.assert_array_equal(counter.wraps(), [12, 20])


# packet after which the recording pauses: hours
PAUSES = {
    "over half the range": {2000: 25},
    "at a block edge": {1400: 25},
    "just after a block edge": {1403: 25},
    "just before a block edge": {1397: 25},
    "over the whole range": {2000: 60},
    "before most packets": {300: 25},
    "short ones that add up": {1000: 15, 2000: 15, 2010: 15},
    "long and short": {1000: 25, 1200: 1, 4000: 30},
}


def make_pauses(
    pauses: dict[int, float], first: int = 1000, n_packets: int = N_PACKETS
) -> tuple[np.ndarray, np.ndarray]:
    """The counter and the system clock, which both go on during the pauses."""
    counter = np.arange(n_packets, dtype=np.int64) + first
    for packet, hours in pauses.items():
        counter[packet:] += int(hours * COUNTS_PER_HOUR)
    sys_clock = 1_700_000_000 * 10**9 + (counter * NS_PER_COUNT).astype(np.int64)
    sys_clock += np.random.default_rng(0).integers(-50_000, 50_000, n_packets)
    return counter, sys_clock


def assert_same_but_for_wraps(counter, expected):
    """Equal, but for a number of wraps added to all, which changes no time."""
    added = np.unique(counter[:] - expected)
    assert len(added) == 1 and added[0] % 2**32 == 0


@pytest.mark.parametrize("block_packets", [10, 700, N_PACKETS])
@pytest.mark.parametrize("first", [1000, 2**32 - 1500], ids=["", "wrap"])
@pytest.mark.parametrize("pauses", PAUSES.values(), ids=PAUSES)
def test_long_pauses_are_measured_with_the_system_clock(pauses, first, block_packets):
    expected, sys_clock = make_pauses(pauses, first)

    counter, sums, _ = join(expected, sys_clock, block_packets)

    assert_same_but_for_wraps(counter, expected)
    slope, _ = sums.line()
    counts = counter[:] - int(counter[0:1][0])
    residual = slope * counts - (sys_clock - sys_clock[0])
    assert np.ptp(residual) < 1e6  # ns; the clock has 0.1 ms of noise

    # at some pauses the packet before has the system clock from after it
    for packet in pauses:
        sys_clock[packet - 1] = sys_clock[packet]
    counter, _, _ = join(expected, sys_clock, block_packets)
    if block_packets == 1:  # a block's only packet cannot be told to be early
        is_early = np.isin(np.arange(N_PACKETS), np.array(list(pauses)) - 1)
        np.testing.assert_array_equal(
            counter[:][is_early] % 2**32, expected[is_early] % 2**32
        )
        assert_same_but_for_wraps(counter[:][~is_early], expected[~is_early])
    else:
        assert_same_but_for_wraps(counter, expected)


def test_long_pauses_in_blocks_of_one_packet():
    test_long_pauses_are_measured_with_the_system_clock(
        PAUSES["short ones that add up"], 1000, 1
    )


def test_a_pause_over_which_the_clocks_differ():
    """As over a 15 h pause in a lab recording, where they differ by 0.4 h."""
    expected, sys_clock = make_pauses({2000: 25})
    sys_clock[2000:] += int(0.7 * 3600 * 1e9)
    counter, _, _ = join(expected, sys_clock)
    assert_same_but_for_wraps(counter, expected)


def test_a_noisy_clock_does_not_change_a_pause():
    """With milliseconds of noise, a few packets do not give the counter's rate."""
    expected, sys_clock = make_pauses({2000: 80})
    noise = np.random.default_rng(1).integers(-5_000_000, 5_000_000, N_PACKETS)
    counter, _, _ = join(expected, sys_clock + noise)
    assert_same_but_for_wraps(counter, expected)


def test_a_clock_set_during_a_block_does_not_change_a_pause():
    """The rate measured in that block is wrong, but not in the others."""
    expected, sys_clock = make_pauses({120_000: 80}, n_packets=200_000)
    sys_clock[:25_000] -= 2 * 10**9
    counter, _, _ = join(expected, sys_clock, block_packets=50_000)
    assert_same_but_for_wraps(counter, expected)


@pytest.mark.parametrize("block_packets", [10, 700, N_PACKETS])
@pytest.mark.parametrize("first", [1000, 2**32 - 1500], ids=["", "wrap"])
@pytest.mark.parametrize(
    "pauses",
    [{2000: 21}, {2000: 38}, {300: 25}, {1000: 11, 2000: 11}],
    ids=["21 h", "38 h", "before most packets", "short ones that add up"],
)
def test_pauses_without_a_system_clock(pauses, first, block_packets):
    """The counter only goes up, so up to 39 h without a value are measured right."""
    expected, _ = make_pauses(pauses, first)
    counter, _, _ = join(expected, block_packets=block_packets)
    assert_same_but_for_wraps(counter, expected)


@pytest.mark.parametrize("block_packets", [10, 700, N_PACKETS])
@pytest.mark.parametrize("hours", [27.4, -27.4, 40, -40, 80, 1e6], ids=str)
def test_a_jump_of_the_system_clock_alone_moves_no_packet(hours, block_packets):
    """As in 20230915_SC1000_12_h1.rec, where it jumps by 27.4 h.

    A jump of about 39.8 h or a multiple of it looks like a wrap of the counter.
    """
    expected, _ = make_clock("drops")
    sys_clock = 1_700_000_000 * 10**9 + (expected * NS_PER_COUNT).astype(np.int64)
    sys_clock[2500:] += int(hours * 3600 * 1e9)

    counter, _, _ = join(expected, sys_clock, block_packets)

    np.testing.assert_array_equal(counter[:], expected)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("block_packets", [10, 700, N_PACKETS])
def test_a_stuck_system_clock_moves_no_packet(block_packets):
    expected, _ = make_clock("drops")
    sys_clock = np.zeros(N_PACKETS, dtype=np.int64)
    counter, _, _ = join(expected, sys_clock, block_packets)
    np.testing.assert_array_equal(counter[:], expected)


@pytest.mark.parametrize("block_packets", [50_000, 100_000])
@pytest.mark.parametrize("factor", [1.5, 1 / 1.5])
def test_wrong_sampling_rate_does_not_change_a_pause(factor, block_packets):
    """The sampling rate of some headers is 1.5 times too high (#237)."""
    # 120 h would be a wrap more
    expected, sys_clock = make_pauses({60_000: 80}, n_packets=100_000)

    counter, _, _ = join(expected, sys_clock, block_packets, NS_PER_COUNT * factor)

    assert_same_but_for_wraps(counter, expected)


@pytest.mark.parametrize("case", CASES)
def test_part_of_counter_runs(case):
    timestamps, _ = make_clock(case)
    counter, _, _ = join(timestamps)
    for start, stop in [(0, 700), (2, 2001), (2000, 9999), (4999, 5000), (30, 30)]:
        part = counter.part(start, stop)
        np.testing.assert_array_equal(part[:], timestamps[start:stop])
        if stop > start:
            assert part.starts[0] == 0


@pytest.mark.parametrize("case", CASES)
def test_filled_counter_runs(case):
    timestamps, _ = make_clock(case)
    counter, _, _ = join(timestamps)
    after = np.flatnonzero(np.diff(timestamps) == 2)

    np.testing.assert_array_equal(counter.dropped_after, after)
    filled = counter.filled()
    expected = np.insert(timestamps, after + 1, timestamps[after] + 1)
    assert len(filled) == len(expected)
    np.testing.assert_array_equal(filled[:], expected)
    assert len(filled.dropped_after) == 0


@pytest.mark.parametrize("case", CASES)
def test_fit_sums_match_a_fit_to_all_points(case):
    timestamps, sys_clock = make_clock(case)
    after = np.flatnonzero(np.diff(timestamps) == 2)
    filled = (
        np.insert(timestamps, after + 1, timestamps[after] + 1),
        np.insert(sys_clock, after + 1, sys_clock[after]),
    )
    _, sums, filled_sums = join(timestamps, sys_clock)

    for result, (x, y) in [(sums, (timestamps, sys_clock)), (filled_sums, filled)]:
        slope, intercept = result.line()
        # shifted, so that the reference does not round the large clock values
        x, y = x.astype(np.int64), y.astype(np.int64)
        reference = linregress(x - x[0], y - y[0])
        fitted = [(slope * int(i) - int(y[0])) + intercept for i in x[[0, -1]]]
        expected = reference.intercept + reference.slope * (x[[0, -1]] - x[0])
        assert result.n == len(x)
        assert slope == pytest.approx(reference.slope, rel=1e-12)
        np.testing.assert_allclose(fitted, expected, rtol=0, atol=600)  # ns
    # exactly the same for any choice of blocks
    assert join(timestamps, sys_clock, 10)[1:] == (sums, filled_sums)
    assert join(timestamps, sys_clock, N_PACKETS)[1:] == (sums, filled_sums)


@pytest.mark.parametrize("largest_clock", [2**61, 2**63 - 1])
def test_fit_sums_are_exact_for_extreme_values(largest_clock):
    rng = np.random.default_rng(1)
    x = rng.integers(0, 2**32, 1000)
    y = rng.integers(-largest_clock, largest_clock, 1000)
    x_ints, y_ints = x.tolist(), y.tolist()
    assert FitSums.of(x, y) == FitSums(
        1000,
        sum(x_ints),
        sum(y_ints),
        sum(i * i for i in x_ints),
        sum(i * j for i, j in zip(x_ints, y_ints)),
    )


def test_fit_sums_are_exact_for_the_most_points():
    n = MAX_SUMMED_VALUES
    x_max, y_max = 2**32 - 1, 2**62
    x, y = np.full(n, x_max), np.full(n, y_max)
    x[0], y[0] = 0, -(2**61)
    assert FitSums.of(x, y) == FitSums(
        n,
        x_max * (n - 1),
        y_max * (n - 1) - 2**61,
        x_max * x_max * (n - 1),
        x_max * y_max * (n - 1),
    )
    with pytest.raises(ValueError, match="At most"):
        FitSums.of(np.zeros(n + 1, dtype=np.int64), np.zeros(n + 1, dtype=np.int64))


def test_fit_needs_two_timestamps():
    with pytest.raises(ValueError, match="two different timestamps"):
        FitSums.of(np.array([5, 5]), np.array([1, 2])).line()


def make_lazy() -> tuple[LazyConcatenation, np.ndarray]:
    """Three parts, one of them empty, and the array they stand for."""
    counters = [
        join(make_clock("drops")[0])[0],
        CounterRuns(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), 0),
        join(make_clock("regular")[0])[0],
    ]
    lazy = LazyConcatenation(
        [lambda rows, counter=counter: counter[rows] / 2 for counter in counters],
        [counter.starts for counter in counters],
        [len(counter) for counter in counters],
        np.float64,
    )
    return lazy, np.concatenate([counter[:] / 2 for counter in counters])


def test_lazy_concatenation_computes_a_slice_in_pieces(monkeypatch):
    monkeypatch.setattr(packet_times, "COMPUTED_ROWS", 700)
    lazy, array = make_lazy()
    computed = []

    def recording(read):
        def read_part(rows):
            computed.append(rows.stop - rows.start)
            return read(rows)

        return read_part

    lazy._read_parts = [recording(read) for read in lazy._read_parts]

    np.testing.assert_array_equal(lazy[4990:9000], array[4990:9000])

    assert sum(computed) == 9000 - 4990
    assert max(computed) == 700


def test_lazy_concatenation_indexes_like_an_array():
    lazy, array = make_lazy()
    assert (len(lazy), lazy.shape, lazy.size) == (len(array), array.shape, array.size)
    assert lazy.dtype == array.dtype
    mask = np.zeros(len(array), dtype=bool)
    mask[[3, 6000]] = True
    for index in [
        slice(None),
        slice(4990, 5010),
        slice(-3, None),
        slice(10, 5),
        slice(None, None, 999),
        slice(None, None, -999),
        np.array([9999, 0, 5000, 4999, -1, 0]),
        [1, 2],
        [],
        mask,
    ]:
        result = lazy[index]
        assert result.dtype == array.dtype
        np.testing.assert_array_equal(result, array[index])
    for row in [0, 4999, 5000, -1, np.int64(7)]:
        assert lazy[row] == array[row]
    np.testing.assert_array_equal(np.asarray(lazy), array)


@pytest.mark.parametrize(
    "index", [10_000, -10_001, [0, 10_000], [-10_001], np.ones(3, dtype=bool), [0.5]]
)
def test_lazy_concatenation_rejects_a_wrong_index(index):
    with pytest.raises(IndexError):
        make_lazy()[0][index]


def test_lazy_concatenation_returns_new_arrays():
    lazy, array = make_lazy()
    lazy[:10][:] = 0
    np.testing.assert_array_equal(lazy[:10], array[:10])


def test_distinct_steps_has_every_step():
    lazy, array = make_lazy()
    np.testing.assert_array_equal(
        np.unique(lazy.distinct_steps()), np.unique(np.diff(array))
    )
