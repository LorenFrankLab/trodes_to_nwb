import numpy as np
import pytest
from scipy.stats import linregress

from trodes_to_nwb.packet_times import (
    ClockBlock,
    CounterRuns,
    FitSums,
    LazyConcatenation,
    join_clock_blocks,
)

N_PACKETS = 5000


def make_clock(case: str) -> tuple[np.ndarray, np.ndarray]:
    """Trodes timestamps (uint32) and system clock (int64 ns) of a recording."""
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
    sys_clock = (1_700_000_000 * 10**9 + counter * 1e9 / 30_000).astype(np.int64)
    sys_clock += rng.integers(-50_000, 50_000, N_PACKETS)
    return counter.astype(np.uint32), sys_clock


CASES = ["regular", "drops", "backwards", "repeated", "last packet"]


def join(timestamps, sys_clock=None, block_packets=700):
    return join_clock_blocks(
        [
            ClockBlock(
                timestamps[i : i + block_packets],
                None if sys_clock is None else sys_clock[i : i + block_packets],
            )
            for i in range(0, len(timestamps), block_packets)
        ]
    )


@pytest.mark.parametrize("block_packets", [1, 700, N_PACKETS])
@pytest.mark.parametrize("case", CASES)
def test_counter_runs_give_back_every_timestamp(case, block_packets):
    timestamps, _ = make_clock(case)
    counter, _, _ = join(timestamps, block_packets=block_packets)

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
        np.testing.assert_array_equal(counter[rows].astype(np.uint32), timestamps[rows])


@pytest.mark.parametrize("case", CASES)
def test_part_of_counter_runs(case):
    timestamps, _ = make_clock(case)
    counter, _, _ = join(timestamps)
    for start, stop in [(0, 700), (2, 2001), (2000, 9999), (4999, 5000), (30, 30)]:
        part = counter.part(start, stop)
        np.testing.assert_array_equal(part[:].astype(np.uint32), timestamps[start:stop])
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
    np.testing.assert_array_equal(filled[:].astype(np.uint32), expected)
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
    assert join(timestamps, sys_clock, 1)[1:] == (sums, filled_sums)
    assert join(timestamps, sys_clock, N_PACKETS)[1:] == (sums, filled_sums)


def test_fit_sums_are_exact_for_extreme_values():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 2**32, 1000)
    y = rng.integers(-(2**61), 2**61, 1000)
    x_ints, y_ints = x.tolist(), y.tolist()
    assert FitSums.of(x, y) == FitSums(
        1000,
        sum(x_ints),
        sum(y_ints),
        sum(i * i for i in x_ints),
        sum(i * j for i, j in zip(x_ints, y_ints)),
    )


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
