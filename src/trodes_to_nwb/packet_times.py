"""The packet timestamps of .rec files and their fit to the system clock.

A recording has billions of packets, so an array with a value for each takes
many gigabytes. The classes here give the values of any packets when asked,
from a few numbers per recording.
"""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

import numpy as np

UINT32_WRAP = 2**32
# the counter goes up by this much over a single dropped packet
STEP_OVER_DROP = 2
# The system clock tells how often the counter wrapped if the two then agree to
# this many counts, 2.5 h at 30 kHz: over a 15 h pause of a lab recording they
# differed by 0.4 h. A jump of the system clock alone agrees only by chance.
MAX_CLOCK_DIFFERENCE = UINT32_WRAP // 16
# Over more counts than this, 26 days at 30 kHz, the system clock is taken to be
# wrong. The rate of the counter is not known well enough to compare the two there.
MAX_CLOCK_COUNTS = 16 * UINT32_WRAP
# If the counter went on to within this many counts, 35 s at 30 kHz, there was no
# long pause, whatever the system clock says: it can jump by about a wrap itself.
MAX_COUNTS_WITHOUT_PAUSE = 2**20
# The counter only goes up, apart from corrupt values and steps back shorter than
# this many counts, 9 min at 30 kHz.
MAX_STEP_BACK = 2**24
# Packets in a row from which the rate of the counter can be measured to a tenth:
# about a second, as the system clock of a packet can be off by some milliseconds.
MIN_RATE_PACKETS = 2**15
# The sampling rate in the header is right to some parts per million, or 1.5 times
# too high (#237). It is taken to be wrong if the measured rate differs by this much.
MAX_RATE_DIFFERENCE = 0.1
# Largest distance in seconds of the system clock from the line fitted to it, as the
# median over each CLOCK_CHECK_PACKETS packets. Where the clocks of a lab recording
# agree it is at most 2.1 ms (27 recordings, read whole). About 300 of 5,349 are over
# the first limit, which gives a warning, and 31 over the second, which gives an error
# (#260). The median leaves out single packets: at some pauses the packet before has
# the system clock from after it.
WARN_CLOCK_FIT_ERROR_S = 0.01
MAX_CLOCK_FIT_ERROR_S = 1.0
CLOCK_CHECK_PACKETS = 2**12
# The rates of the clocks may differ by this factor. It leaves room for the 1.5 above,
# and for a short file with a jump.
MAX_CLOCK_RATE_RATIO = 2
# To find the packet where the clocks part ways, the medians of this many packets on
# each side are compared. A change of less than MIN_CLOCK_STEP_S is not called a jump:
# the system clock of some packets is a few milliseconds late. A clock that advances
# less than MIN_CLOCK_JUMP_S over them, or than half of the change if that is less,
# goes on without a jump.
CLOCK_STEP_PACKETS = 16
MIN_CLOCK_STEP_S = 0.005
MIN_CLOCK_JUMP_S = 0.1


class CounterRuns:
    """A counter that goes up by one per row, except at a few rows.

    Only the rows where it does something else are stored. Reading rows gives
    int64 values, which go on past 2**32 where the uint32 Trodes timestamp starts
    again from 0 (after 39.8 h at 30 kHz). The timestamp is their lowest 32 bits.

    Parameters
    ----------
    starts : np.ndarray of int64, shape (n_runs,)
        First row of each run of rows in which the counter goes up by one. The
        first is 0, unless there are no rows.
    offsets : np.ndarray of int64, shape (n_runs,)
        The counter minus the row, for the rows of each run.
    n_rows : int
        Number of rows.
    """

    def __init__(self, starts: np.ndarray, offsets: np.ndarray, n_rows: int) -> None:
        self.starts = starts
        self.offsets = offsets
        self._n_rows = n_rows

    def __len__(self) -> int:
        return self._n_rows

    def __getitem__(self, rows: slice | np.ndarray) -> np.ndarray:
        """The counter at a slice of rows, or at an array of rows from 0 on."""
        if not isinstance(rows, slice):
            return rows + self.offsets[np.searchsorted(self.starts, rows, "right") - 1]
        start, stop, step = rows.indices(self._n_rows)
        if step != 1:
            raise IndexError("A counter is read by slices of consecutive rows")
        values = np.arange(start, max(start, stop), dtype=np.int64)
        if len(values):
            runs = self._runs(start, stop)
            edges = np.append(np.maximum(self.starts[runs], start), stop)
            values += np.repeat(self.offsets[runs], np.diff(edges))
        return values

    def _runs(self, start: int, stop: int) -> slice:
        """The runs that rows `start` to `stop` are in."""
        return slice(
            np.searchsorted(self.starts, start, "right") - 1,
            np.searchsorted(self.starts, stop, "left"),
        )

    def part(self, start: int, stop: int) -> "CounterRuns":
        """Rows `start` to `stop`, counted from 0."""
        start, stop, _ = slice(start, stop).indices(self._n_rows)
        if stop <= start:
            return CounterRuns(self.starts[:0], self.offsets[:0], 0)
        runs = self._runs(start, stop)
        return CounterRuns(
            np.maximum(self.starts[runs] - start, 0),
            self.offsets[runs] + start,
            stop - start,
        )

    def _skips_one(self) -> np.ndarray:
        """Whether one value is missing before each run, shape (n_runs,)."""
        return np.diff(self.offsets, prepend=self.offsets[:1]) == 1

    def wraps(self) -> np.ndarray:
        """The rows from which the counter stays past each multiple of 2**32.

        Runs of one row are left out: a corrupt value is one.
        """
        lengths = np.diff(self.starts, append=self._n_rows)
        is_long = lengths > 1
        starts, lengths = self.starts[is_long], lengths[is_long]
        if len(starts) == 0:
            return starts
        values = starts + self.offsets[is_long]
        rows = []
        next_wrap = (int(values[0]) // UINT32_WRAP + 1) * UINT32_WRAP
        last_value = int(values[-1] + lengths[-1] - 1)
        for wrap in range(next_wrap, last_value + 1, UINT32_WRAP):
            run = np.flatnonzero(values < wrap)[-1]
            rows.append(starts[run] + min(wrap - values[run], lengths[run]))
        return np.array(rows, dtype=np.int64)

    @property
    def dropped_after(self) -> np.ndarray:
        """The rows after which exactly one value is missing."""
        return self.starts[self._skips_one()] - 1

    def filled(self) -> "CounterRuns":
        """The counter with a row put in wherever exactly one value is missing."""
        skips_one = self._skips_one()
        n_added = np.cumsum(skips_one)
        return CounterRuns(
            (self.starts + n_added)[~skips_one],
            (self.offsets - n_added)[~skips_one],
            self._n_rows + int(np.count_nonzero(skips_one)),
        )


# Exact sums of int64 values: each value is split into signed limbs of 21 bits,
# so the sum of 2**20 products of two limbs stays below 2**62.
_LIMB_BITS = 21
MAX_SUMMED_VALUES = 2**20


def _limbs(values: np.ndarray) -> list[np.ndarray]:
    """Splits int64 values: values == sum(limb << (21 * i) for i, limb)."""
    limbs = []
    while values.min() < -(1 << _LIMB_BITS) or values.max() >= 1 << _LIMB_BITS:
        limbs.append(values & ((1 << _LIMB_BITS) - 1))
        values = values >> _LIMB_BITS
    return [*limbs, values]


def _exact_dot(a: list[np.ndarray], b: list[np.ndarray]) -> int:
    """The sum of the products of two arrays, given their limbs."""
    return sum(
        int(np.dot(a_limb, b_limb)) << (_LIMB_BITS * (i + j))
        for i, a_limb in enumerate(a)
        for j, b_limb in enumerate(b)
    )


@dataclass(frozen=True)
class FitSums:
    """What a least-squares line through points needs of them, as exact integers.

    The sums of blocks of points can be added, so that a line is fitted to more
    points than fit in memory, with the same result for any choice of blocks.
    """

    n: int = 0
    x: int = 0
    y: int = 0
    xx: int = 0
    xy: int = 0

    @classmethod
    def of(cls, x: np.ndarray, y: np.ndarray) -> "FitSums":
        """The sums for int64 points, at most MAX_SUMMED_VALUES, each shape (n,)."""
        if len(x) == 0:
            return cls()
        if len(x) > MAX_SUMMED_VALUES:
            raise ValueError(f"At most {MAX_SUMMED_VALUES} points, got {len(x)}")
        # sums of small numbers need fewer limbs
        x_0, y_0 = int(x[0]), int(y[0])
        if int(y.max()) - int(y.min()) >= 2**63:  # y - y_0 could overflow
            y_0 = 0
        x_limbs, y_limbs = _limbs(x - x_0), _limbs(y - y_0)
        ones = [np.ones(len(x), dtype=np.int64)]
        return cls(
            len(x),
            _exact_dot(x_limbs, ones),
            _exact_dot(y_limbs, ones),
            _exact_dot(x_limbs, x_limbs),
            _exact_dot(x_limbs, y_limbs),
        ).shifted(x_0, y_0)

    def shifted(self, dx: int, dy: int) -> "FitSums":
        """The sums with `dx` and `dy` added to every point."""
        return FitSums(
            self.n,
            self.x + self.n * dx,
            self.y + self.n * dy,
            self.xx + 2 * dx * self.x + self.n * dx * dx,
            self.xy + dx * self.y + dy * self.x + self.n * dx * dy,
        )

    def __add__(self, other: "FitSums") -> "FitSums":
        return FitSums(
            self.n + other.n,
            self.x + other.x,
            self.y + other.y,
            self.xx + other.xx,
            self.xy + other.xy,
        )

    def line(self) -> tuple[float, float]:
        """The slope and intercept of the least-squares line."""
        spread = self.n * self.xx - self.x * self.x
        if spread == 0:
            raise ValueError(
                "The system clock cannot be fitted to the Trodes timestamps: "
                f"the {self.n} packets do not have two different timestamps"
            )
        slope = float(Fraction(self.n * self.xy - self.x * self.y, spread))
        intercept = float((self.y - Fraction(slope) * self.x) / self.n)
        return slope, intercept


def _from(offsets: np.ndarray, lowest: int | np.ndarray) -> np.ndarray:
    """Adds to each offset the multiple of 2**32 that puts it in the 2**32 from `lowest`."""
    return (offsets - lowest) % UINT32_WRAP + lowest


def _nearest(offsets: np.ndarray, expected: int | np.ndarray) -> np.ndarray:
    """Adds to each offset the multiple of 2**32 that brings it nearest to another."""
    return _from(offsets, expected - UINT32_WRAP // 2)


@dataclass(frozen=True)
class ClockPoint:
    """A packet of a run of the counter, or one packet of each of several runs.

    Parameters
    ----------
    row : int or np.ndarray of int64, shape (n_runs,)
        The packet.
    offset : int or np.ndarray of int64, shape (n_runs,)
        The counter minus the row.
    sys_clock : int or np.ndarray of int64, shape (n_runs,), or None
        System clock of the packet in ns, if the file has one.
    """

    row: int | np.ndarray
    offset: int | np.ndarray
    sys_clock: int | np.ndarray | None

    def unwrap(self, reference: "ClockPoint", ns_per_count: float) -> np.ndarray:
        """The offsets, with 2**32 added as often as the counter wrapped.

        A run of a uint32 counter belongs to one of many: the counter may have
        wrapped any number of times between it and the reference. Dropped packets
        and pauses make the offset larger, the later the packet.

        Without a system clock, the counter is taken to have gone up by less than
        2**32 more than the packets, which is right if the pauses add up to less
        than 39.6 h at 30 kHz.

        The system clock gives the right offset for longer pauses too, but it can be
        wrong itself, so it is used only where the counter agrees with it. Elsewhere
        the offset nearest to that of the reference is taken, which is right up to
        19.9 h and keeps corrupt values from bending the fit more than they must.

        This does not depend on the runs between the two, which may be corrupt values.
        """
        if self.sys_clock is None:
            is_after = self.row >= reference.row
            lowest = np.where(is_after, -MAX_STEP_BACK, MAX_STEP_BACK - UINT32_WRAP + 1)
            return _from(self.offset, reference.offset + lowest)
        nearest = _nearest(self.offset, reference.offset)
        goes_on = np.abs(nearest - reference.offset) <= MAX_COUNTS_WITHOUT_PAUSE
        # as float64, as the difference of corrupt values may not fit in an int64
        elapsed = self.sys_clock.astype(np.float64) - float(reference.sys_clock)
        counts = elapsed / ns_per_count
        is_possible = np.abs(counts) <= MAX_CLOCK_COUNTS
        counts = np.where(is_possible, counts, 0).astype(np.int64)
        expected = reference.offset + counts - (self.row - reference.row)
        unwrapped = _nearest(self.offset, expected)
        agrees = np.abs(unwrapped - expected) <= MAX_CLOCK_DIFFERENCE
        return np.where(is_possible & agrees & ~goes_on, unwrapped, nearest)


def median_packets(
    counter: np.ndarray, sys_clock: np.ndarray, ns_per_count: float
) -> np.ndarray:
    """The packet with the median distance between the clocks, of each stretch.

    That packet stands for its stretch of CLOCK_CHECK_PACKETS packets when the line
    is known: a line with another slope moves the whole short stretch by nearly the
    same. That is not so if there is a long pause in it.

    Parameters
    ----------
    counter, sys_clock : np.ndarray of int64, shape (n_packets,)
        The clocks of consecutive packets, the system clock in ns.
    ns_per_count : float
        Time in which the counter goes up by one.

    Returns
    -------
    np.ndarray of int64, shape (n_stretches,)
        The packets. Packets left over after the last whole stretch are one more
        stretch if they are at least half as many.
    """
    distance = sys_clock.astype(np.float64) - float(sys_clock[0])
    distance -= (counter - counter[0]) * ns_per_count
    n_whole = len(distance) // CLOCK_CHECK_PACKETS
    whole, left_over = np.split(distance, [n_whole * CLOCK_CHECK_PACKETS])
    middle = CLOCK_CHECK_PACKETS // 2
    whole = whole.reshape(n_whole, CLOCK_CHECK_PACKETS)
    packets = np.argpartition(whole, middle, axis=1)[:, middle]
    if len(left_over) >= middle:
        packets = np.append(packets, np.argsort(left_over)[len(left_over) // 2])
    return packets + np.arange(len(packets)) * CLOCK_CHECK_PACKETS


def _format_seconds(seconds: float, sign: str = "") -> str:
    """The time in seconds, or in milliseconds if it is less than one."""
    if abs(seconds) < 1:
        return f"{seconds * 1e3:{sign}.0f} ms"
    return f"{seconds:{sign}.1f} s"


def describe_disagreement(
    counter: np.ndarray,
    sys_clock: np.ndarray,
    first_packet: int,
    ns_per_count: float,
    min_step_s: float,
) -> str:
    """Says which clock jumps, where the two part ways.

    Parameters
    ----------
    counter, sys_clock : np.ndarray of int64, shape (n_packets,)
        The clocks of the packets around that place, the system clock in ns.
    first_packet : int
        Number of the first of them in the file.
    ns_per_count : float
        Time in which the counter goes up by one, from the sampling rate.
    min_step_s : float
        If the distance between the clocks changes by less than this at every packet,
        it changes little by little.
    """
    counter_s = (counter - counter[0]) * ns_per_count / 1e9
    sys_clock_s = (sys_clock.astype(np.float64) - float(sys_clock[0])) / 1e9
    sides = np.lib.stride_tricks.sliding_window_view(
        sys_clock_s - counter_s, CLOCK_STEP_PACKETS
    )
    medians = np.median(sides, axis=1)
    steps = np.abs(medians[CLOCK_STEP_PACKETS:] - medians[:-CLOCK_STEP_PACKETS])
    if steps.max() < min_step_s:
        return (
            "The two clocks ran at different rates over a stretch, or moved apart "
            "little by little."
        )
    # The medians place the step to within a few packets, and the clocks can jump one
    # packet after the other, so take how far each goes over the packets around it.
    last_before = int(np.argmax(steps)) + CLOCK_STEP_PACKETS - 1
    around = slice(
        max(last_before - CLOCK_STEP_PACKETS, 0), last_before + CLOCK_STEP_PACKETS + 2
    )
    counter_s, sys_clock_s = counter_s[around], sys_clock_s[around]
    normal_s = (len(counter_s) - 1) * ns_per_count / 1e9
    counter_jump = counter_s[-1] - counter_s[0] - normal_s
    sys_clock_jump = sys_clock_s[-1] - sys_clock_s[0] - normal_s
    jumps = np.maximum(np.abs(np.diff(counter_s)), np.abs(np.diff(sys_clock_s)))
    where = f"after packet {first_packet + around.start + int(np.argmax(jumps))}"
    difference = sys_clock_jump - counter_jump
    # at least one of them jumps by half of the difference
    min_jump_s = min(MIN_CLOCK_JUMP_S, abs(difference) / 2)
    counter_text = _format_seconds(counter_jump, "+")
    sys_clock_text = _format_seconds(sys_clock_jump, "+")
    if abs(counter_jump) < min_jump_s:
        return (
            f"The system clock jumps {sys_clock_text} {where} while the Trodes "
            "counter goes on, as when the computer's clock is changed or the computer "
            "stalls."
        )
    if abs(sys_clock_jump) < min_jump_s:
        return (
            f"The Trodes counter jumps {counter_text} {where} while the system "
            "clock goes on."
        )
    return (
        f"Both clocks jump {where}, but not by the same time: the Trodes counter by "
        f"{counter_text} and the system clock by {sys_clock_text}, "
        f"{_format_seconds(abs(difference))} {'more' if difference > 0 else 'less'}."
    )


def check_fit(
    counter: CounterRuns,
    errors: np.ndarray,
    slope: float,
    intercept: float,
    median_rates: np.ndarray,
    ns_per_count: float,
    read_sys_clock: Callable[[int, int], np.ndarray],
) -> str:
    """Raises an error if the system clock is far from the line fitted to it.

    Parameters
    ----------
    counter : CounterRuns
        Trodes timestamp of each packet in the file, at least one.
    errors : np.ndarray, shape (n_stretches,)
        The system clock minus the line in seconds, at the packet that
        `median_packets` chose for each stretch.
    slope, intercept : float
        The line, in ns.
    median_rates : np.ndarray, shape (n_stretches,)
        The `ns_per_count` with which `median_packets` chose the packets.
    ns_per_count : float
        Time in which the counter goes up by one, from the sampling rate.
    read_sys_clock : Callable
        Gives the system clock in ns of the packets from a first one to before a
        last one. It is called only for stretches near a limit, and to say why the
        clocks disagree.

    Returns
    -------
    str
        A warning if the system clock is more than `WARN_CLOCK_FIT_ERROR_S` from the
        line somewhere, or "".

    Raises
    ------
    ValueError
        If it is more than `MAX_CLOCK_FIT_ERROR_S` from the line somewhere, or
        stands still, runs backward or runs at another rate.
    """
    n_packets = len(counter)
    stretch_starts = np.arange(len(errors)) * CLOCK_CHECK_PACKETS
    stretch_stops = np.minimum(stretch_starts + CLOCK_CHECK_PACKETS, n_packets)
    # The packets were chosen with a rate that was known before the line. That can
    # change the median by the difference over the stretch, which is a lot only if
    # there is a long pause in it. Where it matters, take the median of all packets.
    counts = np.abs(counter[stretch_stops - 1] - counter[stretch_starts])
    uncertainty = counts * np.abs(slope - median_rates) / 1e9
    limits = np.array([[WARN_CLOCK_FIT_ERROR_S], [MAX_CLOCK_FIT_ERROR_S]])
    distance_to_limit = np.abs(np.abs(errors) - limits).min(axis=0)
    errors = errors.copy()
    for i in np.flatnonzero(distance_to_limit <= uncertainty):
        start, stop = int(stretch_starts[i]), int(stretch_stops[i])
        fitted = counter[start:stop] * slope + intercept
        sys_clock = read_sys_clock(start, stop)
        errors[i] = np.median(sys_clock - fitted) / 1e9

    largest_error = np.abs(errors).max(initial=0)
    description = ""
    if largest_error > WARN_CLOCK_FIT_ERROR_S:
        description = describe_fit_errors(counter, errors, ns_per_count, read_sys_clock)
    if largest_error > MAX_CLOCK_FIT_ERROR_S:
        raise ValueError(f"{description} See issue #260.")
    # a clock that stands still or runs backward is on a straight line, too
    rate_ratio = slope / ns_per_count
    first, last = counter[np.array([0, n_packets - 1])].tolist()
    counted_s = abs(last - first) * ns_per_count / 1e9
    if (
        not 1 / MAX_CLOCK_RATE_RATIO < rate_ratio < MAX_CLOCK_RATE_RATIO
        and abs(rate_ratio - 1) * counted_s > MAX_CLOCK_FIT_ERROR_S
    ):
        raise ValueError(
            f"The system clock advances {rate_ratio * counted_s:.1f} s while the "
            f"Trodes counter advances {counted_s:.1f} s, so the times computed from "
            "them would be wrong. See issue #260."
        )
    return description


def describe_fit_errors(
    counter: CounterRuns,
    errors: np.ndarray,
    ns_per_count: float,
    read_sys_clock: Callable[[int, int], np.ndarray],
) -> str:
    """Says how far the system clock is from the fit, where, and why.

    The parameters are those of `check_fit`.
    """
    worst = int(np.argmax(np.abs(errors)))
    start = worst * CLOCK_CHECK_PACKETS
    causes = "Causes can be"
    if len(errors) > 1:
        # read the two stretches between which the error changes most
        changes = np.abs(np.diff(errors))
        i = int(np.argmax(changes))
        first = i * CLOCK_CHECK_PACKETS
        last = first + 2 * CLOCK_CHECK_PACKETS
        disagreement = describe_disagreement(
            counter[first:last],
            read_sys_clock(first, last),
            first,
            ns_per_count,
            min_step_s=max(changes[i] / 2, MIN_CLOCK_STEP_S),
        )
        causes = f"{disagreement} Other causes can be"
    largest_error = abs(errors[worst])
    limit = ""
    if largest_error > MAX_CLOCK_FIT_ERROR_S:
        limit = f"; the limit is {MAX_CLOCK_FIT_ERROR_S} s"
    interval_error = max(np.ptp(errors), largest_error)
    return (
        f"The system clock is {_format_seconds(largest_error)} off the straight line "
        f"fitted to it and the Trodes counter (median over {CLOCK_CHECK_PACKETS} "
        f"packets from packet {start}, {start / len(counter):.0%} into the "
        f"file){limit}. The two clocks disagree in part of the file. All times are "
        "computed from the line, so they may be off by as much or more anywhere in "
        f"it, and intervals by {_format_seconds(interval_error)} or more. {causes} "
        "garbage packets at the end of the file (#235) or single corrupt packets "
        "(#272)."
    )


class ClockBlock:
    """The counter runs and the fit sums of consecutive packets.

    Parameters
    ----------
    timestamps : np.ndarray of uint32, shape (n_packets,)
        Trodes timestamps, at least one.
    sys_clock : np.ndarray of int64, shape (n_packets,), or None
        System clock in ns, if the file has one.
    ns_per_count : float
        Time in which the counter goes up by one, from the sampling rate.
    """

    def __init__(
        self,
        timestamps: np.ndarray,
        sys_clock: np.ndarray | None,
        ns_per_count: float,
    ) -> None:
        n_packets = len(timestamps)
        # the difference of uint32 is 1 where the counter wraps too
        starts = np.append(0, np.flatnonzero(np.diff(timestamps) != 1) + 1)
        offsets = timestamps[starts].astype(np.int64) - starts
        lengths = np.diff(starts, append=n_packets)
        # the packet before a pause can have the system clock from after it, so
        # take a packet from the middle of each run
        rows = starts + (lengths - 1) // 2
        clocks = None if sys_clock is None else sys_clock[rows]
        longest = np.argmax(lengths)
        self.ns_per_count = ns_per_count
        if sys_clock is not None and lengths[longest] >= MIN_RATE_PACKETS:
            quarter = lengths[longest] // 4
            first, last = rows[longest] - quarter, rows[longest] + quarter
            measured = (float(sys_clock[last]) - float(sys_clock[first])) / (
                last - first
            )
            if measured > 0 and abs(measured / ns_per_count - 1) > MAX_RATE_DIFFERENCE:
                self.ns_per_count = measured
        self.reference = ClockPoint(
            int(rows[longest]),
            int(offsets[longest]),
            None if clocks is None else int(clocks[longest]),
        )
        offsets = ClockPoint(rows, offsets, clocks).unwrap(
            self.reference, self.ns_per_count
        )
        self.counter = CounterRuns(starts, offsets, n_packets)
        counter = self.counter[:]
        self.first, self.last = int(counter[0]), int(counter[-1])
        self.sums = self.added_sums = self.last_clock = None
        if sys_clock is not None:
            self.sums = FitSums.of(counter, sys_clock)
            after = self.counter.dropped_after
            # of the points that filling in the dropped packets adds
            self.added_sums = FitSums.of(counter[after] + 1, sys_clock[after])
            self.last_clock = int(sys_clock[-1])
            self.median_packets = median_packets(counter, sys_clock, self.ns_per_count)
            self.median_clocks = sys_clock[self.median_packets]


def join_clock_blocks(
    blocks: list[ClockBlock],
) -> tuple[CounterRuns, FitSums | None, FitSums | None]:
    """Joins the blocks of a file, in order.

    Returns
    -------
    counter : CounterRuns
        The Trodes timestamp of every packet, going on past 2**32.
    sums : FitSums or None
        For the fit of the system clock to the timestamps, if there is one.
    filled_sums : FitSums or None
        The same with a point added for each single dropped packet: its
        timestamp, and the system clock of the packet before it.
    """
    if not blocks:
        no_runs = np.empty(0, dtype=np.int64)
        return CounterRuns(no_runs, no_runs, 0), None, None
    edges = np.cumsum([0, *(len(block.counter) for block in blocks)])
    first_rows, n_rows = edges[:-1], edges[-1]
    has_clock = blocks[0].sums is not None
    n_runs = [len(block.counter.starts) for block in blocks]
    starts = np.concatenate([block.counter.starts for block in blocks])
    starts += np.repeat(first_rows, n_runs)
    offsets = np.concatenate([block.counter.offsets for block in blocks])
    offsets -= np.repeat(first_rows, n_runs)

    # Count the wraps from the longest run of the file, which holds good values.
    # Its offset is about the counter at the first row, so from 0 to 2**32.
    goes_on = np.diff(offsets % UINT32_WRAP, prepend=-1) == 0
    run_starts = starts[~goes_on]
    longest = np.argmax(np.diff(run_starts, append=n_rows))
    # a packet of it: from the block it starts in, the one in the middle of the
    # block's longest run, or the last one, if the run goes on in the next block
    i = np.searchsorted(first_rows, run_starts[longest], "right") - 1
    row = first_rows[i] + blocks[i].reference.row
    sys_clock = blocks[i].reference.sys_clock
    if row < run_starts[longest]:
        row = first_rows[i] + len(blocks[i].counter) - 1
        sys_clock = blocks[i].last_clock
    reference = ClockPoint(
        int(row), int(offsets[~goes_on][longest]) % UINT32_WRAP, sys_clock
    )
    ns_per_count = np.median([block.ns_per_count for block in blocks])
    if has_clock:
        # move each block as a whole, as its sums are of the counter within it
        points = ClockPoint(
            first_rows + np.array([block.reference.row for block in blocks]),
            np.array([block.reference.offset for block in blocks]) - first_rows,
            np.array([block.reference.sys_clock for block in blocks]),
        )
        shifts = points.unwrap(reference, ns_per_count) - points.offset
        offsets += np.repeat(shifts, n_runs)
    else:
        offsets = ClockPoint(starts, offsets, None).unwrap(reference, ns_per_count)

    is_start = np.diff(offsets, prepend=offsets[0] - 1) != 0
    counter = CounterRuns(starts[is_start], offsets[is_start], int(n_rows))
    if not has_clock:
        return counter, None, None
    sums = added_sums = FitSums()
    last = last_clock = None  # counter and system clock of the packet before
    for block, shift in zip(blocks, shifts.tolist(), strict=True):
        sums += block.sums.shifted(shift, 0)
        added_sums += block.added_sums.shifted(shift, 0)
        if last is not None and block.first + shift - last == STEP_OVER_DROP:
            x, y = last + 1, last_clock
            added_sums += FitSums(1, x, y, x * x, x * y)
        last, last_clock = block.last + shift, block.last_clock
    return counter, sums, sums + added_sums


class MedianPackets(NamedTuple):
    """The packet that stands for each stretch of CLOCK_CHECK_PACKETS packets of a
    file when the fit is checked (`median_packets`).

    Attributes
    ----------
    packets : np.ndarray of int64, shape (n_stretches,)
        The packets, numbered in the file.
    clocks : np.ndarray of int64, shape (n_stretches,)
        Their system clock in ns.
    rates : np.ndarray, shape (n_stretches,)
        The `ns_per_count` with which each was chosen.
    """

    packets: np.ndarray
    clocks: np.ndarray
    rates: np.ndarray


def join_median_packets(blocks: list[ClockBlock]) -> MedianPackets | None:
    """Joins the median packets of the blocks of a file, in order.

    Every block but the last has a multiple of CLOCK_CHECK_PACKETS packets. None
    if there is no system clock.
    """
    if not blocks or blocks[0].sums is None:
        return None
    first_rows = np.cumsum([0, *(len(block.counter) for block in blocks[:-1])])
    packets = [
        first + block.median_packets
        for first, block in zip(first_rows, blocks, strict=True)
    ]
    return MedianPackets(
        np.concatenate(packets),
        np.concatenate([block.median_clocks for block in blocks]),
        np.repeat(
            [block.ns_per_count for block in blocks],
            [len(block.median_packets) for block in blocks],
        ),
    )


class LazyConcatenation:
    """A 1-D array made of parts whose values are computed when they are read.

    It is indexed like a NumPy array, and every read returns a new array. To
    keep memory low, read slices or the rows needed; `np.asarray` and `[:]`
    compute every value.

    Parameters
    ----------
    read_parts : list[Callable]
        For each part, a function that returns the values at a slice of
        consecutive rows of the part, or at an array of its rows.
    starts : list[np.ndarray]
        For each part, the rows at which its values do not go on as before,
        starting with 0. Between them, neighbours differ by a fixed amount.
    lengths : list[int]
        Number of rows of each part.
    dtype : np.dtype
        Type of the values.
    """

    ndim = 1

    def __init__(
        self,
        read_parts: list[Callable[[slice | np.ndarray], np.ndarray]],
        starts: list[np.ndarray],
        lengths: list[int],
        dtype: np.dtype,
    ) -> None:
        self._read_parts = read_parts
        self._starts = starts
        self._edges = np.cumsum([0, *lengths])
        self.dtype = np.dtype(dtype)
        self.shape = (int(self._edges[-1]),)

    def __len__(self) -> int:
        return self.shape[0]

    @property
    def size(self) -> int:
        return self.shape[0]

    def __getitem__(self, index: int | slice | np.ndarray) -> np.ndarray:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step == 1:
                return self._read_slice(start, stop)
            return self._read_rows(np.arange(start, stop, step))
        if isinstance(index, (int, np.integer)):
            row = range(len(self))[index]
            return self._read_slice(row, row + 1)[0]
        index = np.asarray(index)
        if index.dtype == bool:
            if index.shape != self.shape:
                raise IndexError(
                    f"A mask of shape {index.shape} cannot index {len(self)} values"
                )
            return self._read_rows(np.flatnonzero(index))
        if index.size == 0:
            return np.empty(index.shape, dtype=self.dtype)
        if index.ndim != 1 or not np.issubdtype(index.dtype, np.integer):
            raise IndexError("Index with an integer, a slice, or a 1-D array of rows")
        rows = index.astype(np.int64)
        rows[rows < 0] += len(self)
        if rows.min() < 0 or rows.max() >= len(self):
            raise IndexError(f"Rows out of bounds for {len(self)} values")
        return self._read_rows(rows)

    def _read_slice(self, start: int, stop: int) -> np.ndarray:
        values = np.empty(max(stop - start, 0), dtype=self.dtype)
        for read, first, last in zip(
            self._read_parts, self._edges[:-1], self._edges[1:], strict=True
        ):
            part_start, part_stop = max(start, first), min(stop, last)
            if part_start < part_stop:
                values[part_start - start : part_stop - start] = read(
                    slice(part_start - first, part_stop - first)
                )
        return values

    def _read_rows(self, rows: np.ndarray) -> np.ndarray:
        values = np.empty(len(rows), dtype=self.dtype)
        parts = np.searchsorted(self._edges, rows, "right") - 1
        for part in np.unique(parts):
            in_part = parts == part
            values[in_part] = self._read_parts[part](rows[in_part] - self._edges[part])
        return values

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        if copy is False:
            raise ValueError("The values are computed, so they cannot be shared")
        values = self[:]
        return values if dtype is None else values.astype(dtype, copy=False)

    def distinct_steps(self) -> np.ndarray:
        """The differences between neighbours, without most of the repeated ones.

        Includes every difference that occurs, so it answers whether the values
        always increase without computing all of them.
        """
        starts = np.concatenate(
            [
                starts + first
                for starts, first in zip(self._starts, self._edges[:-1], strict=True)
            ]
        )
        # the step into each run, and the first step within it
        rows = np.union1d(starts, starts + 1)
        rows = rows[(rows > 0) & (rows < len(self))]
        return self._read_rows(rows) - self._read_rows(rows - 1)


def distinct_steps(values: np.ndarray | LazyConcatenation) -> np.ndarray:
    """The differences between neighbours; for a lazy array, each at least once."""
    if isinstance(values, LazyConcatenation):
        return values.distinct_steps()
    return np.diff(values)
