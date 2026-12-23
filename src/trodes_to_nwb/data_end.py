"""Finds where the data in the packets of a .rec file end.

Some files end in packets that are not data: garbage, after an unclean shutdown or a
truncated write, or packets that repeat one sample while the clocks disagree (#235).
"""

from dataclasses import dataclass

import numpy as np

from .packet_times import UINT32_WRAP

TIMESTAMP_SIZE_BYTES = 4  # uint32
SYSCLOCK_SIZE_BYTES = 8  # int64
NANOSECONDS_PER_SECOND = 1e9
# most packets read at a time when looking back for the start of a run
RUN_BLOCK_PACKETS = 2**18

SYNC_BYTE = 0x55  # first byte of every valid packet

# Garbage-tail detection (#235). Some .rec files end in packets that are not data
# (unclean shutdown or truncated write). These constants define a valid packet.
# A counter step is forward if it is less than half the uint32 period (serial-number
# arithmetic), so a wrap (2**32 - 1 -> 0) is a step of one tick.
UINT32_HALF_PERIOD = UINT32_WRAP // 2
NANOSECONDS_PER_DAY = 86_400 * 10**9
# SysClock must lie within [creation - 1 day, creation + 30 days]. Lab files
# (5,336 with SysClock) start 0.1 s to 1.7 h after systemTimeAtCreation and end
# at most 65 h after it; garbage SysClock values are 0, negative or decades off.
SYSCLOCK_MAX_NS_BEFORE_CREATION = NANOSECONDS_PER_DAY
SYSCLOCK_MAX_NS_AFTER_CREATION = 30 * NANOSECONDS_PER_DAY
# The data end in a run of at least this many packets that each go on from the one
# before (33 ms at 30 kHz), so a few garbage packets that look valid by chance, or
# a short replayed buffer (2-11 packets in lab files), are not taken for data.
MIN_VALID_RUN_PACKETS = 1000
# Raise instead of truncating when more than this fraction of the file would be
# cut. A sampled scan of the 14 lab files with garbage tails put their tails at
# 0.001% to 17.5% of the packets, except two files that are 92% and 99.8% garbage.
MAX_GARBAGE_TAIL_FRACTION = 0.25
# The scan for the last run reads at most this many single packets at a time.
MAX_TAIL_SCAN_SAMPLES = 4096
# Some files end in packets that repeat one sample of every channel while
# SysClock runs ahead of the counter: 35 times faster in the lab files that have
# them (20260908_ST17_01, 20260421_ST13_01, 20260423_ST16_01), so any limit well
# above 1 finds them. Repeated samples with clocks that agree are kept.
MIN_FROZEN_CLOCK_RATIO = 2.0
# Number of packets read at a time to find where the repeated sample starts.
FROZEN_BLOCK_PACKETS = 50_000


@dataclass(frozen=True)
class GarbageTail:
    """Where the valid data of a .rec file ends, when it ends in garbage packets.

    The garbage packets are invalid (see `find_valid_packet_count`), or repeat one
    sample while the clocks disagree (see `find_frozen_end`).

    Attributes
    ----------
    n_packets_in_file : int
        Number of packets in the file, garbage included.
    n_packets_kept : int
        Number of packets kept: the clean prefix of the file.
    last_kept_trodes_timestamp : int
        Trodes counter of the last kept packet.
    last_kept_sysclock_ns : int or None
        SysClock of the last kept packet (Unix ns), or None without SysClock.
    n_frozen_packets : int
        How many of the dropped packets repeat one sample while SysClock runs
        ahead of the counter (see `find_frozen_end`); they come first.
    """

    n_packets_in_file: int
    n_packets_kept: int
    last_kept_trodes_timestamp: int
    last_kept_sysclock_ns: int | None
    n_frozen_packets: int = 0

    def describe_frozen_packets(self) -> str:
        """Describe the dropped packets that repeat one sample.

        Returns
        -------
        str
            A clause that starts with "; ", or "" if there are none.
        """
        if not self.n_frozen_packets:
            return ""
        return (
            f"; {self.n_frozen_packets} of the dropped packets repeat one sample of "
            "every channel while SysClock runs ahead of the Trodes counter"
        )

    def describe_last_kept_packet(self) -> str:
        """Describe the counter and SysClock of the last kept packet.

        Returns
        -------
        str
            "last kept packet: Trodes timestamp <t>, SysClock <ns> ns", or ending
            in "SysClock not recorded" without SysClock.
        """
        sysclock = (
            "not recorded"
            if self.last_kept_sysclock_ns is None
            else f"{self.last_kept_sysclock_ns} ns"
        )
        return (
            f"last kept packet: Trodes timestamp {self.last_kept_trodes_timestamp}, "
            f"SysClock {sysclock}"
        )


def _read_packet_fields(
    packets: np.ndarray,
    rows: slice | np.ndarray,
    timestamp_byte: int,
    sysclock_byte: int | bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Read the sync byte, Trodes counter and SysClock of some packets.

    Parameters
    ----------
    packets : np.ndarray, shape (n_packets, packet_size)
        The packets of a .rec file as uint8 (usually a memmap).
    rows : slice or np.ndarray of int
        Packets to read.
    timestamp_byte : int
        Byte offset of the uint32 Trodes counter in a packet.
    sysclock_byte : int or False
        Byte offset of the int64 SysClock in a packet, or False if absent.

    Returns
    -------
    sync : np.ndarray, shape (n_rows,)
        First byte of each packet.
    trodes_timestamp : np.ndarray, shape (n_rows,)
        Trodes counter as int64.
    sysclock : np.ndarray or None, shape (n_rows,)
        SysClock in Unix ns, or None if the file has no SysClock.
    """
    # each field's bytes are contiguous within a packet, so .view works on the
    # strided rows of a slice as well as on the copy made by fancy indexing
    sync = np.asarray(packets[rows, 0])
    trodes_timestamp = (
        packets[rows, timestamp_byte : timestamp_byte + TIMESTAMP_SIZE_BYTES]
        .view("<u4")
        .reshape(-1)
        .astype(np.int64)
    )
    sysclock = None
    if sysclock_byte:
        sysclock = (
            packets[rows, sysclock_byte : sysclock_byte + SYSCLOCK_SIZE_BYTES]
            .view("<i8")
            .reshape(-1)
        )
    return sync, trodes_timestamp, sysclock


def _is_forward_step(counter_step: np.ndarray) -> np.ndarray:
    """Whether Trodes counter steps go forward: 1 to 2**31 - 1 ticks.

    Parameters
    ----------
    counter_step : np.ndarray of int, shape (n,)
        Steps of the Trodes counter, modulo 2**32.

    Returns
    -------
    forward : np.ndarray of bool, shape (n,)
    """
    return (counter_step >= 1) & (counter_step < UINT32_HALF_PERIOD)


def _in_sysclock_bounds(
    sysclock: np.ndarray, sysclock_bounds_ns: tuple[int, int]
) -> np.ndarray:
    """Whether each SysClock value lies within inclusive bounds.

    Parameters
    ----------
    sysclock : np.ndarray, shape (n,)
        SysClock values, Unix ns.
    sysclock_bounds_ns : tuple of int
        Inclusive (low, high) bounds, Unix ns.

    Returns
    -------
    in_bounds : np.ndarray of bool, shape (n,)
    """
    return (sysclock >= sysclock_bounds_ns[0]) & (sysclock <= sysclock_bounds_ns[1])


class _DataEnd:
    """Finds where the data end in the packets of a .rec file.

    The data end with the last run of `MIN_VALID_RUN_PACKETS` packets in a row that
    each go on from the one before (see `_goes_on`). What comes after it is garbage.
    The same goes for a run of old packets, written again after newer ones.

    Parameters
    ----------
    packets : np.ndarray, shape (n_packets, packet_size)
        The packets of the file as uint8.
    timestamp_byte, sysclock_byte : int
        See `_read_packet_fields`.
    sysclock_bounds_ns : tuple of int or None
        Inclusive (low, high) bounds on SysClock; None without SysClock.
    ns_per_count : float
        Time in which the counter goes up by one, from the sampling rate.
    filename : str
        Name of the file, for error messages.
    """

    def __init__(
        self,
        packets: np.ndarray,
        *,
        timestamp_byte: int,
        sysclock_byte: int | bool,
        sysclock_bounds_ns: tuple[int, int] | None,
        ns_per_count: float,
        filename: str,
    ) -> None:
        self.packets = packets
        self.n_packets = packets.shape[0]
        self.timestamp_byte = timestamp_byte
        self.sysclock_byte = sysclock_byte
        self.sysclock_bounds_ns = sysclock_bounds_ns
        self.ns_per_count = ns_per_count
        self.filename = filename

    def _read(self, rows: slice | np.ndarray) -> tuple[np.ndarray, ...]:
        """Whether each packet can be data, its counter, and its SysClock or None."""
        sync, counter, sysclock = _read_packet_fields(
            self.packets, rows, self.timestamp_byte, self.sysclock_byte
        )
        is_possible = sync == SYNC_BYTE
        if sysclock is not None:
            is_possible &= _in_sysclock_bounds(sysclock, self.sysclock_bounds_ns)
        return is_possible, counter, sysclock

    def _n_wraps(self, step: np.ndarray, elapsed_ns: np.ndarray) -> np.ndarray:
        """How often the counter wrapped over a step, by the time on SysClock.

        It is -1 or less for a step back.
        """
        return np.rint((elapsed_ns / self.ns_per_count - step) / UINT32_WRAP)

    def _goes_on(self, start: int, stop: int, no_jumps: bool = False) -> np.ndarray:
        """Whether each packet goes on from the one before, shape (stop - start,).

        Both have the sync byte 0x55, and a SysClock within the bounds. The counter
        goes up, by 1 to 2**31 - 1 (modulo 2**32), or by more after a pause that
        SysClock shows. SysClock does not go back by more than a second.

        At some pauses the last packet before has the SysClock from after it, so the
        SysClock of the packet before that will do, too.

        Parameters
        ----------
        start, stop : int
            Packets to check. The first packet of a file goes on from none.
        no_jumps : bool
            Whether the counter must also not run ahead of SysClock by more than a
            second, or go up by more than a second if there is no SysClock. The
            counter of a garbage packet is often ahead, but so is that of data after
            heavy packet loss.
        """
        first = max(start - 2, 0)
        is_possible, counter, sysclock = self._read(slice(first, stop))
        step = np.diff(counter) % UINT32_WRAP
        goes_on = np.zeros(len(step), dtype=bool)
        if sysclock is None:
            goes_on = _is_forward_step(step)
            if no_jumps:
                goes_on &= step * self.ns_per_count <= NANOSECONDS_PER_SECOND
        elif len(step):
            # as float, as garbage can be out of the range of int64
            sysclock = sysclock.astype(np.float64) - float(sysclock[0])
            from_last = np.diff(sysclock)
            from_second_last = np.append(from_last[:1], sysclock[2:] - sysclock[:-2])
            for elapsed_ns in (from_last, from_second_last):
                n_wraps = self._n_wraps(step, elapsed_ns)
                possible = (_is_forward_step(step) | ((step > 0) & (n_wraps >= 0))) & (
                    elapsed_ns >= -NANOSECONDS_PER_SECOND
                )
                if no_jumps:
                    counted_ns = step * self.ns_per_count
                    possible &= counted_ns - elapsed_ns <= NANOSECONDS_PER_SECOND
                goes_on |= possible
        goes_on &= is_possible[1:] & is_possible[:-1]
        # nothing comes before the first packet of the file
        return np.append(is_possible[:1] & (first == 0), goes_on)[start - first :]

    def _last_run_end(self, stop: int) -> int | None:
        """The last packet before `stop` that ends a run, or None if there is none.

        Every run holds two neighbors of the packets that are a multiple of half its
        length, so only those are read, back from `stop`, and in full only around two
        neighbors that can both be data. A run from the first packet of the file may
        be shorter.
        """
        spacing = MIN_VALID_RUN_PACKETS // 2
        last = (stop - 1) // spacing
        n_samples = 2
        while last > 0:
            samples = np.arange(max(last - n_samples, 0), last + 1) * spacing
            is_possible, _, _ = self._read(samples)
            for sample in samples[:-1][is_possible[1:] & is_possible[:-1]][::-1]:
                # a run that goes on past this was found with the samples after it
                end = self._run_end_within(
                    max(int(sample) - spacing, 0),
                    min(int(sample) + 2 * spacing, stop),
                )
                if end is not None:
                    return self._without_jumps_at_end(end)
            last = int(samples[0]) // spacing
            n_samples = min(2 * n_samples, MAX_TAIL_SCAN_SAMPLES)
        end = self._run_end_within(0, min(spacing, stop))
        return None if end is None else self._without_jumps_at_end(end)

    def _run_end_within(self, start: int, stop: int) -> int | None:
        """The last packet that ends a run within some consecutive packets."""
        goes_on = self._goes_on(start, stop)
        n_breaks = np.cumsum(~goes_on)
        n_steps = MIN_VALID_RUN_PACKETS - 1
        is_end = np.zeros(stop - start, dtype=bool)
        is_end[n_steps:] = (
            n_breaks[n_steps:] == n_breaks[: max(len(n_breaks) - n_steps, 0)]
        )
        if start == 0:
            is_end |= n_breaks == 0
        (ends,) = np.nonzero(is_end)
        return start + int(ends[-1]) if len(ends) else None

    def _without_jumps_at_end(self, end: int) -> int:
        """The last packet up to `end` that the counter does not jump to."""
        if end == self.n_packets - 1:
            return end
        start = max(end + 1 - MIN_VALID_RUN_PACKETS, 0)
        (steady,) = np.nonzero(self._goes_on(start, end + 1, no_jumps=True))
        return start + int(steady[-1]) if len(steady) else end

    def _run_start(self, end: int) -> int:
        """The first packet of the run that ends with packet `end`, jumps included."""
        stop, n_read = end + 1, MIN_VALID_RUN_PACKETS
        while stop > 0:
            start = max(stop - n_read, 0)
            (breaks,) = np.nonzero(~self._goes_on(start, stop))
            if len(breaks):
                return start + int(breaks[-1])
            stop, n_read = start, min(2 * n_read, RUN_BLOCK_PACKETS)
        return 0

    def _is_in_place(self, packet: int) -> bool:
        """Whether the counter went up by one or more per packet up to this one.

        It is compared with the first packet of the file, and with packets 1,000,
        2,000, 4,000 and so on before this one, so that old packets are found also in
        a file with dropped packets. Some packets may be extra: fewer than a run.
        """
        distance = MIN_VALID_RUN_PACKETS * 2 ** np.arange(
            max(packet // MIN_VALID_RUN_PACKETS, 1).bit_length()
        )
        rows = np.append(np.maximum(packet - distance, 0), packet)
        _, counter, sysclock = self._read(np.append(0, rows))
        n_since = packet - np.append(0, rows)[:-1]
        step = (counter[-1] - counter[:-1]) % UINT32_WRAP
        is_in_place = (step - n_since + MIN_VALID_RUN_PACKETS) % UINT32_WRAP
        is_in_place = is_in_place < UINT32_HALF_PERIOD
        if sysclock is not None:  # it shows pauses that are longer than that
            elapsed_ns = float(sysclock[-1]) - sysclock[:-1].astype(np.float64)
            n_counts = step + self._n_wraps(step, elapsed_ns) * UINT32_WRAP
            is_in_place |= n_counts > n_since - MIN_VALID_RUN_PACKETS
        return bool(is_in_place.all())

    def _is_after(self, start: int, end: int, before: int) -> bool:
        """Whether packets `start` to `end` were recorded after packet `before`.

        It is enough if this holds for the last, as old packets can come before new
        ones, or for one of the first `MIN_VALID_RUN_PACKETS`, as the pauses in between
        can add up to more than half a round of the counter.

        Raises
        ------
        ValueError
            If the counter restarted between them. Trodes cannot reset the hardware
            counter, and acquisition cannot restart into a .rec file that already has
            data, so the packets come from another recording joined to the first, or
            from a hardware (MCU) reset.
        """
        run = np.arange(start, min(start + MIN_VALID_RUN_PACKETS, end + 1))
        _, counter, sysclock = self._read(np.concatenate([[0, before], run, [end]]))
        first, last, run_first = counter[:3]
        if np.any(_is_forward_step((counter[2:] - last) % UINT32_WRAP)):
            return True
        if sysclock is not None:
            # old packets, to the last, have both clocks of an earlier part of the file
            clock_first, clock_last, *run_clocks = sysclock[[0, 1, 2, -1]].astype(
                np.float64
            )
            elapsed_ns = run_clocks[0] - clock_first
            step = (run_first - first) % UINT32_WRAP
            step += max(self._n_wraps(step, elapsed_ns), 0) * UINT32_WRAP
            difference_ns = abs(step * self.ns_per_count - elapsed_ns)
            if max(run_clocks) < clock_last and difference_ns < (
                NANOSECONDS_PER_SECOND + 0.5 * abs(elapsed_ns)
            ):
                return False
        if before < MIN_VALID_RUN_PACKETS - 1 and self._run_start(before) == 0:
            raise ValueError(
                f"{self.filename}: the first {before + 1} packet(s) do not go with the "
                f"data after them: the Trodes counter steps back from {last} to "
                f"{run_first} at packet {start} (counted from 0). Inspect the file "
                "before converting it."
            )
        raise ValueError(
            f"{self.filename}: the Trodes counter steps back from {last} "
            f"to {run_first} at packet {start} (counted from 0), and "
            f"the first {MIN_VALID_RUN_PACKETS} of the {self.n_packets - start} "
            "packets from there to the end of the file are well-formed. This "
            "looks like a counter restart (two recordings joined into one file, "
            "or a hardware/MCU reset), not garbage, so the converter will not "
            "cut it as a garbage tail. Inspect the file before converting it."
        )

    def find(self) -> int:
        """The number of packets up to the end of the data.

        Reads about 2 * `MIN_VALID_RUN_PACKETS` packets of a file without garbage.
        """
        end = self._last_run_end(self.n_packets)
        # Go back from run to run until one is in place, or to the first.
        run_end = end
        while run_end is not None and not self._is_in_place(run_end):
            start = self._run_start(run_end)
            if start == 0:
                break
            before = self._last_run_end(start)
            if before is None:
                raise ValueError(
                    f"{self.filename}: the first {start} packet(s) are not valid, but "
                    "those after them are. Inspect the file before converting it."
                )
            if not self._is_after(start, run_end, before):
                end = before
            run_end = before
        if end is None:
            raise _too_much_garbage_error(self.filename, self.n_packets)
        return end + 1


def _too_much_garbage_error(filename: str, n_packets: int) -> ValueError:
    """The error for a file whose invalid data is not a short garbage tail."""
    return ValueError(
        f"{filename}: no run of {MIN_VALID_RUN_PACKETS} valid packets with live "
        f"channels in the last {MAX_GARBAGE_TAIL_FRACTION:.0%} of its {n_packets} "
        "packets, so the invalid data is not a garbage tail. Inspect the file before "
        "converting it."
    )


def find_valid_packet_count(
    packets: np.ndarray,
    *,
    timestamp_byte: int,
    sysclock_byte: int | bool,
    system_time_at_creation_ms: int,
    ns_per_count: float,
    filename: str,
) -> int:
    """Count the packets of a .rec file that come before a garbage tail.

    See `_DataEnd` for what is taken for garbage.

    Parameters
    ----------
    packets : np.ndarray, shape (n_packets, packet_size)
        The packets of the file as uint8 (usually a memmap).
    timestamp_byte : int
        Byte offset of the uint32 Trodes counter in a packet.
    sysclock_byte : int or False
        Byte offset of the int64 SysClock in a packet, or False if absent.
    system_time_at_creation_ms : int
        Header systemTimeAtCreation, Unix ms.
    ns_per_count : float
        Time in which the counter goes up by one, from the sampling rate.
    filename : str
        Name of the file, for error messages.

    Returns
    -------
    n_valid : int
        Number of packets to keep; `n_packets` if the file has no garbage tail.

    Raises
    ------
    ValueError
        If no run of valid packets is found, if the counter restarted, or if cutting
        the garbage would remove more than `MAX_GARBAGE_TAIL_FRACTION` of the file.
    """
    n_packets = packets.shape[0]
    if n_packets == 0:
        return 0
    sysclock_bounds_ns = None
    if sysclock_byte:
        creation_ns = system_time_at_creation_ms * 10**6
        sysclock_bounds_ns = (
            creation_ns - SYSCLOCK_MAX_NS_BEFORE_CREATION,
            creation_ns + SYSCLOCK_MAX_NS_AFTER_CREATION,
        )

    n_valid = _DataEnd(
        packets,
        timestamp_byte=timestamp_byte,
        sysclock_byte=sysclock_byte,
        sysclock_bounds_ns=sysclock_bounds_ns,
        ns_per_count=ns_per_count,
        filename=filename,
    ).find()
    if n_valid < n_packets - int(MAX_GARBAGE_TAIL_FRACTION * n_packets):
        raise _too_much_garbage_error(filename, n_packets)
    return n_valid


def find_frozen_end(
    packets: np.ndarray,
    *,
    timestamp_byte: int,
    sysclock_byte: int | bool,
    ns_per_count: float,
    filename: str,
) -> int:
    """Count the packets of a .rec file that come before a frozen end.

    In a frozen end, every byte of the packets but the Trodes counter and SysClock
    stays the same to the end of the file, and SysClock advances more than
    `MIN_FROZEN_CLOCK_RATIO` times as fast as the counter. No channel holds data
    there, and the clocks no longer agree, so the packets would only move the
    times of the rest of the file. A file is left alone if it has no SysClock, no
    channels, fewer than `MIN_VALID_RUN_PACKETS` frozen packets, or clocks that
    agree over them.

    The clocks are compared in blocks of `MIN_VALID_RUN_PACKETS` packets, by the
    median step, so that one jump of SysClock does not count. Packets that repeat
    the sample while the clocks still agree are kept: the frozen end starts with
    the first block from which on SysClock is ahead in every block.

    Reads `MIN_VALID_RUN_PACKETS` packets of a file whose clocks agree at its end, and
    otherwise every packet of the frozen end.

    Parameters
    ----------
    packets : np.ndarray, shape (n_packets, packet_size)
        The packets of the file as uint8, without a garbage tail (see
        `find_valid_packet_count`).
    timestamp_byte, sysclock_byte : int
        See `_read_packet_fields`.
    ns_per_count : float
        Time in which the counter goes up by one, from the sampling rate.
    filename : str
        Name of the file, for the error message.

    Returns
    -------
    n_live : int
        Number of packets to keep; `n_packets` if the file has no frozen end.

    Raises
    ------
    ValueError
        If more than `MAX_GARBAGE_TAIL_FRACTION` of the packets are frozen.
    """
    n_packets, packet_size = packets.shape
    is_channel_byte = np.ones(packet_size, dtype=bool)
    is_channel_byte[0] = False  # the sync byte
    is_channel_byte[timestamp_byte : timestamp_byte + TIMESTAMP_SIZE_BYTES] = False
    if sysclock_byte:
        is_channel_byte[sysclock_byte : sysclock_byte + SYSCLOCK_SIZE_BYTES] = False
    if (
        not sysclock_byte
        or not is_channel_byte.any()
        or n_packets < MIN_VALID_RUN_PACKETS
    ):
        return n_packets

    def is_clock_ahead(start: int) -> np.ndarray:
        """For each block of packets from `start` on; the last block is longer."""
        _, counter, sysclock = _read_packet_fields(
            packets, slice(start, n_packets), timestamp_byte, sysclock_byte
        )
        counter_ns = (np.diff(counter) % UINT32_WRAP) * ns_per_count
        is_ahead = np.diff(sysclock) > MIN_FROZEN_CLOCK_RATIO * counter_ns
        n_blocks = max(len(counter) // MIN_VALID_RUN_PACKETS, 1)
        edges = np.arange(1, n_blocks) * MIN_VALID_RUN_PACKETS
        return np.array([block.mean() > 0.5 for block in np.split(is_ahead, edges)])

    if not is_clock_ahead(n_packets - MIN_VALID_RUN_PACKETS).all():
        return n_packets

    # read every packet back to the last one that differs, so that no event, however
    # short, is dropped
    last_sample = np.asarray(packets[-1])[is_channel_byte]
    n_live = n_packets
    n_read = MIN_VALID_RUN_PACKETS
    while n_live > 0:
        start = max(n_live - n_read, 0)
        samples = np.asarray(packets[start:n_live])[:, is_channel_byte]
        (live,) = np.nonzero((samples != last_sample).any(axis=1))
        if len(live):
            n_live = start + int(live[-1]) + 1
            break
        n_live = start
        if n_packets - n_live > MAX_GARBAGE_TAIL_FRACTION * n_packets:
            break
        n_read = FROZEN_BLOCK_PACKETS
    if n_packets - n_live < MIN_VALID_RUN_PACKETS:
        return n_packets
    (agreeing_blocks,) = np.nonzero(~is_clock_ahead(n_live))
    if len(agreeing_blocks):
        n_live += (int(agreeing_blocks[-1]) + 1) * MIN_VALID_RUN_PACKETS
    n_frozen = n_packets - n_live
    if n_frozen > MAX_GARBAGE_TAIL_FRACTION * n_packets:
        raise ValueError(
            f"{filename}: more than {MAX_GARBAGE_TAIL_FRACTION:.0%} of its {n_packets} "
            "packets, at its end, repeat one sample of every channel while SysClock "
            "runs ahead of the Trodes counter. Inspect the file before converting it."
        )
    return n_live


def find_garbage_tail(
    packets: np.ndarray,
    *,
    timestamp_byte: int,
    sysclock_byte: int | bool,
    system_time_at_creation_ms: int,
    ns_per_count: float,
    filename: str,
) -> GarbageTail | None:
    """Find the garbage and frozen packets that a .rec file ends in.

    The parameters are those of `find_valid_packet_count`.

    Returns
    -------
    GarbageTail or None
        None if the data go on to the end of the file.

    Raises
    ------
    ValueError
        See `find_valid_packet_count` and `find_frozen_end`; also if more than
        `MAX_GARBAGE_TAIL_FRACTION` of the file is garbage or frozen in all.
    """
    fields = dict(
        timestamp_byte=timestamp_byte,
        sysclock_byte=sysclock_byte,
        ns_per_count=ns_per_count,
        filename=filename,
    )
    n_packets = packets.shape[0]
    n_valid = find_valid_packet_count(
        packets, system_time_at_creation_ms=system_time_at_creation_ms, **fields
    )
    n_kept = find_frozen_end(packets[:n_valid], **fields)
    if n_kept < n_valid:
        # there can be garbage between the data and the frozen packets
        n_kept = find_valid_packet_count(
            packets[:n_kept],
            system_time_at_creation_ms=system_time_at_creation_ms,
            **fields,
        )
    if n_kept < n_packets - int(MAX_GARBAGE_TAIL_FRACTION * n_packets):
        # each of the two is below the limit, but not both together
        raise _too_much_garbage_error(filename, n_packets)
    if n_kept == n_packets:
        return None
    _, last_timestamp, last_sysclock = _read_packet_fields(
        packets, slice(n_kept - 1, n_kept), timestamp_byte, sysclock_byte
    )
    return GarbageTail(
        n_packets_in_file=n_packets,
        n_packets_kept=n_kept,
        last_kept_trodes_timestamp=int(last_timestamp[0]),
        last_kept_sysclock_ns=(
            None if last_sysclock is None else int(last_sysclock[0])
        ),
        n_frozen_packets=n_valid - n_kept,
    )
