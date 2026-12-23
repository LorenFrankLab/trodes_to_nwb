"""Custom implementation of a Neo RawIO class for reading SpikeGadgets .rec files.

Handles parsing the header, reading continuous signal chunks (ephys, analog, DIO),
timestamp extraction (Trodes, system clock), and optional interpolation of dropped packets.
Intended as a temporary solution until official support is available in Neo.
"""

# TODO use neo.rawio.SpikeGadgetsRawIO instead of this file when it is available in neo
# see https://github.com/NeuralEnsemble/python-neo/pull/1303

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
from xml.etree import ElementTree

import blosc2
import numpy as np
from neo.rawio.baserawio import (  # TODO the import location was updated for this notebook
    BaseRawIO,
    _event_channel_dtype,
    _signal_channel_dtype,
    _signal_stream_dtype,
    _spike_channel_dtype,
)

from .blosc2_threads import releasing_gil
from .packet_times import (
    UINT32_WRAP,
    ClockBlock,
    ClockPoint,
    CounterRuns,
    FitSums,
    join_clock_blocks,
)

BITS_PER_BYTE = 8
TIMESTAMP_SIZE_BYTES = 4  # uint32
SYSCLOCK_SIZE_BYTES = 8  # int64
EPHYS_SAMPLE_SIZE_BYTES = 2  # int16
NANOSECONDS_PER_SECOND = 1e9
MILLISECONDS_PER_SECOND = 1e3
# packets read at a time when looking for multiplexed channel updates
MULTIPLEXED_BLOCK_PACKETS = 2**20
# packets read at a time when looking for digital state changes
DIGITAL_BLOCK_PACKETS = 2**20
# Packets each thread reads at a time (148 MB of file at 566 bytes per packet)
COLUMN_BLOCK_PACKETS = 2**18


def _copy_column(column: np.ndarray, n_threads: int) -> np.ndarray:
    """Copies one value of each packet out of a .rec file, in one pass.

    A column of a memory-mapped file is a view: each use of its values goes through
    all of the packets again, on one thread. For a file that is not in memory, that
    is a read of the whole file from storage.

    Parameters
    ----------
    column : np.ndarray, shape (n_packets,)
        View of one value of each packet.
    n_threads : int
        Number of threads that copy when there is more than one block. On the lab's
        network storage, eight read a file that is not in memory about twice as
        fast as one.

    Returns
    -------
    np.ndarray, shape (n_packets,)
        The values, in memory.
    """
    values = np.empty_like(column)

    def copy_block(block: slice) -> None:
        values[block] = column[block]

    _for_each_block(copy_block, len(column), n_threads)
    return values


def _packet_values(packets: np.ndarray, byte: int, dtype: type) -> np.ndarray:
    """The value that starts at a byte of each packet, shape (n_packets,)."""
    size = np.dtype(dtype).itemsize
    return packets[:, byte : byte + size].copy().view(dtype)[:, 0]


def _for_each_block(
    read_block: Callable[[slice], None], n_packets: int, n_threads: int
) -> None:
    """Calls `read_block` with each COLUMN_BLOCK_PACKETS packets, in threads."""
    blocks = [
        slice(start, min(start + COLUMN_BLOCK_PACKETS, n_packets))
        for start in range(0, n_packets, COLUMN_BLOCK_PACKETS)
    ]
    if n_threads == 1 or len(blocks) <= 1:
        for block in blocks:
            read_block(block)
        return
    # numpy releases the GIL while it copies, so the threads wait for storage together
    with ThreadPoolExecutor(min(n_threads, len(blocks))) as pool:
        list(pool.map(read_block, blocks))  # list() raises if a read failed


class PacketHeaders:
    """The bytes before the ephys samples of each packet of a .rec, in memory.

    They hold the clock, the digital and analog inputs and the headstage sensors.
    They take the place of a reader's memory map, for reads that need no ephys
    samples: a slice of packets, or one packet, and optionally a slice of bytes.
    The bytes are compressed: 54 bytes per packet take about 7 in lab files.

    Parameters
    ----------
    blocks : list[bytes]
        The compressed bytes of each `block_packets` packets.
    block_packets : int
        Number of packets in every block but the last, which may have fewer.
    shape : tuple[int, int]
        Number of packets, and of bytes kept of each.
    first_packet : int, optional
        Packet of the first block that is packet 0 of this object, by default 0.
    """

    def __init__(
        self,
        blocks: list[bytes],
        block_packets: int,
        shape: tuple[int, int],
        first_packet: int = 0,
    ) -> None:
        self._blocks = blocks
        self._block_packets = block_packets
        self._first_packet = first_packet
        self.shape = shape

    @staticmethod
    def compress(packet_bytes: np.ndarray) -> bytes:
        """Compresses the bytes of some packets, shape (n_packets, n_bytes)."""
        return blosc2.compress2(
            packet_bytes,
            codec=blosc2.Codec.ZSTD,
            clevel=1,
            # puts the same byte of all packets together
            typesize=packet_bytes.shape[1],
            filters=[blosc2.Filter.SHUFFLE],
            nthreads=1,
        )

    def part(self, start: int, stop: int) -> "PacketHeaders":
        """Some of the packets, without a copy."""
        start, stop, _ = slice(start, stop).indices(self.shape[0])
        return PacketHeaders(
            self._blocks,
            self._block_packets,
            (max(stop - start, 0), self.shape[1]),
            self._first_packet + start,
        )

    def __getitem__(self, index: int | slice | tuple) -> np.ndarray:
        rows, columns = index if isinstance(index, tuple) else (index, slice(None))
        if not isinstance(rows, slice):
            packet = range(self.shape[0])[rows]
            return self[packet : packet + 1, columns][0]
        start, stop, step = rows.indices(self.shape[0])
        if step != 1 or not isinstance(columns, slice):
            raise IndexError("PacketHeaders are read by slices of packets and bytes")
        n_columns = len(range(*columns.indices(self.shape[1])))
        values = np.empty((max(stop - start, 0), n_columns), dtype=np.uint8)
        # packets counted from the start of the first block
        start, stop = start + self._first_packet, stop + self._first_packet
        position = start
        with releasing_gil():  # so that threads decompress at the same time
            while position < stop:
                i_block, offset = divmod(position, self._block_packets)
                block = np.frombuffer(
                    blosc2.decompress2(self._blocks[i_block], nthreads=1),
                    dtype=np.uint8,
                ).reshape(-1, self.shape[1])
                block = block[offset : offset + stop - position, columns]
                values[position - start : position - start + len(block)] = block
                position += len(block)
        return values


class PacketClock:
    """The packet timestamps of one .rec file, and the fit of its system clock.

    Readers of the same file share it, so that the file is read once for them.

    Parameters
    ----------
    counter : CounterRuns
        Trodes timestamp of each packet in the file.
    sums : FitSums, optional
        For the fit of the system clock to the timestamps. None if the file has
        no system clock.
    filled_sums : FitSums, optional
        The same with the single dropped packets filled in.
    headers : PacketHeaders, optional
        The bytes before the ephys samples of each packet, if they were kept.
    first_count : int, optional
        Trodes timestamp of the first packet of the file, from which times are
        counted without a system clock. By default the first of `counter`.
    """

    def __init__(
        self,
        counter: CounterRuns,
        sums: FitSums | None = None,
        filled_sums: FitSums | None = None,
        headers: PacketHeaders | None = None,
        first_count: int | None = None,
    ) -> None:
        self.counter = counter
        if first_count is None:
            first_count = int(counter[:1][0]) if len(counter) > 0 else 0
        self.first_count = first_count
        self._sums = sums
        self._filled_sums = filled_sums
        self.headers = headers

    def fit(self, fill_dropped: bool) -> dict[str, float]:
        """Fits the system clock to the Trodes timestamps.

        Parameters
        ----------
        fill_dropped : bool
            Whether to fit with the single dropped packets filled in, as readers
            with `interpolate_dropped_packets` see the file.

        Returns
        -------
        dict[str, float]
            The "slope" and "intercept" of the fit, in ns.
        """
        if len(self.counter) == 0:
            raise ValueError("The file has no packets")
        sums = self._filled_sums if fill_dropped else self._sums
        if sums is None:
            raise ValueError("sysClock not available")
        slope, intercept = sums.line()
        return {"slope": slope, "intercept": intercept}

    def part(self, start: int, stop: int) -> "PacketClock":
        """The timestamps of some of the packets."""
        return PacketClock(self.counter.part(start, stop), first_count=self.first_count)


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
# Steps between packets are not checked for agreement between the counter and
# SysClock: real data with heavy packet loss or a pause has steps that disagree
# by large factors (Marcus 20260727 09_s9), and disagreeing clocks are not
# garbage (#260).
# The valid data must end in a run of at least this many consecutive valid
# packets (33 ms at 30 kHz), so a few garbage packets that look valid by chance,
# or a short replayed buffer (2-11 packets in lab files), cannot end the scan.
MIN_VALID_RUN_PACKETS = 1000
# Raise instead of truncating when more than this fraction of the file would be
# cut. A sampled scan of the 14 lab files with garbage tails put their tails at
# 0.001% to 17.5% of the packets, except two files that are 92% and 99.8% garbage.
MAX_GARBAGE_TAIL_FRACTION = 0.25
# The tail scan reads one packet every MIN_VALID_RUN_PACKETS, at most this many
# per block, doubling from one.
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


def _is_plausible_packet(
    packet_index: np.ndarray,
    sync: np.ndarray,
    trodes_timestamp: np.ndarray,
    sysclock: np.ndarray | None,
    *,
    first_trodes_timestamp: int,
    sysclock_bounds_ns: tuple[int, int] | None,
) -> np.ndarray:
    """Check each packet on its own, without its neighbours.

    A packet is plausible if its sync byte is 0x55, its Trodes counter has advanced
    at least one tick per packet since the file's first packet (modulo 2**32, so
    counter wraps pass), and its SysClock, if any, lies within `sysclock_bounds_ns`.
    The counter test rejects old packets replayed at the end of a file.

    Parameters
    ----------
    packet_index : np.ndarray, shape (n,)
        Index of each packet in the file.
    sync : np.ndarray, shape (n,)
        First byte of each packet.
    trodes_timestamp : np.ndarray, shape (n,)
        Trodes counter of each packet, int64.
    sysclock : np.ndarray or None, shape (n,)
        SysClock of each packet, Unix ns; None without SysClock.
    first_trodes_timestamp : int
        Trodes counter of the file's first packet.
    sysclock_bounds_ns : tuple of int or None
        Inclusive (low, high) bounds on SysClock; None without SysClock.

    Returns
    -------
    plausible : np.ndarray of bool, shape (n,)
    """
    plausible = sync == SYNC_BYTE
    ticks_beyond_packets = (
        trodes_timestamp - first_trodes_timestamp - packet_index
    ) % UINT32_WRAP
    plausible &= ticks_beyond_packets < UINT32_HALF_PERIOD
    if sysclock is not None:
        plausible &= _in_sysclock_bounds(sysclock, sysclock_bounds_ns)
    return plausible


def _is_valid_step(
    trodes_timestamp: np.ndarray,
    sysclock: np.ndarray | None,
) -> np.ndarray:
    """Check each step between consecutive packets.

    The Trodes counter must step forward (1 to 2**31 - 1 ticks, modulo 2**32), and
    SysClock, if any, must increase.

    Parameters
    ----------
    trodes_timestamp : np.ndarray, shape (n,)
        Trodes counter of consecutive packets, int64.
    sysclock : np.ndarray or None, shape (n,)
        SysClock of the same packets, Unix ns; None without SysClock.

    Returns
    -------
    valid : np.ndarray of bool, shape (n - 1,)
        Whether the step from packet i to packet i + 1 is valid.
    """
    valid = _is_forward_step(np.diff(trodes_timestamp) % UINT32_WRAP)
    if sysclock is not None:
        # garbage SysClock steps may overflow int64; such packets are implausible
        # and rejected by _is_plausible_packet
        with np.errstate(over="ignore"):
            valid &= np.diff(sysclock) > 0
    return valid


def _read_valid_links(
    packets: np.ndarray,
    start: int,
    stop: int,
    *,
    timestamp_byte: int,
    sysclock_byte: int | bool,
    first_trodes_timestamp: int,
    sysclock_bounds_ns: tuple[int, int] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read packets [start, stop) and check which are joined to the one before.

    Parameters
    ----------
    packets : np.ndarray, shape (n_packets, packet_size)
        The packets of the file as uint8.
    start, stop : int
        Packets to read.
    timestamp_byte, sysclock_byte : int
        See `_read_packet_fields`.
    first_trodes_timestamp, sysclock_bounds_ns
        See `_is_plausible_packet`.

    Returns
    -------
    plausible : np.ndarray of bool, shape (stop - start,)
        See `_is_plausible_packet`.
    linked : np.ndarray of bool, shape (stop - start - 1,)
        Whether packets start + i and start + i + 1 are both plausible and joined
        by a valid step (see `_is_valid_step`).
    """
    sync, trodes_timestamp, sysclock = _read_packet_fields(
        packets, slice(start, stop), timestamp_byte, sysclock_byte
    )
    plausible = _is_plausible_packet(
        np.arange(start, stop),
        sync,
        trodes_timestamp,
        sysclock,
        first_trodes_timestamp=first_trodes_timestamp,
        sysclock_bounds_ns=sysclock_bounds_ns,
    )
    linked = plausible[1:] & plausible[:-1] & _is_valid_step(trodes_timestamp, sysclock)
    return plausible, linked


def _last_valid_run_end(
    packets: np.ndarray,
    start: int,
    stop: int,
    *,
    timestamp_byte: int,
    sysclock_byte: int | bool,
    first_trodes_timestamp: int,
    sysclock_bounds_ns: tuple[int, int] | None,
) -> int | None:
    """Find the last packet in [start, stop) that ends a long enough valid run.

    A run is a sequence of plausible packets joined by valid steps. It qualifies if
    it has at least `MIN_VALID_RUN_PACKETS` packets, or if it starts at the file's
    first packet.

    Parameters
    ----------
    packets : np.ndarray, shape (n_packets, packet_size)
        The packets of the file as uint8.
    start, stop : int
        Packets to read.
    timestamp_byte, sysclock_byte : int
        See `_read_packet_fields`.
    first_trodes_timestamp, sysclock_bounds_ns
        See `_is_plausible_packet`.

    Returns
    -------
    run_end : int or None
        Index in the file of the last packet of the run, or None if none qualifies.
    """
    plausible, linked = _read_valid_links(
        packets,
        start,
        stop,
        timestamp_byte=timestamp_byte,
        sysclock_byte=sysclock_byte,
        first_trodes_timestamp=first_trodes_timestamp,
        sysclock_bounds_ns=sysclock_bounds_ns,
    )
    # continues[i]: packet start + i is valid and follows a valid packet
    continues = np.zeros(stop - start, dtype=bool)
    continues[1:] = linked
    if start == 0:
        continues[0] = plausible[0]  # the file's first packet starts a run

    # A run of MIN_VALID_RUN_PACKETS packets ends at e if
    # continues[e - MIN_VALID_RUN_PACKETS + 2 : e + 1] are all True; a run from the
    # file's first packet qualifies at any length.
    n_breaks = np.concatenate(([0], np.cumsum(~continues)))
    run_end = np.arange(stop - start)
    run_start = run_end - (MIN_VALID_RUN_PACKETS - 2)
    # continues[0] is unknown when start > 0; a run from packet 0 may be short
    has_window = (run_start >= 1) | (start == 0)
    run_start = np.maximum(run_start, 0)
    qualifies = has_window & (n_breaks[run_end + 1] == n_breaks[run_start])
    (ends,) = np.nonzero(qualifies)
    return start + int(ends[-1]) if len(ends) else None


def _scan_for_valid_end(
    packets: np.ndarray,
    *,
    timestamp_byte: int,
    sysclock_byte: int | bool,
    first_trodes_timestamp: int,
    sysclock_bounds_ns: tuple[int, int] | None,
) -> int | None:
    """Find the last packet of the file that ends a qualifying valid run.

    Every run of `MIN_VALID_RUN_PACKETS` packets contains a packet whose index is a
    multiple of `MIN_VALID_RUN_PACKETS`, so the scan reads only those packets,
    backward from the end in growing blocks. Around each plausible one (a
    candidate) it reads `MIN_VALID_RUN_PACKETS` packets on each side to find the
    last qualifying run end (see `_last_valid_run_end`).

    A candidate after the first packet with no valid step to either neighbour is
    skipped after reading only those 3 packets. A run of 2 or more packets that
    contains it would need one of those steps, so every run end its window can
    hold comes before it: the packet just before it, ending a run of
    `MIN_VALID_RUN_PACKETS` packets, or, if the window starts at packet 0, the end
    of a shorter run from packet 0. Such a run contains the next candidate,
    `MIN_VALID_RUN_PACKETS` packets earlier, whose window holds the same run ends,
    so skipping does not change the result.

    Parameters
    ----------
    packets : np.ndarray, shape (n_packets, packet_size)
        The packets of the file as uint8.
    timestamp_byte, sysclock_byte : int
        See `_read_packet_fields`.
    first_trodes_timestamp, sysclock_bounds_ns
        See `_is_plausible_packet`.

    Returns
    -------
    run_end : int or None
        Index of the last packet of the last qualifying run, or None if the file
        has none.
    """
    n_packets = packets.shape[0]
    fields = dict(
        timestamp_byte=timestamp_byte,
        sysclock_byte=sysclock_byte,
        first_trodes_timestamp=first_trodes_timestamp,
        sysclock_bounds_ns=sysclock_bounds_ns,
    )
    sample = (n_packets - 1) // MIN_VALID_RUN_PACKETS * MIN_VALID_RUN_PACKETS
    n_samples = 1
    while sample >= 0:
        samples = np.arange(
            sample,
            max(sample - n_samples * MIN_VALID_RUN_PACKETS, -1),
            -MIN_VALID_RUN_PACKETS,
        )
        sync, trodes_timestamp, sysclock = _read_packet_fields(
            packets, samples, timestamp_byte, sysclock_byte
        )
        candidates = samples[
            _is_plausible_packet(
                samples,
                sync,
                trodes_timestamp,
                sysclock,
                first_trodes_timestamp=first_trodes_timestamp,
                sysclock_bounds_ns=sysclock_bounds_ns,
            )
        ]
        for candidate in candidates.tolist():
            if candidate > 0:
                _, linked = _read_valid_links(
                    packets,
                    candidate - 1,
                    min(candidate + 2, n_packets),
                    **fields,
                )
                if not linked.any():
                    continue
            run_end = _last_valid_run_end(
                packets,
                max(candidate - MIN_VALID_RUN_PACKETS, 0),
                min(candidate + MIN_VALID_RUN_PACKETS, n_packets),
                **fields,
            )
            if run_end is not None:
                return run_end
        sample = int(samples[-1]) - MIN_VALID_RUN_PACKETS
        n_samples = min(2 * n_samples, MAX_TAIL_SCAN_SAMPLES)
    return None


def _recording_goes_on(
    packets: np.ndarray,
    n_valid: int,
    *,
    timestamp_byte: int,
    sysclock_byte: int | bool,
    sysclock_bounds_ns: tuple[int, int] | None,
    ns_per_count: float,
) -> bool:
    """Whether the packet after the last valid one continues the recording.

    `_is_plausible_packet` takes the counter to be at most 2**31 ticks (19.9 h at
    30 kHz) beyond the number of packets, so packets are not plausible after a
    longer pause, or after several that add up to more. Here only the step to the
    packet is checked: it must be valid as in `_is_valid_step`. A pause of more
    than 2**31 ticks looks like a step back of the counter; the system clock tells
    the two apart, as in `ClockPoint.unwrap`.

    Parameters
    ----------
    packets : np.ndarray, shape (n_packets, packet_size)
        The packets of the file as uint8.
    n_valid : int
        Index of the packet to check; at least 1.
    timestamp_byte, sysclock_byte : int
        See `_read_packet_fields`.
    sysclock_bounds_ns : tuple of int or None
        Inclusive (low, high) bounds on SysClock; None without SysClock.
    ns_per_count : float
        Time in which the counter goes up by one, from the sampling rate.

    Returns
    -------
    goes_on : bool
    """
    # two packets before it, as the last one before a pause can have the system
    # clock from after the pause
    sync, trodes_timestamp, sysclock = _read_packet_fields(
        packets,
        slice(max(n_valid - 2, 0), n_valid + 1),
        timestamp_byte,
        sysclock_byte,
    )
    if sync[-1] != SYNC_BYTE:
        return False
    if sysclock is not None and not (
        _in_sysclock_bounds(sysclock[-1], sysclock_bounds_ns)
        and sysclock[-1] > sysclock[-2]
    ):
        return False
    last_counter, counter = trodes_timestamp[-2:]
    if _is_forward_step((counter - last_counter) % UINT32_WRAP):
        return True
    if sysclock is None:
        return False
    packet = ClockPoint(0, counter, sysclock[-1:])
    return any(
        packet.unwrap(ClockPoint(0, last_counter, clock), ns_per_count)[0]
        > last_counter
        for clock in sysclock[:-1]
    )


def _raise_if_counter_restart(
    packets: np.ndarray,
    n_valid: int,
    *,
    timestamp_byte: int,
    sysclock_byte: int | bool,
    sysclock_bounds_ns: tuple[int, int] | None,
    filename: str,
) -> None:
    """Raise if the packets after a garbage-tail cut are data on a restarted counter.

    Trodes cannot reset the hardware counter, and acquisition cannot restart
    into a .rec file that already has data, so data after a backward step come
    from a second recording joined to the first or from a hardware (MCU) reset.
    Unlike garbage, they are well-formed: the first `MIN_VALID_RUN_PACKETS`
    packets after the step have the sync byte 0x55 and a counter that advances
    1 to 2**31 - 1 ticks per packet (modulo 2**32), and, with SysClock, SysClock
    lies within `sysclock_bounds_ns` and does not go backward, from the packet
    before the step on. The SysClock test rejects old packets replayed after
    newer ones.

    Reads the packet before the cut and the `MIN_VALID_RUN_PACKETS` packets after
    it.

    Parameters
    ----------
    packets : np.ndarray, shape (n_packets, packet_size)
        The packets of the file as uint8.
    n_valid : int
        Index of the first packet that would be cut; at least 1.
    timestamp_byte, sysclock_byte : int
        See `_read_packet_fields`.
    sysclock_bounds_ns : tuple of int or None
        Inclusive (low, high) bounds on SysClock; None without SysClock.
    filename : str
        Name of the file, for the error message.

    Raises
    ------
    ValueError
        If the counter steps backward from packet `n_valid - 1` to `n_valid` and
        the `MIN_VALID_RUN_PACKETS` packets from `n_valid` on are well-formed.
    """
    sync, trodes_timestamp, sysclock = _read_packet_fields(
        packets,
        slice(n_valid - 1, n_valid + MIN_VALID_RUN_PACKETS),
        timestamp_byte,
        sysclock_byte,
    )
    if len(trodes_timestamp) < MIN_VALID_RUN_PACKETS + 1:
        return
    counter_step = np.diff(trodes_timestamp) % UINT32_WRAP
    if counter_step[0] < UINT32_HALF_PERIOD:  # not a backward step
        return
    well_formed = np.all(sync[1:] == SYNC_BYTE) and np.all(
        _is_forward_step(counter_step[1:])
    )
    if well_formed and sysclock is not None:
        well_formed = np.all(_in_sysclock_bounds(sysclock, sysclock_bounds_ns)) and (
            np.all(np.diff(sysclock) >= 0)
        )
    if well_formed:
        raise ValueError(
            f"{filename}: the Trodes counter steps back from {trodes_timestamp[0]} "
            f"to {trodes_timestamp[1]} at packet {n_valid} (counted from 0), and "
            f"the first {MIN_VALID_RUN_PACKETS} of the {packets.shape[0] - n_valid} "
            "packets from there to the end of the file are well-formed. This "
            "looks like a counter restart (two recordings joined into one file, "
            "or a hardware/MCU reset), not garbage, so the converter will not "
            "cut it as a garbage tail. Inspect the file before converting it."
        )


def _too_much_garbage_error(filename: str, n_packets: int) -> ValueError:
    """The error for a file whose invalid data is not a short garbage tail."""
    return ValueError(
        f"{filename}: no run of {MIN_VALID_RUN_PACKETS} valid packets in the last "
        f"{MAX_GARBAGE_TAIL_FRACTION:.0%} of its {n_packets} packets, so the invalid "
        "data is not a garbage tail. Inspect the file before converting it."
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

    Scans backward from the end of the file for the last packet that ends a run of
    at least `MIN_VALID_RUN_PACKETS` valid packets (see `_is_plausible_packet`,
    `_is_valid_step` and `_scan_for_valid_end`). A clean file costs about
    2 * `MIN_VALID_RUN_PACKETS` packets of reads, whatever its size. If the
    recording goes on after that packet (see `_recording_goes_on`), it scans again
    from there. Before cutting, it reads the `MIN_VALID_RUN_PACKETS` packets after the cut: if they
    are well-formed data on a restarted counter (see `_raise_if_counter_restart`),
    they are not garbage, and it raises.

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
        If no valid run is found, if the packets after the cut are data on a
        restarted counter, or if cutting the garbage would remove more than
        `MAX_GARBAGE_TAIL_FRACTION` of the file.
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

    # the scan goes past the MAX_GARBAGE_TAIL_FRACTION limit, so that a counter
    # restart that would cut too much is found and reported as one
    n_valid, not_scanned = 0, packets
    while True:
        _, first_timestamp, _ = _read_packet_fields(
            not_scanned, slice(0, 1), timestamp_byte, sysclock_byte
        )
        run_end = _scan_for_valid_end(
            not_scanned,
            timestamp_byte=timestamp_byte,
            sysclock_byte=sysclock_byte,
            first_trodes_timestamp=int(first_timestamp[0]),
            sysclock_bounds_ns=sysclock_bounds_ns,
        )
        if run_end is None:
            raise _too_much_garbage_error(filename, n_packets)
        n_valid += run_end + 1
        if n_valid == n_packets or not _recording_goes_on(
            packets,
            n_valid,
            timestamp_byte=timestamp_byte,
            sysclock_byte=sysclock_byte,
            sysclock_bounds_ns=sysclock_bounds_ns,
            ns_per_count=ns_per_count,
        ):
            break
        not_scanned = packets[n_valid:]
    if n_valid < n_packets:
        _raise_if_counter_restart(
            packets,
            n_valid,
            timestamp_byte=timestamp_byte,
            sysclock_byte=sysclock_byte,
            sysclock_bounds_ns=sysclock_bounds_ns,
            filename=filename,
        )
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

    Reads two packets of a file whose clocks agree at its end, and otherwise every
    packet of the frozen end.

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

    def is_clock_ahead(start: int) -> bool:
        _, counter, sysclock = _read_packet_fields(
            packets, np.array([start, n_packets - 1]), timestamp_byte, sysclock_byte
        )
        counter_ns = ((counter[1] - counter[0]) % UINT32_WRAP) * ns_per_count
        return sysclock[1] - sysclock[0] > MIN_FROZEN_CLOCK_RATIO * counter_ns

    if not is_clock_ahead(n_packets - MIN_VALID_RUN_PACKETS):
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
    n_frozen = n_packets - n_live
    if n_frozen < MIN_VALID_RUN_PACKETS or not is_clock_ahead(n_live):
        return n_packets
    if n_frozen > MAX_GARBAGE_TAIL_FRACTION * n_packets:
        raise ValueError(
            f"{filename}: more than {MAX_GARBAGE_TAIL_FRACTION:.0%} of its {n_packets} "
            "packets, at its end, repeat one sample of every channel while SysClock "
            "runs ahead of the Trodes counter. Inspect the file before converting it."
        )
    return n_live


class SpikeGadgetsRawIO(BaseRawIO):
    extensions = ["rec"]
    rawmode = "one-file"

    def __init__(
        self,
        filename: str = "",
        selected_streams: list[str] | str | None = None,
        interpolate_dropped_packets: bool = False,
        n_read_threads: int = 1,
    ):
        """
        Initializes the SpikeGadgetsRawIO class for reading SpikeGadgets .rec files.

        Parameters
        ----------
        filename : str, optional
            The path to the .rec file. Default is an empty string.
        selected_streams : list of str or str, optional
            Stream(s) to be loaded. If `None`, loads all available streams. If a string, loads only the specified stream.
            If a list, loads multiple specified streams.
        interpolate_dropped_packets : bool, optional
            If True, enables interpolation for dropped packets in analog data. Default is False.
        n_read_threads : int, optional
            Number of threads that read the packet timestamps and the system clock. Default is 1.
        """
        BaseRawIO.__init__(self)
        self.n_read_threads = n_read_threads
        # the timestamps in memory, once load_packet_clock was called: of the file,
        # and of this reader, which may have filled in dropped packets
        self._packet_clock = None
        self._counter = None
        self.filename = filename
        self.selected_streams = selected_streams
        self.interpolate_dropped_packets = interpolate_dropped_packets
        self._multiplexed_update_cache = None

    def _source_name(self) -> str:
        """
        Returns the filename of the current SpikeGadgetsRawIO instance.

        Returns
        -------
        str
            The filename of the associated .rec file.
        """
        return self.filename

    @staticmethod
    def _produce_ephys_channel_ids(
        n_total_channels: int,
        n_channels_recorded: int,
        n_channels_per_chip: int,
        hw_channels_recorded: list[str] = None,
    ) -> list[int]:
        """Computes the hardware channel IDs for ephys data.

        The ephys channels in the .rec file are stored in the following order:
        hwChan ID of channel 0 of first chip, hwChan ID of channel 0 of second chip, ..., hwChan ID of channel 0 of Nth chip,
        hwChan ID of channel 1 of first chip, hwChan ID of channel 1 of second chip, ..., hwChan ID of channel 1 of Nth chip,
        ...
        So if there are 32 channels per chip and 128 channels (4 chips), then the channel IDs are:
        0, 32, 64, 96, 1, 33, 65, 97, ..., 128

        Parameters
        ----------
        n_total_channels : int
            Total number of ephys channels in the hardware configuration.
        n_channels_recorded : int
            Total number of ephys channels recorded.
        n_channels_per_chip : int
            Number of channels per headstage chip/amplifier.
        hw_channels_recorded : list of str, optional
            List of hardware channel IDs that were actually recorded. If `None`, all channels are assumed
            to be recorded. This is used to filter the returned list if `n_total_channels`
            is not equal to `n_channels_recorded`.

        Returns
        -------
        list[int]
            List of hardware channel IDs in the interleaved order as they
            appear in the data packets. Returns an empty list if
            `n_total_channels` or `n_channels_per_chip` is 0.

        Raises
        ------
        ValueError
            If `n_total_channels` is not a multiple of `n_channels_per_chip`.

        See Also
        --------
        https://github.com/NeuralEnsemble/python-neo/issues/1215 : Discussion
            on SpikeGadgets channel ordering in Neo.
        """
        if n_total_channels == 0 or n_channels_per_chip == 0:
            return []  # Handle edge case of zero channels

        if n_total_channels % n_channels_per_chip != 0:
            raise ValueError(
                "Total number of channels must be a multiple of channels per chip "
                f"({n_total_channels} % {n_channels_per_chip} != 0)"
            )

        x = []
        for k in range(n_channels_per_chip):
            x.append(
                [
                    k + i * n_channels_per_chip
                    for i in range(int(n_total_channels / n_channels_per_chip))
                ]
            )

        channel_names = [item for sublist in x for item in sublist]

        if n_total_channels == n_channels_recorded:
            # case where all channels are recorded, no censoring required
            return channel_names

        if not hw_channels_recorded or len(hw_channels_recorded) != n_channels_recorded:
            raise ValueError(
                "If n_total_channels != n_channels_recorded, "
                "hw_channels_recorded must be provided to censor the returned list."
            )
        return [x for x in channel_names if str(x) in hw_channels_recorded]

    def _parse_header(self):
        """
        Parses the XML header of the SpikeGadgets .rec file to extract important configuration data.

        This includes system time at creation, sampling rate, number of channels, and other configuration
        details from the XML metadata.

        Raises
        ------
        ValueError
            If the header XML is missing or invalid, if the spike configuration
            lists more channels than the hardware configuration, if an analog
            channel's two bytes (startByte onward) do not fit in its device's
            bytes, or if two analog channels use the same packet byte.
        """
        # parse file until "</Configuration>"
        header_size = None
        with open(self.filename, mode="rb") as f:
            while True:
                line = f.readline()
                if b"</Configuration>" in line:
                    header_size = f.tell()
                    break

            if header_size is None:
                raise ValueError(
                    "SpikeGadgets: the xml header does not contain '</Configuration>'"
                )

            f.seek(0)
            header_txt = f.read(header_size).decode("utf8")

        # explore xml header
        root = ElementTree.fromstring(header_txt)
        gconf = root.find("GlobalConfiguration")
        hconf = root.find("HardwareConfiguration")
        sconf = root.find("SpikeConfiguration")

        # unix time in milliseconds at creation
        self.system_time_at_creation = gconf.attrib["systemTimeAtCreation"].strip()
        self.timestamp_at_creation = gconf.attrib["timestampAtCreation"].strip()
        # convert to python datetime object
        # dt = datetime.datetime.fromtimestamp(int(self.system_time_at_creation) / 1000.0)

        self._sampling_rate = float(hconf.attrib["samplingRate"])
        num_chip_channels = int(
            hconf.attrib["numChannels"]
        )  # number of channels the hardware supports
        num_ephy_channels = num_chip_channels  # number of channels recorded
        # check for agreement with number of channels in xml
        sconf_channels = np.sum([len(x) for x in sconf])
        num_ephy_channels = min(num_ephy_channels, sconf_channels)
        if sconf_channels > num_ephy_channels:
            raise ValueError(
                "SpikeGadgets: the number of channels in the spike configuration is larger than the number of channels in the hardware configuration"
            )

        try:
            num_chan_per_chip = int(sconf.attrib["chanPerChip"])
        except KeyError:
            num_chan_per_chip = 32  # default value

        # explore sub stream and count packet size
        # first bytes is 0x55
        packet_size = 1
        device_bytes = {}
        for device in hconf:
            device_name = device.attrib["name"]
            num_bytes = int(device.attrib["numBytes"])
            device_bytes[device_name] = packet_size
            packet_size += num_bytes
        self.sysClock_byte = device_bytes.get("SysClock", False)

        # timestamps 4 uint32
        self._timestamp_byte = packet_size
        packet_size += TIMESTAMP_SIZE_BYTES
        assert (
            "sysTimeIncluded" not in hconf.attrib
        ), "sysTimeIncluded not supported yet"
        # if sysTimeIncluded, then 8-byte system clock is included after timestamp

        packet_size += EPHYS_SAMPLE_SIZE_BYTES * num_ephy_channels

        # read the binary part lazily
        raw_memmap = np.memmap(self.filename, mode="r", offset=header_size, dtype="<u1")

        num_packet = raw_memmap.size // packet_size
        raw_memmap = raw_memmap[: num_packet * packet_size]
        self._raw_memmap = raw_memmap.reshape(-1, packet_size)

        # Drop a garbage tail here, so that every reader of the file (ephys, DIO,
        # analog, timestamps, SysClock regression) sees the same packets (#235).
        self.garbage_tail = None
        num_valid_packet = find_valid_packet_count(
            self._raw_memmap,
            timestamp_byte=self._timestamp_byte,
            sysclock_byte=self.sysClock_byte,
            system_time_at_creation_ms=int(self.system_time_at_creation),
            ns_per_count=NANOSECONDS_PER_SECOND / self._sampling_rate,
            filename=self.filename,
        )
        num_live_packet = find_frozen_end(
            self._raw_memmap[:num_valid_packet],
            timestamp_byte=self._timestamp_byte,
            sysclock_byte=self.sysClock_byte,
            ns_per_count=NANOSECONDS_PER_SECOND / self._sampling_rate,
            filename=self.filename,
        )
        num_frozen_packet = num_valid_packet - num_live_packet
        num_valid_packet = num_live_packet
        if num_valid_packet < num_packet:
            self._raw_memmap = self._raw_memmap[:num_valid_packet]
            _, last_timestamp, last_sysclock = _read_packet_fields(
                self._raw_memmap,
                slice(num_valid_packet - 1, num_valid_packet),
                self._timestamp_byte,
                self.sysClock_byte,
            )
            self.garbage_tail = GarbageTail(
                n_packets_in_file=num_packet,
                n_packets_kept=num_valid_packet,
                last_kept_trodes_timestamp=int(last_timestamp[0]),
                last_kept_sysclock_ns=(
                    None if last_sysclock is None else int(last_sysclock[0])
                ),
                n_frozen_packets=num_frozen_packet,
            )
            logging.getLogger("convert").warning(
                "%s ends in %d garbage packets; keeping the first %d of %d packets "
                "(%s%s).",
                self.filename,
                num_packet - num_valid_packet,
                num_valid_packet,
                num_packet,
                self.garbage_tail.describe_last_kept_packet(),
                self.garbage_tail.describe_frozen_packets(),
            )

        # create signal channels - parallel lists
        stream_ids = []
        signal_streams = []
        signal_channels = []

        self._mask_channels_ids = {}
        self._mask_channels_bytes = {}
        self._mask_channels_bits = {}  # for digital data

        self.multiplexed_channel_xml = {}  # dictionary from id to channel xml
        analog_byte_owner = {}  # packet byte -> id of the analog channel using it
        if "Multiplexed" in device_bytes:
            self._multiplexed_byte_start = device_bytes["Multiplexed"]
        elif "headstageSensor" in device_bytes:
            self._multiplexed_byte_start = device_bytes["headstageSensor"]

        # walk through xml devices
        for device in hconf:
            device_name = device.attrib["name"]
            for channel in device:
                if (
                    device.attrib["name"] in ["Multiplexed", "headstageSensor"]
                    and channel.attrib["dataType"] == "analog"
                ):
                    # the multiplexed analog device has interleaved data from multiple sources
                    # that are sampled at a lower rate.
                    # for each packet,
                    # the interleavedDataIDByte and the interleavedDataIDBit indicate which
                    # channel has an updated value.
                    # the startByte contains the int16 updated value.
                    # if there was no update, use the last value received.
                    # thus, there is a value at every timestamp, but usually it will be the same
                    # as the previous value.
                    # it is assumed that for a given startByte, only one of the
                    # interleavedDataIDByte and interleavedDataIDBit combinations that
                    # use that startByte is active at any given timestamp,
                    # i.e. there should be at most one 1 in the interleavedDataIDByte value
                    # at each timestamp.

                    # the typical mask approach will not work, so store the channel specs
                    # and use them to read the analog data on demand.
                    self.multiplexed_channel_xml[channel.attrib["id"]] = channel
                    continue

                # one device can have streams with different data types,
                # so create a stream_id that differentiates them.
                # users need to be aware of this when using the API
                stream_id = device_name + "_" + channel.attrib["dataType"]

                if "interleavedDataIDByte" in channel.attrib:
                    # TODO LATER: deal with "headstageSensor" which have interleaved
                    continue

                if channel.attrib["dataType"] == "analog":
                    if stream_id not in stream_ids:
                        stream_ids.append(stream_id)
                        stream_name = stream_id
                        signal_streams.append(
                            (
                                stream_name,
                                stream_id,
                                "",
                            )
                        )
                        self._mask_channels_ids[stream_id] = []
                        self._mask_channels_bytes[stream_id] = []
                        self._mask_channels_bits[stream_id] = []

                    name = channel.attrib["id"]
                    chan_id = channel.attrib["id"]
                    dtype = "int16"
                    # TODO LATER : handle gain correctly according the file version
                    units = ""
                    gain = 1.0
                    offset = 0.0
                    signal_channels.append(
                        (
                            name,
                            chan_id,
                            self._sampling_rate,
                            dtype,
                            units,
                            gain,
                            offset,
                            stream_id,
                            "",
                        )
                    )

                    self._mask_channels_ids[stream_id].append(channel.attrib["id"])

                    start_byte = int(channel.attrib["startByte"])
                    device_size = int(device.attrib["numBytes"])
                    if not 0 <= start_byte <= device_size - EPHYS_SAMPLE_SIZE_BYTES:
                        raise ValueError(
                            f"SpikeGadgets: {self.filename}: analog channel "
                            f"{chan_id} has startByte {start_byte}, but its "
                            f"{EPHYS_SAMPLE_SIZE_BYTES} bytes do not fit in the "
                            f"{device_size} bytes of device {device_name}"
                        )
                    num_bytes_offset = device_bytes[device_name] + start_byte
                    channel_bytes = range(
                        num_bytes_offset, num_bytes_offset + EPHYS_SAMPLE_SIZE_BYTES
                    )
                    for byte in channel_bytes:
                        if byte in analog_byte_owner:
                            raise ValueError(
                                f"SpikeGadgets: {self.filename}: analog channels "
                                f"{analog_byte_owner[byte]} and {chan_id} both "
                                f"use packet byte {byte}"
                            )
                        analog_byte_owner[byte] = chan_id
                    chan_mask_bytes = np.zeros(packet_size, dtype="bool")
                    chan_mask_bytes[channel_bytes] = True
                    self._mask_channels_bytes[stream_id].append(chan_mask_bytes)
                    chan_mask_bits = np.zeros(
                        packet_size * BITS_PER_BYTE, dtype="bool"
                    )  # TODO
                    self._mask_channels_bits[stream_id].append(chan_mask_bits)

                elif channel.attrib["dataType"] == "digital":  # handle DIO
                    if stream_id not in stream_ids:
                        stream_ids.append(stream_id)
                        stream_name = stream_id
                        signal_streams.append(
                            (
                                stream_name,
                                stream_id,
                                "",
                            )
                        )
                        self._mask_channels_ids[stream_id] = []
                        self._mask_channels_bytes[stream_id] = []
                        self._mask_channels_bits[stream_id] = []

                    # NOTE store data in signal_channels to make neo happy
                    name = channel.attrib["id"]
                    chan_id = channel.attrib["id"]
                    dtype = "int8"
                    units = ""
                    gain = 1.0
                    offset = 0.0

                    signal_channels.append(
                        (
                            name,
                            chan_id,
                            self._sampling_rate,
                            dtype,
                            units,
                            gain,
                            offset,
                            stream_id,
                            "",
                        )
                    )

                    self._mask_channels_ids[stream_id].append(channel.attrib["id"])

                    # to handle digital data, need to split the data by bits
                    num_bytes = device_bytes[device_name] + int(
                        channel.attrib["startByte"]
                    )
                    chan_byte_mask = np.zeros(packet_size, dtype="bool")
                    chan_byte_mask[num_bytes] = True
                    self._mask_channels_bytes[stream_id].append(chan_byte_mask)

                    # within the concatenated, masked bytes, mask the bit (flipped order)
                    chan_bit_mask = np.zeros(BITS_PER_BYTE * 1, dtype="bool")
                    chan_bit_mask[int(channel.attrib["bit"])] = True
                    chan_bit_mask = np.flip(chan_bit_mask)
                    self._mask_channels_bits[stream_id].append(chan_bit_mask)

                    # NOTE: _mask_channels_ids, _mask_channels_bytes, and
                    # _mask_channels_bits are parallel lists

        if num_ephy_channels > 0:
            stream_id = "trodes"
            stream_name = stream_id
            signal_streams.append(
                (
                    stream_name,
                    stream_id,
                    "",
                )
            )
            self._mask_channels_bytes[stream_id] = []

            # get list of all hardware channels recorded
            hw_channels_recorded = []
            for trode in sconf:
                for schan in trode:
                    hw_channels_recorded.append(schan.attrib["hwChan"])

            channel_ids = self._produce_ephys_channel_ids(
                num_chip_channels,
                num_ephy_channels,
                num_chan_per_chip,
                hw_channels_recorded,
            )

            chan_ind = 0
            for chan_ind in range(len(channel_ids)):
                chan_id = str(channel_ids[chan_ind])
                name = "chan" + chan_id

                # TODO LATER : handle gain correctly according the file version
                units = ""
                gain = 1.0
                offset = 0.0
                signal_channels.append(
                    (
                        name,
                        chan_id,
                        self._sampling_rate,
                        "int16",
                        units,
                        gain,
                        offset,
                        stream_id,
                        "",
                    )
                )

                chan_mask = np.zeros(packet_size, dtype="bool")
                num_bytes_offset = (
                    packet_size
                    - (EPHYS_SAMPLE_SIZE_BYTES * num_ephy_channels)
                    + (EPHYS_SAMPLE_SIZE_BYTES * chan_ind)
                )
                chan_mask[
                    num_bytes_offset : num_bytes_offset + EPHYS_SAMPLE_SIZE_BYTES
                ] = True
                self._mask_channels_bytes[stream_id].append(chan_mask)

        # make mask as array (used in _get_analogsignal_chunk(...))
        for stream_id, channels_bytes in self._mask_channels_bytes.items():
            self._mask_channels_bytes[stream_id] = np.array(channels_bytes)

        signal_streams = np.array(signal_streams, dtype=_signal_stream_dtype)
        signal_channels = np.array(signal_channels, dtype=_signal_channel_dtype)

        # remove some stream if no wanted
        if self.selected_streams is not None:
            if isinstance(self.selected_streams, str):
                self.selected_streams = [self.selected_streams]
            assert isinstance(self.selected_streams, list)

            keep = np.in1d(signal_streams["id"], self.selected_streams)
            signal_streams = signal_streams[keep]

            keep = np.in1d(signal_channels["stream_id"], self.selected_streams)
            signal_channels = signal_channels[keep]

        # No events channels
        event_channels = []
        event_channels = np.array(event_channels, dtype=_event_channel_dtype)

        # No spikes  channels
        spike_channels = []
        spike_channels = np.array(spike_channels, dtype=_spike_channel_dtype)

        # fille into header dict
        self.header = {}
        self.header["nb_block"] = 1
        self.header["nb_segment"] = [1]
        self.header["signal_streams"] = signal_streams
        self.header["signal_channels"] = signal_channels
        self.header["spike_channels"] = spike_channels
        self.header["event_channels"] = event_channels

        # initialize interpolate index as none so can check if it has been set in a trodes timestamps call
        self.interpolate_index = None

        # initialize systime parameters as empty dict so can check if they have been set in a fit_regressed_systime call
        self.regressed_systime_parameters = {}

        self._generate_minimal_annotations()
        # info from GlobalConfiguration in xml are copied to block and seg annotations
        bl_ann = self.raw_annotations["blocks"][0]
        seg_ann = self.raw_annotations["blocks"][0]["segments"][0]
        for ann in (bl_ann, seg_ann):
            ann.update(gconf.attrib)

    def _segment_t_start(self, block_index: int, seg_index: int) -> float:
        return 0.0

    def _segment_t_stop(self, block_index: int, seg_index: int) -> float:
        size = self._raw_memmap.shape[0]
        t_stop = size / self._sampling_rate
        return t_stop

    def _get_signal_size(
        self, block_index: int, seg_index: int, stream_index: int
    ) -> int:
        """
        Returns the size of the signal for a given stream.

        Parameters
        ----------
        block_index : int
            The block index.
        seg_index : int
            The segment index.
        stream_index : int
            The stream index.

        Returns
        -------
        int
            The size of the signal in the specified block and segment.

        Raises
        ------
        ValueError
            If interpolation index is not set but interpolation is enabled.
        """
        if self.interpolate_dropped_packets and self.interpolate_index is None:
            raise ValueError("interpolate_index must be set before calling this")
        size = self._raw_memmap.shape[0]
        return size

    def _get_signal_t_start(
        self, block_index: int, seg_index: int, stream_index: int
    ) -> float:
        return 0.0

    def _get_analogsignal_chunk(
        self,
        block_index: int,
        seg_index: int,
        i_start: int,
        i_stop: int,
        stream_index: int,
        channel_indexes: np.ndarray | list[int] | slice | None = None,
    ) -> np.ndarray:
        """Returns a chunk of the analog signal data from the .rec file.

        Parameters
        ----------
        block_index : int
            The block index.
        seg_index : int
            The segment index.
        i_start : int
            The start index for the chunk.
        i_stop : int
            The stop index for the chunk.
        stream_index : int
            The index of the signal stream to be retrieved.
        channel_indexes : np.ndarray of int, list of int, slice or None, optional
            Stream channel indexes, in the order the columns are returned. If
            `None`, retrieves all channels. neo's `get_analogsignal_chunk`
            turns channel ids and boolean masks into these indexes.

        Returns
        -------
        np.ndarray of int16, shape (n_samples, n_requested + n_multiplexed)
            The raw samples, with columns in the requested order. For the
            ECU_analog stream every multiplexed channel is appended after the
            requested ones; n_multiplexed is 0 for other streams.
        """
        stream_id = self.header["signal_streams"][stream_index]["id"]
        if stream_id.endswith("_digital"):
            # digital channels are single bits, not two-byte samples
            raise ValueError(
                f"SpikeGadgets: {self.filename}: {stream_id} is a digital stream; "
                "read it with get_digitalsignal"
            )

        if channel_indexes is None:
            channel_indexes = slice(None)
        elif not isinstance(channel_indexes, slice):
            # neo passes channel_ids on as an index array; an empty selection
            # arrives as an empty float array, which cannot index
            channel_indexes = np.asarray(channel_indexes, dtype=int)
        # the first of each requested channel's two bytes within a packet
        byte_starts = np.argmax(
            self._mask_channels_bytes[stream_id][channel_indexes], axis=1
        )
        byte_columns = (
            byte_starts[:, np.newaxis] + np.arange(EPHYS_SAMPLE_SIZE_BYTES)
        ).reshape(-1)
        # one copy: gather each requested channel's little-endian bytes, in the
        # requested channel order
        raw_unit16 = np.take(
            self._raw_memmap[i_start:i_stop], byte_columns, axis=1
        ).view("<i2")

        if stream_id == "ECU_analog":
            # automatically include the interleaved analog signals:
            analog_multiplexed_data = self.get_analogsignal_multiplexed(
                i_start=i_start, i_stop=i_stop
            )
            raw_unit16 = np.concatenate((raw_unit16, analog_multiplexed_data), axis=1)

        return raw_unit16

    def get_analogsignal_timestamps(self, i_start: int, i_stop: int) -> np.ndarray:
        """Get timestamps for analog signal data.

        Parameters
        ----------
        i_start : int
            Start index for the data chunk.
        i_stop : int
            Stop index for the data chunk.

        Returns
        -------
        np.ndarray, shape (n_samples,)
            Array of timestamps for the analog signal data.
        """
        if self._packet_clock is None and not self.interpolate_dropped_packets:
            # without a read of the whole file
            return _copy_column(
                self._timestamp_column(i_start, i_stop), self.n_read_threads
            )
        return self.trodes_timestamps(slice(i_start, i_stop))

    @property
    def packet_clock(self) -> PacketClock:
        """The clock of the packets, read from the file on the first use."""
        return self._packet_clock or self.load_packet_clock()

    @property
    def counter(self) -> CounterRuns:
        """The Trodes timestamp of every packet.

        The first use reads the whole file, unless `load_packet_clock` was called,
        and with `interpolate_dropped_packets` fills in the single dropped packets,
        here and in the data.
        """
        self._prepare_counter()
        return self._counter

    def _prepare_counter(self) -> None:
        if self._packet_clock is None:
            self.load_packet_clock()
        if self.interpolate_dropped_packets and self.interpolate_index is None:
            self.interpolate_index = self._counter.dropped_after
            self._counter = self._counter.filled()
            self._interpolate_raw_memmap()

    def trodes_timestamps(self, rows: slice | np.ndarray) -> np.ndarray:
        """The Trodes timestamps (uint32) of a slice or an array of packets."""
        return self.counter[rows].astype(np.uint32)

    def _timestamp_column(self, i_start: int, i_stop: int | None) -> np.ndarray:
        """View of the packets' Trodes timestamps, shape (n_samples,)."""
        raw_uint8 = self._raw_memmap[
            i_start:i_stop,
            self._timestamp_byte : self._timestamp_byte + TIMESTAMP_SIZE_BYTES,
        ]
        return raw_uint8.view("uint8").reshape(-1, 4).view("uint32").reshape(-1)

    def _sys_clock_column(self, i_start: int, i_stop: int | None) -> np.ndarray:
        """View of the packets' system clock, shape (n_samples,)."""
        raw_uint8 = self._raw_memmap[
            i_start:i_stop,
            self.sysClock_byte : self.sysClock_byte + SYSCLOCK_SIZE_BYTES,
        ]
        return raw_uint8.view(dtype=np.int64).reshape(-1)

    def load_packet_clock(
        self, clock: PacketClock | None = None, keep_headers: bool = False
    ) -> PacketClock:
        """Takes the timestamps from memory from now on, and the clock fit.

        Call it on a reader of a whole file, before its first read.

        Parameters
        ----------
        clock : PacketClock, optional
            The clock that another reader of the same file loaded. By default it
            is read from the file.
        keep_headers : bool, optional
            Whether to keep the bytes before the ephys samples of each packet too,
            when the clock is read from the file, by default False.

        Returns
        -------
        PacketClock
            The clock, to give to other readers of the file.
        """
        n_packets = self._raw_memmap.shape[0]
        if clock is None:
            clock = self._read_packet_clock(keep_headers)
        elif len(clock.counter) != n_packets:
            raise ValueError(
                f"{self.filename} has {n_packets} packets, but the clock given for "
                f"it has {len(clock.counter)}"
            )
        self._packet_clock = clock
        self._counter = clock.counter
        return clock

    def _read_packet_clock(self, keep_headers: bool) -> PacketClock:
        """Reads the clock, and the packet headers if asked, in one pass of the file."""
        n_packets = self._raw_memmap.shape[0]
        # the timestamp is the last thing before the ephys samples
        header_size = self._timestamp_byte + TIMESTAMP_SIZE_BYTES
        # smaller blocks than are read at a time, as later reads are of few packets
        header_packets = COLUMN_BLOCK_PACKETS // 4
        header_blocks = [None] * -(-n_packets // header_packets)
        clock_blocks = [None] * -(-n_packets // COLUMN_BLOCK_PACKETS)

        def read_block(block: slice) -> None:
            # a copy, so that the packets are read from the file once
            packets = np.array(self._raw_memmap[block, :header_size])
            clock_blocks[block.start // COLUMN_BLOCK_PACKETS] = ClockBlock(
                _packet_values(packets, self._timestamp_byte, np.uint32),
                (
                    _packet_values(packets, self.sysClock_byte, np.int64)
                    if self.sysClock_byte
                    else None
                ),
                ns_per_count=NANOSECONDS_PER_SECOND / self._sampling_rate,
            )
            if keep_headers:
                for start in range(0, len(packets), header_packets):
                    header_blocks[(block.start + start) // header_packets] = (
                        PacketHeaders.compress(packets[start : start + header_packets])
                    )

        with releasing_gil():
            _for_each_block(read_block, n_packets, self.n_read_threads)
        headers = None
        if keep_headers:
            headers = PacketHeaders(
                header_blocks, header_packets, (n_packets, header_size)
            )
        return PacketClock(*join_clock_blocks(clock_blocks), headers)

    def read_from_headers(self) -> None:
        """Reads all but ephys samples from memory, if the clock has the headers."""
        if self._packet_clock is not None and self._packet_clock.headers is not None:
            self._raw_memmap = self._packet_clock.headers

    def get_sys_clock(self, i_start: int, i_stop: int) -> np.ndarray:
        """Get system clock data from the raw memory map.

        Parameters
        ----------
        i_start : int
            Start index for the data chunk.
        i_stop : int
            Stop index for the data chunk.

        Returns
        -------
        np.ndarray, shape (n_samples,)
            Array of system clock values.
        """
        if not self.sysClock_byte:
            raise ValueError("sysClock not available")
        if i_stop is None:
            i_stop = self._raw_memmap.shape[0]
        return _copy_column(
            self._sys_clock_column(i_start, i_stop), self.n_read_threads
        )

    def get_analogsignal_multiplexed(
        self,
        channel_names: list[str] | None = None,
        i_start: int | None = None,
        i_stop: int | None = None,
    ) -> np.ndarray:
        """Retrieves multiplexed analog signal data.

        A multiplexed channel is only sent in some packets. In every other packet it
        keeps the last value sent. Before a channel's first value arrives it reads
        as the bytes the first packet holds at the channel's position. (A
        `SpikeGadgetsRawIOPartial` with a previous state starts from that state
        instead.)

        Parameters
        ----------
        channel_names : list of str, optional
            A list of channel names to retrieve. If `None`, fetches all channels.
        i_start : int, optional
            First packet to return, by default the first packet of the file.
        i_stop : int, optional
            Packet to stop before, by default (`None`) the end of the file.

        Returns
        -------
        np.ndarray, shape (n_samples, n_channels)
            The multiplexed analog signal data, int16, one column per name in
            `channel_names`.

        Raises
        ------
        ValueError
            If any specified `channel_names` are not found in the file.
        """
        channel_names = self._check_multiplexed_channel_names(channel_names)
        return self._hold_multiplexed_values(
            i_start,
            i_stop,
            channel_names,
            self._multiplexed_start_values(channel_names),
        )

    def get_analogsignal_multiplexed_partial(
        self,
        i_start: int,
        i_stop: int,
        channel_names: list = None,
        padding: int = 30000,
    ) -> np.ndarray:
        """Returns part of the multiplexed data, ignoring packets before the padding.

        Unlike `get_analogsignal_multiplexed`, the values are decoded from `padding`
        packets before `i_start`, without the packets before that. A channel that is
        not sent within the padding reads as the bytes at its position in the first
        padding packet until its next value. The whole file is still scanned once.

        Parameters
        ----------
        i_start : int
            index start
        i_stop : int
            index stop
        channel_names : list[str], optional
            channels to get, by default None will get all multiplex channels
        padding : int, optional
            How many packets before `i_start` to decode from (fewer if `i_start` is
            closer to the start of the file), by default 30000. Values sent before
            them are ignored.

        Returns
        -------
        np.ndarray, shape (n_samples, n_channels)
            The multiplexed analog signal data, int16, one column per name in
            `channel_names`.

        Raises
        ------
        ValueError
            If any specified `channel_names` are not found in the file, or
            `padding` is negative.
        """
        if padding < 0:
            raise ValueError(f"padding must not be negative, got {padding}")
        channel_names = self._check_multiplexed_channel_names(channel_names)
        decode_start = max(i_start - padding, 0)
        return self._hold_multiplexed_values(
            i_start,
            i_stop,
            channel_names,
            self._multiplexed_packet_values(decode_start, channel_names),
            decode_start=decode_start,
        )

    def _check_multiplexed_channel_names(
        self, channel_names: list[str] | None
    ) -> list[str]:
        """Returns the requested multiplexed channel names, by default all of them."""
        if channel_names is None:
            return list(self.multiplexed_channel_xml.keys())
        for ch_name in channel_names:
            if ch_name not in self.multiplexed_channel_xml:
                raise ValueError(f"Channel name '{ch_name}' not found in file.")
        return list(channel_names)

    def _multiplexed_byte_offsets(self, channel_name: str) -> tuple[int, int, int]:
        """Returns where a multiplexed channel sits in a packet.

        Returns
        -------
        tuple of int
            The first of the two bytes of its value, the byte holding its ID bit, and
            the position of that bit. The bit is set in the packets that carry a new
            value for the channel.
        """
        ch_xml = self.multiplexed_channel_xml[channel_name]
        start_byte = self._multiplexed_byte_start + int(ch_xml.attrib["startByte"])
        id_byte = self._multiplexed_byte_start + int(
            ch_xml.attrib["interleavedDataIDByte"]
        )
        id_bit = int(ch_xml.attrib["interleavedDataIDBit"])
        packet_size = self._raw_memmap.shape[1]
        if not (
            0 <= start_byte <= packet_size - EPHYS_SAMPLE_SIZE_BYTES
            and 0 <= id_byte < packet_size
            and 0 <= id_bit < BITS_PER_BYTE
        ):
            raise ValueError(
                f"{self.filename}: multiplexed channel '{channel_name}' has value "
                f"bytes {start_byte}-{start_byte + EPHYS_SAMPLE_SIZE_BYTES - 1}, ID "
                f"byte {id_byte} and ID bit {id_bit}, which do not fit in a "
                f"{packet_size}-byte packet"
            )
        return start_byte, id_byte, id_bit

    def _multiplexed_packet_values(
        self, packet: int, channel_names: list[str]
    ) -> np.ndarray:
        """Returns the int16 at each channel's position in one packet, shape (n_channels,)."""
        packet_bytes = self._raw_memmap[packet]
        value_bytes = np.array(
            [
                packet_bytes[start_byte : start_byte + EPHYS_SAMPLE_SIZE_BYTES]
                for start_byte, _, _ in map(
                    self._multiplexed_byte_offsets, channel_names
                )
            ],
            dtype=np.uint8,
        )
        return value_bytes.view("int16").reshape(-1)

    def _multiplexed_start_values(self, channel_names: list[str]) -> np.ndarray:
        """Returns the value each channel holds from the first packet, shape (n_channels,)."""
        return self._multiplexed_packet_values(0, channel_names)

    def _multiplexed_updates(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Returns the packets that carry a new value for each multiplexed channel.

        Read from the file a block of packets at a time, and kept on the reader.
        It is much smaller than the decoded signal when channels are sent sparsely
        (every 300th packet in lab files). Not a `functools.cached_property`,
        which before Python 3.12 makes readers in different threads scan one at
        a time.

        Returns
        -------
        dict of str to (np.ndarray, np.ndarray)
            For every multiplexed channel, the packet indices with the channel's ID
            bit set, shape (n_updates,), and the int16 values those packets carry,
            shape (n_updates,).
        """
        if self._multiplexed_update_cache is not None:
            return self._multiplexed_update_cache
        channel_names = list(self.multiplexed_channel_xml.keys())
        offsets = [self._multiplexed_byte_offsets(name) for name in channel_names]
        # channels often share an ID bit (an accelerometer's three axes do)
        id_bits = {(id_byte, id_bit) for _, id_byte, id_bit in offsets}
        first_id_byte = min((id_byte for id_byte, _ in id_bits), default=0)
        stop_id_byte = max((id_byte + 1 for id_byte, _ in id_bits), default=0)
        update_packets = [[] for _ in channel_names]
        update_values = [[] for _ in channel_names]
        n_packets = self._raw_memmap.shape[0]
        for block_start in range(0, n_packets, MULTIPLEXED_BLOCK_PACKETS):
            block = self._raw_memmap[
                block_start : min(block_start + MULTIPLEXED_BLOCK_PACKETS, n_packets)
            ]
            # one pass over the block for the ID bytes; the values are then read
            # only from the packets that carry one
            id_byte_values = np.ascontiguousarray(block[:, first_id_byte:stop_id_byte])
            updated_by_bit = {
                (id_byte, id_bit): np.flatnonzero(
                    (id_byte_values[:, id_byte - first_id_byte] >> id_bit) & 1
                )
                for id_byte, id_bit in id_bits
            }
            for j, (start_byte, id_byte, id_bit) in enumerate(offsets):
                updated = updated_by_bit[id_byte, id_bit]
                value_bytes = block[
                    updated, start_byte : start_byte + EPHYS_SAMPLE_SIZE_BYTES
                ]
                update_packets[j].append(updated + block_start)
                update_values[j].append(value_bytes.view("int16").reshape(-1))
        self._multiplexed_update_cache = {
            name: (np.concatenate(update_packets[j]), np.concatenate(update_values[j]))
            for j, name in enumerate(channel_names)
        }
        return self._multiplexed_update_cache

    def _hold_multiplexed_values(
        self,
        i_start: int | None,
        i_stop: int | None,
        channel_names: list[str],
        start_values: np.ndarray,
        decode_start: int = 0,
    ) -> np.ndarray:
        """Returns each channel's value in every packet of a range.

        Parameters
        ----------
        i_start : int, optional
            First packet to return, by default the first packet of the file.
        i_stop : int, optional
            Packet to stop before, by default the end of the file.
        channel_names : list of str
            The multiplexed channels to return.
        start_values : np.ndarray, shape (n_channels,)
            The value each channel holds at packet `decode_start`, until the next
            packet that carries a new value for it.
        decode_start : int, optional
            The packet the decoding starts from, by default 0. Values sent in or
            before this packet are not used. It must not be after `i_start`.

        Returns
        -------
        np.ndarray, shape (n_samples, n_channels)
            The multiplexed analog signal data, int16.
        """
        i_start, i_stop, _ = slice(i_start, i_stop).indices(self._raw_memmap.shape[0])
        held = np.empty((max(i_stop - i_start, 0), len(channel_names)), dtype=np.int16)
        if held.shape[0] == 0:
            return held
        for j, name in enumerate(channel_names):
            packets, values = self._multiplexed_updates()[name]
            first_update = np.searchsorted(packets, decode_start, side="right")
            # the updates after i_start and before i_stop each begin a run of
            # packets holding one value; the run before them holds the value at i_start
            run_first = np.searchsorted(packets, i_start, side="right")
            run_stop = np.searchsorted(packets, i_stop, side="left")
            value_at_start = (
                values[run_first - 1] if run_first > first_update else start_values[j]
            )
            run_edges = np.concatenate(
                ([i_start], packets[run_first:run_stop], [i_stop])
            )
            held[:, j] = np.repeat(
                np.concatenate(([value_at_start], values[run_first:run_stop])),
                np.diff(run_edges),
            )
        return held

    def get_digitalsignal(
        self, stream_id: str, channel_id: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Retrieves the digital signal changes for one channel of a stream.

        The same as `get_digitalsignals` with one channel.

        Parameters
        ----------
        stream_id : str
            The ID of the stream to retrieve the signal from.
        channel_id : str
            The ID of the channel within the stream.

        Returns
        -------
        tuple of np.ndarray
            - An array of timestamps when the signal changed, shape (n_changes + 1,).
              The first is the time of the first packet.
            - An array of the state after each change (0 or 1), shape
              (n_changes + 1,). The first is the state in the first packet.
            A `SpikeGadgetsRawIOPartial` leaves out the first entry of both.
        """
        return self.get_digitalsignals(stream_id, [channel_id])[0]

    def get_digitalsignals(
        self,
        stream_id: str,
        channel_ids: list[str],
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """
        Retrieves the digital signal changes for several channels of a stream.

        The file is read once for all the channels, a block of packets at a time.

        Parameters
        ----------
        stream_id : str
            The ID of the stream to retrieve the signals from.
        channel_ids : list of str
            The IDs of the channels within the stream.

        Returns
        -------
        list of tuple of np.ndarray
            For each channel, in the order of `channel_ids`:
            - An array of timestamps when the signal changed, shape (n_changes + 1,).
              The first is the time of the first packet.
            - An array of the state after each change (0 or 1), shape
              (n_changes + 1,). The first is the state in the first packet.
        """
        if not channel_ids:
            return []
        n_packets = self._raw_memmap.shape[0]
        stream_channel_ids = self._mask_channels_ids[stream_id]
        byte_columns = []
        bits = []
        for channel_id in channel_ids:
            assert (
                channel_id in stream_channel_ids
            ), f"channel_id {channel_id} not found in stream {stream_id}"
            channel_index = stream_channel_ids.index(channel_id)
            byte_mask = self._mask_channels_bytes[stream_id][channel_index]
            bit_mask = self._mask_channels_bits[stream_id][channel_index]
            if byte_mask.sum() != 1 or bit_mask.sum() != 1:
                raise ValueError(
                    f"Channel {channel_id} of stream {stream_id} in {self.filename} "
                    "is not one bit of one byte, so it is not a digital channel."
                )
            byte_columns.append(int(np.argmax(byte_mask)))
            # the bit mask is stored most significant bit first
            bits.append(BITS_PER_BYTE - 1 - int(np.argmax(bit_mask)))

        # one column per byte that holds a requested channel, and each channel's
        # column among them
        read_columns, channel_columns = np.unique(byte_columns, return_inverse=True)
        # read the span of bytes from the first column to the last, which may
        # include bytes with no requested channel, then keep the requested columns.
        # A list of columns would fail on an InsertedMemmap (a reader that fills in
        # dropped packets; add_dios reads without one): for rows that hold an
        # inserted packet it indexes with an array of rows, which numpy pairs
        # element by element with a list of columns.
        column_span = slice(read_columns[0], read_columns[-1] + 1)
        span_columns = read_columns - read_columns[0]
        previous_bytes = None
        change_packets = [[] for _ in channel_ids]
        change_states = [[] for _ in channel_ids]
        for block_start in range(0, n_packets, DIGITAL_BLOCK_PACKETS):
            block_bytes = self._raw_memmap[
                block_start : min(block_start + DIGITAL_BLOCK_PACKETS, n_packets),
                column_span,
            ][:, span_columns]
            if previous_bytes is None:
                # every bit differs from its complement, so the first packet
                # gives each channel its first entry
                previous_bytes = ~block_bytes[0]
            # bits that differ from the packet before
            changed_bits = block_bytes ^ np.concatenate(
                (previous_bytes[np.newaxis], block_bytes[:-1])
            )
            previous_bytes = block_bytes[-1]
            # the packets where each byte read changes, found once per byte
            changed_rows = [
                np.flatnonzero(changed_bits[:, column_index])
                for column_index in range(len(read_columns))
            ]
            for j, (column_index, bit) in enumerate(zip(channel_columns, bits)):
                changed = changed_rows[column_index]
                rows = changed[((changed_bits[changed, column_index] >> bit) & 1) == 1]
                change_packets[j].append(rows + block_start)
                change_states[j].append((block_bytes[rows, column_index] >> bit) & 1)

        return [
            (
                self.packet_times(np.concatenate(packets)),
                np.concatenate(states).astype(np.uint8),
            )
            for packets, states in zip(change_packets, change_states)
        ]

    def packet_times(self, rows: slice | np.ndarray) -> np.ndarray:
        """The time of some packets in seconds, float64.

        From the fit to the system clock, or for a file without one, from the
        file's creation time and the sampling rate.

        Parameters
        ----------
        rows : slice or np.ndarray of int
            The packets, consecutive for a slice.
        """
        if self.sysClock_byte:
            return self.fitted_times(rows)
        return self.times_from_creation(rows)

    def fitted_times(self, rows: slice | np.ndarray) -> np.ndarray:
        """The time of some packets from the fit to the system clock, in seconds."""
        self.fit_regressed_systime()
        times = self.counter[rows].astype(np.float64)
        times *= self.regressed_systime_parameters["slope"]
        times += self.regressed_systime_parameters["intercept"]
        times /= NANOSECONDS_PER_SECOND
        return times

    def times_from_creation(self, rows: slice | np.ndarray) -> np.ndarray:
        """The time of some packets, counted from the file's creation, in seconds."""
        n_samples = self.counter[rows] - self.packet_clock.first_count
        return (
            n_samples * (1.0 / self._sampling_rate)
            + int(self.system_time_at_creation) / MILLISECONDS_PER_SECOND
        )

    def get_regressed_systime(
        self, i_start: int, i_stop: int | None = None
    ) -> np.ndarray:
        """
        Retrieves the regressed system time based on the Trodes timestamp and the system clock.

        The system clock of the whole file is fitted to its Trodes timestamps by
        linear regression, once. The times are the fit at the Trodes timestamps.

        Parameters
        ----------
        i_start : int
            The start index for the time range.
        i_stop : int, optional
            The stop index for the time range. If `None`, uses the full available range.

        Returns
        -------
        np.ndarray
            A NumPy array containing the adjusted system timestamps.
        """
        return self.fitted_times(slice(i_start, i_stop))

    def fit_regressed_systime(self) -> None:
        """Fits the system clock of the whole file, if that was not done yet.

        Reads the clock of the whole file if it is not in memory.
        """
        if not self.regressed_systime_parameters:
            clock = self.packet_clock
            try:
                self.regressed_systime_parameters = clock.fit(
                    fill_dropped=self.interpolate_dropped_packets
                )
            except ValueError as error:
                raise ValueError(f"{self.filename}: {error}") from error

    def get_systime_from_trodes_timestamps(
        self, i_start: int, i_stop: int | None = None
    ) -> np.ndarray:
        """
        Retrieves system time based on Trodes timestamps.

        This method computes the system time by using the Trodes timestamps
        and the system time at creation.

        Parameters
        ----------
        i_start : int
            The start index for the time range.
        i_stop : int, optional
            The stop index for the time range. If `None`, uses the full available range.

        Returns
        -------
        np.ndarray
            A NumPy array containing the computed system time values.
        """
        return self.times_from_creation(slice(i_start, i_stop))

    def _interpolate_raw_memmap(
        self,
    ):
        # """Interpolates single dropped packets in the analog data."""
        print("Interpolate memmap: ", self.filename)
        self._raw_memmap = InsertedMemmap(self._raw_memmap, self.interpolate_index)
        # the multiplexed updates were found at the packet positions before the fill
        self._multiplexed_update_cache = None

    def get_stream_index_from_id(self, stream_id: int) -> int:
        return np.where(self.header["signal_streams"]["id"] == stream_id)[0][0]

    def get_stream_id_from_index(self, stream_index: int) -> int:
        return self.header["signal_streams"]["id"][stream_index]


class InsertedMemmap:
    """
    class to return slices into an interpolated memmap
    Avoids loading data into memory during np.insert
    """

    def __init__(
        self, _raw_memmap: np.ndarray, inserted_index: np.ndarray | None = None
    ) -> None:
        """
        Initializes an InsertedMemmap object to handle slices into an interpolated memmap.

        Parameters
        ----------
        _raw_memmap : np.ndarray
            The raw memory-mapped data to be accessed.
        inserted_index : np.ndarray, optional
            The indices where interpolation has occurred. Defaults to an empty array if not provided.
        """
        if inserted_index is None:
            inserted_index = np.array([])
        self._raw_memmap = _raw_memmap
        self.inserted_locations = inserted_index + np.arange(len(inserted_index))
        self.shape = (
            self._raw_memmap.shape[0] + len(inserted_index),
            self._raw_memmap.shape[1],
        )

    def __getitem__(self, index: int | slice | tuple) -> np.ndarray:
        """
        Retrieves data from the memory-mapped array based on the given index or slice.

        Parameters
        ----------
        index : int, slice or tuple
            The index or slice for time and/or channel selection.

        Returns
        -------
        np.ndarray
            A NumPy array containing the selected data.
        """
        # request a slice in both time and channel
        if isinstance(index, tuple):
            index_chan = index[1]
            return self._raw_memmap[self.access_coordinates(index[0]), index_chan]
        # request a slice in time
        return self._raw_memmap[self.access_coordinates(index)]

    def access_coordinates(self, index: int | slice) -> np.ndarray:
        """
        Returns the coordinates of the memory-mapped data based on the provided index or slice.

        Parameters
        ----------
        index : int or slice
            The index or slice to select coordinates.

        Returns
        -------
        np.ndarray
            A NumPy array of coordinates for the selected index or slice.
        """
        if isinstance(index, slice):
            start, stop, step = index.indices(self.shape[0])
            # inserted packets before the slice, and before its end. ``stop`` is
            # exclusive: one inserted exactly there is not part of the slice.
            n_before, n_until = np.searchsorted(self.inserted_locations, (start, stop))
            if step == 1 and n_before == n_until:
                return slice(start - n_before, max(start, stop) - n_before)
            rows = np.arange(start, stop, step)
        else:
            rows = np.asarray(index)
            if not np.issubdtype(rows.dtype, np.integer):
                raise IndexError("Index packets with a slice or with integers")
            rows = np.where(rows < 0, rows + self.shape[0], rows)
        return rows - np.searchsorted(self.inserted_locations, rows)


class SpikeGadgetsRawIOPartial(SpikeGadgetsRawIO):
    extensions = ["rec"]
    rawmode = "one-file"

    def __init__(
        self,
        full_io: SpikeGadgetsRawIO,
        start_index: int,
        stop_index: int,
        previous_multiplex_state: np.ndarray | None = None,
    ):
        """Initialize a partial SpikeGadgetsRawIO object.

        Parameters
        ----------
        full_io : SpikeGadgetsRawIO
            The SpikeGadgetsRawIO for the complete rec file
        start_index : int
            Where this partial file starts in the complete file
        stop_index : int
            Where this partial file stops in the complete file
        previous_multiplex_state : np.ndarray, optional
            The last multiplex state in the previous partial file, shape
            (n_multiplexed_channels,), in `multiplexed_channel_xml` order. It also
            replaces a value sent in this part's first packet.
            If None, will default to behavior of SpikeGadgetsRawIO.
            Use None if first partial iterator for the rec file or if not accessing multiplex data.
            By default None
        """
        # initialization from the base class
        BaseRawIO.__init__(self)
        self.filename = full_io.filename
        self.selected_streams = full_io.selected_streams
        self.interpolate_dropped_packets = full_io.interpolate_dropped_packets

        # define some key information
        self.interpolate_index = None
        self.previous_multiplex_state = previous_multiplex_state
        self._multiplexed_update_cache = None

        # copy conserved information from parsed_header from full_io
        self.header = full_io.header
        self.system_time_at_creation = full_io.system_time_at_creation
        self.timestamp_at_creation = full_io.timestamp_at_creation
        self._sampling_rate = full_io._sampling_rate
        self.sysClock_byte = full_io.sysClock_byte
        self.n_read_threads = full_io.n_read_threads
        self._timestamp_byte = full_io._timestamp_byte
        self._mask_channels_ids = full_io._mask_channels_ids
        self._mask_channels_bytes = full_io._mask_channels_bytes
        self._mask_channels_bits = full_io._mask_channels_bits
        self.multiplexed_channel_xml = full_io.multiplexed_channel_xml
        self._multiplexed_byte_start = full_io._multiplexed_byte_start
        self.selected_streams = full_io.selected_streams
        self.garbage_tail = full_io.garbage_tail
        self._generate_minimal_annotations()

        # crop key information to range of interest
        header_size = None
        with open(self.filename, mode="rb") as f:
            while True:
                line = f.readline()
                if b"</Configuration>" in line:
                    header_size = f.tell()
                    break

            if header_size is None:
                raise ValueError(
                    "SpikeGadgets: the xml header does not contain '</Configuration>'"
                )
        # Inherit the original memmap object from the full_io object to conserve virtual memory
        if isinstance(full_io._raw_memmap, InsertedMemmap):
            self._raw_memmap = full_io._raw_memmap._raw_memmap
        else:
            self._raw_memmap = full_io._raw_memmap
        if isinstance(self._raw_memmap, PacketHeaders):
            self._raw_memmap = self._raw_memmap.part(start_index, stop_index)
        else:
            self._raw_memmap = self._raw_memmap[start_index:stop_index]
        # from the whole file, so that the counter goes on from the parts before
        self.load_packet_clock(full_io.packet_clock.part(start_index, stop_index))
        if full_io.sysClock_byte:
            full_io.fit_regressed_systime()
        self.regressed_systime_parameters = full_io.regressed_systime_parameters
        # fill in the dropped packets now, as that changes the length
        if self.interpolate_dropped_packets:
            self._prepare_counter()

    def _multiplexed_start_values(self, channel_names: list[str]) -> np.ndarray:
        """
        Override of the superclass to use the last state of the previous file segment
        to define the first state of the current file segment, also for a channel
        sent in this segment's first packet.
        """
        if self.previous_multiplex_state is None:
            # assume first segment. Default to superclass behavior
            return super()._multiplexed_start_values(channel_names)
        all_channel_names = list(self.multiplexed_channel_xml.keys())
        return np.asarray(self.previous_multiplex_state)[
            [all_channel_names.index(name) for name in channel_names]
        ]

    def get_digitalsignals(
        self,
        stream_id: str,
        channel_ids: list[str],
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """
        Retrieves the digital signal changes for several channels of a stream.

        Unlike the superclass, the first entry of each channel, the state in this
        part's first packet, is left out, also for a part that starts at packet 0.
        A change at the part's first packet is not reported: that packet is not
        compared with the packet before it.

        Parameters
        ----------
        stream_id : str
            The ID of the stream to retrieve the signals from.
        channel_ids : list of str
            The IDs of the channels within the stream.

        Returns
        -------
        list of tuple of np.ndarray
            For each channel, in the order of `channel_ids`:
            - An array of timestamps when the signal changed, shape (n_changes,).
            - An array of the state after each change (0 or 1), shape (n_changes,).
        """
        # clip the setting of the first state
        return [
            (dio_change_times[1:], change_dir_trim[1:])
            for dio_change_times, change_dir_trim in super().get_digitalsignals(
                stream_id, channel_ids
            )
        ]
