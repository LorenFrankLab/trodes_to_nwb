"""Handles the conversion of raw electrophysiology (ephys) data from Trodes .rec files
into an NWB ElectricalSeries object. Includes a DataChunkIterator for efficient reading.
"""

import logging
from collections.abc import Callable
from warnings import warn

import numpy as np
from hdmf.backends.hdf5 import H5DataIO
from hdmf.data_utils import GenericDataChunkIterator
from pynwb import NWBFile
from pynwb.ecephys import ElectricalSeries

from trodes_to_nwb import convert_rec_header

from .spike_gadgets_raw_io import (
    SYNC_BYTE,
    TRODES_TIMESTAMP_PERIOD,
    InsertedMemmap,
    SpikeGadgetsRawIO,
    SpikeGadgetsRawIOPartial,
)

MICROVOLTS_PER_VOLT = 1e6
VOLTS_PER_MICROVOLT = 1e-6
MILLISECONDS_PER_SECOND = 1e3
NANOSECONDS_PER_SECOND = 1e9
NANOSECONDS_PER_MILLISECOND = 10**6

DEFAULT_SAMPLING_RATE = 30000  # 30 kHz
SECONDS_PER_MINUTE = 60
MAX_ITERATOR_MINUTES = 30

# maximum size of the iterator in samples
# Just a guess, but should be large enough to not cause issues
MAXIMUM_ITERATOR_SIZE = int(
    DEFAULT_SAMPLING_RATE * SECONDS_PER_MINUTE * MAX_ITERATOR_MINUTES
)  # 30 min of data at 30 kHz
DEFAULT_CHUNK_TIME_DIM = 16384
DEFAULT_CHUNK_MAX_CHANNEL_DIM = 32

# samples compared per pass when checking that timestamps increase; bounds the
# temporary boolean arrays to this many bytes each
TIMESTAMP_CHECK_CHUNK_SIZE = 2**24
# a backward step in this last fraction of a file's samples is read as
# garbage packets at the end of the file
GARBAGE_TAIL_FRACTION = 0.01
N_CORRUPT_BLOCKS_SHOWN = 5  # corrupt blocks listed in an error message
# packets on either side of a corrupt block whose sync bytes are read; a
# block's edge packets can keep an intact Trodes timestamp
N_EDGE_SYNC_PACKETS = 2
# a counter step of at least this many ticks modulo 2**32 is backward
UINT32_HALF_PERIOD = TRODES_TIMESTAMP_PERIOD // 2
# A backward step of the Trodes counter followed by this many well-formed packets
# (33 ms at 30 kHz) is a counter restart, not garbage (issue #235).
MIN_VALID_RUN_PACKETS = 1000
NANOSECONDS_PER_DAY = 86_400 * 10**9
# SysClock of a well-formed packet lies within [creation - 1 day, creation + 30
# days]. Lab files start 0.1 s to 1.7 h after systemTimeAtCreation and end at most
# 65 h after it; garbage SysClock values are 0, negative or decades off.
SYSCLOCK_MAX_NS_BEFORE_CREATION = NANOSECONDS_PER_DAY
SYSCLOCK_MAX_NS_AFTER_CREATION = 30 * NANOSECONDS_PER_DAY


def _count_timestamp_steps(timestamps: np.ndarray) -> tuple[int, int | None, int]:
    """Count backward and repeated steps between consecutive timestamps.

    Compares ``TIMESTAMP_CHECK_CHUNK_SIZE`` neighbors per pass so that memory
    use does not grow with the length of ``timestamps``.

    Parameters
    ----------
    timestamps : np.ndarray, shape (n_time,)
        Timestamps in seconds.

    Returns
    -------
    n_backward : int
        Number of samples whose next timestamp is smaller.
    first_backward : int or None
        Index of the first such sample, or None if there is none.
    n_repeated : int
        Number of samples whose next timestamp is equal.
    """
    n_backward = 0
    first_backward = None
    n_repeated = 0
    n_pairs = len(timestamps) - 1
    for start in range(0, n_pairs, TIMESTAMP_CHECK_CHUNK_SIZE):
        stop = min(start + TIMESTAMP_CHECK_CHUNK_SIZE, n_pairs)
        current = timestamps[start:stop]
        following = timestamps[start + 1 : stop + 1]
        backward = following < current
        n_chunk_backward = int(np.count_nonzero(backward))
        if n_chunk_backward and first_backward is None:
            first_backward = start + int(np.argmax(backward))
        n_backward += n_chunk_backward
        del backward
        n_repeated += int(np.count_nonzero(following == current))
    return n_backward, first_backward, n_repeated


def _counter_step(before, after):
    """Ticks from one Trodes timestamp to the next, modulo 2**32.

    Parameters
    ----------
    before, after : int or np.ndarray of int64
        Trodes timestamps; signed, so that their difference does not wrap
        before the modulo.

    Returns
    -------
    int or np.ndarray of int64
        The step, in [0, 2**32); a wrap from 2**32 - 1 to 0 is one tick.
    """
    return (after - before) % TRODES_TIMESTAMP_PERIOD


def _is_backward(step):
    """Whether a step of the Trodes counter, from `_counter_step`, is backward.

    A step is forward if it is less than half the uint32 period (serial-number
    arithmetic), so a wrap (2**32 - 1 -> 0) is a forward step of one tick.

    Parameters
    ----------
    step : int or np.ndarray of int64
        Step modulo 2**32.

    Returns
    -------
    bool or np.ndarray of bool
        True where the step is at least 2**31 ticks.
    """
    return step >= UINT32_HALF_PERIOD


def _first_packet_clocks(neo_io: SpikeGadgetsRawIO) -> tuple[int, int | str]:
    """Return the clocks at a .rec file's first packet.

    Parameters
    ----------
    neo_io : SpikeGadgetsRawIO
        Reader whose first row is the first packet of its file.

    Returns
    -------
    trodes_timestamp : int
        Trodes timestamp (hardware counter) of the first packet.
    system_time : int or str
        SysClock (ns) of the first packet, or the header's
        ``systemTimeAtCreation`` if the file has no SysClock.
    """
    trodes_timestamp = int(neo_io.get_analogsignal_timestamps(0, 1)[0])
    if neo_io.sysClock_byte:
        return trodes_timestamp, int(neo_io.get_sys_clock(0, 1)[0])
    return trodes_timestamp, neo_io.system_time_at_creation


def _format_step(seconds: float) -> str:
    """Format a time step in s, or in ns if it is below 1 us.

    Parameters
    ----------
    seconds : float
        Positive time step in seconds.

    Returns
    -------
    str
        The step with its unit.
    """
    if seconds < 1e-6:
        return f"{seconds * 1e9:.3g} ns"
    return f"{seconds:.6f} s"


def same_start_hint(readers: list[SpikeGadgetsRawIO]) -> str:
    """Name .rec files that start at the same time as probable copies.

    Files whose first packets have the same Trodes timestamp and SysClock
    (``systemTimeAtCreation`` without SysClock) are copies of one recording.
    Reads only the first packet of each file.

    Parameters
    ----------
    readers : list of SpikeGadgetsRawIO
        Readers of the files. A file can have several readers; its first one
        must start at the file's first packet.

    Returns
    -------
    str
        One line per group of two or more files with the same start, each
        starting with a newline; empty if there are none.
    """
    first_readers = {}
    for reader in readers:
        first_readers.setdefault(str(reader.filename), reader)
    files_by_start = {}
    for filename, reader in first_readers.items():
        files_by_start.setdefault(_first_packet_clocks(reader), []).append(filename)
    return "".join(
        f"\n{' and '.join(files)} start at the same Trodes timestamp and "
        "system time, so all but one are probably duplicates or partial "
        "copies. Remove the copies from the session folder."
        for files in files_by_start.values()
        if len(files) > 1
    )


def _read_range(
    readers: list[SpikeGadgetsRawIO],
    sample_starts: np.ndarray,
    start: int,
    stop: int,
    read: Callable[[SpikeGadgetsRawIO, int, int], np.ndarray],
) -> np.ndarray:
    """Read samples ``start:stop`` of a file across its readers.

    Parameters
    ----------
    readers : list of SpikeGadgetsRawIO
        The consecutive readers of one file, in order.
    sample_starts : np.ndarray, shape (n_readers + 1,)
        Index of each reader's first sample in the file, then the file's
        number of samples.
    start, stop : int
        Samples of the file to read, with ``start < stop``.
    read : callable
        ``read(reader, i_start, i_stop)`` returns samples ``i_start:i_stop``
        of one reader.

    Returns
    -------
    np.ndarray, shape (stop - start,)
        The samples, concatenated across the readers.
    """
    return np.concatenate(
        [
            read(
                reader,
                max(start, reader_start) - reader_start,
                min(stop, reader_stop) - reader_start,
            )
            for reader, reader_start, reader_stop in zip(
                readers, sample_starts[:-1], sample_starts[1:]
            )
            if start < reader_stop and stop > reader_start
        ]
    )


def _readers_of_file(
    neo_io: list[SpikeGadgetsRawIO], sample_starts: np.ndarray, filename: str
) -> tuple[list[SpikeGadgetsRawIO], np.ndarray, int]:
    """Find the readers of one .rec file and where their samples start.

    Parameters
    ----------
    neo_io : list of SpikeGadgetsRawIO
        Readers in the order their samples appear in the timestamps. A file's
        readers are consecutive.
    sample_starts : np.ndarray, shape (len(neo_io) + 1,)
        Index of each reader's first sample in the timestamps, then the number
        of timestamps.
    filename : str
        Path to the .rec file, as ``str(reader.filename)``.

    Returns
    -------
    readers : list of SpikeGadgetsRawIO
        The file's readers, in order.
    file_sample_starts : np.ndarray, shape (len(readers) + 1,)
        Index of each of them's first sample in the file, then the file's
        number of samples.
    file_start : int
        Index of the file's first sample in the timestamps.
    """
    in_file = [i for i, io in enumerate(neo_io) if str(io.filename) == filename]
    starts = sample_starts[in_file[0] : in_file[-1] + 2]
    return [neo_io[i] for i in in_file], starts - starts[0], int(starts[0])


def _sync_byte_is_bad(
    readers: list[SpikeGadgetsRawIO], sample_starts: np.ndarray, start: int, stop: int
) -> bool:
    """Whether any sample in ``start:stop`` of a file has a bad sync byte.

    Parameters
    ----------
    readers : list of SpikeGadgetsRawIO
        The consecutive readers of one file, in order.
    sample_starts : np.ndarray, shape (n_readers + 1,)
        Index of each reader's first sample in the file, then the file's
        number of samples.
    start, stop : int
        Samples of the file to read.

    Returns
    -------
    bool
        True if a packet of these samples does not start with ``SYNC_BYTE``.
    """
    sync = _read_range(
        readers,
        sample_starts,
        start,
        stop,
        lambda reader, i, j: reader.get_sync_byte(i, j),
    )
    return bool(np.any(sync != SYNC_BYTE))


def _counter_at(
    readers: list[SpikeGadgetsRawIO], sample_starts: np.ndarray, sample: int
) -> int:
    """Trodes timestamp of one sample of consecutive readers.

    Parameters
    ----------
    readers : list of SpikeGadgetsRawIO
        Consecutive readers, in order: those of one file, or all readers of
        the timestamps.
    sample_starts : np.ndarray, shape (n_readers + 1,)
        Index of each reader's first sample, then the number of samples.
    sample : int
        Sample, counted from the first reader's first sample.

    Returns
    -------
    int
        The sample's Trodes timestamp.
    """
    i = int(np.searchsorted(sample_starts, sample, side="right")) - 1
    local = sample - int(sample_starts[i])
    return int(readers[i].get_analogsignal_timestamps(local, local + 1)[0])


def _file_packet(
    readers: list[SpikeGadgetsRawIO], sample_starts: np.ndarray, sample: int
) -> int:
    """Index in its .rec file of the packet that holds a sample.

    Differs from the sample index when a file is split into several readers
    with interpolated dropped packets.

    Parameters
    ----------
    readers : list of SpikeGadgetsRawIO
        The consecutive readers of one file, in order.
    sample_starts : np.ndarray, shape (n_readers + 1,)
        Index of each reader's first sample in the file, then the file's
        number of samples.
    sample : int
        Sample of the file; not an interpolated one.

    Returns
    -------
    int
        The packet's index in the file, counted from 0.
    """
    i = int(np.searchsorted(sample_starts, sample, side="right")) - 1
    packet = sample - int(sample_starts[i])
    if isinstance(readers[i]._raw_memmap, InsertedMemmap):
        packet = int(readers[i]._raw_memmap.mapped_index[packet])
    # packets of the file's earlier readers, without interpolated ones
    for reader in readers[:i]:
        memmap = reader._raw_memmap
        if isinstance(memmap, InsertedMemmap):
            memmap = memmap._raw_memmap
        packet += memmap.shape[0]
    return packet


def _file_counter_steps(
    readers: list[SpikeGadgetsRawIO], sample_starts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find where a .rec file's Trodes timestamp does not step by one tick.

    Uses the irregular steps that the readers recorded when their timestamps
    were read, and reads only the boundaries between the readers.

    Parameters
    ----------
    readers : list of SpikeGadgetsRawIO
        The consecutive readers of one file, in order. Each must have recorded
        its irregular steps (``irregular_step_index`` is not None) without
        truncation.
    sample_starts : np.ndarray, shape (n_readers + 1,)
        Index of each reader's first sample in the file, then the file's
        number of samples.

    Returns
    -------
    steps : np.ndarray, shape (n_steps,)
        Samples of the file whose next sample's Trodes timestamp is not one
        tick (modulo 2**32) later, in order.
    before, after : np.ndarray of uint32, shape (n_steps,)
        Trodes timestamps of those samples and of the samples after them.
    """
    steps, before, after = [], [], []
    for i, reader in enumerate(readers):
        steps.append(sample_starts[i] + reader.irregular_step_index)
        before.append(reader.irregular_step_counter[:, 0])
        after.append(reader.irregular_step_counter[:, 1])
        if i + 1 < len(readers):
            # the step into the file's next reader
            n_reader = int(sample_starts[i + 1] - sample_starts[i])
            last = reader.get_analogsignal_timestamps(n_reader - 1, n_reader)
            first = readers[i + 1].get_analogsignal_timestamps(0, 1)
            if _counter_step(int(last[0]), int(first[0])) != 1:
                steps.append(np.array([sample_starts[i + 1] - 1]))
                before.append(np.asarray(last, dtype=np.uint32))
                after.append(np.asarray(first, dtype=np.uint32))
    return np.concatenate(steps), np.concatenate(before), np.concatenate(after)


def _find_corrupt_blocks(
    readers: list[SpikeGadgetsRawIO], sample_starts: np.ndarray
) -> list[tuple[int, int, int | None]]:
    """Find blocks of corrupt packets inside a .rec file, before its end.

    A packet is in sequence if its Trodes timestamp is one tick from that of
    a neighbor. A run of packets that are not in sequence is a corrupt block
    if the Trodes timestamp after the run goes on from the one before it as
    if the run were intact (overwritten in place) or not there (inserted), or
    if one of its packets has a bad sync byte. Packets between dropped
    packets are neither. A run that reaches the end of the file is garbage at
    its end (issue #235), not a block inside it.

    Uses the irregular steps of the Trodes timestamp that the readers recorded
    when their timestamps were read, so it does not read the file again. It
    reads only the boundaries between the readers, the sync bytes of runs
    that the Trodes timestamp alone does not show to be corrupt, and the sync
    bytes of up to ``N_EDGE_SYNC_PACKETS`` packets on either side of each run.
    A block extends over those with a bad sync byte: an overwrite can start
    or end partway through a packet and leave its Trodes timestamp intact.

    Limitations: a corrupt packet whose Trodes timestamp is in sequence, as
    an intact one or as garbage that happens to be one tick from a
    neighbor's, is found only within ``N_EDGE_SYNC_PACKETS`` packets of a
    run. Its timestamp is then not wrong, but its samples are. And this can
    only run if the readers read their timestamps: with timestamps passed to
    the iterator, they have no record of the steps, and no corrupt packets
    are looked for.

    Parameters
    ----------
    readers : list of SpikeGadgetsRawIO
        The consecutive readers of one file, in order. Each must have recorded
        its irregular steps (``irregular_step_index`` is not None) without
        truncation.
    sample_starts : np.ndarray, shape (n_readers + 1,)
        Index of each reader's first sample in the file, then the file's
        number of samples.

    Returns
    -------
    list of tuple of (int, int, int or None)
        ``(start, stop, resume)`` for each block, in file order: the block is
        packets ``start`` to ``stop - 1`` of the file, counted from 0, and the
        Trodes timestamp advances by ``resume`` ticks (modulo 2**32) from the
        packet before the block to the packet after it. ``resume`` is None for
        a block at the start of the file.
    """
    n_samples = int(sample_starts[-1])
    steps, before, after = _file_counter_steps(readers, sample_starts)

    # samples whose steps on both sides are irregular; the file's ends count
    out = np.intersect1d(np.append(0, steps + 1), np.append(steps, n_samples - 1))
    if not len(out):
        return []
    run_first = np.flatnonzero(np.diff(out, prepend=out[0] - 2) != 1)
    starts = out[run_first]
    stops = out[np.append(run_first[1:] - 1, len(out) - 1)] + 1
    inside = stops < n_samples
    starts, stops = starts[inside], stops[inside]
    # the steps into and out of each run are irregular, so they are recorded
    resume = (
        after[np.searchsorted(steps, stops - 1)]
        - before[np.searchsorted(steps, np.maximum(starts - 1, 0))]
    )
    is_corrupt = (starts > 0) & ((resume == stops - starts + 1) | (resume == 1))

    def sync_is_bad(start: int, stop: int) -> bool:
        return _sync_byte_is_bad(readers, sample_starts, start, stop)

    blocks = []  # [start, stop, resume or -1 if it must be read]
    for start, stop, ticks, corrupt in zip(starts, stops, resume, is_corrupt):
        # an overwrite can start or end partway through a packet, leaving its
        # Trodes timestamp intact but not its sync byte
        block_start, block_stop = int(start), int(stop)
        while (
            start - block_start < N_EDGE_SYNC_PACKETS
            and block_start > 0
            and sync_is_bad(block_start - 1, block_start)
        ):
            block_start -= 1
        while (
            block_stop - stop < N_EDGE_SYNC_PACKETS
            and block_stop < n_samples
            and sync_is_bad(block_stop, block_stop + 1)
        ):
            block_stop += 1
        extended = (block_start, block_stop) != (start, stop)
        if not (corrupt or extended or sync_is_bad(int(start), int(stop))):
            continue
        ticks = -1 if extended else int(ticks)
        if blocks and block_start <= blocks[-1][1]:
            block_start = blocks.pop()[0]
            ticks = -1
        blocks.append([block_start, block_stop, ticks])

    result = []
    for start, stop, ticks in blocks:
        if stop == n_samples:  # extended to the end of the file
            continue
        if start == 0:
            ticks = None
        elif ticks == -1:
            ticks = _counter_step(
                _counter_at(readers, sample_starts, start - 1),
                _counter_at(readers, sample_starts, stop),
            )
        result.append(
            (
                _file_packet(readers, sample_starts, start),
                _file_packet(readers, sample_starts, stop - 1) + 1,
                ticks,
            )
        )
    return result


def _corruption_hint(filename: str, blocks: list[tuple[int, int, int | None]]) -> str:
    """Describe corrupt blocks of packets inside a .rec file.

    Parameters
    ----------
    filename : str
        Path to the .rec file.
    blocks : list of tuple of (int, int, int or None)
        Output of `_find_corrupt_blocks`; not empty.

    Returns
    -------
    str
        Where the blocks are and what they do, starting with a newline.
    """
    n_corrupt = sum(stop - start for start, stop, _ in blocks)
    ranges = ", ".join(
        str(start) if stop - start == 1 else f"{start}-{stop - 1}"
        for start, stop, _ in blocks[:N_CORRUPT_BLOCKS_SHOWN]
    )
    if len(blocks) > N_CORRUPT_BLOCKS_SHOWN:
        ranges += f" and {len(blocks) - N_CORRUPT_BLOCKS_SHOWN} more"
    hint = (
        f"\n{filename} is corrupted inside, not only at its end: {n_corrupt} "
        f"packet(s) in {len(blocks)} block(s) have a bad sync byte or a Trodes "
        f"timestamp out of sequence, at packet(s) {ranges} (counted from 0)."
    )
    n_in_place = sum(resume == stop - start + 1 for start, stop, resume in blocks)
    n_inserted = sum(resume == 1 for _, _, resume in blocks)
    if n_in_place:
        hint += (
            f" After {n_in_place} of the blocks the Trodes timestamp goes on as "
            "if they were intact, so their packets were overwritten in place."
        )
    if n_inserted:
        hint += (
            f" After {n_inserted} of the blocks the Trodes timestamp goes on "
            "from the packet before them, so their packets were inserted."
        )
    return hint + (
        " The corrupt packets' clock values are garbage and distort the "
        "timestamps of the file, so the backward steps need not be at these "
        "packets; their samples are garbage too. Cutting garbage packets from "
        "the end of a file does not remove them (issue #272)."
    )


def _check_timestamps_increase(
    timestamps: np.ndarray,
    neo_io: list[SpikeGadgetsRawIO],
    n_time: list[int],
) -> None:
    """Raise if the concatenated timestamps ever step backward.

    Equal consecutive timestamps only warn. They come from a repeated Trodes
    timestamp, which the acquisition software does not discard, or from a
    SysClock fit whose slope is too small to resolve at float64 precision.

    Parameters
    ----------
    timestamps : np.ndarray, shape (n_time,)
        Timestamps in seconds of all readers, concatenated in order.
    neo_io : list of SpikeGadgetsRawIO
        Readers in the order their samples appear in ``timestamps``. A large
        file can be split into several consecutive readers.
    n_time : list of int
        Number of samples of each reader.

    Raises
    ------
    ValueError
        If any timestamp is smaller than the one before it. The message names
        the .rec file(s) at the first backward step. If they have corrupt
        packets inside them, it says where those are; otherwise it suggests a
        likely cause. Corrupt packets are looked for only if the readers
        recorded the irregular steps of their Trodes timestamps when reading
        them, which they do unless ``timestamps`` were passed to the iterator.
    """
    n_backward, first, n_repeated = _count_timestamp_steps(timestamps)
    if n_repeated:
        warn(
            f"{n_repeated} samples have the same timestamp as the sample before "
            "them. This may cause problems with some software or data analysis.",
            stacklevel=3,
        )
    if not n_backward:
        return

    sample_starts = np.cumsum([0] + list(n_time))
    reader_ends = sample_starts[1:]
    before = int(np.searchsorted(reader_ends, first, side="right"))
    after = int(np.searchsorted(reader_ends, first + 1, side="right"))
    file_before = str(neo_io[before].filename)
    file_after = str(neo_io[after].filename)
    time_before = float(timestamps[first])
    time_after = float(timestamps[first + 1])

    if file_before == file_after:
        where = f"inside {file_before}"
    else:
        where = f"at the seam between {file_before} and {file_after}"

    same_start = same_start_hint(neo_io)
    corruption = ""
    too_many_steps = ""
    for filename in dict.fromkeys([file_before, file_after]):
        readers, file_sample_starts, _ = _readers_of_file(
            neo_io, sample_starts, filename
        )
        # with timestamps passed in, the readers have no record of the steps
        if any(reader.irregular_step_index is None for reader in readers):
            continue
        if any(reader.irregular_steps_truncated for reader in readers):
            too_many_steps += (
                f"\n{filename} has too many irregular steps of the Trodes "
                "timestamp to locate corrupt blocks without a full read, so it "
                "was not checked for corrupt packets inside it (issue #272)."
            )
            continue
        blocks = _find_corrupt_blocks(readers, file_sample_starts)
        if blocks:
            corruption += _corruption_hint(filename, blocks)
    # corrupt packets distort the timestamps, so the step's location and the
    # other hints would be misleading
    if corruption:
        raise ValueError(
            "Timestamps must increase, but they step backward "
            f"{n_backward} time(s), first {where}." + corruption + same_start
        )

    message = (
        f"Timestamps must increase, but they step backward {n_backward} time(s). "
        f"The first backward step is {where}: sample {first} is at "
        f"{time_before:.6f} s and sample {first + 1} is at {time_after:.6f} s, "
        f"{_format_step(time_before - time_after)} earlier."
    )
    message += same_start
    if file_before == file_after:
        message += _inside_file_hint(neo_io, sample_starts, first, before, after)
    elif not same_start:
        message += (
            "\nThe two files probably come from different sessions or "
            "recordings in the same folder, or their epochs are numbered out "
            "of time order. Move files that do not belong to this session out "
            "of the folder, or renumber the epochs in recording order."
        )
    raise ValueError(message + too_many_steps)


def _is_counter_restart(
    sync: np.ndarray,
    trodes_timestamp: np.ndarray,
    sysclock: np.ndarray | None,
    system_time_at_creation_ms: int,
) -> bool:
    """Whether the packets after a backward step of the Trodes counter are data.

    Trodes cannot reset the hardware counter, but the counter starts over when
    acquisition is stopped and restarted, so data recorded after a restart, or
    from a second recording joined to the first, follow a backward step. Unlike
    garbage, they are well-formed: the first ``MIN_VALID_RUN_PACKETS`` packets
    after the step have the sync byte 0x55 and a counter that advances 1 to
    2**31 - 1 ticks per packet (modulo 2**32), and, with SysClock, SysClock
    lies within ``SYSCLOCK_MAX_NS_BEFORE_CREATION`` before and
    ``SYSCLOCK_MAX_NS_AFTER_CREATION`` after the file's creation time and does
    not go backward, from the packet before the step on. The SysClock test
    rejects old packets replayed after newer ones.

    Parameters
    ----------
    sync : np.ndarray, shape (n,)
        First byte of the packet before the step, then of the packets after it.
    trodes_timestamp : np.ndarray, shape (n,)
        Trodes counter of the same packets, int64.
    sysclock : np.ndarray or None, shape (n,)
        SysClock of the same packets, Unix ns; None without SysClock.
    system_time_at_creation_ms : int
        The file's ``systemTimeAtCreation``, Unix ms.

    Returns
    -------
    bool
        True if the counter steps backward from the first packet to the second
        and the ``MIN_VALID_RUN_PACKETS`` packets after the step are
        well-formed.
    """
    n_run = MIN_VALID_RUN_PACKETS
    if len(trodes_timestamp) < n_run + 1:
        return False
    counter = trodes_timestamp[: n_run + 1]
    counter_step = _counter_step(counter[:-1], counter[1:])
    if not _is_backward(counter_step[0]):
        return False
    if not (
        np.all(sync[1 : n_run + 1] == SYNC_BYTE)
        and np.all((counter_step[1:] >= 1) & ~_is_backward(counter_step[1:]))
    ):
        return False
    if sysclock is None:
        return True
    creation_ns = system_time_at_creation_ms * NANOSECONDS_PER_MILLISECOND
    sysclock = sysclock[: n_run + 1]
    in_bounds = np.all(
        (sysclock >= creation_ns - SYSCLOCK_MAX_NS_BEFORE_CREATION)
        & (sysclock <= creation_ns + SYSCLOCK_MAX_NS_AFTER_CREATION)
    )
    return bool(in_bounds and np.all(np.diff(sysclock) >= 0))


def _first_counter_drop(
    readers: list[SpikeGadgetsRawIO], sample_starts: np.ndarray
) -> int | None:
    """Find the first backward step of a .rec file's Trodes counter.

    Uses the irregular steps that the readers recorded when their timestamps
    were read, and reads only the boundaries between the readers. A step is
    backward if it is at least 2**31 ticks modulo 2**32, so a wrap is not.

    Parameters
    ----------
    readers : list of SpikeGadgetsRawIO
        The consecutive readers of one file, in order.
    sample_starts : np.ndarray, shape (n_readers + 1,)
        Index of each reader's first sample in the file, then the file's
        number of samples.

    Returns
    -------
    int or None
        Sample of the file before the step; None if the counter never steps
        backward, or if a reader did not record all its irregular steps.
    """
    if any(
        reader.irregular_step_index is None or reader.irregular_steps_truncated
        for reader in readers
    ):
        return None
    steps, before, after = _file_counter_steps(readers, sample_starts)
    backward = _is_backward(
        _counter_step(before.astype(np.int64), after.astype(np.int64))
    )
    if not np.any(backward):
        return None
    return int(steps[np.argmax(backward)])


def _counter_restart_hint(
    readers: list[SpikeGadgetsRawIO],
    sample_starts: np.ndarray,
    step: int,
    file_start: int,
) -> str:
    """Describe a backward step of the Trodes counter if data follow it.

    Reads the packet before the step and the ``MIN_VALID_RUN_PACKETS`` packets
    after it.

    Parameters
    ----------
    readers : list of SpikeGadgetsRawIO
        The consecutive readers of one file, in order.
    sample_starts : np.ndarray, shape (n_readers + 1,)
        Index of each reader's first sample in the file, then the file's
        number of samples.
    step : int
        Sample of the file before the backward step.
    file_start : int
        Index of the file's first sample in the timestamps, for the message.

    Returns
    -------
    str
        The counter restart, starting with a space, if `_is_counter_restart`
        holds for the packets from ``step`` on; otherwise empty.
    """
    stop = min(step + 1 + MIN_VALID_RUN_PACKETS, int(sample_starts[-1]))

    def read(get):
        return _read_range(readers, sample_starts, step, stop, get)

    sync = read(lambda reader, i, j: reader.get_sync_byte(i, j))
    counter = read(
        lambda reader, i, j: reader.get_analogsignal_timestamps(i, j)
    ).astype(np.int64)
    sysclock = None
    if readers[0].sysClock_byte:
        sysclock = read(lambda reader, i, j: reader.get_sys_clock(i, j))
    if not _is_counter_restart(
        sync, counter, sysclock, int(readers[0].system_time_at_creation)
    ):
        return ""
    return (
        f" The Trodes counter starts over at sample {file_start + step + 1} (from "
        f"{counter[0]} to {counter[1]}), and the {MIN_VALID_RUN_PACKETS} packets "
        "from there on look valid, so this is probably a counter restart "
        "(acquisition restarted while recording, or files joined), not garbage "
        "at the end of the file."
    )


def _inside_file_hint(
    neo_io: list[SpikeGadgetsRawIO],
    sample_starts: np.ndarray,
    first: int,
    before: int,
    after: int,
) -> str:
    """Describe a backward step between two samples of the same .rec file.

    Only called when no corrupt blocks were found inside the file (see
    `_find_corrupt_blocks`), so a drop of the counter near the end of the file
    is not a block overwritten in place. None are looked for if the
    timestamps were passed in or the file has too many irregular steps.

    Parameters
    ----------
    neo_io : list of SpikeGadgetsRawIO
        Readers in the order their samples appear in the timestamps.
    sample_starts : np.ndarray, shape (len(neo_io) + 1,)
        Index of each reader's first sample in the timestamps, then the number
        of timestamps.
    first : int
        Index of the sample before the backward step.
    before, after : int
        Indices of the readers holding samples ``first`` and ``first + 1``.

    Returns
    -------
    str
        What the Trodes counter does at the step and, when the data match a
        known cause, that cause.
    """
    reader = neo_io[before]
    if before != after and not reader.sysClock_byte:
        return (
            "\nThe step is where the converter splits a long recording without "
            "SysClock into parts. This is a converter bug (issue "
            "#199), not a problem with the file."
        )

    counter_before = _counter_at(neo_io, sample_starts, first)
    counter_after = _counter_at(neo_io, sample_starts, first + 1)
    hint = (
        f"\nThe Trodes timestamp goes from {counter_before} to {counter_after} there."
    )

    file_readers, file_sample_starts, file_start = _readers_of_file(
        neo_io, sample_starts, str(reader.filename)
    )
    file_stop = file_start + int(file_sample_starts[-1])
    slope = reader.regressed_systime_parameters.get("slope")
    counter_step = _counter_step(counter_before, counter_after)
    # with SysClock, a counter restart turns the fit's slope negative, so time
    # can step back at another sample than the counter
    if _is_backward(counter_step):
        counter_drop = first - file_start
    else:
        counter_drop = _first_counter_drop(file_readers, file_sample_starts)
    restart = ""
    if counter_drop is not None:
        restart = _counter_restart_hint(
            file_readers, file_sample_starts, counter_drop, file_start
        )
    # the counter itself drops at a wrap; with a negative slope it can step
    # forward by one tick where time steps back
    if counter_after < counter_before and counter_step < reader._sampling_rate:
        hint += " The counter wrapped past 2**32 (issue #169)."
    elif restart:
        hint += restart
    elif file_stop - (first + 1) <= GARBAGE_TAIL_FRACTION * (file_stop - file_start):
        hint += (
            " The step is near the end of the file, which probably ends in "
            "garbage packets (issue #235)."
        )
    elif _file_ends_in_garbage(file_readers, file_sample_starts):
        hint += (
            " The file probably ends in garbage packets (issue #235), which "
            "distort the fit of SysClock against the Trodes timestamp for the "
            "whole file."
        )
    elif reader.sysClock_byte and slope is not None and slope < 0:
        hint += (
            " Time runs backward through this file: the fit of SysClock "
            "against the Trodes timestamp has a negative slope, as when the "
            "counter wraps during the recording (issue #169)."
        )
    return hint


def _file_ends_in_garbage(
    readers: list[SpikeGadgetsRawIO], sample_starts: np.ndarray
) -> bool:
    """Whether a .rec file's last packets look like garbage.

    Reads only the file's first packet and its last packets.

    Parameters
    ----------
    readers : list of SpikeGadgetsRawIO
        The consecutive readers of one file, in order.
    sample_starts : np.ndarray, shape (n_readers + 1,)
        Index of each reader's first sample in the file, then the file's
        number of samples.

    Returns
    -------
    bool
        True if the Trodes timestamp decreases within the last
        ``GARBAGE_TAIL_FRACTION`` of the file's packets, or if the last
        packet's SysClock is before the first packet's.
    """
    n_samples = int(sample_starts[-1])
    # one more packet than the tail, to include the step into it
    n_tail = int(np.ceil(GARBAGE_TAIL_FRACTION * n_samples)) + 1
    tail = _read_range(
        readers,
        sample_starts,
        max(n_samples - n_tail, 0),
        n_samples,
        lambda reader, i, j: reader.get_analogsignal_timestamps(i, j),
    )
    if np.any(np.diff(tail.astype(np.int64)) < 0):
        return True
    if not readers[0].sysClock_byte:
        return False
    n_last = int(sample_starts[-1] - sample_starts[-2])
    last_sys_clock = readers[-1].get_sys_clock(n_last - 1, n_last)[0]
    return bool(last_sys_clock < readers[0].get_sys_clock(0, 1)[0])


class RecFileDataChunkIterator(GenericDataChunkIterator):
    """Data chunk iterator for SpikeGadgets rec files."""

    def __init__(
        self,
        rec_file_path: list[str],
        nwb_hw_channel_order=None,
        conversion: float = 1.0,
        stream_index: int = None,  # TODO use the stream name instead of the index
        stream_id: str = None,
        is_analog: bool = False,
        interpolate_dropped_packets: bool = False,
        timestamps=None,  # Use this if you already have timestamps from intializing another rec iterator on the same files
        behavior_only: bool = False,
        **kwargs,
    ):
        """

        Parameters
        ----------
        rec_file_path : list[str]
            list of paths to rec files
        nwb_hw_channel_order : list, optional
            order of hw channels in the nwb file, by default []
        conversion : float, optional
            conversion factor from raw data to volts, by default 1.0
        stream_index : int, optional
            index of stream to use. If both this and stream_id provided values must match in rec header, by default None
        stream_id : str, optional
            id name of stream to use. If both this and stream_index provided values must match in rec header, by default None
        is_analog : bool, optional
            whether this is an analog stream, by default False
        interpolate_dropped_packets : bool, optional
            whether to interpolate single dropped packets, by default False
        timestamps : [type], optional
            timestamps to use. Can provide efficiency improvements by skipping recalculating timestamps from rec files, by default None
        behavior_only : bool, optional
            indicate if file contains only behavior data (no e-phys), by default False
        kwargs : dict
            additional arguments to pass to GenericDataChunkIterator
        """
        if not rec_file_path:
            raise FileNotFoundError("Must provide at least one rec file path")
        logger = logging.getLogger("convert")
        self.conversion = conversion
        self.is_analog = is_analog
        self.neo_io = [
            SpikeGadgetsRawIO(
                filename=file, interpolate_dropped_packets=interpolate_dropped_packets
            )
            for file in rec_file_path
        ]  # get all streams for all files
        logger.info("Parsing headers")
        [neo_io.parse_header() for neo_io in self.neo_io]
        # TODO see what else spikeinterface does and whether it is necessary
        logger.info("Parsing header COMPLETE")
        # for now, make sure that there is only one block, one segment, and four streams:
        # Controller_DIO_digital
        # ECU_digital
        # ECU_analog
        # trodes
        assert all(neo_io.block_count() == 1 for neo_io in self.neo_io)
        assert all(neo_io.segment_count(0) == 1 for neo_io in self.neo_io)
        assert all(
            neo_io.signal_streams_count() == 4 - behavior_only for neo_io in self.neo_io
        ), (
            "Unexpected number of signal streams. "
            + "Confirm whether behavior_only is set correctly for this recording"
        )

        self.block_index = 0
        self.seg_index = 0

        # resolve stream index and id based on rec header and provided info
        if stream_id is not None:  # if stream id is provided
            if (
                stream_index is None
            ):  # if stream index is not provided, get from the SpikegadgetsRawIO object
                stream_index = self.neo_io[0].get_stream_index_from_id(stream_id)
            # if both provided, check that they agree
            elif self.neo_io[0].get_stream_id_from_index(stream_index) != stream_id:
                raise ValueError(
                    f"Provided stream index {stream_index} does not match provided stream id {stream_id}"
                )
        else:  # if stream id is not provided
            stream_id = self.neo_io[0].get_stream_id_from_index(stream_index)

        if behavior_only and stream_id == "trodes":
            raise ValueError(
                "Behavior only recordings do not contain a `trodes` stream"
            )
        self.stream_id = stream_id
        self.stream_index = stream_index

        # check that all files have the same number of channels.
        if (
            len(
                {
                    neo_io.signal_channels_count(stream_index=self.stream_index)
                    for neo_io in self.neo_io
                }
            )
            > 1
        ):
            raise ValueError("All files must have the same number of signal channels.")
        self.n_channel = self.neo_io[0].signal_channels_count(
            stream_index=self.stream_index
        )
        self.n_multiplexed_channel = 0
        if self.is_analog:
            self.n_multiplexed_channel += len(self.neo_io[0].multiplexed_channel_xml)

        # order that the hw channels are in within the nwb table
        if nwb_hw_channel_order is None:
            nwb_hw_channel_order = []
        if len(nwb_hw_channel_order) == 0:  # TODO: raise error instead?
            self.nwb_hw_channel_order = np.arange(self.n_channel)
        else:
            self.nwb_hw_channel_order = nwb_hw_channel_order

        if (
            self.stream_id == "trodes"
            and len(self.nwb_hw_channel_order) < self.n_channel
        ):
            self.n_channel = len(self.nwb_hw_channel_order)
        """split excessively large iterators into smaller ones
        """
        iterator_size = [neo_io._raw_memmap.shape[0] for neo_io in self.neo_io]
        iterator_size.reverse()
        for i, size in enumerate(
            iterator_size
        ):  # iterate backwards so can insert new iterators
            if size > MAXIMUM_ITERATOR_SIZE:
                # split into smaller iterators
                sub_iterators = []
                j = 0
                previous_multiplex_state = None
                iterator_loc = len(iterator_size) - i - 1
                # calculate systime regression on full epoch, parameters stored and inherited by partial iterators
                if self.neo_io[iterator_loc].sysClock_byte:
                    self.neo_io[iterator_loc].get_regressed_systime(0, None)
                while j < size:
                    sub_iterators.append(
                        SpikeGadgetsRawIOPartial(
                            self.neo_io[iterator_loc],
                            start_index=j,
                            stop_index=j + MAXIMUM_ITERATOR_SIZE,
                            previous_multiplex_state=previous_multiplex_state,
                        )
                    )
                    if self.n_multiplexed_channel > 0:
                        partial_size = sub_iterators[-1]._raw_memmap.shape[0]
                        previous_multiplex_state = sub_iterators[
                            -1
                        ].get_analogsignal_multiplexed_partial(
                            i_start=partial_size - 10,
                            i_stop=partial_size,
                            padding=30000,
                        )[
                            -1
                        ]
                    j += MAXIMUM_ITERATOR_SIZE
                self.neo_io.pop(iterator_loc)
                self.neo_io[iterator_loc:iterator_loc] = sub_iterators
        logger.info(f"# iterators: {len(self.neo_io)}")
        # NOTE: this will read all the timestamps from the rec file, which can be slow
        if timestamps is not None:
            self.timestamps = timestamps

        elif self.neo_io[0].sysClock_byte:  # use this if have sysClock
            self.timestamps = np.concatenate(
                [
                    neo_io.get_regressed_systime(0, None, record_irregular_steps=True)
                    for neo_io in self.neo_io
                ]
            )

        else:  # use this to convert Trodes timestamps into systime based on sampling rate
            self.timestamps = np.concatenate(
                [
                    neo_io.get_systime_from_trodes_timestamps(
                        0, None, record_irregular_steps=True
                    )
                    for neo_io in self.neo_io
                ]
            )

        logger.info("Reading timestamps COMPLETE")

        self.n_time = [
            neo_io.get_signal_size(
                block_index=self.block_index,
                seg_index=self.seg_index,
                stream_index=self.stream_index,
            )
            for neo_io in self.neo_io
        ]
        _check_timestamps_increase(self.timestamps, self.neo_io, self.n_time)

        super().__init__(**kwargs)

    def _get_data(self, selection: tuple[slice]) -> np.ndarray:
        """Get data chunk from the electrophysiology files.

        Parameters
        ----------
        selection : tuple[slice]
            Tuple of slices for (time, channel) selection.

        Returns
        -------
        np.ndarray, shape (n_time_selected, n_channels_selected)
            Array containing the selected electrophysiology data.
        """
        # selection is (time, channel)
        assert selection[0].step is None

        # slice to indices
        # DCI will want channels 0 to X first to put into the array in that order
        # those are stored in the file as channel IDs
        # make into list form passed to neo_io
        selection_list = list(selection)
        if self.is_analog:
            selection_list[1] = slice(
                selection[1].start,
                min(selection[1].stop, self.n_channel),
                selection[1].step,
            )
        channel_ids = [str(x) for x in self.nwb_hw_channel_order[selection_list[1]]]
        # what global index each file starts at
        file_start_ind = np.append(np.zeros(1), np.cumsum(self.n_time))
        # the time indexes we want
        time_index = np.arange(selection_list[0].start, selection_list[0].stop)[
            :: selection_list[0].step
        ]
        data = []
        i = time_index[0]
        while i < min(time_index[-1], self._get_maxshape()[0]):
            # find the stream where this piece of slice begins
            io_stream = np.argmin(i >= file_start_ind) - 1
            # get the data from that stream
            data.append(
                self.neo_io[io_stream].get_analogsignal_chunk(
                    block_index=self.block_index,
                    seg_index=self.seg_index,
                    i_start=int(i - file_start_ind[io_stream]),
                    i_stop=int(
                        min(
                            time_index[-1] - file_start_ind[io_stream],
                            self.n_time[io_stream],
                        )
                    )
                    + 1,
                    stream_index=self.stream_index,
                    channel_ids=channel_ids,
                )
            )
            i += min(
                self.n_time[io_stream]
                - (i - file_start_ind[io_stream]),  # if added up to the end of stream
                time_index[-1] - i,  # if finished in this stream
            )

        data = (np.concatenate(data) * self.conversion).astype("int16")
        # Handle the appended multiplex data
        if (
            self.neo_io[0].header["signal_streams"][self.stream_index]["id"]
            == "ECU_analog"
        ) and self.is_analog:
            multiplex_keys = self.neo_io[0].multiplexed_channel_xml.keys()
            n_multiplex = len(multiplex_keys)
            n_analog = (
                self.n_channel
            )  # number of non-multiplexed channels in the dataset
            n_analog_selected = data.shape[1] - n_multiplex
            return_indices = np.arange(
                n_analog_selected
            )  # include all non-multiplexed channels pulled
            # determine which multiplex channels are being requested
            if (
                selection[1].stop > n_analog
            ):  # if multiplexed channels are being requested
                requested_multiplex = np.arange(n_multiplex) + n_analog_selected
                multiplex_slice = slice(
                    max(selection[1].start - n_analog, 0),
                    max(selection[1].stop - n_analog, 0),
                    selection[1].step,
                )
                requested_multiplex = requested_multiplex[multiplex_slice]
                return_indices = np.append(return_indices, requested_multiplex)
            data = data[:, return_indices]

        return data

    def _get_maxshape(self) -> tuple[int, int]:
        """Get the maximum shape of the data array.

        Returns
        -------
        tuple[int, int]
            Maximum shape as (n_time_total, n_channels_total).
        """
        return (
            np.sum(self.n_time),
            self.n_channel + self.n_multiplexed_channel,
        )  # TODO: Is this right for maxshape @rly

    def _get_dtype(self) -> np.dtype:
        return np.dtype("int16")


def add_raw_ephys(
    nwbfile: NWBFile,
    recfile: list[str],
    electrode_row_indices: list[int],
    metadata: dict = None,
) -> None:
    """Adds the raw ephys data to a NWB file. Must be called after add_electrode_groups

    Parameters
    ----------
    nwbfile : NWBFile
        nwb file being assembled
    recfile : list[str]
        ordered list of file paths to all recfiles with session's data
    electrode_row_indices : list
        which electrodes to add to table
    metadata : dict, optional
        metadata dictionary, useed only for conversion if not in rec, by default None
    """

    electrode_table_region = nwbfile.create_electrode_table_region(
        region=electrode_row_indices,
        description="electrodes used in raw e-series recording",
    )
    # get hw channel order
    nwb_hw_chan_order = [
        int(x) for x in list(nwbfile.electrodes.to_dataframe()["hwChan"])
    ]
    # get conversion factor from rec file
    rec_header = convert_rec_header.read_header(recfile[0])
    spike_config = rec_header.find("SpikeConfiguration")
    if "rawScalingToUv" in spike_config[0].attrib:
        conversion = float(spike_config[0].attrib["rawScalingToUv"])
    else:
        conversion = (
            metadata["raw_data_to_volts"] * MICROVOLTS_PER_VOLT
        )  # Use metadata-provided conversion if not available in rec file

    # make the data iterator
    rec_dci = RecFileDataChunkIterator(
        recfile,
        nwb_hw_channel_order=nwb_hw_chan_order,
        conversion=conversion,
        interpolate_dropped_packets=True,
        stream_id="trodes",
    )  # can set buffer_gb if needed

    # (16384, 32) chunks of dtype int16 (2 bytes) is 1 MB, which is recommended
    # by studies by the NWB team.
    # could also add compression here. zstd/blosc-zstd are recommended by the NWB team, but
    # they require the hdf5plugin library to be installed. gzip is available by default.
    data_data_io = H5DataIO(
        rec_dci,
        chunks=(
            DEFAULT_CHUNK_TIME_DIM,
            min(rec_dci.n_channel, DEFAULT_CHUNK_MAX_CHANNEL_DIM),
        ),
    )

    # do we want to pull the timestamps from the rec file? or is there another source?
    eseries = ElectricalSeries(
        name="e-series",
        data=data_data_io,
        timestamps=rec_dci.timestamps,
        electrodes=electrode_table_region,  # TODO
        conversion=VOLTS_PER_MICROVOLT,
        offset=0.0,  # TODO
    )

    nwbfile.add_acquisition(eseries)
