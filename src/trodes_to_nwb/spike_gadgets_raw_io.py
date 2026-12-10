"""Custom implementation of a Neo RawIO class for reading SpikeGadgets .rec files.

Handles parsing the header, reading continuous signal chunks (ephys, analog, DIO),
timestamp extraction (Trodes, system clock), and optional interpolation of dropped packets.
Intended as a temporary solution until official support is available in Neo.
"""

# TODO use neo.rawio.SpikeGadgetsRawIO instead of this file when it is available in neo
# see https://github.com/NeuralEnsemble/python-neo/pull/1303

from dataclasses import dataclass
import functools
import logging
from xml.etree import ElementTree

import numpy as np
from neo.rawio.baserawio import (  # TODO the import location was updated for this notebook
    BaseRawIO,
    _event_channel_dtype,
    _signal_channel_dtype,
    _signal_stream_dtype,
    _spike_channel_dtype,
)
from scipy.stats import linregress

INT_16_CONVERSION = 256
BITS_PER_BYTE = 8
TIMESTAMP_SIZE_BYTES = 4  # uint32
SYSCLOCK_SIZE_BYTES = 8  # int64
EPHYS_SAMPLE_SIZE_BYTES = 2  # int16
SYNC_BYTE = 0x55  # first byte of every valid packet
EXPECTED_TIMESTAMP_DIFF_DROP = 2  # Indicates a single dropped packet
TRODES_TIMESTAMP_PERIOD = 2**32  # the uint32 Trodes counter wraps here

# Garbage-tail detection (#235). Some .rec files end in packets that are not data
# (unclean shutdown or truncated write). These constants define a valid packet.
# A counter step is forward if it is less than half the uint32 period (serial-number
# arithmetic), so a wrap (2**32 - 1 -> 0) is a step of one tick.
UINT32_HALF_PERIOD = TRODES_TIMESTAMP_PERIOD // 2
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


@dataclass(frozen=True)
class GarbageTail:
    """Where the valid data of a .rec file ends, when it ends in garbage packets.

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
    """

    n_packets_in_file: int
    n_packets_kept: int
    last_kept_trodes_timestamp: int
    last_kept_sysclock_ns: int | None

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
    ) % TRODES_TIMESTAMP_PERIOD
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
    valid = _is_forward_step(np.diff(trodes_timestamp) % TRODES_TIMESTAMP_PERIOD)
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

    Trodes cannot reset the hardware counter, but the counter starts over when
    acquisition is stopped and restarted, so data recorded after a restart, or
    from a second recording joined to the first, follow a backward step. Unlike
    garbage, they are well-formed: the first `MIN_VALID_RUN_PACKETS` packets after
    the step have the sync byte 0x55 and a counter that advances 1 to 2**31 - 1
    ticks per packet (modulo 2**32), and, with SysClock, SysClock lies within
    `sysclock_bounds_ns` and does not go backward, from the packet before the
    step on. The SysClock test rejects old packets replayed after newer ones.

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
    counter_step = np.diff(trodes_timestamp) % TRODES_TIMESTAMP_PERIOD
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
            "looks like a counter restart (acquisition restarted while the file "
            "was open, or two recordings joined into one file), not garbage, so "
            "the converter will not cut it as a garbage tail. Inspect the file "
            "before converting it."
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
    filename: str,
) -> int:
    """Count the packets of a .rec file that come before a garbage tail.

    Scans backward from the end of the file for the last packet that ends a run of
    at least `MIN_VALID_RUN_PACKETS` valid packets (see `_is_plausible_packet`,
    `_is_valid_step` and `_scan_for_valid_end`). A clean file costs about
    2 * `MIN_VALID_RUN_PACKETS` packets of reads, whatever its size. Before
    cutting, it reads the `MIN_VALID_RUN_PACKETS` packets after the cut: if they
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
    first_trodes_timestamp = int(
        _read_packet_fields(packets, slice(0, 1), timestamp_byte, sysclock_byte)[1][0]
    )
    sysclock_bounds_ns = None
    if sysclock_byte:
        creation_ns = system_time_at_creation_ms * 10**6
        sysclock_bounds_ns = (
            creation_ns - SYSCLOCK_MAX_NS_BEFORE_CREATION,
            creation_ns + SYSCLOCK_MAX_NS_AFTER_CREATION,
        )

    # the scan goes past the MAX_GARBAGE_TAIL_FRACTION limit, so that a counter
    # restart that would cut too much is found and reported as one
    run_end = _scan_for_valid_end(
        packets,
        timestamp_byte=timestamp_byte,
        sysclock_byte=sysclock_byte,
        first_trodes_timestamp=first_trodes_timestamp,
        sysclock_bounds_ns=sysclock_bounds_ns,
    )
    if run_end is None:
        raise _too_much_garbage_error(filename, n_packets)
    n_valid = run_end + 1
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


class SpikeGadgetsRawIO(BaseRawIO):
    extensions = ["rec"]
    rawmode = "one-file"

    def __init__(
        self,
        filename: str = "",
        selected_streams: list[str] | str | None = None,
        interpolate_dropped_packets: bool = False,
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
        """
        BaseRawIO.__init__(self)
        self.filename = filename
        self.selected_streams = selected_streams
        self.interpolate_dropped_packets = interpolate_dropped_packets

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
            If the header XML is missing or invalid.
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
            filename=self.filename,
        )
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
            )
            logging.getLogger("convert").warning(
                "%s ends in %d garbage packets; keeping the first %d of %d packets "
                "(%s).",
                self.filename,
                num_packet - num_valid_packet,
                num_valid_packet,
                num_packet,
                self.garbage_tail.describe_last_kept_packet(),
            )

        # create signal channels - parallel lists
        stream_ids = []
        signal_streams = []
        signal_channels = []

        self._mask_channels_ids = {}
        self._mask_channels_bytes = {}
        self._mask_channels_bits = {}  # for digital data

        self.multiplexed_channel_xml = {}  # dictionary from id to channel xml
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

                    num_bytes_offset = device_bytes[device_name] + int(
                        channel.attrib["startByte"]
                    )
                    chan_mask_bytes = np.zeros(packet_size, dtype="bool")
                    chan_mask_bytes[
                        num_bytes_offset : num_bytes_offset + EPHYS_SAMPLE_SIZE_BYTES
                    ] = True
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
        self._mask_streams = {}
        for stream_id, channels_bytes in self._mask_channels_bytes.items():
            mask = np.array(channels_bytes)
            self._mask_channels_bytes[stream_id] = mask
            self._mask_streams[stream_id] = np.any(mask, axis=0)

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

        # initialize systime parameters as empty dict so can check if they have been set in a get_regressed_systime call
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
        channel_indexes: int | np.ndarray | slice | None = None,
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
        channel_indexes : int, np.ndarray, slice or None, optional
            The specific channel(s) to retrieve from the stream. If `None`, retrieves all channels.

        Returns
        -------
        np.ndarray, shape (n_samples, n_channels)
            A NumPy array containing the requested chunk of the analog signal data.
        """
        stream_id = self.header["signal_streams"][stream_index]["id"]

        raw_unit8 = self._raw_memmap[i_start:i_stop]

        num_chan = len(self._mask_channels_bytes[stream_id])
        re_order = None
        if channel_indexes is None:
            # no loop : entire stream mask
            stream_mask = self._mask_streams[stream_id]
        else:
            # accumulate mask
            if isinstance(channel_indexes, slice):
                chan_inds = np.arange(num_chan)[channel_indexes]
            else:
                chan_inds = channel_indexes

                if np.any(np.diff(channel_indexes) < 0):
                    # handle channel are not ordered
                    sorted_channel_indexes = np.sort(channel_indexes)
                    re_order = np.array(
                        [
                            list(sorted_channel_indexes).index(ch)
                            for ch in channel_indexes
                        ]
                    )

            stream_mask = np.zeros(raw_unit8.shape[1], dtype="bool")
            for chan_ind in chan_inds:
                chan_mask = self._mask_channels_bytes[stream_id][chan_ind]
                stream_mask |= chan_mask

        # this copies the data from the memmap into memory
        raw_unit8_mask = raw_unit8[:, stream_mask]
        shape = raw_unit8_mask.shape
        shape = (shape[0], shape[1] // 2)
        # reshape the and retype by view
        raw_unit16 = raw_unit8_mask.reshape(-1).view("int16").reshape(shape)

        if re_order is not None:
            raw_unit16 = raw_unit16[:, re_order]

        if stream_id == "ECU_analog":
            # automatically include the interleaved analog signals:
            analog_multiplexed_data = self.get_analogsignal_multiplexed()[
                i_start:i_stop, :
            ]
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
        if not self.interpolate_dropped_packets:
            # no interpolation
            raw_uint8 = self._raw_memmap[
                i_start:i_stop,
                self._timestamp_byte : self._timestamp_byte + TIMESTAMP_SIZE_BYTES,
            ]
            raw_uint32 = (
                raw_uint8.view("uint8").reshape(-1, 4).view("uint32").reshape(-1)
            )
            return raw_uint32

        if self.interpolate_dropped_packets and self.interpolate_index is None:
            # first call in a interpolation iterator, needs to find the dropped packets
            # has to run through the entire file to find missing packets
            raw_uint8 = self._raw_memmap[
                :, self._timestamp_byte : self._timestamp_byte + TIMESTAMP_SIZE_BYTES
            ]
            raw_uint32 = (
                raw_uint8.view("uint8").reshape(-1, 4).view("uint32").reshape(-1)
            )
            self.interpolate_index = np.where(
                np.diff(raw_uint32) == EXPECTED_TIMESTAMP_DIFF_DROP
            )[
                0
            ]  # find locations of single dropped packets
            self._interpolate_raw_memmap()  # interpolates in the memmap

        # subsequent calls in a interpolation iterator don't remake the interpolated memmap, start here
        if i_stop is None:
            i_stop = self._raw_memmap.shape[0]
        raw_uint8 = self._raw_memmap[
            i_start:i_stop,
            self._timestamp_byte : self._timestamp_byte + TIMESTAMP_SIZE_BYTES,
        ]
        raw_uint32 = raw_uint8.view("uint8").reshape(-1, 4).view("uint32").reshape(-1)
        # add +1 to the inserted locations
        inserted_locations = np.array(self._raw_memmap.inserted_locations) - i_start + 1
        inserted_locations = inserted_locations[
            (inserted_locations >= 0) & (inserted_locations < i_stop - i_start)
        ]
        if len(inserted_locations) != 0:
            raw_uint32[inserted_locations] += 1
        return raw_uint32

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
        raw_uint8 = self._raw_memmap[
            i_start:i_stop,
            self.sysClock_byte : self.sysClock_byte + SYSCLOCK_SIZE_BYTES,
        ]
        raw_uint64 = raw_uint8.view(dtype=np.int64).reshape(-1)
        return raw_uint64

    @functools.lru_cache(maxsize=2)
    def get_analogsignal_multiplexed(
        self, channel_names: list[str] | None = None
    ) -> np.ndarray:
        """Retrieves multiplexed analog signal data.

        If `channel_names` is provided, it retrieves data for the specified channels.
        Otherwise, it fetches all multiplexed channels.

        Parameters
        ----------
        channel_names : list of str, optional
            A list of channel names to retrieve. If `None`, fetches all channels.

        Returns
        -------
        np.ndarray, shape (n_samples, n_channels)
            A NumPy array containing the multiplexed analog signal data.

        Raises
        ------
        ValueError
            If any specified `channel_names` are not found in the file.
        """
        print("compute multiplex cache", self.filename)
        if channel_names is None:
            # read all multiplexed channels
            channel_names = list(self.multiplexed_channel_xml.keys())
        else:
            for ch_name in channel_names:
                if ch_name not in self.multiplexed_channel_xml:
                    raise ValueError(f"Channel name '{ch_name}' not found in file.")

        # because of the encoding scheme, it is easiest to read all the data in sequence
        # one packet at a time
        num_packet = self._raw_memmap.shape[0]
        analog_multiplexed_data = np.empty(
            (num_packet, len(channel_names)), dtype=np.int16
        )

        # precompute the static data offsets
        data_offsets = np.empty((len(channel_names), 3), dtype=int)
        for j, ch_name in enumerate(channel_names):
            ch_xml = self.multiplexed_channel_xml[ch_name]
            data_offsets[j, 0] = int(
                self._multiplexed_byte_start + int(ch_xml.attrib["startByte"])
            )
            data_offsets[j, 1] = int(
                self._multiplexed_byte_start
                + int(ch_xml.attrib["interleavedDataIDByte"])
            )
            data_offsets[j, 2] = int(ch_xml.attrib["interleavedDataIDBit"])
        interleaved_data_id_byte_values = self._raw_memmap[:, data_offsets[:, 1]]
        interleaved_data_id_bit_values = (
            interleaved_data_id_byte_values >> data_offsets[:, 2]
        ) & 1
        # calculate which packets encode for which channel
        initialize_stream_mask = np.logical_or(
            (np.arange(num_packet) == 0)[:, None], interleaved_data_id_bit_values == 1
        )
        # read the data into int16
        data = (
            self._raw_memmap[:, data_offsets[:, 0]].astype(np.int16)
            + self._raw_memmap[:, data_offsets[:, 0] + 1].astype(np.int16)
            * INT_16_CONVERSION
        )
        # initialize the first row
        analog_multiplexed_data[0] = data[0]
        # for packets that do not have an update for a channel, use the previous value
        for i in range(1, num_packet):
            analog_multiplexed_data[i] = np.where(
                initialize_stream_mask[i], data[i], analog_multiplexed_data[i - 1]
            )
        return analog_multiplexed_data

    def get_analogsignal_multiplexed_partial(
        self,
        i_start: int,
        i_stop: int,
        channel_names: list = None,
        padding: int = 30000,
    ) -> np.ndarray:
        """Alternative method to access part of the multiplexed data.
        Not memory efficient for many calls because it reads a buffer chunk before the requested data.
        Better than get_analogsignal_multiplexed when need one call to specific time region

        Parameters
        ----------
        i_start : int
            index start
        i_stop : int
            index stop
        channel_names : list[str], optional
            channels to get, by default None will get all multiplex channels
        padding : int, optional
            how many packets before the desired series to load to ensure every channel receives update before requested,
            by default 30000

        Returns
        -------
        np.ndarray
            multiplex data

        Raises
        ------
        ValueError
            _description_
        """
        print("compute multiplex cache", self.filename)
        if channel_names is None:
            # read all multiplexed channels
            channel_names = list(self.multiplexed_channel_xml.keys())
        else:
            for ch_name in channel_names:
                if ch_name not in self.multiplexed_channel_xml:
                    raise ValueError(f"Channel name '{ch_name}' not found in file.")
        # determine which packets to get from data
        padding = min(padding, i_start)
        i_start = i_start - padding
        if i_stop is None:
            i_stop = self._raw_memmap.shape[0]

        # Make object to hold data
        num_packet = i_stop - i_start
        analog_multiplexed_data = np.empty(
            (num_packet, len(channel_names)), dtype=np.int16
        )

        # precompute the static data offsets
        data_offsets = np.empty((len(channel_names), 3), dtype=int)
        for j, ch_name in enumerate(channel_names):
            ch_xml = self.multiplexed_channel_xml[ch_name]
            data_offsets[j, 0] = int(
                self._multiplexed_byte_start + int(ch_xml.attrib["startByte"])
            )
            data_offsets[j, 1] = int(
                self._multiplexed_byte_start
                + int(ch_xml.attrib["interleavedDataIDByte"])
            )
            data_offsets[j, 2] = int(ch_xml.attrib["interleavedDataIDBit"])
        interleaved_data_id_byte_values = self._raw_memmap[
            i_start:i_stop, data_offsets[:, 1]
        ]
        interleaved_data_id_bit_values = (
            interleaved_data_id_byte_values >> data_offsets[:, 2]
        ) & 1
        # calculate which packets encode for which channel
        initialize_stream_mask = np.logical_or(
            (np.arange(num_packet) == 0)[:, None], interleaved_data_id_bit_values == 1
        )
        # read the data into int16
        data = (
            self._raw_memmap[i_start:i_stop, data_offsets[:, 0]].astype(np.int16)
            + self._raw_memmap[i_start:i_stop, data_offsets[:, 0] + 1].astype(np.int16)
            * INT_16_CONVERSION
        )
        # initialize the first row
        analog_multiplexed_data[0] = data[0]
        # for packets that do not have an update for a channel, use the previous value
        # this method assumes that every channel has an update within the buffer
        for i in range(1, num_packet):
            analog_multiplexed_data[i] = np.where(
                initialize_stream_mask[i], data[i], analog_multiplexed_data[i - 1]
            )
        return analog_multiplexed_data[padding:]

    def get_digitalsignal(
        self, stream_id: int, channel_id: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Retrieves the digital signal changes for a given stream and channel.

        This method returns the timestamps and the change direction (0 to 1 or 1 to 0) for the specified channel in the stream.

        Parameters
        ----------
        stream_id : int
            The ID of the stream to retrieve the signal from.
        channel_id : int
            The ID of the channel within the stream.

        Returns
        -------
        tuple of np.ndarray
            A tuple containing:
            - An array of timestamps when the signal changed.
            - An array of the change direction (0 or 1) for each timestamp.
        """
        # stream_id = self.header["signal_streams"][stream_index]["id"]

        # for now, allow only reading the entire dataset
        i_start = 0
        i_stop = None

        channel_index = -1
        for i, chan_id in enumerate(self._mask_channels_ids[stream_id]):
            if chan_id == channel_id:
                channel_index = i
                break
        assert (
            channel_index >= 0
        ), f"channel_id {channel_id} not found in stream {stream_id}"

        # num_chan = len(self._mask_channels_bytes[stream_id])
        # re_order = None
        # if channel_indexes is None:
        #     # no loop : entire stream mask
        #     stream_mask = self._mask_streams[stream_id]
        # else:
        #     # accumulate mask
        #     if isinstance(channel_indexes, slice):
        #         chan_inds = np.arange(num_chan)[channel_indexes]
        #     else:
        #         chan_inds = channel_indexes

        #         if np.any(np.diff(channel_indexes) < 0):
        #             # handle channel are not ordered
        #             sorted_channel_indexes = np.sort(channel_indexes)
        #             re_order = np.array(
        #                 [
        #                     list(sorted_channel_indexes).index(ch)
        #                     for ch in channel_indexes
        #                 ]
        #             )

        #     stream_mask = np.zeros(raw_packets.shape[1], dtype="bool")
        #     for chan_ind in chan_inds:
        #         chan_mask = self._mask_channels_bytes[stream_id][chan_ind]
        #         stream_mask |= chan_mask

        # this copies the data from the memmap into memory
        byte_mask = self._mask_channels_bytes[stream_id][channel_index]
        raw_packets_masked = self._raw_memmap[i_start:i_stop, byte_mask]

        bit_mask = self._mask_channels_bits[stream_id][channel_index]
        continuous_dio = np.unpackbits(raw_packets_masked, axis=1)[:, bit_mask].reshape(
            -1
        )
        change_dir = np.diff(continuous_dio).astype(
            np.int8
        )  # possible values: [-1, 0, 1]
        change_dir_trim = change_dir[change_dir != 0]  # keeps -1 and 1
        change_dir_trim[change_dir_trim == -1] = 0  # change -1 to 0
        # resulting array has 1 when there is a change from 0 to 1,
        # 0 when there is change from 1 to 0

        # track the timestamps when there is a change from 0 to 1 or 1 to 0
        if self.sysClock_byte:
            timestamps = self.get_regressed_systime(i_start, i_stop)
        else:
            timestamps = self.get_systime_from_trodes_timestamps(i_start, i_stop)
        dio_change_times = timestamps[np.where(change_dir)[0] + 1]

        # insert the first timestamp with the first value
        dio_change_times = np.insert(dio_change_times, 0, timestamps[0])
        change_dir_trim = np.insert(change_dir_trim, 0, continuous_dio[0])

        change_dir_trim = change_dir_trim.astype(np.uint8)

        # if re_order is not None:
        #     raw_unit16 = raw_unit16[:, re_order]

        return dio_change_times, change_dir_trim

    @functools.lru_cache(maxsize=1)
    def get_regressed_systime(
        self, i_start: int, i_stop: int | None = None
    ) -> np.ndarray:
        """
        Retrieves the regressed system time based on the Trodes timestamp and the system clock.

        This method performs a linear regression between the Trodes timestamps and the system clock
        to adjust the timestamps to the system time.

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
        NANOSECONDS_PER_SECOND = 1e9
        # get trodes timestamp values
        trodestime = self.get_analogsignal_timestamps(i_start, i_stop)
        # Convert
        trodestime_index = np.asarray(trodestime, dtype=np.float64)
        if not self.regressed_systime_parameters:
            # get raw systime values
            systime_seconds = self.get_sys_clock(i_start, i_stop)
            # regress
            slope, intercept, _, _, _ = linregress(trodestime_index, systime_seconds)
            self.regressed_systime_parameters = {
                "slope": slope,
                "intercept": intercept,
            }
        else:
            slope = self.regressed_systime_parameters["slope"]
            intercept = self.regressed_systime_parameters["intercept"]
        adjusted_timestamps = intercept + slope * trodestime_index
        return (adjusted_timestamps) / NANOSECONDS_PER_SECOND

    @functools.lru_cache(maxsize=1)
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
        MILLISECONDS_PER_SECOND = 1e3
        # get values
        trodestime = self.get_analogsignal_timestamps(i_start, i_stop)
        initial_time = self.get_analogsignal_timestamps(0, 1)[0]
        return (trodestime - initial_time) * (1.0 / self._sampling_rate) + int(
            self.system_time_at_creation
        ) / MILLISECONDS_PER_SECOND

    def _interpolate_raw_memmap(
        self,
    ):
        # """Interpolates single dropped packets in the analog data."""
        print("Interpolate memmap: ", self.filename)
        self._raw_memmap = InsertedMemmap(self._raw_memmap, self.interpolate_index)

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
        self.mapped_index = np.arange(self._raw_memmap.shape[0])
        self.mapped_index = np.insert(
            self.mapped_index, inserted_index, self.mapped_index[inserted_index]
        )
        self.inserted_locations = inserted_index + np.arange(len(inserted_index))
        self.shape = (self.mapped_index.size, self._raw_memmap.shape[1])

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
        if isinstance(index, int):
            return self.mapped_index[index]
        # if slice object
        elif isinstance(index, slice):
            # see if slice contains inserted values
            if (
                (
                    (index.start is not None)
                    and (index.stop is not None)
                    and np.any(
                        (self.inserted_locations >= index.start)
                        & (self.inserted_locations < index.stop)
                    )
                )
                | (
                    (index.start is None)
                    and (index.stop is not None)
                    and np.any(self.inserted_locations < index.stop)
                )
                | (
                    index.stop is None
                    and (index.start is not None)
                    and np.any(self.inserted_locations > index.start)
                )
                | (
                    index.start is None
                    and index.stop is None
                    and len(self.inserted_locations) > 0
                )
            ):
                # if so, need to use advanced indexing. return list of indeces
                return self.mapped_index[index]
            # if not, return slice object with coordinates adjusted
            else:
                return slice(
                    index.start
                    - np.searchsorted(self.inserted_locations, index.start, "right"),
                    index.stop
                    - np.searchsorted(self.inserted_locations, index.stop, "right"),
                    index.step,
                )
        # if list of indeces
        else:
            return self.mapped_index[index]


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
            The last multiplex state in the previous partial file.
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

        # copy conserved information from parsed_header from full_io
        self.header = full_io.header
        self.system_time_at_creation = full_io.system_time_at_creation
        self.timestamp_at_creation = full_io.timestamp_at_creation
        self._sampling_rate = full_io._sampling_rate
        self.sysClock_byte = full_io.sysClock_byte
        self._timestamp_byte = full_io._timestamp_byte
        self._mask_channels_ids = full_io._mask_channels_ids
        self._mask_channels_bytes = full_io._mask_channels_bytes
        self._mask_channels_bits = full_io._mask_channels_bits
        self.multiplexed_channel_xml = full_io.multiplexed_channel_xml
        self._multiplexed_byte_start = full_io._multiplexed_byte_start
        self._mask_streams = full_io._mask_streams
        self.selected_streams = full_io.selected_streams
        self.garbage_tail = full_io.garbage_tail
        self._generate_minimal_annotations()
        self.regressed_systime_parameters = full_io.regressed_systime_parameters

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
        self._raw_memmap = self._raw_memmap[start_index:stop_index]
        # ensure interpolation
        if self.interpolate_dropped_packets and self.interpolate_index is None:
            raw_uint8 = self._raw_memmap[
                :, self._timestamp_byte : self._timestamp_byte + TIMESTAMP_SIZE_BYTES
            ]
            raw_uint32 = (
                raw_uint8.view("uint8").reshape(-1, 4).view("uint32").reshape(-1)
            )
            self.interpolate_index = np.where(
                np.diff(raw_uint32) == EXPECTED_TIMESTAMP_DIFF_DROP
            )[
                0
            ]  # find locations of single dropped packets
            self._interpolate_raw_memmap()

    @functools.lru_cache(maxsize=2)
    def get_analogsignal_multiplexed(
        self, channel_names: list[str] | None = None
    ) -> np.ndarray:
        """
        Overide of the superclass to use the last state of the previous file segment
        to define the first state of the current file segment.
        """
        print("compute multiplex cache", self.filename)
        if channel_names is None:
            # read all multiplexed channels
            channel_names = list(self.multiplexed_channel_xml.keys())
        else:
            for ch_name in channel_names:
                if ch_name not in self.multiplexed_channel_xml:
                    raise ValueError(f"Channel name '{ch_name}' not found in file.")

        # because of the encoding scheme, it is easiest to read all the data in sequence
        # one packet at a time
        num_packet = self._raw_memmap.shape[0]
        analog_multiplexed_data = np.empty(
            (num_packet, len(channel_names)), dtype=np.int16
        )

        # precompute the static data offsets
        data_offsets = np.empty((len(channel_names), 3), dtype=int)
        for j, ch_name in enumerate(channel_names):
            ch_xml = self.multiplexed_channel_xml[ch_name]
            data_offsets[j, 0] = int(
                self._multiplexed_byte_start + int(ch_xml.attrib["startByte"])
            )
            data_offsets[j, 1] = int(
                self._multiplexed_byte_start
                + int(ch_xml.attrib["interleavedDataIDByte"])
            )
            data_offsets[j, 2] = int(ch_xml.attrib["interleavedDataIDBit"])
        interleaved_data_id_byte_values = self._raw_memmap[:, data_offsets[:, 1]]
        interleaved_data_id_bit_values = (
            interleaved_data_id_byte_values >> data_offsets[:, 2]
        ) & 1
        # calculate which packets encode for which channel
        initialize_stream_mask = np.logical_or(
            (np.arange(num_packet) == 0)[:, None], interleaved_data_id_bit_values == 1
        )
        # read the data into int16
        data = (
            self._raw_memmap[:, data_offsets[:, 0]].astype(np.int16)
            + self._raw_memmap[:, data_offsets[:, 0] + 1].astype(np.int16)
            * INT_16_CONVERSION
        )
        # initialize the first row
        # if no previous state, assume first segment. Default to superclass behavior
        analog_multiplexed_data[0] = data[0]
        if self.previous_multiplex_state is not None:
            # if previous state, use it to initialize elements of first row not updated in that packet
            ind = np.where(initialize_stream_mask[0])[0]
            analog_multiplexed_data[0][ind] = self.previous_multiplex_state[ind]
        # for packets that do not have an update for a channel, use the previous value
        for i in range(1, num_packet):
            analog_multiplexed_data[i] = np.where(
                initialize_stream_mask[i], data[i], analog_multiplexed_data[i - 1]
            )
        return analog_multiplexed_data

    def get_digitalsignal(
        self, stream_id: int, channel_id: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Retrieves the digital signal changes for a given stream and channel.

        This method returns the timestamps and the change direction (0 to 1 or 1 to 0) for the specified channel in the stream.

        Parameters
        ----------
        stream_id : int
            The ID of the stream to retrieve the signal from.
        channel_id : int
            The ID of the channel within the stream.

        Returns
        -------
        tuple of np.ndarray
            A tuple containing:
            - An array of timestamps when the signal changed.
            - An array of the change direction (0 or 1) for each timestamp.
        """
        dio_change_times, change_dir_trim = super().get_digitalsignal(
            stream_id, channel_id
        )
        # clip the setting of the first state
        return dio_change_times[1:], change_dir_trim[1:]
