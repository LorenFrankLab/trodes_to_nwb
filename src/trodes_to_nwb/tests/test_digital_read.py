"""Check the DIO read against the packet bytes, decoded one channel at a time."""

import threading

import numpy as np
import pytest

from trodes_to_nwb import spike_gadgets_raw_io
from trodes_to_nwb.convert_rec_header import read_header
from trodes_to_nwb.spike_gadgets_raw_io import (
    InsertedMemmap,
    SpikeGadgetsRawIO,
    SpikeGadgetsRawIOPartial,
)
from trodes_to_nwb.tests.utils import data_path, open_rec

REC_FILE = data_path / "20230622_sample_01_a1.rec"


def header_digital_channels(rec_file) -> dict[str, dict[str, tuple[int, int]]]:
    """(byte, bit) of every digital channel in a packet, by stream and channel id.

    Read from the header: a packet is one sync byte followed by each device's bytes
    in header order.
    """
    channels = {}
    device_start = 1
    for device in read_header(rec_file).find("HardwareConfiguration"):
        for channel in device:
            if channel.attrib["dataType"] == "digital":
                channels.setdefault(device.attrib["name"] + "_digital", {})[
                    channel.attrib["id"]
                ] = (
                    device_start + int(channel.attrib["startByte"]),
                    int(channel.attrib["bit"]),
                )
        device_start += int(device.attrib["numBytes"])
    return channels


def state_changes(
    packets: np.ndarray, byte: int, bit: int
) -> tuple[np.ndarray, np.ndarray]:
    """One channel's state in the first packet, then each packet where it changes.

    Returns
    -------
    tuple of np.ndarray
        Packet indices, shape (n_changes + 1,), and the state from each of those
        packets on, shape (n_changes + 1,).
    """
    state = (packets[:, byte] >> bit) & 1
    changed = np.flatnonzero(state[1:] != state[:-1]) + 1
    changed = np.concatenate(([0], changed))
    return changed, state[changed]


def assert_signals_match_packets(
    signals, channels, packets: np.ndarray, timestamps: np.ndarray, first: int = 0
) -> list[int]:
    """Check each channel's times and states against its bit in the packets.

    Parameters
    ----------
    signals : list of tuple of np.ndarray
        (times, states) of each channel, as `get_digitalsignals` returns them.
    channels : iterable of tuple of int
        (byte, bit) of each channel, in the order of `signals`.
    packets : np.ndarray, shape (n_packets, n_bytes)
    timestamps : np.ndarray, shape (n_packets,)
        Time of each packet.
    first : int
        Number of leading entries the reader leaves out: 1 for a partial reader.

    Returns
    -------
    list of int
        Number of entries for each channel, counting the first packet.
    """
    channels = list(channels)
    assert len(signals) == len(channels)
    lengths = []
    for (times, states), (byte, bit) in zip(signals, channels, strict=True):
        expected_packets, expected_states = state_changes(packets, byte, bit)
        np.testing.assert_array_equal(states, expected_states[first:])
        np.testing.assert_array_equal(times, timestamps[expected_packets[first:]])
        assert states.dtype == np.uint8
        assert times.dtype == np.float64
        lengths.append(len(expected_packets))
    return lengths


@pytest.fixture(scope="module")
def raw_io() -> SpikeGadgetsRawIO:
    io = SpikeGadgetsRawIO(filename=str(REC_FILE))
    io.parse_header()
    return io


@pytest.fixture(scope="module")
def packets(raw_io) -> np.ndarray:
    return np.asarray(raw_io._raw_memmap)


@pytest.mark.parametrize("stream_id", ["ECU_digital", "Controller_DIO_digital"])
def test_digitalsignals_match_packet_bytes(raw_io, packets, stream_id):
    channels = header_digital_channels(REC_FILE)[stream_id]
    assert list(channels) == raw_io._mask_channels_ids[stream_id]
    timestamps = raw_io.get_regressed_systime(0, None)

    signals = raw_io.get_digitalsignals(stream_id, list(channels))

    lengths = assert_signals_match_packets(
        signals, channels.values(), packets, timestamps
    )
    if stream_id == "ECU_digital":
        # the sample file has channels that change and channels that never do
        assert sum(lengths) - len(lengths) > 500
        assert min(lengths) == 1


def test_digitalsignals_follow_the_requested_channels(raw_io):
    stream_id = "ECU_digital"
    channel_ids = raw_io._mask_channels_ids[stream_id]
    every = raw_io.get_digitalsignals(stream_id, channel_ids)
    busiest = int(np.argmax([len(states) for _, states in every]))
    channel_bytes = [
        byte for byte, _ in header_digital_channels(REC_FILE)[stream_id].values()
    ]
    same_byte = next(
        i
        for i, byte in enumerate(channel_bytes)
        if byte == channel_bytes[busiest] and i != busiest
    )
    # out of header order, with a repeat, and channels that share a byte
    picked = [same_byte, busiest, 0, busiest]

    signals = raw_io.get_digitalsignals(stream_id, [channel_ids[i] for i in picked])

    for (times, states), i in zip(signals, picked, strict=True):
        np.testing.assert_array_equal(times, every[i][0])
        np.testing.assert_array_equal(states, every[i][1])
    times, states = raw_io.get_digitalsignal(stream_id, channel_ids[busiest])
    np.testing.assert_array_equal(times, every[busiest][0])
    np.testing.assert_array_equal(states, every[busiest][1])


def test_part_of_a_reader_that_is_not_fitted(raw_io):
    """The part gets the fit of the whole file."""
    io = open_rec(REC_FILE)
    part = SpikeGadgetsRawIOPartial(io, start_index=50_000, stop_index=60_000)
    np.testing.assert_array_equal(
        part.get_regressed_systime(0, None),
        raw_io.get_regressed_systime(50_000, 60_000),
    )


def test_unknown_digital_channel_raises(raw_io):
    with pytest.raises(AssertionError, match="not_a_channel not found"):
        raw_io.get_digitalsignals("ECU_digital", ["ECU_Din1", "not_a_channel"])


def test_analog_channel_raises(raw_io):
    # an analog channel has no single bit to read
    with pytest.raises(ValueError, match="ECU_Ain1 .*20230622_sample_01_a1.rec"):
        raw_io.get_digitalsignals("ECU_analog", ["ECU_Ain1"])


def test_partial_file_leaves_out_the_first_state(raw_io, packets):
    start, stop = 50_000, 250_000
    stream_id = "ECU_digital"
    channels = header_digital_channels(REC_FILE)[stream_id]
    raw_io.get_regressed_systime(0, None)  # the fit a partial file inherits
    part = SpikeGadgetsRawIOPartial(raw_io, start_index=start, stop_index=stop)
    timestamps = part.get_regressed_systime(0, None)

    signals = part.get_digitalsignals(stream_id, list(channels))

    lengths = assert_signals_match_packets(
        signals, channels.values(), packets[start:stop], timestamps, first=1
    )
    assert sum(lengths) - len(lengths) > 100
    times, states = part.get_digitalsignal(stream_id, list(channels)[0])
    np.testing.assert_array_equal(states, signals[0][1])


class CountingPackets:
    """Packets that count how many rows and bytes are read from them."""

    def __init__(self, packets: np.ndarray):
        self.packets = packets
        self.shape = packets.shape
        self.rows_read = 0
        self.bytes_read = 0
        self._lock = threading.Lock()

    def __getitem__(self, index):
        rows = self.packets[index]
        with self._lock:
            self.rows_read += rows.shape[0] if rows.ndim == 2 else 1
            self.bytes_read += rows.nbytes
        return rows


# (byte, bit): three channels share byte 1, one is alone in byte 3
SYNTHETIC_CHANNELS = {"a": (1, 0), "b": (1, 7), "c": (1, 3), "d": (3, 5)}
# bytes 1 to 3 of each packet: the span that holds the channels
SYNTHETIC_BYTES_PER_PACKET = 3


def synthetic_io(packets, n_read_threads: int = 1) -> SpikeGadgetsRawIO:
    """A reader over in-memory packets, timed by packet index."""
    io = SpikeGadgetsRawIO(filename="synthetic.rec", n_read_threads=n_read_threads)
    io._raw_memmap = packets
    io.sysClock_byte = False
    io.packet_times = lambda rows: rows.astype(np.float64)
    io._mask_channels_ids = {"digital": list(SYNTHETIC_CHANNELS)}
    io._mask_channels_bytes = {"digital": []}
    io._mask_channels_bits = {"digital": []}
    for byte, bit in SYNTHETIC_CHANNELS.values():
        byte_mask = np.zeros(packets.shape[1], dtype=bool)
        byte_mask[byte] = True
        io._mask_channels_bytes["digital"].append(byte_mask)
        # as the header parser stores it: most significant bit first
        io._mask_channels_bits["digital"].append(np.flip(np.arange(8) == bit))
    return io


def synthetic_packets() -> np.ndarray:
    """500 packets of 4 bytes, shape (500, 4), with changes in the channel bytes."""
    rng = np.random.default_rng(0)
    packets = np.zeros((500, 4), dtype=np.uint8)
    # byte 1: mostly constant with scattered changes; byte 3: changes nearly every packet
    packets[:, 1] = np.repeat(rng.integers(0, 256, 50, dtype=np.uint8), 10)
    packets[:, 3] = rng.integers(0, 256, 500, dtype=np.uint8)
    # changes in the second and the last packet, and on both sides of a block edge
    packets[1, 1] ^= 0x01
    packets[63:65, 1] ^= 0x80
    packets[-1, 1] ^= 0x08
    return packets


@pytest.mark.parametrize("n_read_threads", [1, 4])
@pytest.mark.parametrize("block_packets", [1, 7, 64, 2**20])
def test_synthetic_packets_match_packet_bytes(
    monkeypatch, block_packets, n_read_threads
):
    # blocks smaller than the data, so that changes fall on block edges
    monkeypatch.setattr(spike_gadgets_raw_io, "DIGITAL_BLOCK_PACKETS", block_packets)
    packets = synthetic_packets()
    counting = CountingPackets(packets)
    io = synthetic_io(counting, n_read_threads)

    signals = io.get_digitalsignals("digital", list(SYNTHETIC_CHANNELS))

    lengths = assert_signals_match_packets(
        signals, SYNTHETIC_CHANNELS.values(), packets, np.arange(500, dtype=float)
    )
    assert min(lengths) > 10
    # every channel comes from one read of the packets, of the span of channel
    # bytes; each block but the first also reads the packet before it
    rows_read = 500 + len(range(block_packets, 500, block_packets))
    assert counting.rows_read == rows_read
    assert counting.bytes_read == rows_read * SYNTHETIC_BYTES_PER_PACKET


@pytest.mark.parametrize("block_packets", [7, 64, 2**20])
def test_synthetic_packets_with_inserted_packets(monkeypatch, block_packets):
    """A reader that fills in dropped packets also reads only the channel byte span."""
    monkeypatch.setattr(spike_gadgets_raw_io, "DIGITAL_BLOCK_PACKETS", block_packets)
    packets = synthetic_packets()
    # inserted at packets 100 and 251, inside blocks
    inserted_index = np.array([100, 250])
    filled = np.insert(packets, inserted_index, packets[inserted_index], axis=0)
    counting = CountingPackets(packets)
    io = synthetic_io(InsertedMemmap(counting, inserted_index))

    signals = io.get_digitalsignals("digital", list(SYNTHETIC_CHANNELS))

    assert_signals_match_packets(
        signals,
        SYNTHETIC_CHANNELS.values(),
        filled,
        np.arange(filled.shape[0], dtype=float),
    )
    n_filled = filled.shape[0]
    rows_read = n_filled + len(range(block_packets, n_filled, block_packets))
    assert counting.rows_read == rows_read
    assert counting.bytes_read == rows_read * SYNTHETIC_BYTES_PER_PACKET


def test_requested_threads_read_blocks_at_the_same_time(monkeypatch):
    monkeypatch.setattr(spike_gadgets_raw_io, "DIGITAL_BLOCK_PACKETS", 100)
    packets = synthetic_packets()
    # passes only when two of the four blocks after the first are read at once
    together = threading.Barrier(2, timeout=5)

    class WaitingPackets(CountingPackets):
        def __getitem__(self, index):
            if index[0].start > 0:
                together.wait()
            return super().__getitem__(index)

    io = synthetic_io(WaitingPackets(packets), n_read_threads=2)

    signals = io.get_digitalsignals("digital", list(SYNTHETIC_CHANNELS))

    assert_signals_match_packets(
        signals, SYNTHETIC_CHANNELS.values(), packets, np.arange(500, dtype=float)
    )


def test_no_channels_read_nothing():
    counting = CountingPackets(synthetic_packets())
    io = synthetic_io(counting)

    assert io.get_digitalsignals("digital", []) == []
    assert counting.rows_read == 0


def test_only_the_times_of_changes_are_computed(raw_io, monkeypatch):
    """Not those of every packet, which would take 8 bytes for each."""
    channel_ids = raw_io._mask_channels_ids["ECU_digital"]
    n_computed = []
    packet_times = raw_io.packet_times

    def recording_packet_times(rows):
        n_computed.append(len(rows))
        return packet_times(rows)

    monkeypatch.setattr(raw_io, "packet_times", recording_packet_times)

    signals = raw_io.get_digitalsignals("ECU_digital", channel_ids)

    assert n_computed == [len(times) for times, _ in signals]


def test_a_file_without_packets_raises(tmp_path):
    """Its channels have no state to start from, so none is returned as empty."""
    header = REC_FILE.read_bytes()[: 2**20].split(b"</Configuration>")[0]
    path = tmp_path / "empty.rec"
    path.write_bytes(header + b"</Configuration>\n")
    io = SpikeGadgetsRawIO(filename=path)
    io.parse_header()
    stream_id, channels = next(iter(header_digital_channels(REC_FILE).items()))
    with pytest.raises(ValueError, match=r"empty\.rec has no packets"):
        io.get_digitalsignals(stream_id, list(channels))


@pytest.mark.parametrize("n_threads", [1, 3])
def test_a_block_that_cannot_be_read_raises(n_threads):
    """Its changes would otherwise be missing without notice."""

    def read_block(rows: slice) -> None:
        if rows.start == 20:
            raise OSError("cannot be read")

    with pytest.raises(OSError, match="cannot be read"):
        spike_gadgets_raw_io._map_blocks(read_block, 45, 10, n_threads)
