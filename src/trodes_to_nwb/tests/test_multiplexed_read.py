"""Check the multiplexed analog decode against a packet-by-packet decoder."""

import threading
from xml.etree import ElementTree

import numpy as np
import pytest

from trodes_to_nwb import spike_gadgets_raw_io
from trodes_to_nwb.spike_gadgets_raw_io import (
    InsertedMemmap,
    SpikeGadgetsRawIO,
    SpikeGadgetsRawIOPartial,
)
from trodes_to_nwb.tests.utils import data_path

REC_FILE = data_path / "20230622_sample_01_a1.rec"


def hold_last_sent_value(
    packets: np.ndarray,
    channels: list[tuple[int, int, int]],
    start_values: list[int] | None = None,
) -> np.ndarray:
    """Decode multiplexed channels one packet at a time.

    Parameters
    ----------
    packets : np.ndarray, shape (n_time, packet_bytes)
    channels : list of (start_byte, id_byte, id_bit)
        Where each channel's value and ID bit sit in a packet.
    start_values : list of int, optional
        Each channel's value in the first packet, by default the bytes at its
        position in the first packet. A later packet changes it when the
        channel's ID bit is set.

    Returns
    -------
    np.ndarray, shape (n_time, n_channels)
    """
    if start_values is None:
        start_values = packet_values(packets[0], channels)
    held = np.empty((len(packets), len(channels)), dtype=np.int16)
    current = [int(value) for value in start_values]
    for i, packet in enumerate(packets):
        if i > 0:
            for j, (start_byte, id_byte, id_bit) in enumerate(channels):
                if (int(packet[id_byte]) >> id_bit) & 1:
                    current[j] = int16_at(packet, start_byte)
        held[i] = current
    return held


def int16_at(packet: np.ndarray, start_byte: int) -> int:
    """The little-endian int16 in a packet's two bytes from `start_byte`."""
    return int.from_bytes(
        packet[start_byte : start_byte + 2].tobytes(), "little", signed=True
    )


def packet_values(packet: np.ndarray, channels: list[tuple[int, int, int]]) -> list:
    """The int16 at each channel's position in one packet."""
    return [int16_at(packet, start) for start, _, _ in channels]


def channel_positions(io: SpikeGadgetsRawIO, names: list[str]) -> list:
    """(start_byte, id_byte, id_bit) of each named channel, from the header."""
    return [
        (
            io._multiplexed_byte_start
            + int(io.multiplexed_channel_xml[name].attrib["startByte"]),
            io._multiplexed_byte_start
            + int(io.multiplexed_channel_xml[name].attrib["interleavedDataIDByte"]),
            int(io.multiplexed_channel_xml[name].attrib["interleavedDataIDBit"]),
        )
        for name in names
    ]


# value bytes at 2-3 are shared by two channels, as in real headers
SYNTHETIC_CHANNELS = {
    "shared_a": (2, 0, 0),
    "shared_b": (2, 0, 1),
    "second_id_byte": (4, 1, 7),
    "never_sent": (6, 1, 0),
    "always_sent": (8, 1, 3),
}
SYNTHETIC_NAMES = list(SYNTHETIC_CHANNELS)
SYNTHETIC_POSITIONS = list(SYNTHETIC_CHANNELS.values())


def synthetic_io(
    packets: np.ndarray,
    channels: dict[str, tuple[int, int, int]] = SYNTHETIC_CHANNELS,
) -> SpikeGadgetsRawIO:
    """A reader over in-memory packets with the given multiplexed channels."""
    io = SpikeGadgetsRawIO(filename="synthetic.rec")
    io._raw_memmap = packets
    io._multiplexed_byte_start = 0
    io.multiplexed_channel_xml = {
        name: ElementTree.Element(
            "Channel",
            startByte=str(start_byte),
            interleavedDataIDByte=str(id_byte),
            interleavedDataIDBit=str(id_bit),
        )
        for name, (start_byte, id_byte, id_bit) in channels.items()
    }
    return io


def synthetic_packets(n_packets: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    packets = rng.integers(0, 256, size=(n_packets, 12), dtype=np.uint8)
    # sparse ID bits, except one channel sent in every packet and one never sent
    packets[:, 0] = rng.choice([0, 1, 2], size=n_packets, p=[0.9, 0.05, 0.05])
    packets[:, 1] = (rng.random(n_packets) < 0.1) * 0x80 + 0x08
    return packets


@pytest.fixture(scope="module")
def raw_io() -> SpikeGadgetsRawIO:
    io = SpikeGadgetsRawIO(filename=str(REC_FILE))
    io.parse_header()
    return io


@pytest.fixture(scope="module")
def raw_io_expected(raw_io) -> np.ndarray:
    """The whole file's multiplexed channels, decoded packet by packet."""
    channels = channel_positions(raw_io, list(raw_io.multiplexed_channel_xml))
    packets = np.asarray(raw_io._raw_memmap)
    return hold_last_sent_value(packets, channels)


def test_multiplexed_matches_packet_decode(raw_io, raw_io_expected):
    decoded = raw_io.get_analogsignal_multiplexed()
    assert decoded.dtype == np.int16
    # the sample file carries real sensor values, not a constant
    assert len(np.unique(raw_io_expected[:, 0])) > 100
    np.testing.assert_array_equal(decoded, raw_io_expected)


def test_multiplexed_channel_names_select_and_order_columns(raw_io, raw_io_expected):
    names = list(raw_io.multiplexed_channel_xml)
    picked = [names[4], names[0], names[2]]
    np.testing.assert_array_equal(
        raw_io.get_analogsignal_multiplexed(picked),
        raw_io_expected[:, [4, 0, 2]],
    )
    with pytest.raises(ValueError, match="not found in file"):
        raw_io.get_analogsignal_multiplexed(["not_a_channel"])


@pytest.mark.parametrize(
    ("i_start", "i_stop"),
    [(0, 1), (0, 5000), (299, 301), (12345, 123456), (-1000, None), (None, None)],
)
def test_ecu_analog_chunk_includes_multiplexed_range(
    raw_io, raw_io_expected, i_start, i_stop
):
    stream_index = raw_io.get_stream_index_from_id("ECU_analog")
    chunk = raw_io.get_analogsignal_chunk(
        block_index=0,
        seg_index=0,
        i_start=i_start,
        i_stop=i_stop,
        stream_index=stream_index,
    )
    n_multiplexed = len(raw_io.multiplexed_channel_xml)
    np.testing.assert_array_equal(
        chunk[:, -n_multiplexed:], raw_io_expected[i_start:i_stop]
    )


@pytest.mark.parametrize(
    ("i_start", "i_stop", "padding"),
    [(50000, 50010, 30000), (10, 500, 30000), (70000, None, 100), (1234, 9999, 0)],
)
def test_multiplexed_partial_decodes_from_the_padding(raw_io, i_start, i_stop, padding):
    channels = channel_positions(raw_io, list(raw_io.multiplexed_channel_xml))
    decode_start = i_start - min(padding, i_start)
    packets = np.asarray(raw_io._raw_memmap[decode_start:i_stop])
    expected = hold_last_sent_value(packets, channels)[i_start - decode_start :]
    np.testing.assert_array_equal(
        raw_io.get_analogsignal_multiplexed_partial(i_start, i_stop, padding=padding),
        expected,
    )


@pytest.mark.parametrize("start_on_sent_packet", [False, True])
def test_partial_file_starts_from_previous_state(
    raw_io, raw_io_expected, start_on_sent_packet
):
    start, stop = 100_000, 160_000
    names = list(raw_io.multiplexed_channel_xml)
    channels = channel_positions(raw_io, names)
    if start_on_sent_packet:
        # a value sent in the part's first packet does not replace the previous state
        _, id_byte, id_bit = channels[0]
        sent = (np.asarray(raw_io._raw_memmap[start:stop, id_byte]) >> id_bit) & 1
        start += int(np.argmax(sent))
        assert sent.any()
    previous_state = np.arange(1, len(names) + 1, dtype=np.int16) * 1000
    part = SpikeGadgetsRawIOPartial(
        raw_io,
        start_index=start,
        stop_index=stop,
        previous_multiplex_state=previous_state,
    )
    expected = hold_last_sent_value(
        np.asarray(raw_io._raw_memmap[start:stop]), channels, previous_state
    )
    # the previous state is replaced as soon as a channel is sent
    assert not np.array_equal(expected[-1, :6], previous_state[:6])
    np.testing.assert_array_equal(part.get_analogsignal_multiplexed(), expected)
    np.testing.assert_array_equal(
        part.get_analogsignal_multiplexed([names[5], names[1]]), expected[:, [5, 1]]
    )

    # without a previous state the part starts from its own first packet
    first_part = SpikeGadgetsRawIOPartial(raw_io, start_index=0, stop_index=start)
    np.testing.assert_array_equal(
        first_part.get_analogsignal_multiplexed(), raw_io_expected[:start]
    )


@pytest.mark.parametrize("block_packets", [7, 64, 2**20])
@pytest.mark.parametrize("seed", [0, 1])
def test_synthetic_packets_match_packet_decode(monkeypatch, block_packets, seed):
    # blocks smaller than the data, so that updates are joined across blocks
    monkeypatch.setattr(
        spike_gadgets_raw_io, "MULTIPLEXED_BLOCK_PACKETS", block_packets
    )
    packets = synthetic_packets(500, seed)
    io = synthetic_io(packets)
    expected = hold_last_sent_value(packets, SYNTHETIC_POSITIONS)
    # the cases the synthetic packets are built to hold
    assert np.all(np.diff(expected[:, SYNTHETIC_NAMES.index("never_sent")]) == 0)
    assert len(np.unique(expected[:, SYNTHETIC_NAMES.index("always_sent")])) > 400
    assert len(np.unique(expected[:, SYNTHETIC_NAMES.index("shared_a")])) > 10

    np.testing.assert_array_equal(io.get_analogsignal_multiplexed(), expected)
    for i_start, i_stop in [(0, 0), (0, 1), (3, 4), (17, 333), (499, 500), (250, 9999)]:
        np.testing.assert_array_equal(
            io.get_analogsignal_multiplexed(i_start=i_start, i_stop=i_stop),
            expected[i_start:i_stop],
        )


def test_synthetic_interpolated_packets_match_packet_decode(monkeypatch):
    monkeypatch.setattr(spike_gadgets_raw_io, "MULTIPLEXED_BLOCK_PACKETS", 64)
    raw = synthetic_packets(500, seed=4)
    # a filled-in packet lands on each block boundary from 64 to 448, and one
    # lands inside a block
    inserted_index = np.array([64, 127, 190, 253, 316, 379, 442, 450])
    inserted = InsertedMemmap(raw, inserted_index)
    boundaries = np.arange(64, 500, 64)
    assert set(boundaries) < set(inserted.inserted_locations)
    packets = np.insert(raw, inserted_index, raw[inserted_index], axis=0)
    io = synthetic_io(inserted)
    expected = hold_last_sent_value(packets, SYNTHETIC_POSITIONS)
    # the packet before each boundary carries a new value for this channel
    always_sent = SYNTHETIC_NAMES.index("always_sent")
    assert np.all(
        expected[boundaries - 1, always_sent] != expected[boundaries - 2, always_sent]
    )
    np.testing.assert_array_equal(io.get_analogsignal_multiplexed(), expected)


def test_decode_after_dropped_packets_are_filled_in():
    raw = synthetic_packets(500, seed=6)
    io = synthetic_io(raw)
    np.testing.assert_array_equal(
        io.get_analogsignal_multiplexed(),
        hold_last_sent_value(raw, SYNTHETIC_POSITIONS),
    )
    # reading timestamps with interpolation on fills in dropped packets after
    # the first decode; the next decode follows the filled-in packets
    io.interpolate_index = np.array([100, 300])
    io._interpolate_raw_memmap()
    packets = np.insert(raw, [100, 300], raw[[100, 300]], axis=0)
    np.testing.assert_array_equal(
        io.get_analogsignal_multiplexed(),
        hold_last_sent_value(packets, SYNTHETIC_POSITIONS),
    )


def test_synthetic_partial_starts_from_the_first_padding_packet():
    packets = synthetic_packets(500, seed=3)
    io = synthetic_io(packets)
    never_sent = SYNTHETIC_NAMES.index("never_sent")
    # the channel that is never sent reads as the bytes of packet 250, not packet 0
    assert packet_values(packets[250], SYNTHETIC_POSITIONS)[never_sent] != (
        packet_values(packets[0], SYNTHETIC_POSITIONS)[never_sent]
    )
    expected = hold_last_sent_value(
        packets[250:400],
        SYNTHETIC_POSITIONS,
        packet_values(packets[250], SYNTHETIC_POSITIONS),
    )[50:]
    np.testing.assert_array_equal(
        io.get_analogsignal_multiplexed_partial(300, 400, padding=50), expected
    )


def test_negative_padding_raises():
    io = synthetic_io(synthetic_packets(50, seed=7))
    with pytest.raises(ValueError, match="padding"):
        io.get_analogsignal_multiplexed_partial(20, 30, padding=-1)


@pytest.mark.parametrize(
    "channel",
    [(11, 0, 0), (12, 0, 0), (2, 12, 0), (2, 0, 8), (2, 0, -1), (-1, 0, 0)],
    ids=["value_past_end", "value_after_end", "id_byte", "bit_8", "bit_-1", "neg"],
)
def test_channel_outside_the_packet_raises(channel):
    # 12-byte packets: the value's two bytes, the ID byte and bit must fit
    io = synthetic_io(synthetic_packets(50, seed=8), {"bad": channel})
    with pytest.raises(ValueError, match="synthetic.rec.*'bad'"):
        io.get_analogsignal_multiplexed()


def test_value_sent_in_first_packet_is_kept():
    packets = np.zeros((6, 4), dtype=np.uint8)
    packets[0] = [1, 0, 0x34, 0x12]  # ID bit set in the first packet
    packets[3] = [1, 0, 0xFF, 0xFF]
    packets[4] = [0, 0, 0x99, 0x99]  # not sent: these bytes are not a value
    io = synthetic_io(packets, {"channel": (2, 0, 0)})
    np.testing.assert_array_equal(
        io.get_analogsignal_multiplexed()[:, 0],
        [0x1234, 0x1234, 0x1234, -1, -1, -1],
    )


class CountingPackets:
    """Packets that count how many rows are read from them."""

    def __init__(self, packets: np.ndarray):
        self.packets = packets
        self.shape = packets.shape
        self.rows_read = 0

    def __getitem__(self, index):
        rows = self.packets[index]
        self.rows_read += rows.shape[0] if rows.ndim == 2 else 1
        return rows


def test_packets_are_scanned_once_for_any_number_of_reads():
    packets = synthetic_packets(3000, seed=2)
    io = synthetic_io(CountingPackets(packets))
    expected = hold_last_sent_value(packets, SYNTHETIC_POSITIONS)
    # 30 reads of different ranges
    for i_start in range(0, 3000, 100):
        np.testing.assert_array_equal(
            io.get_analogsignal_multiplexed(i_start=i_start, i_stop=i_start + 100),
            expected[i_start : i_start + 100],
        )
    # one scan of the packets, plus the first packet for each read's start values
    assert io._raw_memmap.rows_read == 3000 + 30


class WaitingPackets:
    """Packets whose block reads wait until `release` is set."""

    def __init__(self, packets: np.ndarray, release: threading.Event):
        self.packets = packets
        self.shape = packets.shape
        self.release = release
        self.waiting = threading.Event()

    def __getitem__(self, index):
        if isinstance(index, slice):
            self.waiting.set()
            self.release.wait(timeout=30)
        return self.packets[index]


def test_readers_scan_their_files_at_the_same_time():
    packets = synthetic_packets(500, seed=5)
    other_done = threading.Event()
    waiting_packets = WaitingPackets(packets, release=other_done)
    waiting = synthetic_io(waiting_packets)
    other = synthetic_io(packets.copy())
    results = {}

    def read(name, io, done=None):
        results[name] = io.get_analogsignal_multiplexed()
        if done is not None:
            done.set()

    first = threading.Thread(target=read, args=("waiting", waiting))
    second = threading.Thread(target=read, args=("other", other, other_done))
    first.start()
    try:
        assert waiting_packets.waiting.wait(timeout=10)
        second.start()
        # one reader in the middle of its scan does not hold up another's
        finished_while_waiting = other_done.wait(timeout=10)
    finally:
        other_done.set()
        first.join()
        if second.is_alive():
            second.join()
    assert finished_while_waiting
    np.testing.assert_array_equal(results["waiting"], results["other"])


@pytest.mark.parametrize("block_packets", [7, 10**6])
@pytest.mark.parametrize(
    "names", [["second_id_byte"], ["always_sent"], ["shared_a", "shared_a"]]
)
def test_sent_values_are_those_of_the_flagged_packets(
    monkeypatch, block_packets, names
):
    """Only the packets that carry a new value, the first packet included."""
    monkeypatch.setattr(
        spike_gadgets_raw_io, "MULTIPLEXED_BLOCK_PACKETS", block_packets
    )
    packets = synthetic_packets(500, seed=1)
    packets[0, :2] = 0x01, 0x88  # the first packet carries values too
    positions = [SYNTHETIC_CHANNELS[name] for name in names]
    _, id_byte, id_bit = positions[0]
    sent = [i for i, p in enumerate(packets) if (int(p[id_byte]) >> id_bit) & 1]

    rows, values = synthetic_io(packets).get_sent_multiplexed_values(names)

    np.testing.assert_array_equal(rows, sent)
    assert values.dtype == np.int16
    np.testing.assert_array_equal(
        values, [packet_values(packets[i], positions) for i in sent]
    )


def test_sent_values_of_a_channel_that_is_never_sent():
    io = synthetic_io(synthetic_packets(500, seed=1))
    rows, values = io.get_sent_multiplexed_values(["never_sent", "never_sent"])
    assert (rows.shape, values.shape) == ((0,), (0, 2))


def test_sent_values_need_channels_sent_together():
    io = synthetic_io(synthetic_packets(500, seed=1))
    with pytest.raises(ValueError, match=r"synthetic\.rec.*shared_a.*shared_b"):
        io.get_sent_multiplexed_values(["shared_a", "shared_b"])
    with pytest.raises(ValueError, match="'not_a_channel' not found"):
        io.get_sent_multiplexed_values(["not_a_channel"])
