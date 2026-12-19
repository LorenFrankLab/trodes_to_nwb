"""Check the analog read path against the packet bytes, decoded independently."""

import re

import numpy as np
import pytest

from trodes_to_nwb.convert_ephys import (
    DEFAULT_CHUNK_MAX_CHANNEL_DIM,
    DEFAULT_CHUNK_TIME_DIM,
    RecFileDataChunkIterator,
    _scale_to_int16,
)
from trodes_to_nwb.spike_gadgets_raw_io import InsertedMemmap, SpikeGadgetsRawIO
from trodes_to_nwb.tests.utils import data_path

REC_FILES = [
    data_path / "20230622_sample_01_a1.rec",
    data_path / "20230622_sample_02_a1.rec",
]


@pytest.fixture(scope="module")
def raw_io() -> SpikeGadgetsRawIO:
    io = SpikeGadgetsRawIO(filename=str(REC_FILES[0]))
    io.parse_header()
    return io


def decode_channels(
    packets: np.ndarray, byte_masks: np.ndarray, channels: np.ndarray
) -> np.ndarray:
    """Decode little-endian int16 samples one channel at a time.

    Parameters
    ----------
    packets : np.ndarray, shape (n_time, packet_bytes)
    byte_masks : np.ndarray, shape (n_stream_channels, packet_bytes)
        True at the two bytes of each channel.
    channels : np.ndarray, shape (n_channels,)
        Stream channel indices, in output column order.

    Returns
    -------
    np.ndarray, shape (n_time, n_channels)
    """
    decoded = np.empty((packets.shape[0], len(channels)), dtype=np.int16)
    for column, channel in enumerate(channels):
        low_byte, high_byte = np.flatnonzero(byte_masks[channel])
        samples = packets[:, low_byte].astype(np.uint16) | (
            packets[:, high_byte].astype(np.uint16) << 8
        )
        decoded[:, column] = samples.view(np.int16)
    return decoded


def channel_selections(n_channels: int) -> dict:
    rng = np.random.default_rng(0)
    return {
        "all": None,
        "slice": slice(1, n_channels - 1),
        "sorted": np.arange(n_channels)[::3],
        "unsorted": rng.permutation(n_channels)[: n_channels // 2],
        "all_unsorted": rng.permutation(n_channels),
        "single": np.array([n_channels // 2]),
        # neo passes an empty channel_ids list on as an empty float array
        "empty": np.array([]),
    }


@pytest.mark.parametrize("stream_id", ["trodes", "ECU_analog"])
@pytest.mark.parametrize(
    "selection",
    ["all", "slice", "sorted", "unsorted", "all_unsorted", "single", "empty"],
)
def test_get_analogsignal_chunk_matches_packet_bytes(raw_io, stream_id, selection):
    stream_index = raw_io.get_stream_index_from_id(stream_id)
    n_channels = raw_io.signal_channels_count(stream_index=stream_index)
    channel_indexes = channel_selections(n_channels)[selection]
    i_start, i_stop = 1000, 6000

    chunk = raw_io._get_analogsignal_chunk(
        0, 0, i_start, i_stop, stream_index, channel_indexes
    )

    if channel_indexes is None:
        channels = np.arange(n_channels)
    elif isinstance(channel_indexes, slice):
        channels = np.arange(n_channels)[channel_indexes]
    else:
        channels = channel_indexes.astype(int)
    expected = decode_channels(
        np.asarray(raw_io._raw_memmap[i_start:i_stop]),
        raw_io._mask_channels_bytes[stream_id],
        channels,
    )
    assert chunk.dtype == np.int16
    # the ECU_analog stream appends the multiplexed channels after the requested ones
    np.testing.assert_array_equal(chunk[:, : len(channels)], expected)
    if stream_id == "ECU_analog":
        np.testing.assert_array_equal(
            chunk[:, len(channels) :],
            raw_io.get_analogsignal_multiplexed()[i_start:i_stop],
        )
    else:
        assert chunk.shape == expected.shape


@pytest.mark.parametrize("stream_id", ["Controller_DIO_digital", "ECU_digital"])
def test_get_analogsignal_chunk_rejects_digital_stream(raw_io, stream_id):
    stream_index = raw_io.get_stream_index_from_id(stream_id)
    with pytest.raises(ValueError, match=f"{stream_id} is a digital stream"):
        raw_io._get_analogsignal_chunk(0, 0, 0, 10, stream_index, None)


@pytest.mark.parametrize(
    "channel, start_byte, message",
    [
        # the sample's ECU device has 32 bytes; ECU_Aout4 already uses the last two
        ("ECU_Ain1", 31, "ECU_Ain1 has startByte 31.*32 bytes of device ECU"),
        ("ECU_Ain1", 32, "ECU_Ain1 has startByte 32.*32 bytes of device ECU"),
        ("ECU_Ain1", 300, "ECU_Ain1 has startByte 300.*32 bytes of device ECU"),
        ("ECU_Ain1", -1, "ECU_Ain1 has startByte -1.*32 bytes of device ECU"),
        # ECU_Ain1 uses startBytes 8 and 9
        ("ECU_Ain2", 9, "ECU_Ain1 and ECU_Ain2 both use packet byte"),
        ("ECU_Ain2", 8, "ECU_Ain1 and ECU_Ain2 both use packet byte"),
    ],
    ids=[
        "high_byte_past_device",
        "past_device",
        "past_packet",
        "before_device",
        "overlapping",
        "same_bytes",
    ],
)
def test_parse_header_rejects_misplaced_analog_channel(
    raw_io, tmp_path, channel, start_byte, message
):
    with open(REC_FILES[0], "rb") as f:
        contents = f.read(1_000_000)
    header_end = contents.index(b"</Configuration>") + len(b"</Configuration>\n")
    packet_size = raw_io._raw_memmap.shape[1]
    header = contents[:header_end]
    original = re.search(rf'startByte="\d+" id="{channel}"'.encode(), header).group()
    assert header.count(original) == 1
    header = header.replace(
        original, f'startByte="{start_byte}" id="{channel}"'.encode()
    )
    bad_rec = tmp_path / "bad_analog_channel.rec"
    bad_rec.write_bytes(header + contents[header_end : header_end + 10 * packet_size])

    io = SpikeGadgetsRawIO(filename=str(bad_rec))
    with pytest.raises(ValueError, match=rf"bad_analog_channel\.rec.*{message}"):
        io.parse_header()


def test_get_analogsignal_chunk_repeats_interpolated_packets():
    io = SpikeGadgetsRawIO(filename=str(REC_FILES[0]))
    io.parse_header()
    packets = np.asarray(io._raw_memmap[:3000])
    # pretend packets were dropped after rows 999, 1999 and 2000
    io._raw_memmap = InsertedMemmap(io._raw_memmap, np.array([1000, 2000, 2001]))
    stream_index = io.get_stream_index_from_id("trodes")
    channels = np.random.default_rng(1).permutation(
        io.signal_channels_count(stream_index=stream_index)
    )

    chunk = io._get_analogsignal_chunk(0, 0, 900, 2100, stream_index, channels)

    source_rows = io._raw_memmap.mapped_index[900:2100]
    assert len(np.unique(source_rows)) < len(source_rows)
    expected = decode_channels(
        packets[source_rows], io._mask_channels_bytes["trodes"], channels
    )
    np.testing.assert_array_equal(chunk, expected)


@pytest.mark.parametrize("lengths", [[5000], [5000, 3, 12000]], ids=["one", "three"])
@pytest.mark.parametrize("conversion", [0.195, 1.0, 3.7])  # 3.7 overflows int16
def test_scale_to_int16_matches_whole_array_scaling(lengths, conversion):
    rng = np.random.default_rng(2)
    pieces = [rng.integers(-32768, 32768, size=(n, 4), dtype=np.int16) for n in lengths]
    pieces[0][0] = [-32768, 32767, 0, -1]
    expected = (np.concatenate(pieces) * conversion).astype("int16")

    scaled = _scale_to_int16(pieces, conversion)

    assert scaled.dtype == np.int16
    np.testing.assert_array_equal(scaled, expected)


@pytest.mark.parametrize(
    "stream_id, conversion, chunk_shape, buffer_shape",
    [
        # 128 channels: channel buffers of 48, 48 and 32
        ("trodes", 0.195, (1000, 16), (7000, 48)),
        # 12 analog + 10 multiplexed channels: the second channel buffer starts
        # inside the multiplexed columns
        ("ECU_analog", 1.0, (1000, 8), (7000, 16)),
    ],
)
def test_iterator_output_matches_packet_bytes_across_buffers(
    stream_id, conversion, chunk_shape, buffer_shape
):
    is_analog = stream_id == "ECU_analog"
    header = SpikeGadgetsRawIO(filename=str(REC_FILES[0]))
    header.parse_header()
    channels = header.header["signal_channels"]
    stream_channel_ids = list(channels["id"][channels["stream_id"] == stream_id])
    channel_order = np.random.default_rng(3).permutation(stream_channel_ids)

    iterator = RecFileDataChunkIterator(
        [str(path) for path in REC_FILES],
        nwb_hw_channel_order=channel_order,
        conversion=conversion,
        stream_id=stream_id,
        is_analog=is_analog,
        chunk_shape=chunk_shape,
        buffer_shape=buffer_shape,
    )
    n_time, n_channels = iterator.maxshape
    # buffers cross the file boundary, and the last one in time is partial
    assert iterator.n_time[0] % buffer_shape[0] != 0
    assert n_time % buffer_shape[0] != 0
    assert n_channels % buffer_shape[1] != 0
    output = np.zeros(iterator.maxshape, dtype=np.int16)
    for chunk in iterator:
        output[chunk.selection] = chunk.data

    channel_indexes = np.array([stream_channel_ids.index(c) for c in channel_order])
    expected = np.concatenate(
        [
            decode_channels(
                np.asarray(io._raw_memmap),
                io._mask_channels_bytes[stream_id],
                channel_indexes,
            )
            for io in iterator.neo_io
        ]
    )
    if is_analog:
        # the multiplexed channels follow the analog ones, in header order
        multiplexed = np.concatenate(
            [io.get_analogsignal_multiplexed() for io in iterator.neo_io]
        )
        expected = np.concatenate([expected, multiplexed], axis=1)
    expected = (expected * conversion).astype("int16")
    np.testing.assert_array_equal(output, expected)


@pytest.mark.parametrize(
    "stream_id, is_analog", [("trodes", False), ("ECU_analog", True)]
)
def test_iterator_buffers_are_whole_hdf5_chunks(stream_id, is_analog):
    iterator = RecFileDataChunkIterator(
        [str(path) for path in REC_FILES], stream_id=stream_id, is_analog=is_analog
    )
    n_time, n_channels = iterator.maxshape
    chunk_shape = (
        DEFAULT_CHUNK_TIME_DIM,
        min(n_channels, DEFAULT_CHUNK_MAX_CHANNEL_DIM),
    )

    assert iterator.chunk_shape == chunk_shape
    assert n_time > iterator.buffer_shape[0]  # more than one buffer in time
    for selection in iterator.buffer_selection_generator:
        for axis_slice, chunk_length in zip(selection, chunk_shape, strict=True):
            assert axis_slice.start % chunk_length == 0
        assert selection[1] == slice(0, n_channels)


def test_iterator_accepts_chunk_mb():
    iterator = RecFileDataChunkIterator(
        [str(REC_FILES[0])], stream_id="trodes", chunk_mb=1.0
    )
    assert iterator.chunk_shape != (
        DEFAULT_CHUNK_TIME_DIM,
        DEFAULT_CHUNK_MAX_CHANNEL_DIM,
    )
