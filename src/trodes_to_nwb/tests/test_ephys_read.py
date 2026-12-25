"""Check the analog read path against the packet bytes, decoded independently."""

import os
import re
import threading

import h5py
import numpy as np
import pytest

from trodes_to_nwb import convert_ephys, spike_gadgets_raw_io
from trodes_to_nwb.convert_analog import _get_ecu_analog_channel_ids
from trodes_to_nwb.convert_ephys import (
    DEFAULT_CHUNK_MAX_CHANNEL_DIM,
    DEFAULT_CHUNK_TIME_DIM,
    RecFileDataChunkIterator,
)
from trodes_to_nwb.parallel_compression import write_compressed_chunks
from trodes_to_nwb.spike_gadgets_raw_io import (
    InsertedMemmap,
    PacketHeaders,
    SpikeGadgetsRawIO,
)
from trodes_to_nwb.tests.utils import data_path, empty_blosc2_dataset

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
    """Decode little-endian int16 samples from each channel's two mask bytes.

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
    byte_pairs = np.array(
        [np.flatnonzero(byte_masks[channel]) for channel in channels], dtype=int
    ).reshape(-1, 2)
    low = packets[:, byte_pairs[:, 0]].astype(np.uint16)
    high = packets[:, byte_pairs[:, 1]].astype(np.uint16)
    return (low | high << 8).view(np.int16)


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
    if stream_id == "ECU_analog":
        # the multiplexed channels follow the requested ones
        multiplexed = raw_io.get_analogsignal_multiplexed()[i_start:i_stop]
        expected = np.concatenate([expected, multiplexed], axis=1)
    assert chunk.dtype == np.int16
    np.testing.assert_array_equal(chunk, expected)


@pytest.mark.parametrize("stream_id", ["Controller_DIO_digital", "ECU_digital"])
def test_get_analogsignal_chunk_rejects_digital_stream(raw_io, stream_id):
    stream_index = raw_io.get_stream_index_from_id(stream_id)
    with pytest.raises(ValueError, match=f"{stream_id} is a digital stream"):
        raw_io._get_analogsignal_chunk(0, 0, 0, 10, stream_index, None)


def write_rec_with_start_byte(
    raw_io: SpikeGadgetsRawIO, path, channel: str, start_byte: int
) -> None:
    """Write the header of raw_io's file, with one channel moved, and 10 packets."""
    header_size = raw_io._raw_memmap.offset
    with open(raw_io.filename, "rb") as f:
        header = f.read(header_size)
        packets = f.read(10 * raw_io._raw_memmap.shape[1])
    original = re.search(rf'startByte="-?\d+" id="{channel}"'.encode(), header).group()
    assert header.count(original) == 1
    moved = f'startByte="{start_byte}" id="{channel}"'.encode()
    path.write_bytes(header.replace(original, moved) + packets)


# the sample's ECU device has 32 bytes, and ECU_Aout4 already uses the last two
@pytest.mark.parametrize(
    "start_byte",
    [31, 32, 300, -1],
    ids=["high_byte_past_device", "past_device", "past_packet", "before_device"],
)
def test_parse_header_rejects_analog_channel_outside_device(
    raw_io, tmp_path, start_byte
):
    bad_rec = tmp_path / "bad_analog_channel.rec"
    write_rec_with_start_byte(raw_io, bad_rec, "ECU_Ain1", start_byte)

    io = SpikeGadgetsRawIO(filename=str(bad_rec))
    message = rf"bad_analog_channel\.rec.*ECU_Ain1 has startByte {start_byte}.*32 bytes"
    with pytest.raises(ValueError, match=message):
        io.parse_header()


# ECU_Ain1 uses startBytes 8 and 9
@pytest.mark.parametrize("start_byte", [9, 8], ids=["overlapping", "same_bytes"])
def test_parse_header_rejects_analog_channels_sharing_bytes(
    raw_io, tmp_path, start_byte
):
    bad_rec = tmp_path / "bad_analog_channel.rec"
    write_rec_with_start_byte(raw_io, bad_rec, "ECU_Ain2", start_byte)

    io = SpikeGadgetsRawIO(filename=str(bad_rec))
    message = r"bad_analog_channel\.rec.*ECU_Ain1 and ECU_Ain2 both use packet byte"
    with pytest.raises(ValueError, match=message):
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

    source_rows = np.insert(np.arange(3000), [1000, 2000, 2001], [1000, 2000, 2001])
    source_rows = source_rows[900:2100]
    assert len(np.unique(source_rows)) < len(source_rows)
    expected = decode_channels(
        packets[source_rows], io._mask_channels_bytes["trodes"], channels
    )
    np.testing.assert_array_equal(chunk, expected)


CONVERSION = 0.195


def scaled_packet_bytes(iterator: RecFileDataChunkIterator) -> np.ndarray:
    """Every file's samples, decoded from the packet bytes and scaled in one piece.

    Returns
    -------
    np.ndarray, shape (n_time, n_channels)
        Columns in the iterator's channel order. For the analog stream, the
        multiplexed channels follow, in header order.
    """
    scaled = []
    for neo_io in iterator.neo_io:
        stream_id = neo_io.header["signal_streams"][iterator.stream_index]["id"]
        signal_channels = neo_io.header["signal_channels"]
        stream_channel_ids = list(
            signal_channels["id"][signal_channels["stream_id"] == stream_id]
        )
        channels = np.array(
            [stream_channel_ids.index(str(x)) for x in iterator.nwb_hw_channel_order]
        )
        decoded = decode_channels(
            np.asarray(neo_io._raw_memmap),
            neo_io._mask_channels_bytes[stream_id],
            channels,
        )
        if iterator.is_analog:
            decoded = np.concatenate(
                [decoded, neo_io.get_analogsignal_multiplexed()], axis=1
            )
        scaled.append((decoded * iterator.conversion).astype("int16"))
    return np.concatenate(scaled)


def threaded_iterator(
    n_read_threads: int | None, conversion: float = CONVERSION, rec_files=REC_FILES
) -> RecFileDataChunkIterator:
    """An e-series iterator over the files with the channels out of file order."""
    order = np.random.default_rng(3).permutation(128)
    return RecFileDataChunkIterator(
        [str(path) for path in rec_files],
        nwb_hw_channel_order=order,
        conversion=conversion,
        stream_id="trodes",
        n_read_threads=n_read_threads,
    )


@pytest.fixture(scope="module")
def expected_eseries() -> np.ndarray:
    return scaled_packet_bytes(threaded_iterator(1))


@pytest.fixture
def small_read_blocks(monkeypatch):
    """Read 1000 rows per block, so that each read is many blocks."""
    monkeypatch.setattr(convert_ephys, "READ_BLOCK_TIME_DIM", 1000)


@pytest.fixture
def read_threads(monkeypatch) -> set:
    """The threads that call get_analogsignal_chunk, added as they call it."""
    threads = set()
    read_chunk = SpikeGadgetsRawIO.get_analogsignal_chunk

    def recording_read_chunk(self, **kwargs):
        threads.add(threading.current_thread())
        return read_chunk(self, **kwargs)

    monkeypatch.setattr(
        SpikeGadgetsRawIO, "get_analogsignal_chunk", recording_read_chunk
    )
    return threads


def test_no_more_threads_read_than_asked_for(tmp_path, read_threads):
    """Data with few columns has many rows in 16 MB: each piece is still read
    on the thread that asks for it, not by more threads."""
    rec_dci = RecFileDataChunkIterator(
        [str(REC_FILES[0])],
        nwb_hw_channel_order=np.arange(8),
        stream_id="trodes",
        n_read_threads=2,
    )
    with h5py.File(tmp_path / "out.h5", "w") as file:
        dataset = empty_blosc2_dataset(
            file, rec_dci.maxshape, rec_dci.dtype, rec_dci.chunk_shape
        )
        write_compressed_chunks(dataset, rec_dci, n_read_threads=2)
    assert len(read_threads) <= 2


@pytest.mark.usefixtures("small_read_blocks")
@pytest.mark.parametrize("n_read_threads", [1, 3, 8])
def test_iterator_data_matches_scaled_packet_bytes(expected_eseries, n_read_threads):
    iterator = threaded_iterator(n_read_threads)
    n_first_file = iterator.n_time[0]
    n_time, n_channels = iterator.maxshape
    assert expected_eseries.shape == (n_time, n_channels)

    selections = [
        (slice(0, 2500), slice(0, n_channels)),  # ends inside a block
        (slice(10, 20), slice(0, n_channels)),  # less than one block
        (slice(0, 3000), slice(0, n_channels)),  # whole blocks
        (slice(n_first_file - 3000, n_first_file), slice(0, n_channels)),
        (slice(n_first_file - 1500, n_first_file + 1700), slice(0, n_channels)),
        (slice(n_first_file - 1000, n_first_file), slice(0, n_channels)),
        (slice(n_time - 4321, n_time), slice(3, 40)),
    ]
    # Rows that end with the first row of a file, or are a single row: the length
    # of a recording decides where the pieces that are written fall.
    selections += [
        (slice(start, stop), slice(0, n_channels))
        for start, stop in [
            (n_first_file - 3, n_first_file),
            (n_first_file - 3, n_first_file + 1),
            (n_first_file, n_first_file + 1),
            (n_first_file - 1, n_first_file + 2),
            (0, 1),
            (n_time - 1, n_time),
        ]
    ]
    for selection in selections:
        data = iterator._get_data(selection)
        assert data.dtype == np.int16
        assert len(data) == selection[0].stop - selection[0].start
        np.testing.assert_array_equal(data, expected_eseries[selection])


@pytest.mark.usefixtures("small_read_blocks")
def test_iterator_scaling_overflows_like_the_whole_array_expression():
    selection = (slice(0, 5000), slice(0, 128))
    raw = threaded_iterator(1, conversion=1.0)._get_data(selection)
    conversion = 40.0
    assert np.any(np.abs(raw * conversion) > np.iinfo(np.int16).max)

    data = threaded_iterator(8, conversion)._get_data(selection)

    np.testing.assert_array_equal(data, (raw * conversion).astype("int16"))


@pytest.mark.usefixtures("small_read_blocks")
@pytest.mark.parametrize("n_read_threads", [1, 4])
def test_iterator_reads_blocks_in_the_requested_threads(read_threads, n_read_threads):
    iterator = threaded_iterator(n_read_threads)

    iterator._get_data((slice(0, 20000), slice(0, 128)))

    if n_read_threads == 1:
        assert read_threads == {threading.main_thread()}
    else:
        assert threading.main_thread() not in read_threads
        assert 1 < len(read_threads) <= n_read_threads


@pytest.mark.usefixtures("small_read_blocks")
@pytest.mark.parametrize("n_read_threads", [1, 4])
def test_iterator_reads_inserted_rows_at_block_edges(expected_eseries, n_read_threads):
    iterator = threaded_iterator(n_read_threads, rec_files=REC_FILES[:1])
    expected = expected_eseries[: iterator.n_time[0]]
    neo_io = iterator.neo_io[0]
    # pretend packets were dropped, so that inserted rows fall where blocks
    # start and stop
    neo_io._raw_memmap = InsertedMemmap(neo_io._raw_memmap, np.array([1000, 1999]))
    np.testing.assert_array_equal(neo_io._raw_memmap.inserted_locations, [1000, 2000])
    iterator.n_time[0] = neo_io._raw_memmap.shape[0]

    data = iterator._get_data((slice(0, 4500), slice(0, 128)))

    source_rows = np.insert(np.arange(4500), [1000, 1999], [1000, 1999])[:4500]
    np.testing.assert_array_equal(data, expected[source_rows])


def fail_to_read(block: np.ndarray) -> np.ndarray:
    raise OSError("block could not be read")


WRONG_SHAPE = r"sample_01_a1\.rec: rows 3000:4000 were read as shape"


@pytest.mark.usefixtures("small_read_blocks")
@pytest.mark.parametrize(
    "change_block, error, message",
    [
        (fail_to_read, OSError, "block could not be read"),
        (lambda block: block[:-1], ValueError, WRONG_SHAPE),
        # one column would otherwise be copied into every column
        (lambda block: block[:, :1], ValueError, WRONG_SHAPE),
    ],
    ids=["read_error", "one_row_short", "one_column"],
)
@pytest.mark.parametrize("is_analog", [False, True], ids=["eseries", "analog"])
def test_iterator_raises_when_a_block_goes_wrong(
    raw_io, monkeypatch, change_block, error, message, is_analog
):
    iterator = (
        analog_iterator(raw_io, 4, rec_files=REC_FILES[:1])
        if is_analog
        else threaded_iterator(4)
    )
    read_chunk = SpikeGadgetsRawIO.get_analogsignal_chunk

    def changed_read_chunk(self, **kwargs):
        block = read_chunk(self, **kwargs)
        return change_block(block) if kwargs["i_start"] == 3000 else block

    monkeypatch.setattr(SpikeGadgetsRawIO, "get_analogsignal_chunk", changed_read_chunk)

    with pytest.raises(error, match=message):
        iterator._get_data((slice(3000, 20000), slice(0, iterator.maxshape[1])))


@pytest.mark.parametrize("allowed_cpus, n_read_threads", [({0, 1}, 2), (range(64), 8)])
def test_iterator_defaults_to_the_cpus_it_may_use(
    monkeypatch, allowed_cpus, n_read_threads
):
    # set even where the OS has no affinity call, as on macOS
    monkeypatch.setattr(
        os, "sched_getaffinity", lambda pid: allowed_cpus, raising=False
    )
    assert threaded_iterator(None).n_read_threads == n_read_threads


@pytest.mark.parametrize("n_read_threads", [0, -1])
def test_iterator_rejects_fewer_than_one_read_thread(n_read_threads):
    with pytest.raises(ValueError, match=f"at least 1, got {n_read_threads}"):
        threaded_iterator(n_read_threads)


def analog_iterator(
    raw_io: SpikeGadgetsRawIO, n_read_threads: int, rec_files=REC_FILES
) -> RecFileDataChunkIterator:
    """An analog iterator over the files, with the multiplexed channels."""
    channels = raw_io.header["signal_channels"]
    return RecFileDataChunkIterator(
        [str(path) for path in rec_files],
        nwb_hw_channel_order=channels["id"][channels["stream_id"] == "ECU_analog"],
        stream_id="ECU_analog",
        is_analog=True,
        n_read_threads=n_read_threads,
    )


@pytest.mark.usefixtures("small_read_blocks")
@pytest.mark.parametrize("n_read_threads", [1, 4])
def test_analog_iterator_reads_blocks_in_the_requested_threads(
    raw_io, read_threads, n_read_threads
):
    iterator = analog_iterator(raw_io, n_read_threads, rec_files=REC_FILES[:1])

    iterator._get_data((slice(0, 20000), slice(0, iterator.maxshape[1])))

    if n_read_threads == 1:
        assert read_threads == {threading.main_thread()}
    else:
        assert threading.main_thread() not in read_threads
        assert 1 < len(read_threads) <= n_read_threads


@pytest.mark.parametrize("max_iterator_size", [5000, 10**9])
def test_analog_iterator_scans_each_file_before_it_is_read(
    raw_io, monkeypatch, max_iterator_size
):
    """The multiplexed values are found once, not by each thread that reads."""
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)

    iterator = analog_iterator(raw_io, 4)

    found = [neo_io._multiplexed_update_cache for neo_io in iterator.neo_io]
    assert None not in found
    iterator._get_data((slice(0, 20000), slice(0, iterator.maxshape[1])))
    for neo_io, updates in zip(iterator.neo_io, found, strict=True):
        assert neo_io._multiplexed_update_cache is updates


def test_analog_iterator_returns_all_channels_without_copying_them(raw_io, monkeypatch):
    iterator = analog_iterator(raw_io, 1, rec_files=REC_FILES[:1])
    n_channels = iterator.maxshape[1]
    read = np.arange(100 * n_channels, dtype="int16").reshape(100, n_channels)
    monkeypatch.setattr(iterator, "_read_scaled", lambda *args, **kwargs: read)

    assert iterator._get_data((slice(0, 100), slice(0, n_channels))) is read
    # some of the multiplexed channels: still the requested columns
    np.testing.assert_array_equal(
        iterator._get_data((slice(0, 100), slice(0, n_channels - 3))), read[:, :-3]
    )


# blocks of 1000 rows, so that each buffer, analog included, is several blocks
@pytest.mark.usefixtures("small_read_blocks")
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
@pytest.mark.parametrize("n_read_threads", [1, 4])
def test_iterator_output_matches_packet_bytes_across_buffers(
    raw_io, stream_id, conversion, chunk_shape, buffer_shape, n_read_threads
):
    is_analog = stream_id == "ECU_analog"
    channels = raw_io.header["signal_channels"]
    stream_channel_ids = channels["id"][channels["stream_id"] == stream_id]
    channel_order = np.random.default_rng(3).permutation(stream_channel_ids)

    iterator = RecFileDataChunkIterator(
        [str(path) for path in REC_FILES],
        nwb_hw_channel_order=channel_order,
        conversion=conversion,
        stream_id=stream_id,
        is_analog=is_analog,
        chunk_shape=chunk_shape,
        buffer_shape=buffer_shape,
        n_read_threads=n_read_threads,
    )
    n_time, n_channels = iterator.maxshape
    # buffers cross the file boundary, and the last one in time is partial
    assert iterator.n_time[0] % buffer_shape[0] != 0
    assert n_time % buffer_shape[0] != 0
    assert n_channels % buffer_shape[1] != 0
    output = np.zeros(iterator.maxshape, dtype=np.int16)
    for chunk in iterator:
        output[chunk.selection] = chunk.data

    np.testing.assert_array_equal(output, scaled_packet_bytes(iterator))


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
        assert selection[0].start % DEFAULT_CHUNK_TIME_DIM == 0
        assert selection[1] == slice(0, n_channels)


def test_iterator_accepts_chunk_mb():
    iterator = RecFileDataChunkIterator(
        [str(REC_FILES[0])], stream_id="trodes", chunk_mb=1.0
    )
    assert iterator.chunk_shape != (
        DEFAULT_CHUNK_TIME_DIM,
        DEFAULT_CHUNK_MAX_CHANNEL_DIM,
    )


def test_iterator_readers_use_its_read_threads(monkeypatch):
    """Whole files and the parts of a long file read their clock with its threads."""
    whole = threaded_iterator(3, rec_files=REC_FILES)
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", 100_000)
    split = threaded_iterator(3, rec_files=REC_FILES)

    assert len(split.neo_io) > len(whole.neo_io)
    assert {io.n_read_threads for io in whole.neo_io + split.neo_io} == {3}


@pytest.mark.parametrize("max_iterator_size", [100_000, 10**9])
def test_iterators_share_packet_clocks(monkeypatch, max_iterator_size):
    """An iterator given another's clocks does not read them, and is the same."""
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)
    files = [str(path) for path in REC_FILES]
    first = RecFileDataChunkIterator(files, stream_id="trodes")
    options = {"stream_id": "trodes", "interpolate_dropped_packets": True}
    alone = RecFileDataChunkIterator(files, **options)

    def fail(*args):
        raise AssertionError("read the clock from the file again")

    monkeypatch.setattr(SpikeGadgetsRawIO, "_read_packet_clock", fail)
    monkeypatch.setattr(spike_gadgets_raw_io, "_copy_column", fail)
    shared = RecFileDataChunkIterator(
        files, packet_clocks=first.packet_clocks, **options
    )

    np.testing.assert_array_equal(shared.timestamps, alone.timestamps)
    assert shared.n_time == alone.n_time
    assert [io.regressed_systime_parameters for io in shared.neo_io] == [
        io.regressed_systime_parameters for io in alone.neo_io
    ]


@pytest.mark.parametrize("max_iterator_size", [100_000, 10**9])
def test_analog_from_packet_headers(monkeypatch, max_iterator_size):
    """The analog data and sensors read from memory equal those read from the files."""
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)
    files = [str(path) for path in REC_FILES]
    session = RecFileDataChunkIterator(
        files, stream_id="trodes", keep_packet_headers=True
    )
    options = {
        "stream_id": "ECU_analog",
        "is_analog": True,
        "nwb_hw_channel_order": _get_ecu_analog_channel_ids(files[0]),
        "timestamps": session.timestamps,
    }
    from_files = RecFileDataChunkIterator(files, **options)
    in_memory = RecFileDataChunkIterator(
        files, packet_clocks=session.packet_clocks, **options
    )

    assert all(isinstance(io._raw_memmap, PacketHeaders) for io in in_memory.neo_io)
    n_time, n_channels = from_files.maxshape
    assert in_memory.maxshape == (n_time, n_channels)
    # across the edge between the two files, and most of the first
    for rows in [slice(0, 300_000), slice(int(n_time) - 200_000, int(n_time))]:
        selection = (rows, slice(0, int(n_channels)))
        expected = from_files._get_data(selection)
        assert np.any(expected)
        np.testing.assert_array_equal(in_memory._get_data(selection), expected)
