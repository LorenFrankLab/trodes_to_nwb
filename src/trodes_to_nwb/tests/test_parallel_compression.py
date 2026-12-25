"""Check chunks compressed by threads against the same data read through the filter."""

import threading
import time
from types import SimpleNamespace

import blosc2
import h5py
import hdf5plugin
from hdmf.data_utils import GenericDataChunkIterator
import numpy as np
from packaging.version import Version
import pytest

from trodes_to_nwb import parallel_compression
from trodes_to_nwb.convert_ephys import COMPRESSION
from trodes_to_nwb.parallel_compression import (
    fill_deferred_writes,
    write_compressed_chunks,
)
from trodes_to_nwb.tests.utils import empty_blosc2_dataset

# from these versions on, the chunks are byte-identical to the filter's; with
# older ones some differ in bytes but decode the same
BYTES_MATCH_THE_FILTER = Version(blosc2.__version__) >= Version("4.0.0") and Version(
    hdf5plugin.version
) >= Version("6.0.0")


class ArrayIterator(GenericDataChunkIterator):
    """Hands out an array and records which selections were read."""

    def __init__(self, array: np.ndarray, **kwargs):
        self.array = array
        self.selections = []
        super().__init__(**kwargs)

    def _get_data(self, selection: tuple[slice, slice]) -> np.ndarray:
        self.selections.append(selection)
        return self.array[selection]

    def _get_maxshape(self) -> tuple[int, int]:
        return self.array.shape

    def _get_dtype(self) -> np.dtype:
        return self.array.dtype


def random_walk(shape: tuple[int, ...], dtype: str = "int16") -> np.ndarray:
    """Compressible data with the type's limits in its first row."""
    steps = np.random.default_rng(4).integers(-40, 41, size=shape)
    data = np.cumsum(steps, axis=0).astype(dtype)
    limits = np.iinfo(dtype) if np.dtype(dtype).kind in "iu" else np.finfo(dtype)
    first_row = data[:1].reshape(-1)
    first_row[0] = limits.min
    first_row[-1] = limits.max
    return data


def write_directly(path, data, chunks, **kwargs) -> ArrayIterator:
    """Create an empty Blosc2 dataset "d" in a new file and fill it from ``data``.

    Each buffer is one row of chunks.
    """
    iterator = ArrayIterator(
        data, chunk_shape=chunks, buffer_shape=(chunks[0], data.shape[1])
    )
    with h5py.File(path, "w") as file:
        dataset = empty_blosc2_dataset(file, data.shape, data.dtype, chunks)
        write_compressed_chunks(dataset, iterator, **kwargs)
    return iterator


def write_array_directly(path, data, chunks, **kwargs) -> None:
    """Create an empty Blosc2 dataset "d" in a new file and fill it from an array."""
    with h5py.File(path, "w") as file:
        dataset = empty_blosc2_dataset(file, data.shape, data.dtype, chunks)
        write_compressed_chunks(dataset, data, **kwargs)


def open_frame(frame: bytes, ndim: int) -> "blosc2.SChunk | blosc2.NDArray":
    """Open a stored chunk as the filter writes it.

    The filter stores 1-D chunks as a plain super-chunk, without the N-D
    container it uses for chunks with more dimensions.
    """
    if ndim == 1:
        return blosc2.schunk_from_cframe(frame)
    return blosc2.ndarray_from_cframe(frame)


def assert_stored_chunks_decode_to(dataset: h5py.Dataset, data: np.ndarray) -> None:
    """Decode every stored chunk without the filter and compare it with ``data``.

    Readers that decode the chunks themselves (PyTables, python-blosc2) go by
    the block layout each chunk records, which the filter ignores, so the
    recorded blocks must be the ones the chunk is cut into.
    """
    chunks = dataset.chunks
    padded = np.zeros(
        tuple(-(-n // c) * c for n, c in zip(data.shape, chunks, strict=True)),
        dtype=data.dtype,
    )
    padded[tuple(slice(0, n) for n in data.shape)] = data
    n_chunks = int(np.prod([n // c for n, c in zip(padded.shape, chunks, strict=True)]))
    assert dataset.id.get_num_chunks() == n_chunks
    for index in range(n_chunks):
        offset = dataset.id.get_chunk_info(index).chunk_offset
        _, frame = dataset.id.read_direct_chunk(offset)
        container = open_frame(frame, data.ndim)
        if data.ndim == 1:
            stored = np.frombuffer(
                container.decompress_chunk(0), dtype="V" + str(data.dtype.itemsize)
            )
        else:
            array = container
            recorded_block_bytes = int(np.prod(array.blocks)) * data.dtype.itemsize
            block_bytes = blosc2.get_cbuffer_sizes(array.schunk.get_chunk(0))[2]
            assert recorded_block_bytes == block_bytes
            stored = array[:]
        assert stored.shape == chunks
        np.testing.assert_array_equal(
            np.ascontiguousarray(stored).view(data.dtype),
            padded[tuple(slice(o, o + c) for o, c in zip(offset, chunks, strict=True))],
        )


@pytest.mark.parametrize(
    "shape, chunks, max_block_bytes",
    [
        # the e-series layout: two blocks per chunk, last rows partial
        ((2 * 16384 + 777, 64), (16384, 32), 2**19),
        # the analog layout: 22 channels in one column of chunks
        ((16384 + 5, 22), (16384, 22), 2**19),
        # many blocks per chunk; last rows and last columns partial
        ((2500, 70), (1024, 32), 2**12),
        # rows per block stop halving at an odd number (125)
        ((3000, 5), (1000, 5), 2**8),
        # one chunk, one block
        ((100, 3), (100, 3), 2**19),
    ],
)
@pytest.mark.parametrize("n_threads", [1, 4])
def test_direct_chunks_read_back_through_the_filter(
    tmp_path, monkeypatch, shape, chunks, max_block_bytes, n_threads
):
    monkeypatch.setattr(parallel_compression, "MAX_BLOCK_BYTES", max_block_bytes)
    data = random_walk(shape)

    write_directly(tmp_path / "direct.h5", data, chunks, n_threads=n_threads)

    with h5py.File(tmp_path / "direct.h5", "r") as file:
        dataset = file["d"]
        # h5py decodes the chunks with the hdf5plugin filter
        np.testing.assert_array_equal(dataset[:], data)
        # a read that needs part of one chunk
        np.testing.assert_array_equal(dataset[-3:, -2:], data[-3:, -2:])
        assert_stored_chunks_decode_to(dataset, data)


@pytest.mark.parametrize(
    "shape, chunks, dtype, max_block_bytes",
    [
        # the timestamps layout: two blocks per chunk, last chunk partial
        ((2 * 131072 + 777,), (131072,), "float64", 2**19),
        # many blocks per chunk
        ((5000,), (1024,), "int64", 2**12),
        ((2500, 70), (1024, 32), "int16", 2**12),
        ((300, 5, 7), (128, 4, 4), "int16", 2**8),
    ],
)
@pytest.mark.parametrize("chunks_per_buffer", [3, 1000])
def test_array_chunks_read_back_through_the_filter(
    tmp_path, monkeypatch, shape, chunks, dtype, max_block_bytes, chunks_per_buffer
):
    monkeypatch.setattr(parallel_compression, "MAX_BLOCK_BYTES", max_block_bytes)
    # a buffer of as many bytes as this many chunks; with 3, every array but
    # the timestamps one takes several buffers
    monkeypatch.setattr(
        parallel_compression,
        "MAX_BUFFER_BYTES",
        chunks_per_buffer * int(np.prod(chunks)) * np.dtype(dtype).itemsize,
    )
    data = random_walk(shape, dtype)

    write_array_directly(tmp_path / "direct.h5", data, chunks)

    with h5py.File(tmp_path / "direct.h5", "r") as file:
        dataset = file["d"]
        assert dataset.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(dataset[:], data)
        np.testing.assert_array_equal(dataset[-3:], data[-3:])
        assert_stored_chunks_decode_to(dataset, data)


def test_array_is_compressed_a_buffer_at_a_time(tmp_path, monkeypatch):
    compress_chunk = parallel_compression._compress_chunk
    stored_at_compress = []

    def counting_compress_chunk(*args):
        stored_at_compress.append(dataset.id.get_num_chunks())
        return compress_chunk(*args)

    monkeypatch.setattr(
        parallel_compression, "_compress_chunk", counting_compress_chunk
    )
    # a buffer of two chunks
    monkeypatch.setattr(parallel_compression, "MAX_BUFFER_BYTES", 2 * 1024 * 8)
    data = random_walk((12 * 1024,), "float64")
    with h5py.File(tmp_path / "direct.h5", "w") as file:
        dataset = empty_blosc2_dataset(file, data.shape, data.dtype, (1024,))
        write_compressed_chunks(dataset, data, n_read_threads=1)

    # one thread reads, at most two buffers ahead of the store, so compressed
    # chunks do not pile up in memory
    assert len(stored_at_compress) == 12
    for buffer_index, n_stored in enumerate(sorted(stored_at_compress)[::2]):
        assert n_stored >= 2 * (buffer_index - 1), stored_at_compress


@pytest.mark.parametrize("dtype", ["int16", "int32"])
def test_direct_chunks_keep_the_dataset_dtype(tmp_path, dtype):
    data = random_walk((5000, 6), dtype)

    write_directly(tmp_path / "direct.h5", data, (2048, 6))

    with h5py.File(tmp_path / "direct.h5", "r") as file:
        assert file["d"].dtype == np.dtype(dtype)
        np.testing.assert_array_equal(file["d"][:], data)


def assert_direct_chunk_has_the_filter_layout(tmp_path, data, chunks) -> None:
    """Compare a chunk of direct.h5 with the same chunk written through the filter."""
    with h5py.File(tmp_path / "filter.h5", "w") as file:
        file.create_dataset("d", data=data, chunks=chunks, **COMPRESSION)

    offset = (chunks[0], *[0] * (len(chunks) - 1))
    stored, frames = {}, {}
    for name in ("direct", "filter"):
        with h5py.File(tmp_path / f"{name}.h5", "r") as file:
            _, frame = file["d"].id.read_direct_chunk(offset)
        frames[name] = frame
        stored[name] = open_frame(frame, len(chunks))

    direct, through_filter = stored["direct"], stored["filter"]
    if len(chunks) == 1:
        schunks = (direct, through_filter)
        assert direct.nchunks == through_filter.nchunks == 1
        assert direct.chunksize == through_filter.chunksize
        assert len(direct.meta) == len(through_filter.meta) == 0
    else:
        schunks = (direct.schunk, through_filter.schunk)
        assert direct.shape == through_filter.shape == chunks
        assert direct.chunks == through_filter.chunks == chunks
        assert direct.blocks == through_filter.blocks
        assert direct.dtype == through_filter.dtype
    cparams = schunks[0].cparams
    for parameter in (
        "codec",
        "clevel",
        "typesize",
        "blocksize",
        "filters",
        "splitmode",
    ):
        assert getattr(cparams, parameter) == getattr(
            schunks[1].cparams, parameter
        ), parameter
    # the compressed chunk itself is cut into the blocks the container records
    block_sizes = [
        blosc2.get_cbuffer_sizes(schunk.get_chunk(0))[2] for schunk in schunks
    ]
    assert block_sizes[0] == block_sizes[1] == cparams.blocksize
    # level 6, bit shuffle, zstd: what COMPRESSION asks for
    assert cparams.codec == blosc2.Codec.ZSTD
    assert cparams.clevel == 6
    assert blosc2.Filter.BITSHUFFLE in cparams.filters
    if BYTES_MATCH_THE_FILTER:
        assert frames["direct"] == frames["filter"]


@pytest.mark.parametrize(
    "chunks", [(16384, 32), (16384, 22), (16384, 17), (16384, 16), (16384, 4)]
)
def test_direct_chunks_have_the_layout_the_filter_writes(tmp_path, chunks):
    data = random_walk((chunks[0] + 100, chunks[1]))
    write_directly(tmp_path / "direct.h5", data, chunks)

    assert_direct_chunk_has_the_filter_layout(tmp_path, data, chunks)


@pytest.mark.parametrize(
    "dtype, chunk_length",
    [
        # 1 MB chunks, the timestamps layout: two blocks
        ("float64", 131072),
        ("int64", 131072),
        # one block
        ("uint32", 131072),
        ("float64", 1024),
        # a short last block
        ("float64", 100001),
        ("int16", 300001),
    ],
)
def test_array_chunks_have_the_layout_the_filter_writes(tmp_path, dtype, chunk_length):
    chunks = (chunk_length,)
    data = random_walk((chunks[0] + 100,), dtype)
    write_array_directly(tmp_path / "direct.h5", data, chunks)

    assert_direct_chunk_has_the_filter_layout(tmp_path, data, chunks)


def test_data_is_read_once_in_whole_rows_of_chunks(tmp_path):
    chunks = (1024, 8)
    data = random_walk((5 * 1024 + 300, 20))
    # a buffer of six chunks holds two rows of the three chunks across
    iterator = ArrayIterator(data, chunk_shape=chunks, buffer_shape=(3 * 1024, 16))
    with h5py.File(tmp_path / "direct.h5", "w") as file:
        dataset = empty_blosc2_dataset(file, data.shape, data.dtype, chunks)
        write_compressed_chunks(dataset, iterator)

        np.testing.assert_array_equal(dataset[:], data)
    # threads read them, in any order
    assert sorted(iterator.selections, key=lambda rows: rows[0].start) == [
        (slice(0, 2048), slice(0, 20)),
        (slice(2048, 4096), slice(0, 20)),
        (slice(4096, 5420), slice(0, 20)),
    ]


def test_large_iterator_buffers_are_read_in_pieces(tmp_path, monkeypatch):
    monkeypatch.setattr(parallel_compression, "MAX_BUFFER_BYTES", 2 * 256 * 4 * 2)
    data = random_walk((8 * 256, 4))
    iterator = ArrayIterator(data, chunk_shape=(256, 4), buffer_shape=data.shape)
    with h5py.File(tmp_path / "direct.h5", "w") as file:
        dataset = empty_blosc2_dataset(file, data.shape, data.dtype, (256, 4))
        write_compressed_chunks(dataset, iterator)

        np.testing.assert_array_equal(dataset[:], data)
    starts = sorted(rows.start for rows, _ in iterator.selections)
    assert starts == [0, 512, 1024, 1536]


def test_requested_threads_read_at_the_same_time(tmp_path):
    n_read_threads = 3
    together = threading.Barrier(n_read_threads, timeout=5)
    threads = set()

    class WaitingIterator(ArrayIterator):
        def _get_data(self, selection: tuple[slice, slice]) -> np.ndarray:
            threads.add(threading.current_thread())
            # passes only when n_read_threads threads are reading at once
            together.wait()
            return super()._get_data(selection)

    data = random_walk((6 * 256, 4))
    iterator = WaitingIterator(data, chunk_shape=(256, 4), buffer_shape=(256, 4))
    with h5py.File(tmp_path / "direct.h5", "w") as file:
        dataset = empty_blosc2_dataset(file, data.shape, data.dtype, (256, 4))
        write_compressed_chunks(dataset, iterator, n_read_threads=n_read_threads)

        np.testing.assert_array_equal(dataset[:], data)
    assert len(threads) == n_read_threads


def test_next_buffer_is_read_while_the_current_one_is_compressed(tmp_path, monkeypatch):
    second_read_started = threading.Event()
    waits = []

    class SignallingIterator(ArrayIterator):
        def _get_data(self, selection: tuple[slice, slice]) -> np.ndarray:
            if selection[0].start == 256:
                second_read_started.set()
            return super()._get_data(selection)

    compress_chunk = parallel_compression._compress_chunk

    def waiting_compress_chunk(*args):
        if not waits:
            # the first buffer's only chunk: times out unless the second
            # buffer is being read by now
            waits.append(second_read_started.wait(timeout=10))
        return compress_chunk(*args)

    monkeypatch.setattr(parallel_compression, "_compress_chunk", waiting_compress_chunk)
    data = random_walk((3 * 256, 4))
    iterator = SignallingIterator(data, chunk_shape=(256, 4), buffer_shape=(256, 4))
    with h5py.File(tmp_path / "direct.h5", "w") as file:
        dataset = empty_blosc2_dataset(file, data.shape, data.dtype, (256, 4))
        # one reader, which has to go on to the next buffer by itself
        write_compressed_chunks(dataset, iterator, n_threads=1, n_read_threads=1)

        np.testing.assert_array_equal(dataset[:], data)
    assert waits == [True]


def test_two_buffers_per_reading_thread_are_in_memory(tmp_path, monkeypatch):
    n_read_threads = 2
    chunks_stored_at_read = {}

    class CountingIterator(ArrayIterator):
        def _get_data(self, selection: tuple[slice, slice]) -> np.ndarray:
            buffer_index = selection[0].start // 256
            chunks_stored_at_read[buffer_index] = self.dataset.id.get_num_chunks()
            return super()._get_data(selection)

    compress_chunk = parallel_compression._compress_chunk

    def slow_compress_chunk(*args):
        # far longer than a read, so reads would run ahead if nothing held them
        time.sleep(0.05)
        return compress_chunk(*args)

    monkeypatch.setattr(parallel_compression, "_compress_chunk", slow_compress_chunk)
    data = random_walk((12 * 256, 8))
    # two chunks across, so a buffer holds two chunks
    iterator = CountingIterator(data, chunk_shape=(256, 4), buffer_shape=(256, 8))
    with h5py.File(tmp_path / "direct.h5", "w") as file:
        iterator.dataset = empty_blosc2_dataset(file, data.shape, data.dtype, (256, 4))
        write_compressed_chunks(
            iterator.dataset, iterator, n_read_threads=n_read_threads
        )

        np.testing.assert_array_equal(iterator.dataset[:], data)
    assert len(chunks_stored_at_read) == 12
    # a buffer is read only once the buffer four before it is stored
    for buffer_index, n_stored in chunks_stored_at_read.items():
        assert n_stored >= 2 * (buffer_index - 3), chunks_stored_at_read


def test_a_read_that_fails_after_the_first_buffer_raises(tmp_path):
    class FailingIterator(ArrayIterator):
        def _get_data(self, selection: tuple[slice, slice]) -> np.ndarray:
            if selection[0].start == 512:
                raise OSError("the .rec file could not be read")
            return super()._get_data(selection)

    data = random_walk((4 * 256, 4))
    iterator = FailingIterator(data, chunk_shape=(256, 4), buffer_shape=(256, 4))
    with h5py.File(tmp_path / "direct.h5", "w") as file:
        dataset = empty_blosc2_dataset(file, data.shape, data.dtype, (256, 4))

        with pytest.raises(OSError, match="the .rec file could not be read"):
            write_compressed_chunks(dataset, iterator)

        # the buffers before the failed read are stored, nothing after it
        assert dataset.id.get_num_chunks() == 2
        np.testing.assert_array_equal(dataset[:512], data[:512])


def test_chunks_are_compressed_by_the_requested_threads(tmp_path, monkeypatch):
    n_threads = 3
    compress_chunk = parallel_compression._compress_chunk
    together = threading.Barrier(n_threads, timeout=5)
    threads = set()
    gil_released = []

    def waiting_compress_chunk(*args):
        # set_releasegil returns the setting it replaces
        gil_released.append(blosc2.set_releasegil(True))
        if len(threads) < n_threads:
            threads.add(threading.current_thread())
            # passes only when n_threads threads are compressing at once
            together.wait()
        return compress_chunk(*args)

    monkeypatch.setattr(parallel_compression, "_compress_chunk", waiting_compress_chunk)
    # three chunks across, so each buffer gives every thread a chunk
    data = random_walk((4 * 256, 12))
    # off before the write, so that only the write can have turned it on
    gil_was_released = blosc2.set_releasegil(False)

    write_directly(tmp_path / "direct.h5", data, (256, 4), n_threads=n_threads)

    assert len(threads) == n_threads
    assert threading.main_thread() not in threads
    # without this the threads would compress one at a time
    assert gil_released == [True] * 12
    assert blosc2.set_releasegil(gil_was_released) is False
    with h5py.File(tmp_path / "direct.h5", "r") as file:
        np.testing.assert_array_equal(file["d"][:], data)


def test_gil_stays_released_until_the_last_of_two_writes_ends(tmp_path, monkeypatch):
    """Two conversions in one process, as under Dask, share the blosc2 setting."""
    compress_chunk = parallel_compression._compress_chunk
    other_write_done = threading.Event()
    released_after_other_write = []

    def waiting_compress_chunk(chunk, *args):
        # the long write's chunks have 256 rows, the short write's 128
        if len(chunk) == 256 and not released_after_other_write:
            assert other_write_done.wait(timeout=10)
            released_after_other_write.append(blosc2.set_releasegil(True))
        return compress_chunk(chunk, *args)

    monkeypatch.setattr(parallel_compression, "_compress_chunk", waiting_compress_chunk)
    gil_was_released = blosc2.set_releasegil(False)
    long_data, short_data = random_walk((512, 4)), random_walk((256, 4))
    long_write = threading.Thread(
        target=write_array_directly,
        args=(tmp_path / "long.h5", long_data, (256, 4)),
        # one thread, so only the first chunk waits
        kwargs={"n_threads": 1},
    )
    long_write.start()
    try:
        write_array_directly(tmp_path / "short.h5", short_data, (128, 4))
    finally:
        other_write_done.set()
        long_write.join()

    assert released_after_other_write == [True]
    # the setting the caller had is put back once both have ended
    assert blosc2.set_releasegil(gil_was_released) is False
    with h5py.File(tmp_path / "long.h5", "r") as file:
        np.testing.assert_array_equal(file["d"][:], long_data)


def test_filled_datasets_let_go_of_their_data(tmp_path):
    """The list does not keep the sources alive once they are written."""
    data = [random_walk((300,), "float64"), random_walk((200, 4))]
    with h5py.File(tmp_path / "direct.h5", "w") as file:
        deferred_writes = [
            (
                SimpleNamespace(
                    dataset=empty_blosc2_dataset(
                        file,
                        array.shape,
                        array.dtype,
                        (128, *array.shape[1:]),
                        name=f"d{index}",
                    )
                ),
                array,
            )
            for index, array in enumerate(data)
        ]

        fill_deferred_writes(deferred_writes)

        assert deferred_writes == []
        for index, array in enumerate(data):
            np.testing.assert_array_equal(file[f"d{index}"][:], array)


def test_a_chunk_that_fails_to_compress_raises(tmp_path, monkeypatch):
    compress_chunk = parallel_compression._compress_chunk
    n_calls = 0

    def failing_compress_chunk(*args):
        nonlocal n_calls
        n_calls += 1
        if n_calls == 3:
            raise RuntimeError("chunk could not be compressed")
        return compress_chunk(*args)

    monkeypatch.setattr(parallel_compression, "_compress_chunk", failing_compress_chunk)
    gil_was_released = blosc2.set_releasegil(False)

    with pytest.raises(RuntimeError, match="chunk could not be compressed"):
        write_directly(tmp_path / "direct.h5", random_walk((2000, 12)), (256, 4))

    # the setting the caller had is put back, also after an error
    assert blosc2.set_releasegil(gil_was_released) is False


@pytest.mark.parametrize(
    "filter_kwargs",
    [{}, {"compression": "gzip"}, {**COMPRESSION, "fletcher32": True}],
    ids=["no filter", "gzip", "Blosc2 and another"],
)
def test_dataset_without_the_blosc2_filter_raises(tmp_path, filter_kwargs):
    data = random_walk((2000, 4))
    iterator = ArrayIterator(data, chunk_shape=(256, 4), buffer_shape=(256, 4))
    with h5py.File(tmp_path / "other.h5", "w") as file:
        dataset = file.create_dataset(
            "d", shape=data.shape, dtype=data.dtype, chunks=(256, 4), **filter_kwargs
        )

        with pytest.raises(ValueError, match="other.h5.*/d must have the Blosc2"):
            write_compressed_chunks(dataset, iterator)

        assert iterator.selections == []
        assert dataset.id.get_num_chunks() == 0


def test_iterator_with_another_shape_raises(tmp_path):
    data = random_walk((2000, 4))
    iterator = ArrayIterator(data, chunk_shape=(256, 4), buffer_shape=(256, 4))
    with h5py.File(tmp_path / "direct.h5", "w") as file:
        dataset = empty_blosc2_dataset(file, (2001, 4), "int16", (256, 4))

        with pytest.raises(
            ValueError, match=r"direct.h5: /d has shape \(2001, 4\).*shape \(2000, 4\)"
        ):
            write_compressed_chunks(dataset, iterator)


class ShortIterator(ArrayIterator):
    """Returns one row too few, as a read that stops early would."""

    def _get_data(self, selection: tuple[slice, slice]) -> np.ndarray:
        return super()._get_data(selection)[:-1]


class FloatIterator(ArrayIterator):
    """Returns the data unscaled, as float64."""

    def _get_data(self, selection: tuple[slice, slice]) -> np.ndarray:
        return super()._get_data(selection).astype("float64")


@pytest.mark.parametrize(
    "iterator_class, message",
    [
        (
            ShortIterator,
            r"direct.h5: rows 0 to 256 of /d were read with shape \(255, 4\)",
        ),
        (FloatIterator, "direct.h5: /d stores int16, but the data to write is float64"),
    ],
)
def test_data_that_does_not_fit_the_dataset_raises(tmp_path, iterator_class, message):
    data = random_walk((2000, 4))
    iterator = iterator_class(data, chunk_shape=(256, 4), buffer_shape=(256, 4))
    with h5py.File(tmp_path / "direct.h5", "w") as file:
        dataset = empty_blosc2_dataset(file, data.shape, data.dtype, (256, 4))

        with pytest.raises(ValueError, match=message):
            write_compressed_chunks(dataset, iterator)

        assert dataset.id.get_num_chunks() == 0


@pytest.mark.parametrize(
    "data, message",
    [
        (np.zeros(2001), r"direct.h5: /d has shape \(2000,\).*shape \(2001,\)"),
        (
            np.zeros(2000, dtype="int64"),
            "direct.h5: /d stores float64, but the data.*is int64",
        ),
    ],
    ids=["shape", "dtype"],
)
def test_array_that_does_not_fit_the_dataset_raises(tmp_path, data, message):
    with h5py.File(tmp_path / "direct.h5", "w") as file:
        dataset = empty_blosc2_dataset(file, (2000,), "float64", (256,))

        with pytest.raises(ValueError, match=message):
            write_compressed_chunks(dataset, data)

        assert dataset.id.get_num_chunks() == 0


def test_default_thread_counts_are_the_cpus_the_process_may_use(tmp_path, monkeypatch):
    """Under taskset or SLURM a process may use fewer CPUs than the machine has."""
    monkeypatch.setattr(
        parallel_compression.os, "sched_getaffinity", lambda pid: {0, 1}, raising=False
    )
    n_workers = []

    class CountingPool(parallel_compression.ThreadPoolExecutor):
        def __init__(self, max_workers):
            n_workers.append(max_workers)
            super().__init__(max_workers)

    monkeypatch.setattr(parallel_compression, "ThreadPoolExecutor", CountingPool)
    data = random_walk((300, 4))
    with h5py.File(tmp_path / "out.h5", "w") as file:
        dataset = empty_blosc2_dataset(file, data.shape, data.dtype, (100, 4))
        write_compressed_chunks(dataset, data)
        np.testing.assert_array_equal(dataset[:], data)
    assert n_workers == [2, 2]
