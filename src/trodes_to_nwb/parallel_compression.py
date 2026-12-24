"""Fill Blosc2-compressed HDF5 datasets with chunks compressed by several threads.

HDF5 compresses every chunk on the one thread that writes it. The functions
here compress the chunks of each buffer in a thread pool and store the results
with HDF5's direct chunk write, which skips the filter. Each stored chunk is in
the container the Blosc2 HDF5 filter itself writes (a one-chunk Blosc2 NDim
array, or a plain Blosc2 super-chunk for a 1-D dataset), so the datasets are
read back through that filter like any other.
"""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import logging
import os

import blosc2
import h5py
import hdf5plugin
from hdmf.data_utils import GenericDataChunkIterator
import numpy as np

from .blosc2_threads import releasing_gil
from .packet_times import LazyConcatenation

# largest block of a chunk in bytes; the filter lays out a 1 MB chunk as two
# blocks of this size
MAX_BLOCK_BYTES = 2**19
MAX_COMPRESSION_THREADS = 8
# measured on a 64-core machine, 128 channels read from the page cache: 16 and
# 32 threads were no faster than 8
MAX_READ_THREADS = 8
# most bytes read at a time. Small enough for the C library to use the memory of
# one buffer again for the next: new memory for larger ones can stall a machine
# whose memory is full of cached files.
MAX_BUFFER_BYTES = 2**24
# Most chunks along the first dimension read at a time from an iterator. With few
# columns more fit in MAX_BUFFER_BYTES, and RecFileDataChunkIterator would read
# them with more threads for each thread that reads here.
MAX_BUFFER_CHUNKS = 4


def _available_cpus() -> int:
    """The CPUs this process may run on (taskset, SLURM), where the OS reports them."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def read_thread_count(n_read_threads: int | None) -> int:
    """Returns the number of threads to read with, by default one per CPU, at most 8.

    Raises
    ------
    ValueError
        If fewer than one thread is asked for.
    """
    if n_read_threads is None:
        return min(MAX_READ_THREADS, _available_cpus())
    if n_read_threads < 1:
        raise ValueError(f"n_read_threads must be at least 1, got {n_read_threads}")
    return n_read_threads


def _blosc2_cparams(dataset: h5py.Dataset) -> blosc2.CParams:
    """Returns the Blosc2 compression parameters a dataset was created with.

    Parameters
    ----------
    dataset : h5py.Dataset
        Dataset whose only HDF5 filter is Blosc2.

    Returns
    -------
    blosc2.CParams
        The codec, level and shuffle of the dataset's filter, with the filter's
        other settings, for one thread. The block size is left unset.

    Raises
    ------
    ValueError
        If the dataset has no filter, another filter, or more than one.
    """
    plist = dataset.id.get_create_plist()
    filters = [plist.get_filter(i) for i in range(plist.get_nfilters())]
    filter_ids = [filter_id for filter_id, *_ in filters]
    if filter_ids != [hdf5plugin.Blosc2.filter_id]:
        raise ValueError(
            f"{dataset.file.filename}: {dataset.name} must have the Blosc2 filter "
            f"({hdf5plugin.Blosc2.filter_id}) as its only HDF5 filter to be written "
            f"in compressed chunks, but its filters are {filter_ids}."
        )
    # filter options: version, block size, type size, chunk size, level,
    # shuffle, codec, then the chunk's rank and shape
    _, _, typesize, _, clevel, shuffle, codec = filters[0][2][:7]
    # the shuffle goes in the last of Blosc2's six filter slots, where the HDF5
    # filter puts it
    no_filters = [blosc2.Filter.NOFILTER] * 5
    return blosc2.CParams(
        codec=blosc2.Codec(codec),
        clevel=clevel,
        filters=[*no_filters, blosc2.Filter(shuffle)],
        typesize=typesize,
        nthreads=1,
        # the split mode the HDF5 filter compresses with
        splitmode=blosc2.SplitMode.FORWARD_COMPAT_SPLIT,
    )


def _block_rows(chunk_shape: tuple[int, ...], itemsize: int) -> int:
    """Returns the number of rows in each Blosc2 block of a chunk.

    A block is a run of whole rows, so a chunk's bytes in C order are its
    blocks one after the other. In a chunk with more than one dimension the
    rows are halved while they divide evenly and the block is larger than
    ``MAX_BLOCK_BYTES``. A 1-D chunk is cut every ``MAX_BLOCK_BYTES``, and its
    last block may be shorter.

    These are the blocks the filter picks when the number of rows is a power
    of two, as in every chunk ``create_nwbs`` makes. For other numbers of rows
    the filter picks other blocks; the chunk then reads back the same, but its
    bytes differ from the filter's.

    Parameters
    ----------
    chunk_shape : tuple[int, ...]
        Shape of an HDF5 chunk.
    itemsize : int
        Bytes per element.

    Returns
    -------
    int
        Rows per block; it divides ``chunk_shape[0]`` unless the chunk is 1-D.
    """
    if len(chunk_shape) == 1:
        return min(chunk_shape[0], MAX_BLOCK_BYTES // itemsize)
    row_bytes = int(np.prod(chunk_shape[1:])) * itemsize
    rows = chunk_shape[0]
    while rows % 2 == 0 and rows * row_bytes > MAX_BLOCK_BYTES:
        rows //= 2
    return rows


def _compress_chunk(
    chunk: np.ndarray, cparams: blosc2.CParams, block_rows: int
) -> bytes:
    """Compresses one whole HDF5 chunk into the bytes the Blosc2 filter stores.

    Parameters
    ----------
    chunk : np.ndarray
        C-contiguous array with the shape of an HDF5 chunk.
    cparams : blosc2.CParams
        Compression parameters, with the block size set to ``block_rows`` rows.
    block_rows : int
        Rows per Blosc2 block; unless the chunk is 1-D, it must divide the
        number of rows of the chunk.

    Returns
    -------
    bytes
        A serialized container with one chunk: a Blosc2 NDim array, or for a
        1-D chunk a plain Blosc2 super-chunk, as the filter stores them.
    """
    # compress2 releases the GIL while blosc2's releasegil setting is on, as
    # write_compressed_chunks sets it; putting the result in its container
    # does not, but only copies the compressed bytes
    compressed = blosc2.compress2(chunk, cparams=cparams)
    if chunk.ndim == 1:
        schunk = blosc2.SChunk(chunksize=chunk.nbytes, cparams=cparams)
        schunk.insert_chunk(0, compressed)
        return schunk.to_cframe()
    array = blosc2.empty(
        chunk.shape,
        # the filter records the element type as opaque bytes
        dtype=np.dtype((np.void, chunk.dtype.itemsize)),
        chunks=chunk.shape,
        blocks=(block_rows, *chunk.shape[1:]),
        cparams=cparams,
    )
    array.schunk.update_chunk(0, compressed)
    return array.to_cframe()


def write_compressed_chunks(
    dataset: h5py.Dataset,
    data: GenericDataChunkIterator | np.ndarray | LazyConcatenation,
    n_threads: int | None = None,
    n_read_threads: int | None = None,
) -> None:
    """Fills an empty Blosc2-compressed dataset with an iterator's or array's data.

    The data is taken a buffer of whole chunks along the first dimension at a
    time. Several threads each read a buffer, other threads compress the chunks
    of the buffers that have been read, and the calling thread stores them in
    order. At most two buffers per reading thread are in memory, raw or
    compressed. The dataset reads back the same as one written through the
    filter.

    Parameters
    ----------
    dataset : h5py.Dataset
        An open, writable, chunked dataset whose only HDF5 filter is Blosc2,
        with no chunk written yet.
    data : GenericDataChunkIterator, np.ndarray or LazyConcatenation
        The data, with the dataset's shape and dtype. It is read in whole
        rows, every column at once: as many whole chunks along the first
        dimension as fit in ``MAX_BUFFER_BYTES``, and at least one; from an
        iterator at most ``MAX_BUFFER_CHUNKS``, and no more bytes than its
        buffer size. Several threads read from it at the same time.
    n_threads : int, optional
        Number of threads that compress, by default one per CPU this process
        may run on, at most ``MAX_COMPRESSION_THREADS``.
    n_read_threads : int, optional
        Number of threads that read, see :func:`read_thread_count`.

    Raises
    ------
    ValueError
        If the dataset is not compressed with Blosc2 alone, or the shape or
        dtype of the data does not match the dataset.
    """
    cparams = _blosc2_cparams(dataset)
    n_rows, *row_shape = dataset.shape
    all_of_a_row = tuple(slice(0, n) for n in row_shape)
    itemsize = dataset.dtype.itemsize
    if isinstance(data, GenericDataChunkIterator):
        data_shape = tuple(data.maxshape)
        buffer_bytes = min(
            int(np.prod(data.buffer_shape)) * itemsize,
            MAX_BUFFER_BYTES,
            MAX_BUFFER_CHUNKS * dataset.chunks[0] * int(np.prod(row_shape)) * itemsize,
        )

        def read_rows(start: int, stop: int) -> np.ndarray:
            return data._get_data((slice(start, stop), *all_of_a_row))

    else:
        data_shape, buffer_bytes = data.shape, MAX_BUFFER_BYTES

        def read_rows(start: int, stop: int) -> np.ndarray:
            return data[start:stop]

    if data_shape != dataset.shape:
        raise ValueError(
            f"{dataset.file.filename}: {dataset.name} has shape {dataset.shape}, "
            f"but the data to write into it has shape {data_shape}."
        )
    if n_threads is None:
        n_threads = min(MAX_COMPRESSION_THREADS, _available_cpus())
    n_read_threads = read_thread_count(n_read_threads)

    chunk_shape = dataset.chunks
    chunk_rows = chunk_shape[0]
    block_rows = _block_rows(chunk_shape, itemsize)
    cparams.blocksize = block_rows * int(np.prod(chunk_shape[1:])) * itemsize
    # as many whole chunks along the first dimension as fit in one buffer
    row_bytes = int(np.prod(row_shape)) * itemsize
    buffer_rows = chunk_rows * max(1, buffer_bytes // (chunk_rows * row_bytes))

    def read(start: int) -> np.ndarray:
        stop = min(start + buffer_rows, n_rows)
        buffer = read_rows(start, stop)
        if buffer.shape != (stop - start, *row_shape):
            raise ValueError(
                f"{dataset.file.filename}: rows {start} to {stop} of "
                f"{dataset.name} were read with shape {buffer.shape} instead "
                f"of {(stop - start, *row_shape)}."
            )
        if buffer.dtype != dataset.dtype:
            raise ValueError(
                f"{dataset.file.filename}: {dataset.name} stores "
                f"{dataset.dtype}, but the data to write is {buffer.dtype}."
            )
        return buffer

    def compress(buffer: np.ndarray, start: int, selection: tuple[slice, ...]) -> bytes:
        rows, *rest = selection
        chunk = buffer[(slice(rows.start - start, rows.stop - start), *rest)]
        if chunk.shape != chunk_shape:
            # HDF5 stores the chunks on the edge of a dataset at full size
            full_chunk = np.zeros(chunk_shape, dtype=dataset.dtype)
            full_chunk[tuple(slice(0, n) for n in chunk.shape)] = chunk
            chunk = full_chunk
        return _compress_chunk(np.ascontiguousarray(chunk), cparams, block_rows)

    def read_and_compress(start: int) -> list[tuple[tuple[int, ...], Future]]:
        """Reads a buffer and hands its chunks to the threads that compress."""
        buffer = read(start)
        # the chunks of the buffer's rows, clipped at the dataset's edge
        selections = dataset.iter_chunks(
            (slice(start, start + len(buffer)), *all_of_a_row)
        )
        return [
            (
                tuple(dimension.start for dimension in selection),
                pool.submit(compress, buffer, start, selection),
            )
            for selection in selections
        ]

    waiting = deque(range(0, n_rows, buffer_rows))
    buffers = deque()
    # the readers end first: they hand work to the pool
    with (
        releasing_gil(),
        ThreadPoolExecutor(n_threads) as pool,
        ThreadPoolExecutor(n_read_threads) as readers,
    ):
        while waiting or buffers:
            while waiting and len(buffers) < 2 * n_read_threads:
                buffers.append(readers.submit(read_and_compress, waiting.popleft()))
            # result() raises here if a read failed or a chunk failed to compress
            for offset, frame in buffers.popleft().result():
                dataset.id.write_direct_chunk(offset, frame.result())


def fill_deferred_writes(
    deferred_writes: list,
    logger: logging.Logger | None = None,
    n_read_threads: int | None = None,
) -> None:
    """Fills the datasets that were created empty with their data.

    Each pair is taken off the list before its dataset is filled, so the list
    keeps no source alive once it is written; it is empty at the end.

    Parameters
    ----------
    deferred_writes : list
        ``(H5DataIO, source)`` pairs, as ``convert_ephys.chunked_data_io`` and
        ``convert_ephys.compress_1d`` collect them. The file holding the
        datasets must be written and still open.
    logger : logging.Logger, optional
        Logs the name of each dataset before it is filled.
    n_read_threads : int, optional
        Number of threads that read the data, see ``write_compressed_chunks``.
    """
    # first in, first out: the order the datasets were added to the file
    deferred_writes.reverse()
    while deferred_writes:
        data_io, data = deferred_writes.pop()
        if logger is not None:
            logger.info(f"FILLING {data_io.dataset.name}")
        write_compressed_chunks(data_io.dataset, data, n_read_threads=n_read_threads)
