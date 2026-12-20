"""Fill Blosc2-compressed HDF5 datasets with chunks compressed by several threads.

HDF5 compresses every chunk on the one thread that writes it. The functions
here compress the chunks of each buffer in a thread pool and store the results
with HDF5's direct chunk write, which skips the filter. Each stored chunk is a
one-chunk Blosc2 NDim array, the container the Blosc2 HDF5 filter itself
writes, so the datasets are read back through that filter like any other.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os

import blosc2
import h5py
import hdf5plugin
from hdmf.data_utils import GenericDataChunkIterator
import numpy as np

# largest block of a chunk in bytes; the filter lays out a 1 MB chunk as two
# blocks of this size
MAX_BLOCK_BYTES = 2**19
MAX_COMPRESSION_THREADS = 8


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
    if [filter_id for filter_id, *_ in filters] != [hdf5plugin.Blosc2.filter_id]:
        raise ValueError(
            f"{dataset.file.filename}: {dataset.name} must have the Blosc2 filter "
            f"({hdf5plugin.Blosc2.filter_id}) as its only HDF5 filter to be written "
            f"in compressed chunks, but its filters are "
            f"{[filter_id for filter_id, *_ in filters]}."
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
    blocks one after the other. The rows are halved while they divide evenly
    and the block is larger than ``MAX_BLOCK_BYTES``.

    Parameters
    ----------
    chunk_shape : tuple[int, ...]
        Shape of an HDF5 chunk.
    itemsize : int
        Bytes per element.

    Returns
    -------
    int
        Rows per block; it divides ``chunk_shape[0]``.
    """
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
        Rows per Blosc2 block; it must divide the number of rows of the chunk.

    Returns
    -------
    bytes
        A Blosc2 NDim array with one chunk, serialized.
    """
    # compress2 releases the GIL; filling the array's one chunk does not, but
    # only copies the compressed bytes
    compressed = blosc2.compress2(chunk, cparams=cparams)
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
    iterator: GenericDataChunkIterator,
    n_threads: int | None = None,
) -> None:
    """Fills an empty Blosc2-compressed dataset with an iterator's data.

    The data is read a buffer of whole rows of chunks at a time. The chunks of
    a buffer are compressed by a thread pool and stored in order, while another
    thread reads the next buffer, so two buffers are in memory at a time. The
    dataset reads back the same as one written through the filter.

    Parameters
    ----------
    dataset : h5py.Dataset, shape (n_time, n_channels)
        An open, writable, chunked dataset whose only HDF5 filter is Blosc2,
        with no chunk written yet.
    iterator : GenericDataChunkIterator
        Source of the data. Its ``maxshape`` must be the dataset's shape, and
        its buffer size sets how many rows are read at a time.
    n_threads : int, optional
        Number of threads that compress, by default the number of CPUs, at
        most ``MAX_COMPRESSION_THREADS``.

    Raises
    ------
    ValueError
        If the dataset is not compressed with Blosc2 alone, or the iterator's
        shape or the data it returns does not match the dataset.
    """
    cparams = _blosc2_cparams(dataset)
    n_time, n_channels = dataset.shape
    if tuple(iterator.maxshape) != dataset.shape:
        raise ValueError(
            f"{dataset.file.filename}: {dataset.name} has shape {dataset.shape}, "
            f"but the data to write into it has shape {tuple(iterator.maxshape)}."
        )
    if n_threads is None:
        n_threads = min(MAX_COMPRESSION_THREADS, os.cpu_count() or 1)

    chunk_rows, chunk_columns = dataset.chunks
    itemsize = dataset.dtype.itemsize
    block_rows = _block_rows(dataset.chunks, itemsize)
    cparams.blocksize = block_rows * chunk_columns * itemsize
    # as many whole rows of chunks as fit in one of the iterator's buffers
    buffer_bytes = int(np.prod(iterator.buffer_shape)) * itemsize
    buffer_rows = chunk_rows * max(
        1, buffer_bytes // (chunk_rows * n_channels * itemsize)
    )

    def read(start: int) -> np.ndarray:
        stop = min(start + buffer_rows, n_time)
        data = iterator._get_data((slice(start, stop), slice(0, n_channels)))
        if data.shape != (stop - start, n_channels):
            raise ValueError(
                f"{dataset.file.filename}: rows {start} to {stop} of "
                f"{dataset.name} were read with shape {data.shape} instead "
                f"of {(stop - start, n_channels)}."
            )
        if data.dtype != dataset.dtype:
            raise ValueError(
                f"{dataset.file.filename}: {dataset.name} stores "
                f"{dataset.dtype}, but the data to write is {data.dtype}."
            )
        return data

    def compress(data: np.ndarray, offset: tuple[int, int]) -> bytes:
        row, column = offset
        chunk = data[row : row + chunk_rows, column : column + chunk_columns]
        if chunk.shape != dataset.chunks:
            # HDF5 stores the chunks on the edge of a dataset at full size
            full_chunk = np.zeros(dataset.chunks, dtype=dataset.dtype)
            full_chunk[: chunk.shape[0], : chunk.shape[1]] = chunk
            chunk = full_chunk
        return _compress_chunk(np.ascontiguousarray(chunk), cparams, block_rows)

    starts = range(0, n_time, buffer_rows)
    gil_was_released = blosc2.set_releasegil(True)
    try:
        with ThreadPoolExecutor(n_threads) as pool, ThreadPoolExecutor(1) as reader:
            next_data = reader.submit(read, starts[0])
            for index, start in enumerate(starts):
                data = next_data.result()
                if index + 1 < len(starts):
                    # read the next buffer while this one is compressed
                    next_data = reader.submit(read, starts[index + 1])
                offsets = [
                    (row, column)
                    for row in range(0, len(data), chunk_rows)
                    for column in range(0, n_channels, chunk_columns)
                ]
                frames = pool.map(partial(compress, data), offsets)
                # raises here if a chunk failed to compress
                for (row, column), frame in zip(offsets, frames, strict=True):
                    dataset.id.write_direct_chunk((start + row, column), frame)
    finally:
        blosc2.set_releasegil(gil_was_released)
