"""Handles the conversion of raw electrophysiology (ephys) data from Trodes .rec files
into an NWB ElectricalSeries object. Includes a DataChunkIterator for efficient reading.
"""

import logging
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from warnings import warn

import hdf5plugin
import numpy as np
from hdmf.backends.hdf5 import H5DataIO
from hdmf.data_utils import GenericDataChunkIterator
from pynwb import NWBFile
from pynwb.ecephys import ElectricalSeries

from trodes_to_nwb import convert_rec_header

from .packet_times import LazyConcatenation, distinct_steps
from .parallel_compression import ARRAY_BUFFER_BYTES
from .spike_gadgets_raw_io import (
    PacketClock,
    SpikeGadgetsRawIO,
    SpikeGadgetsRawIOPartial,
)

MICROVOLTS_PER_VOLT = 1e6
VOLTS_PER_MICROVOLT = 1e-6
MILLISECONDS_PER_SECOND = 1e3
NANOSECONDS_PER_SECOND = 1e9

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
# chunk length of the 1-D timestamp and sample count arrays (1 MB of float64)
DEFAULT_CHUNK_1D = 131072

# HDF5 filter for the large datasets: Blosc2 with zstd level 6 and bit shuffle.
# Readers must import hdf5plugin (or set HDF5_PLUGIN_PATH) to read these datasets.
COMPRESSION = hdf5plugin.Blosc2(
    cname="zstd", clevel=6, filters=hdf5plugin.Blosc2.BITSHUFFLE
)


def compression_kwargs(compress: bool) -> dict:
    """Returns the ``H5DataIO`` keyword arguments that select the compression.

    Parameters
    ----------
    compress : bool
        Whether the dataset is to be compressed.

    Returns
    -------
    dict
        ``compression`` and ``compression_opts`` from ``COMPRESSION`` plus
        ``allow_plugin_filters=True`` if ``compress``, otherwise empty.
    """
    if not compress:
        return {}
    return {**COMPRESSION, "allow_plugin_filters": True}


def compress_1d(
    data: np.ndarray | LazyConcatenation,
    compress: bool,
    deferred_writes: list | None = None,
) -> np.ndarray | GenericDataChunkIterator | H5DataIO:
    """Wraps a 1-D array so that it is written chunked and compressed, or defers it.

    Parameters
    ----------
    data : np.ndarray or LazyConcatenation, shape (n_samples,)
        Timestamps or sample counts. A lazy array is never computed as a whole.
    compress : bool
        Whether the dataset is to be compressed.
    deferred_writes : list, optional
        If given and the array is compressed, the dataset is created empty and
        ``(H5DataIO, data)`` is appended to this list, for the caller to fill
        as described in ``chunked_data_io``. By default None: the data is
        written with the rest of the file, compressed on one thread.

    Returns
    -------
    np.ndarray, GenericDataChunkIterator or H5DataIO
        ``data`` wrapped for a compressed write if ``compress``; with
        ``deferred_writes``, the description of the empty compressed dataset,
        without ``data``. Otherwise an array unchanged, which is written as one
        contiguous block, or an iterator over a lazy array, which is written
        chunked. An empty ``data`` is returned as an array, because HDF5 cannot
        chunk it.
    """
    if len(data) == 0:
        return np.asarray(data)
    chunks = (min(len(data), DEFAULT_CHUNK_1D),)
    if compress and deferred_writes is not None:
        return _deferred_data_io(data, data.shape, chunks, deferred_writes)
    if isinstance(data, LazyConcatenation):
        # pynwb would write it as one array, computing every value at once
        data = _BlockIterator(
            data, chunk_shape=chunks, buffer_gb=ARRAY_BUFFER_BYTES / 1e9
        )
    if not compress:
        return data
    return H5DataIO(data, chunks=chunks, **compression_kwargs(True))


class _BlockIterator(GenericDataChunkIterator):
    """Gives a 1-D array to HDF5 a block at a time."""

    def __init__(self, data: np.ndarray | LazyConcatenation, **kwargs) -> None:
        self._data = data
        super().__init__(**kwargs)

    def _get_data(self, selection: tuple[slice]) -> np.ndarray:
        return self._data[selection[0]]

    def _get_maxshape(self) -> tuple[int]:
        return self._data.shape

    def _get_dtype(self) -> np.dtype:
        return self._data.dtype


def _deferred_data_io(
    source, shape: tuple[int, ...], chunks: tuple[int, ...], deferred_writes: list
) -> H5DataIO:
    """Describes an empty compressed dataset and queues ``source`` to fill it.

    Parameters
    ----------
    source : np.ndarray, LazyConcatenation or RecFileDataChunkIterator
        The data the dataset is filled with after the file is written.
    shape : tuple[int, ...]
        Shape of the dataset, the full shape of ``source``.
    chunks : tuple[int, ...]
        HDF5 chunk shape of the dataset.
    deferred_writes : list
        ``(H5DataIO, source)`` is appended to it.

    Returns
    -------
    H5DataIO
        The description of the empty dataset.
    """
    data_io = H5DataIO(
        shape=shape, dtype=source.dtype, chunks=chunks, **compression_kwargs(True)
    )
    deferred_writes.append((data_io, source))
    return data_io


def chunked_data_io(
    rec_dci: "RecFileDataChunkIterator",
    chunks: tuple[int, int],
    compress: bool,
    deferred_writes: list | None = None,
) -> H5DataIO:
    """Wraps an iterator's data so that it is written chunked.

    Parameters
    ----------
    rec_dci : RecFileDataChunkIterator
        Source of the data, shape (n_time, n_channels).
    chunks : tuple[int, int]
        HDF5 chunk shape of the dataset.
    compress : bool
        Whether the dataset is to be compressed.
    deferred_writes : list, optional
        If given and ``compress``, the dataset is created empty and
        ``(H5DataIO, rec_dci)`` is appended to this list. After the file is
        written, the caller must fill the dataset with
        ``parallel_compression.write_compressed_chunks(data_io.dataset, rec_dci)``
        while the file is still open. By default None: the data is written
        with the rest of the file, compressed on one thread.

    Returns
    -------
    H5DataIO
        The wrapped data, or the description of the empty dataset.
    """
    if compress and deferred_writes is not None:
        return _deferred_data_io(
            rec_dci, tuple(rec_dci.maxshape), chunks, deferred_writes
        )
    return H5DataIO(rec_dci, chunks=chunks, **compression_kwargs(compress))


# rows each thread reads and scales at a time
READ_BLOCK_TIME_DIM = 4 * DEFAULT_CHUNK_TIME_DIM
# measured on a 64-core machine, 128 channels read from the page cache: 16 and
# 32 threads were no faster than 8
MAX_READ_THREADS = 8


def join_packets(
    neo_io: list[SpikeGadgetsRawIO],
    read_packets: list[Callable[[slice | np.ndarray], np.ndarray]],
    dtype: type,
) -> LazyConcatenation:
    """A value of every packet of several readers, computed when it is read.

    Parameters
    ----------
    neo_io : list[SpikeGadgetsRawIO]
        The readers, in order.
    read_packets : list[Callable]
        For each reader, its method that gives the value of some packets, e.g.
        `packet_times` or `trodes_timestamps`.
    dtype : type
        Type of the values.
    """
    counters = [io.counter for io in neo_io]
    return LazyConcatenation(
        read_packets,
        [counter.starts for counter in counters],
        [len(counter) for counter in counters],
        dtype,
    )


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
        n_read_threads: int | None = None,
        packet_clocks: list[PacketClock] | None = None,
        keep_packet_headers: bool = False,
        include_multiplexed: bool = True,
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
        timestamps : np.ndarray or LazyConcatenation, shape (n_samples,), optional
            timestamps to use, in seconds; stored as float64. Can provide efficiency improvements by skipping recalculating timestamps from rec files, by default None
        behavior_only : bool, optional
            indicate if file contains only behavior data (no e-phys), by default False
        n_read_threads : int, optional
            number of threads that read and scale the data, and that read the
            packet timestamps and system clock of each file, at least 1. By
            default the number of CPUs this process may run on, capped at 8.
        packet_clocks : list[PacketClock], optional
            `packet_clocks` of another iterator over the same files, so that the
            timestamps and system clock are not read from the files again. By
            default they are read, unless `timestamps` is given. If they hold the
            packet headers, a stream other than ``trodes`` is read from those.
        keep_packet_headers : bool, optional
            Whether to keep the packet headers in `packet_clocks`, for readers of
            the digital and analog inputs, by default False.
        include_multiplexed : bool, optional
            with `is_analog`, whether the multiplexed channels (headstage sensors)
            follow the channels of `nwb_hw_channel_order`, by default True.
        kwargs : dict
            additional arguments to pass to GenericDataChunkIterator. Unless
            `chunk_mb` or `chunk_shape` is given, `chunk_shape` defaults to
            (min(DEFAULT_CHUNK_TIME_DIM, n_time), min(DEFAULT_CHUNK_MAX_CHANNEL_DIM,
            n_channels)), the chunks the NWB datasets are written with; a
            `buffer_shape` must then be a multiple of it.
        """
        if not rec_file_path:
            raise FileNotFoundError("Must provide at least one rec file path")
        logger = logging.getLogger("convert")
        self.conversion = conversion
        self.rec_file_path = rec_file_path
        self.is_analog = is_analog
        if n_read_threads is None:
            # the CPUs this process may run on (taskset, SLURM), where the OS
            # reports them
            if hasattr(os, "sched_getaffinity"):
                n_cpus = len(os.sched_getaffinity(0))
            else:
                n_cpus = os.cpu_count() or 1
            n_read_threads = min(MAX_READ_THREADS, n_cpus)
        elif n_read_threads < 1:
            raise ValueError(f"n_read_threads must be at least 1, got {n_read_threads}")
        self.n_read_threads = n_read_threads
        # indexes into self.neo_io of the files read from at least once
        self._files_read = set()
        self.neo_io = [
            SpikeGadgetsRawIO(
                filename=file,
                interpolate_dropped_packets=interpolate_dropped_packets,
                n_read_threads=self.n_read_threads,
                append_multiplexed=include_multiplexed,
            )
            for file in rec_file_path
        ]  # get all streams for all files
        logger.info("Parsing headers")
        [neo_io.parse_header() for neo_io in self.neo_io]
        # TODO see what else spikeinterface does and whether it is necessary
        logger.info("Parsing header COMPLETE")
        # Read the clock of each file once, for this iterator and for others given
        # its packet_clocks.
        if packet_clocks is not None:
            for neo_io, clock in zip(self.neo_io, packet_clocks, strict=True):
                neo_io.load_packet_clock(clock)
        elif timestamps is None:
            packet_clocks = [
                neo_io.load_packet_clock(keep_headers=keep_packet_headers)
                for neo_io in self.neo_io
            ]
        self.packet_clocks = packet_clocks
        # for now, make sure that there is only one block, one segment, and four streams:
        # Controller_DIO_digital
        # ECU_digital
        # ECU_analog
        # trodes
        assert all(neo_io.block_count() == 1 for neo_io in self.neo_io)
        assert all(neo_io.segment_count(0) == 1 for neo_io in self.neo_io)
        for neo_io in self.neo_io:
            if neo_io.signal_streams_count() != 4 - behavior_only:
                streams = ", ".join(s["id"] for s in neo_io.header["signal_streams"])
                raise ValueError(
                    f"{neo_io.filename}: the recording has the streams {streams}. It "
                    "needs the digital inputs of the controller, the digital and the "
                    "analog channels of the ECU, and, unless behavior_only is set, "
                    "the ephys (trodes)."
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
        if stream_id != "trodes":
            for neo_io in self.neo_io:
                neo_io.read_from_headers()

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
        if self.is_analog and include_multiplexed:
            self.n_multiplexed_channel += len(self.neo_io[0].multiplexed_channel_xml)

        # order that the hw channels are in within the nwb table
        if nwb_hw_channel_order is None:
            nwb_hw_channel_order = []
        if len(nwb_hw_channel_order) == 0:  # TODO: raise error instead?
            self.nwb_hw_channel_order = np.arange(self.n_channel)
        else:
            self.nwb_hw_channel_order = nwb_hw_channel_order

        if len(self.nwb_hw_channel_order) < self.n_channel:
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
        if isinstance(timestamps, LazyConcatenation):
            self.timestamps = timestamps
        elif timestamps is not None:
            # float64 seconds, as computed below and required by NWB; a
            # compressed dataset written later is created with this type
            self.timestamps = np.asarray(timestamps, dtype=np.float64)
        elif self.neo_io[0].sysClock_byte:  # use this if have sysClock
            for neo_io in self.neo_io:
                neo_io.fit_regressed_systime()
            self.timestamps = join_packets(
                self.neo_io, [io.fitted_times for io in self.neo_io], np.float64
            )
        else:  # use this to convert Trodes timestamps into systime based on sampling rate
            self.timestamps = join_packets(
                self.neo_io, [io.times_from_creation for io in self.neo_io], np.float64
            )

        logger.info("Reading timestamps COMPLETE")
        is_timestamps_sequential = np.all(distinct_steps(self.timestamps) > 0)
        if not is_timestamps_sequential:
            warn(
                "Timestamps are not sequential: some repeat or go backwards. This may cause problems with some software or data analysis.",
                stacklevel=2,
            )

        self.n_time = [
            neo_io.get_signal_size(
                block_index=self.block_index,
                seg_index=self.seg_index,
                stream_index=self.stream_index,
            )
            for neo_io in self.neo_io
        ]

        # Match the chunks that add_raw_ephys and add_analog_data give H5DataIO.
        # hdmf makes each buffer a whole multiple of chunk_shape (cut short only
        # at the end of the data), so no HDF5 chunk is split between two
        # buffers and written (and with a compression filter, compressed) twice.
        if "chunk_mb" not in kwargs:
            n_time_total, n_channel_total = self._get_maxshape()
            kwargs.setdefault(
                "chunk_shape",
                (
                    min(DEFAULT_CHUNK_TIME_DIM, int(n_time_total)),
                    min(DEFAULT_CHUNK_MAX_CHANNEL_DIM, n_channel_total),
                ),
            )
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
                self._read_scaled(
                    io_stream,
                    i_start=int(i - file_start_ind[io_stream]),
                    i_stop=int(
                        min(
                            time_index[-1] - file_start_ind[io_stream],
                            self.n_time[io_stream],
                        )
                    )
                    + 1,
                    channel_ids=channel_ids,
                )
            )
            i += min(
                self.n_time[io_stream]
                - (i - file_start_ind[io_stream]),  # if added up to the end of stream
                time_index[-1] - i,  # if finished in this stream
            )

        data = data[0] if len(data) == 1 else np.concatenate(data)
        # Handle the appended multiplex data
        if self.n_multiplexed_channel > 0:
            n_multiplex = self.n_multiplexed_channel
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
            # The indices increase, so as many as there are columns means every
            # column in order, as hdmf's default buffers ask for: no copy then.
            if len(return_indices) != data.shape[1]:
                data = data[:, return_indices]

        return data

    def _read_scaled(
        self, io_stream: int, i_start: int, i_stop: int, channel_ids: list[str]
    ) -> np.ndarray:
        """Read rows of one file, scaled and truncated to int16.

        The rows are read and scaled a block at a time, by up to
        `self.n_read_threads` threads when there is more than one block (with
        multiplexed channels, on the first read of a file, the first block is read
        first, alone). The values equal
        ``(raw * conversion).astype("int16")`` for the whole range.

        Parameters
        ----------
        io_stream : int
            Index of the file in `self.neo_io`.
        i_start : int
            First row of the file to read.
        i_stop : int
            Row of the file to stop before. Rows past the end of the file are
            left out.
        channel_ids : list[str]
            Ids of the channels to read, in output column order.

        Returns
        -------
        np.ndarray, shape (n_rows, len(channel_ids) + n_multiplexed_channel)
            The scaled data as int16, with n_rows = min(i_stop, rows in the
            file) - i_start. The multiplexed channels, if any, follow the
            requested ones and are scaled too.
        """
        neo_io = self.neo_io[io_stream]
        i_stop = min(i_stop, self.n_time[io_stream])
        # resolved once here, not once per block
        channel_indexes = neo_io.channel_id_to_index(self.stream_index, channel_ids)
        scaled = np.empty(
            (i_stop - i_start, len(channel_ids) + self.n_multiplexed_channel),
            dtype="int16",
        )

        def read_block(block_start: int) -> None:
            block_stop = min(block_start + READ_BLOCK_TIME_DIM, i_stop)
            block = neo_io.get_analogsignal_chunk(
                block_index=self.block_index,
                seg_index=self.seg_index,
                i_start=block_start,
                i_stop=block_stop,
                stream_index=self.stream_index,
                channel_indexes=channel_indexes,
            )
            out = scaled[block_start - i_start : block_stop - i_start]
            # np.multiply would spread a single row or column over all of `out`
            if block.shape != out.shape:
                raise ValueError(
                    f"{neo_io.filename}: rows {block_start}:{block_stop} were read "
                    f"as shape {block.shape}, expected {out.shape}"
                )
            np.multiply(block, self.conversion, out=out, casting="unsafe")

        block_starts = range(i_start, i_stop, READ_BLOCK_TIME_DIM)
        if self.n_read_threads == 1 or len(block_starts) == 1:
            for block_start in block_starts:
                read_block(block_start)
        else:
            if self.n_multiplexed_channel > 0 and io_stream not in self._files_read:
                # The first read from a reader goes through the whole file for
                # its multiplexed channels and keeps the result. Read one block
                # before starting the threads, so that they do not each do that.
                read_block(block_starts[0])
                block_starts = block_starts[1:]
            with ThreadPoolExecutor(self.n_read_threads) as pool:
                # list() raises here if a block failed
                list(pool.map(read_block, block_starts))
        self._files_read.add(io_stream)
        return scaled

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
    compress: bool = True,
    n_read_threads: int | None = None,
    deferred_writes: list | None = None,
    packet_clocks: list[PacketClock] | None = None,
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
    compress : bool, optional
        Whether to compress the data and timestamps with ``COMPRESSION``, by
        default True.
    n_read_threads : int, optional
        number of threads that read and scale the data, at least 1. By default the
        number of CPUs this process may run on, capped at 8.
    deferred_writes : list, optional
        If given and ``compress``, the data and the timestamps are not written
        with the rest of the file; an ``(H5DataIO, source)`` pair for each is
        appended. See ``chunked_data_io``. By default None.
    packet_clocks : list[PacketClock], optional
        `packet_clocks` of another iterator over the same files. By default the
        timestamps and system clock are read from the files.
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
        n_read_threads=n_read_threads,
        packet_clocks=packet_clocks,
    )  # can set buffer_gb if needed

    # (16384, 32) chunks of dtype int16 (2 bytes) is 1 MB, which is recommended
    # by studies by the NWB team.
    data_data_io = chunked_data_io(
        rec_dci,
        chunks=(
            DEFAULT_CHUNK_TIME_DIM,
            min(rec_dci.n_channel, DEFAULT_CHUNK_MAX_CHANNEL_DIM),
        ),
        compress=compress,
        deferred_writes=deferred_writes,
    )

    # do we want to pull the timestamps from the rec file? or is there another source?
    eseries = ElectricalSeries(
        name="e-series",
        data=data_data_io,
        timestamps=compress_1d(rec_dci.timestamps, compress, deferred_writes),
        electrodes=electrode_table_region,  # TODO
        conversion=VOLTS_PER_MICROVOLT,
        offset=0.0,  # TODO
    )

    nwbfile.add_acquisition(eseries)
