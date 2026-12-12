"""Handles the conversion of raw electrophysiology (ephys) data from Trodes .rec files
into an NWB ElectricalSeries object. Includes a DataChunkIterator for efficient reading.
"""

import logging
from pathlib import Path
from warnings import warn
from xml.etree import ElementTree

import numpy as np
from hdmf.backends.hdf5 import H5DataIO
from hdmf.data_utils import GenericDataChunkIterator
from pynwb import NWBFile
from pynwb.ecephys import ElectricalSeries

from trodes_to_nwb import convert_rec_header

from .spike_gadgets_raw_io import SpikeGadgetsRawIO, SpikeGadgetsRawIOPartial

MICROVOLTS_PER_VOLT = 1e6
# Trodes 2.2.3+ reads a missing rawScalingToUv as 0.195 uV (Intan); see
# SpikeConfiguration parsing in Trodes' configuration.cpp. Older builds (1.8.2,
# 1.9.1) don't write the attribute and hardcode AD_CONVERSION_FACTOR 12780, i.e.
# 12780/65536 = 0.19501 uV per count.
TRODES_DEFAULT_RAW_SCALING_TO_UV = 0.195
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
                [neo_io.get_regressed_systime(0, None) for neo_io in self.neo_io]
            )

        else:  # use this to convert Trodes timestamps into systime based on sampling rate
            self.timestamps = np.concatenate(
                [
                    neo_io.get_systime_from_trodes_timestamps(0, None)
                    for neo_io in self.neo_io
                ]
            )

        logger.info("Reading timestamps COMPLETE")
        is_timestamps_sequential = np.all(np.diff(self.timestamps))
        if not is_timestamps_sequential:
            warn(
                "Timestamps are not sequential. This may cause problems with some software or data analysis.",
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


def get_raw_scaling_to_uv(
    spike_config: ElementTree.Element, metadata: dict, recfile: str | Path
) -> float:
    """Return the factor that converts raw ephys samples to microvolts.

    The .rec header's ``rawScalingToUv`` is used when present. Trodes stores it
    per ntrode, and all ntrodes must agree, because the converter writes one
    scaling for the whole e-series. The metadata YAML's ``raw_data_to_volts``
    is only needed for older .rec files whose header lacks it. Trodes itself
    uses about 0.195 uV then (2.2.3+ reads a missing value as 0.195; 1.8.2 and
    1.9.1 hardcode 12780/65536 = 0.19501), so a different YAML value logs a
    warning.

    Parameters
    ----------
    spike_config : ElementTree.Element
        ``SpikeConfiguration`` element of the .rec header.
    metadata : dict
        Metadata from the YAML file.
    recfile : str or Path
        Path of the .rec file the header came from, used in messages.

    Returns
    -------
    float
        Microvolts per raw sample unit.

    Raises
    ------
    ValueError
        If the ntrodes' ``rawScalingToUv`` values differ or only some ntrodes
        have one, or the header has none and the metadata's
        ``raw_data_to_volts`` is missing or not positive.
    """
    yaml_volts = metadata.get("raw_data_to_volts")
    header_values = [ntrode.attrib.get("rawScalingToUv") for ntrode in spike_config]
    present = [float(value) for value in header_values if value is not None]
    if present and (
        len(present) < len(header_values)
        or not np.allclose(present, present[0], rtol=1e-9, atol=0)
    ):
        raise ValueError(
            f"{recfile}: the .rec header's ntrodes have different rawScalingToUv "
            f"values ({sorted(set(header_values), key=str)}), but the converter "
            "writes one scaling for all channels."
        )
    if not present:
        if yaml_volts is None:
            raise ValueError(
                f"{recfile}: the .rec header has no rawScalingToUv, so the "
                "metadata YAML must set raw_data_to_volts (volts per raw sample "
                "unit, e.g. 1.95e-07 for Intan headstages)."
            )
        if yaml_volts <= 0:
            raise ValueError(
                f"{recfile}: the .rec header has no rawScalingToUv and the "
                f"metadata raw_data_to_volts is {yaml_volts}, which would zero or "
                "invert the data; set it to the headstage's volts per raw sample "
                "unit (1.95e-07 for Intan headstages)."
            )
        yaml_uv = yaml_volts * MICROVOLTS_PER_VOLT
        if not np.isclose(yaml_uv, TRODES_DEFAULT_RAW_SCALING_TO_UV):
            logging.getLogger("convert").warning(
                f"{recfile}: the .rec header has no rawScalingToUv, for which "
                f"Trodes uses about {TRODES_DEFAULT_RAW_SCALING_TO_UV} uV; using the "
                f"metadata raw_data_to_volts={yaml_volts} ({yaml_uv} uV) instead. "
                "Check that this headstage's scaling really differs."
            )
        return yaml_uv

    header_uv = present[0]
    if yaml_volts is not None and not np.isclose(
        yaml_volts * MICROVOLTS_PER_VOLT, header_uv
    ):
        logging.getLogger("convert").warning(
            f"{recfile}: ignoring metadata raw_data_to_volts={yaml_volts}; "
            f"using the .rec header's rawScalingToUv={header_uv} "
            f"({header_uv / MICROVOLTS_PER_VOLT} V)."
        )
    return header_uv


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
    conversion = get_raw_scaling_to_uv(
        rec_header.find("SpikeConfiguration"), metadata or {}, recfile[0]
    )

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
