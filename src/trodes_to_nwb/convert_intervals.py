"""Module for creating and adding epoch intervals (start/stop times) and
sample count information (mapping Trodes timestamps to system time) to the NWB file.
"""

import logging

import numpy as np
import pandas as pd
from pynwb import NWBFile, TimeSeries

from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO


def add_epochs(
    nwbfile: NWBFile,
    session_df: pd.DataFrame,
    neo_io: list[SpikeGadgetsRawIO],
):
    """Add epochs to nwbfile.

    Parameters
    ----------
    nwbfile : NWBFile
        NWB file to add epochs to.
    session_df : pd.DataFrame
        DataFrame with session file information.
    neo_io : list[SpikeGadgetsRawIO]
        List of neo_io iterators for each rec file. Contains time information.
    """
    logger = logging.getLogger("convert")
    for epoch in set(session_df.epoch):
        rec_file_list = session_df[
            (session_df.epoch == epoch) & (session_df.file_extension == ".rec")
        ]
        if len(rec_file_list) == 0:
            logger.info(f"no rec files for epoch {epoch}, No epoch interval created")
            continue
        start_time = None
        end_time = None
        logger.info(list(rec_file_list.full_path))
        for io in neo_io:
            if io.filename in list(rec_file_list.full_path):
                # The file (or split part of a file) spans its first to last
                # sample, timed on the same clock as the data
                # (RecFileDataChunkIterator.timestamps), so the epoch contains
                # every sample it labels.
                n_time = io._raw_memmap.shape[0]
                if io.sysClock_byte:
                    if not io.regressed_systime_parameters:
                        # fit on the whole file, as RecFileDataChunkIterator does
                        io.get_regressed_systime(0, None)
                    file_start_time = io.get_regressed_systime(0, 1)[0]
                    file_end_time = io.get_regressed_systime(n_time - 1, n_time)[0]
                else:
                    file_start_time = io.get_systime_from_trodes_timestamps(0, 1)[0]
                    file_end_time = io.get_systime_from_trodes_timestamps(
                        n_time - 1, n_time
                    )[0]
                if start_time is None or file_start_time < start_time:
                    start_time = float(file_start_time)
                if end_time is None or file_end_time > end_time:
                    end_time = float(file_end_time)

        tag = f"{epoch:02d}_{rec_file_list.tag.iloc[0]}"
        nwbfile.add_epoch(start_time, end_time, tag)


def add_sample_count(
    nwbfile: NWBFile,
    rec_dci: RecFileDataChunkIterator,
):
    """add sample counts to nwbfile
    nwbfile : NWBFile
        nwbfle to add sample counts to
    rec_dci: RecFileDataChunkIterator
        rec file iterator with all the rec files for the session already in it
    """
    if "sample_count" in nwbfile.processing:
        try:
            raise ValueError("sample_count already exists in nwbfile.processing")
        except ValueError as e:
            logger = logging.getLogger("convert")
            logger.error(e)
            raise

    # make the objects to add to the nwb file
    nwbfile.create_processing_module(
        name="sample_count",
        description="corespondence between sample count and timestamps",
    )

    # get the systime information
    systime = np.array(rec_dci.timestamps)
    # get the sample count information
    trodes_sample = np.concatenate(
        [neo_io.get_analogsignal_timestamps(0, None) for neo_io in rec_dci.neo_io]
    )

    # insert into nwbfile
    nwbfile.processing["sample_count"].add(
        TimeSeries(
            name="sample_count",
            description="acquisition system sample count",
            data=trodes_sample,
            timestamps=systime,
            unit="int64",
        )
    )
