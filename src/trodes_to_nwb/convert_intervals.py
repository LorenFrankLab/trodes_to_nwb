"""Module for creating and adding epoch intervals (start/stop times) and
sample count information (mapping Trodes timestamps to system time) to the NWB file.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from pynwb import NWBFile, TimeSeries

from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO

MILLISECONDS_PER_SECOND = 1e3
NANOSECONDS_PER_SECOND = 1e9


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
                file_start_time = (
                    float(io.system_time_at_creation) / MILLISECONDS_PER_SECOND
                )
                if start_time is None or file_start_time < start_time:
                    start_time = file_start_time
                n_time = io._raw_memmap.shape[0]
                if io.sysClock_byte:
                    file_end_time = (
                        np.max(io.get_sys_clock(n_time - 1, n_time))
                        / NANOSECONDS_PER_SECOND
                    )
                else:
                    file_end_time = np.max(
                        io.get_systime_from_trodes_timestamps(n_time - 1, n_time)
                    )
                if end_time is None or file_end_time > end_time:
                    end_time = float(file_end_time)

        tag = f"{epoch:02d}_{rec_file_list.tag.iloc[0]}"
        nwbfile.add_epoch(start_time, end_time, tag)


def _describe_garbage_tails(neo_io: list[SpikeGadgetsRawIO]) -> str:
    """Describe each .rec file whose garbage tail was dropped (#235).

    Parameters
    ----------
    neo_io : list[SpikeGadgetsRawIO]
        Readers of the session's rec files; a file split into partial readers
        appears several times.

    Returns
    -------
    str
        One sentence per truncated file, each starting with a newline, or "" if
        no file was truncated.
    """
    tails = {io.filename: io.garbage_tail for io in neo_io if io.garbage_tail}
    return "".join(
        f"\nGarbage tail dropped from {Path(filename).name}: kept {tail.n_packets_kept}"
        f" of {tail.n_packets_in_file} packets; last kept packet: Trodes timestamp"
        f" {tail.last_kept_trodes_timestamp}, SysClock "
        + (
            f"{tail.last_kept_sysclock_ns} ns."
            if tail.last_kept_sysclock_ns is not None
            else "not recorded."
        )
        for filename, tail in tails.items()
    )


def add_sample_count(
    nwbfile: NWBFile,
    rec_dci: RecFileDataChunkIterator,
):
    """add sample counts to nwbfile

    If a rec file ended in garbage packets, which were dropped when it was read,
    the description of the sample_count series records the file name, the
    original and kept packet counts, and the Trodes timestamp and SysClock of the
    last kept packet.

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
            description="acquisition system sample count"
            + _describe_garbage_tails(rec_dci.neo_io),
            data=trodes_sample,
            timestamps=systime,
            unit="int64",
        )
    )
