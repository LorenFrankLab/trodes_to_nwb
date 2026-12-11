"""Module for creating and adding epoch intervals (start/stop times) and
sample count information (mapping Trodes timestamps to system time) to the NWB file.
"""

import logging
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
from pynwb import NWBFile, TimeSeries

from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO, find_uint32_wraps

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


def _describe_counter_wraps(
    neo_io: list[SpikeGadgetsRawIO],
    trodes_samples: list[np.ndarray],
    systime: np.ndarray,
) -> str:
    """Describe the uint32 counter wraps unwrapped before each SysClock fit (#169).

    Every backward step of the Trodes timestamp counter larger than 2**31 is
    taken as a uint32 wrap and unwrapped by ``get_regressed_systime``, which
    times the files that have SysClock. This records, per such file, where.

    Parameters
    ----------
    neo_io : list[SpikeGadgetsRawIO]
        Readers of the session's rec files, in order; a file split into partial
        readers appears several times in a row.
    trodes_samples : list[np.ndarray]
        The Trodes timestamp counter of each reader.
    systime : np.ndarray, shape (n_samples,)
        Time (s) of every sample of the concatenated readers.

    Returns
    -------
    str
        One sentence per file with wraps, each starting with a newline, or "".
    """
    logger = logging.getLogger("convert")
    starts = np.cumsum([0] + [len(samples) for samples in trodes_samples])
    readers = zip(neo_io, trodes_samples, starts)
    sentences = []
    for filename, file_readers in groupby(readers, key=lambda r: r[0].filename):
        file_readers = list(file_readers)
        if not file_readers[0][0].sysClock_byte:
            continue  # timed from the counter alone, without get_regressed_systime
        wraps = find_uint32_wraps(np.concatenate([r[1] for r in file_readers]))
        if wraps.size == 0:
            continue
        times = ", ".join(f"{t:.6f}" for t in systime[file_readers[0][2] + wraps])
        sentence = (
            f"{Path(filename).name}: the uint32 Trodes timestamp counter wrapped "
            f"{wraps.size} time(s) and was unwrapped (2**32 added) before the "
            f"SysClock fit, at packet(s) {wraps.tolist()} (time(s) [{times}] s)"
        )
        logger.warning(sentence)
        sentences.append(f"\n{sentence}.")
    return "".join(sentences)


def add_sample_count(
    nwbfile: NWBFile,
    rec_dci: RecFileDataChunkIterator,
):
    """add sample counts to nwbfile

    If the uint32 Trodes timestamp counter of a rec file with SysClock wrapped
    and was unwrapped, the description of the sample_count series records the
    file name, the packet index (row of the file) after each wrap and its time.
    The stored sample counts are the counter as recorded (wrapped).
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
    trodes_samples = [
        neo_io.get_analogsignal_timestamps(0, None) for neo_io in rec_dci.neo_io
    ]
    trodes_sample = np.concatenate(trodes_samples)

    # insert into nwbfile
    nwbfile.processing["sample_count"].add(
        TimeSeries(
            name="sample_count",
            description="acquisition system sample count"
            + _describe_counter_wraps(rec_dci.neo_io, trodes_samples, systime),
            data=trodes_sample,
            timestamps=systime,
            unit="int64",
        )
    )
