"""Module for creating and adding epoch intervals (start/stop times) and
sample count information (mapping Trodes timestamps to system time) to the NWB file.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from pynwb import NWBFile, TimeSeries

from trodes_to_nwb.convert_ephys import (
    RecFileDataChunkIterator,
    join_packets,
    written_in_blocks,
)
from trodes_to_nwb.packet_times import LazyConcatenation
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO

# with more missing at a wrap, say that the counter may have been restarted instead
MAX_HOURS_MISSING_AT_WRAP = 1 / 60
# Without a system clock, warn if the first packet comes later than this after the time
# in the header. In 5,276 lab recordings with a system clock, the time of the first
# packet counted from the header is more than 1 s off in 23 of 2,205 with a longer
# delay, by up to 36 minutes, and in 2 of 3,071 with a shorter one (#215).
MAX_SECONDS_TO_FIRST_PACKET = 10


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
                # the first and last packet, timed as the data, so that the epoch
                # contains every packet of the file
                file_start_time, file_end_time = io.packet_times(
                    np.array([0, len(io.counter) - 1])
                ).tolist()
                if start_time is None or file_start_time < start_time:
                    start_time = file_start_time
                if end_time is None or file_end_time > end_time:
                    end_time = file_end_time

        tag = f"{epoch:02d}_{rec_file_list.tag.iloc[0]}"
        nwbfile.add_epoch(start_time, end_time, tag)


def get_epoch_row(nwbfile: NWBFile, epoch: int, source: str) -> pd.Series:
    """Get the row of the epochs table for an epoch number.

    ``add_epochs`` tags each epoch ``"{epoch:02d}_{tag}"`` and skips epochs
    without a .rec file, so rows are matched on the epoch number at the start
    of the tag, not on their position in the table.

    Parameters
    ----------
    nwbfile : NWBFile
        NWB file whose epochs table was made by ``add_epochs``.
    epoch : int
        Epoch number, as in the session's file names.
    source : str
        Where the epoch number came from (e.g. a file), named in the error.

    Returns
    -------
    pd.Series
        The epoch's row, with ``start_time``, ``stop_time`` and ``tags``.

    Raises
    ------
    ValueError
        If no row, or more than one row, has this epoch number.
    """
    if nwbfile.epochs is None:
        epoch_df = pd.DataFrame(columns=["start_time", "stop_time", "tags"])
    else:
        epoch_df = nwbfile.epochs.to_dataframe()
    tags = [row_tags[0] for row_tags in epoch_df.tags]
    rows = epoch_df[[int(tag.split("_", 1)[0]) == epoch for tag in tags]]
    if len(rows) == 0:
        raise ValueError(
            f"Epoch {epoch} (from {source}) has no row in the epochs table, "
            f"whose tags are {tags}. add_epochs adds one row per epoch with a "
            f".rec file, tagged with the epoch number. Add the .rec file for "
            f"epoch {epoch}, or rename it if its file name has the wrong epoch "
            f"number. If epoch {epoch} has no recording, remove {epoch} from "
            "the `epochs` list of the metadata's `fs_gui_yamls` entry, or move "
            "the position tracking file out of the data folder, whichever "
            "named it."
        )
    if len(rows) > 1:
        raise ValueError(
            f"Epoch {epoch} (from {source}) matches {len(rows)} rows of the "
            f"epochs table, whose tags are {tags}. add_epochs adds one row per "
            "epoch with a .rec file, tagged with the epoch number."
        )
    return rows.iloc[0]


def _describe_counter_wraps(rec_dci: RecFileDataChunkIterator) -> str:
    """Says where the uint32 Trodes timestamps started again from 0 (#169).

    Returns
    -------
    str
        One sentence for each file with wraps, each on a new line, or "".
    """
    logger = logging.getLogger("convert")
    sampling_rate = rec_dci.neo_io[0]._sampling_rate
    first_packet = 0
    sentences = []
    for filename, clock in zip(
        rec_dci.rec_file_path, rec_dci.packet_clocks, strict=True
    ):
        packets = clock.counter.wraps()
        if len(packets) > 0:
            times = ", ".join(
                f"{time:.6f}" for time in rec_dci.timestamps[first_packet + packets]
            )
            sentence = (
                f"{Path(filename).name}: the uint32 Trodes timestamp counter wrapped "
                f"{len(packets)} time(s) and was unwrapped (2**32 added) to compute "
                f"the times, at packet(s) {packets.tolist()} (time(s) [{times}] s)"
            )
            missing = clock.counter[packets] - clock.counter[packets - 1] - 1
            hours = missing.max() / sampling_rate / 3600
            if hours > MAX_HOURS_MISSING_AT_WRAP:
                sentence += (
                    f". Up to {hours:.1f} h of counts are missing there. If the counter "
                    "started again from 0 instead, the times after it are too late"
                )
            logger.warning(sentence)
            sentences.append(f"\n{sentence}.")
        first_packet += len(clock.counter)
    return "".join(sentences)


def _describe_late_first_packets(rec_dci: RecFileDataChunkIterator) -> str:
    """Says which files without a system clock may have a wrong start time (#215).

    Returns
    -------
    str
        One sentence for each file whose first packet comes long after the time in its
        header, each on a new line, or "".
    """
    delays = {
        io.filename: io.seconds_from_creation_to_first_packet()
        for io in rec_dci.neo_io
        if not io.sysClock_byte
    }
    sentences = [
        f"{Path(filename).name}: the times of this file may all be wrong by the same "
        "amount. It has no system clock, so they are counted from the time in its "
        f"header, and its first packet comes {delay:.1f} s after that by the Trodes "
        f"counter. After more than {MAX_SECONDS_TO_FIRST_PACKET} s, about 1 in 100 "
        "recordings starts seconds to minutes earlier or later than that."
        for filename, delay in delays.items()
        if delay > MAX_SECONDS_TO_FIRST_PACKET
    ]
    for sentence in sentences:
        logging.getLogger("convert").warning(sentence)
    return "".join(f"\n{sentence}" for sentence in sentences)


def add_sample_count(
    nwbfile: NWBFile,
    rec_dci: RecFileDataChunkIterator,
) -> LazyConcatenation:
    """add sample counts to nwbfile

    The stored sample counts are the counter as recorded, a uint32. If it wrapped,
    the description of the series says at which packets and times. It also says which
    files without a system clock may have a wrong start time.

    nwbfile : NWBFile
        nwbfle to add sample counts to
    rec_dci: RecFileDataChunkIterator
        rec file iterator with all the rec files for the session already in it,
        which read their clock and does not fill in dropped packets

    Returns
    -------
    LazyConcatenation, shape (n_samples,)
        The acquisition system sample counts, computed when they are read.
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

    # get the sample count information
    trodes_sample = join_packets(
        rec_dci.neo_io, [io.trodes_timestamps for io in rec_dci.neo_io], np.uint32
    )

    # insert into nwbfile
    nwbfile.processing["sample_count"].add(
        TimeSeries(
            name="sample_count",
            description="acquisition system sample count"
            + _describe_counter_wraps(rec_dci)
            + _describe_late_first_packets(rec_dci),
            data=written_in_blocks(trodes_sample),
            timestamps=written_in_blocks(rec_dci.timestamps),
            unit="int64",
        )
    )
    return trodes_sample
