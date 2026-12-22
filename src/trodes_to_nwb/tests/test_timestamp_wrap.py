"""Recordings whose uint32 Trodes timestamps start again from 0 (#169)."""

import logging
from datetime import datetime, timezone

import numpy as np
import pytest
from pynwb import NWBFile

from trodes_to_nwb import convert_ephys, spike_gadgets_raw_io
from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.convert_intervals import add_sample_count
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO
from trodes_to_nwb.tests.utils import data_path

REC_FILES = [
    str(data_path / "20230622_sample_01_a1.rec"),
    str(data_path / "20230622_sample_02_a1.rec"),
]
PART_PACKETS = 100_000
WRAPS = {
    "inside a part": 123_456,
    "at the start of a part": 2 * PART_PACKETS,
    "at the last packet of a part": 2 * PART_PACKETS - 1,
}


def session(**kwargs) -> RecFileDataChunkIterator:
    return RecFileDataChunkIterator(REC_FILES, stream_id="trodes", **kwargs)


def wrap_counter(monkeypatch, packet: int) -> None:
    """Reads the files as if the counter of the first one wrapped at `packet`.

    Both files get the same number added, so the first timestamp of the second is
    past the wrap.
    """
    reader = SpikeGadgetsRawIO(filename=REC_FILES[0])
    reader.parse_header()
    added = 2**32 - int(reader.get_analogsignal_timestamps(packet, packet + 1)[0])
    packet_values = spike_gadgets_raw_io._packet_values

    def shifted_packet_values(packets, byte, dtype):
        values = packet_values(packets, byte, dtype)
        if dtype is np.uint32:
            values = values + np.uint32(added)
        return values

    monkeypatch.setattr(spike_gadgets_raw_io, "_packet_values", shifted_packet_values)


@pytest.mark.parametrize("max_iterator_size", [PART_PACKETS, 10**9])
@pytest.mark.parametrize("packet", WRAPS.values(), ids=WRAPS)
@pytest.mark.parametrize("fill_dropped", [False, True])
@pytest.mark.parametrize("has_system_clock", [True, False])
def test_times_do_not_depend_on_a_wrap(
    monkeypatch, max_iterator_size, packet, fill_dropped, has_system_clock
):
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)
    if not has_system_clock:
        parse_header = SpikeGadgetsRawIO._parse_header

        def parse_header_without_system_clock(self):
            parse_header(self)
            self.sysClock_byte = False

        monkeypatch.setattr(
            SpikeGadgetsRawIO, "_parse_header", parse_header_without_system_clock
        )
    expected = session(interpolate_dropped_packets=fill_dropped).timestamps[:]
    wrap_counter(monkeypatch, packet)

    times = session(interpolate_dropped_packets=fill_dropped).timestamps[:]

    np.testing.assert_allclose(times, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("max_iterator_size", [PART_PACKETS, 10**9])
@pytest.mark.parametrize("packet", WRAPS.values(), ids=WRAPS)
def test_sample_count_records_the_wrap(monkeypatch, caplog, max_iterator_size, packet):
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)
    wrap_counter(monkeypatch, packet)
    rec_dci = session()
    nwbfile = NWBFile("test", "test", datetime(2023, 6, 22, tzinfo=timezone.utc))

    with caplog.at_level(logging.WARNING, logger="convert"):
        counts = add_sample_count(nwbfile, rec_dci)

    # stored as recorded: from the largest uint32 to 0
    assert counts.dtype == np.uint32
    np.testing.assert_array_equal(counts[packet - 1 : packet + 1], [2**32 - 1, 0])
    description = nwbfile.processing["sample_count"]["sample_count"].description
    assert description == (
        "acquisition system sample count\n20230622_sample_01_a1.rec: the uint32 "
        "Trodes timestamp counter wrapped 1 time(s) and was unwrapped (2**32 added) "
        f"to compute the times, at packet(s) [{packet}] (time(s) "
        f"[{rec_dci.timestamps[packet]:.6f}] s)."
    )
    assert "20230622_sample_01_a1.rec" in caplog.text


def test_sample_count_without_a_wrap_says_nothing():
    nwbfile = NWBFile("test", "test", datetime(2023, 6, 22, tzinfo=timezone.utc))
    add_sample_count(nwbfile, session())
    series = nwbfile.processing["sample_count"]["sample_count"]
    assert series.description == "acquisition system sample count"
