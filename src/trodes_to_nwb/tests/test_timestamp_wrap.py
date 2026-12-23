"""Recordings whose uint32 Trodes timestamps start again from 0 (#169)."""

import logging
from collections.abc import Callable

import numpy as np
import pytest
from pynwb.testing.mock.file import mock_NWBFile

from trodes_to_nwb import convert_ephys, spike_gadgets_raw_io
from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.convert_intervals import add_sample_count
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO
from trodes_to_nwb.tests.utils import data_path, open_rec, remove_system_clock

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


def change_counter(monkeypatch, change: Callable[[np.ndarray], np.ndarray]) -> None:
    """Reads the files with `change` applied to the uint32 counter of each block."""
    packet_values = spike_gadgets_raw_io._packet_values

    def changed_packet_values(packets, byte, dtype):
        values = packet_values(packets, byte, dtype)
        return change(values) if dtype is np.uint32 else values

    monkeypatch.setattr(spike_gadgets_raw_io, "_packet_values", changed_packet_values)


def wrap_counter(monkeypatch, packet: int, file: str = REC_FILES[0]) -> None:
    """Reads the files as if the counter of one wrapped at `packet`.

    Both files get the same number added, also to the timestamp in their headers.
    """
    reader = open_rec(file)
    added = 2**32 - int(reader.get_analogsignal_timestamps(packet, packet + 1)[0])
    change_counter(monkeypatch, lambda values: values + np.uint32(added))
    parse_header = SpikeGadgetsRawIO._parse_header

    def parse_shifted_header(self):
        parse_header(self)
        self.timestamp_at_creation = str(
            (int(self.timestamp_at_creation) + added) % 2**32
        )

    monkeypatch.setattr(SpikeGadgetsRawIO, "_parse_header", parse_shifted_header)


@pytest.mark.parametrize("max_iterator_size", [PART_PACKETS, 10**9])
def test_times_without_a_system_clock(monkeypatch, max_iterator_size):
    """Over a range of more than 2**32 values, with two pauses of 25 h."""
    reader = open_rec(REC_FILES[0])
    first = int(reader.get_analogsignal_timestamps(0, 1)[0])
    pauses = [80_000, 250_000]  # the longest run is between them
    remove_system_clock(monkeypatch)
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)

    def add_pauses(values):
        n_pauses = np.searchsorted(pauses, values - first, "right").astype(np.uint32)
        return values + n_pauses * np.uint32(25 * 3600 * 30_000)

    change_counter(monkeypatch, add_pauses)

    times = RecFileDataChunkIterator(REC_FILES[:1], stream_id="trodes").timestamps[:]

    packets = np.arange(len(times))
    seconds = packets / 30_000 + 25 * 3600 * np.searchsorted(pauses, packets, "right")
    created = int(reader.system_time_at_creation) / 1000
    created_to_first = (first - int(reader.timestamp_at_creation)) / 30_000
    np.testing.assert_allclose(
        times, created + created_to_first + seconds, rtol=0, atol=1e-6
    )


@pytest.mark.parametrize("fill_dropped", [False, True])
def test_parts_without_a_system_clock_go_on_from_each_other(monkeypatch, fill_dropped):
    """The time of a packet is counted from the start of its file, not of its part."""
    remove_system_clock(monkeypatch)
    expected = session(interpolate_dropped_packets=fill_dropped).timestamps[:]
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", PART_PACKETS)

    rec_dci = session(interpolate_dropped_packets=fill_dropped)

    assert len(rec_dci.neo_io) > len(REC_FILES)
    np.testing.assert_array_equal(rec_dci.timestamps[:], expected)


@pytest.mark.parametrize("max_iterator_size", [PART_PACKETS, 10**9])
@pytest.mark.parametrize("packet", WRAPS.values(), ids=WRAPS)
@pytest.mark.parametrize("fill_dropped", [False, True])
@pytest.mark.parametrize("has_system_clock", [True, False])
def test_times_do_not_depend_on_a_wrap(
    monkeypatch, max_iterator_size, packet, fill_dropped, has_system_clock
):
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)
    if not has_system_clock:
        remove_system_clock(monkeypatch)
    expected = session(interpolate_dropped_packets=fill_dropped).timestamps[:]
    wrap_counter(monkeypatch, packet)

    times = session(interpolate_dropped_packets=fill_dropped).timestamps[:]

    np.testing.assert_allclose(times, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("max_iterator_size", [PART_PACKETS, 10**9])
@pytest.mark.parametrize("packet", WRAPS.values(), ids=WRAPS)
def test_times_go_on_during_a_long_pause(monkeypatch, max_iterator_size, packet):
    """Of 25 h, more than half the time in which the counter wraps."""
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)
    reader = open_rec(REC_FILES[0])
    expected = reader.get_sys_clock(0, None) / 1e9
    expected[packet:] += 25 * 3600
    start = int(reader.get_analogsignal_timestamps(packet, packet + 1)[0])
    packet_values = spike_gadgets_raw_io._packet_values

    def paused_packet_values(packets, byte, dtype):
        counter = packet_values(packets, reader._timestamp_byte, np.uint32)
        is_after = counter >= start
        values = packet_values(packets, byte, dtype)
        if dtype is np.uint32:
            return values + np.uint32(25 * 3600 * 30_000) * is_after
        return values + int(25 * 3600 * 1e9) * is_after

    monkeypatch.setattr(spike_gadgets_raw_io, "_packet_values", paused_packet_values)

    times = RecFileDataChunkIterator(REC_FILES[:1], stream_id="trodes").timestamps[:]

    # the counter runs at 30 kHz only to a few ppm, some 0.1 s in 25 h
    np.testing.assert_allclose(times, expected, rtol=0, atol=1)
    assert np.all(np.diff(times) > 0)


@pytest.mark.parametrize("max_iterator_size", [PART_PACKETS, 10**9])
@pytest.mark.parametrize("packet", WRAPS.values(), ids=WRAPS)
def test_sample_count_records_the_wrap(monkeypatch, caplog, max_iterator_size, packet):
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)
    wrap_counter(monkeypatch, packet)
    rec_dci = session()
    nwbfile = mock_NWBFile()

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


def test_a_wrap_after_a_long_gap_may_be_a_restart(monkeypatch):
    """A counter that starts again from 0 looks the same as one that wrapped."""
    remove_system_clock(monkeypatch)
    reader = open_rec(REC_FILES[0])
    start = int(reader.get_analogsignal_timestamps(5000, 5001)[0])

    def restart(values):
        return np.where(values >= start, values - start, values).astype(np.uint32)

    change_counter(monkeypatch, restart)
    rec_dci = RecFileDataChunkIterator(REC_FILES[:1], stream_id="trodes")
    nwbfile = mock_NWBFile()

    add_sample_count(nwbfile, rec_dci)

    hours = (2**32 - start) / 30_000 / 3600
    description = nwbfile.processing["sample_count"]["sample_count"].description
    assert "at packet(s) [5000]" in description
    assert (
        f"Up to {hours:.1f} h of counts are missing there. If the counter started "
        "again from 0 instead, the times after it are too late"
    ) in description


def test_sample_count_records_a_wrap_in_the_second_file(monkeypatch):
    """Its packet is counted in the file, and its time is that of the packet."""
    reader = open_rec(REC_FILES[0])
    n_first = reader._raw_memmap.shape[0]
    wrap_counter(monkeypatch, 5000, file=REC_FILES[1])
    rec_dci = session()
    nwbfile = mock_NWBFile()

    add_sample_count(nwbfile, rec_dci)

    description = nwbfile.processing["sample_count"]["sample_count"].description
    assert "20230622_sample_02_a1.rec" in description
    assert "20230622_sample_01_a1.rec" not in description
    time = rec_dci.timestamps[n_first + 5000]
    assert f"at packet(s) [5000] (time(s) [{time:.6f}] s)" in description


@pytest.mark.parametrize("step", [0, -50], ids=["repeated", "backwards"])
def test_times_that_do_not_increase_warn(monkeypatch, step):
    def add_step(values):
        values[100] = int(values[99]) + step
        return values

    change_counter(monkeypatch, add_step)
    with pytest.warns(UserWarning, match="Timestamps are not sequential"):
        session()


def test_sample_count_without_a_wrap_says_nothing():
    nwbfile = mock_NWBFile()
    add_sample_count(nwbfile, session())
    series = nwbfile.processing["sample_count"]["sample_count"]
    assert series.description == "acquisition system sample count"
