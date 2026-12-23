"""Times of recordings without a system clock, from the header's creation time (#215)."""

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from pynwb.testing.mock.file import mock_NWBFile

from trodes_to_nwb import convert_ephys
from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.convert_intervals import add_sample_count
from trodes_to_nwb.spike_gadgets_raw_io import (
    SpikeGadgetsRawIO,
    SpikeGadgetsRawIOPartial,
)
from trodes_to_nwb.tests.utils import data_path, remove_system_clock

# These have a system clock, so that the times can be compared with it. Their first
# packets come 1.8 s to 66.5 s after the creation of the file.
REC_FILES = [
    "20230622_sample_01_a1.rec",
    "20230622_sample_02_a1.rec",
    "20210710_j16_02_r1.rec",
    "20220224_Banner_02_wtrackBan77mWlockout80mstheta90.rec",
    "behavior_only.rec",
]
FIRST_FILE = REC_FILES[0]


def open_rec(filename: str | Path) -> SpikeGadgetsRawIO:
    path = data_path / filename
    if not path.exists():
        pytest.skip(f"Test data file not found: {path}")
    reader = SpikeGadgetsRawIO(filename=str(path))
    reader.parse_header()
    return reader


def first_timestamp(reader: SpikeGadgetsRawIO) -> int:
    return int(reader.get_analogsignal_timestamps(0, 1)[0])


def write_changed_copy(folder: Path, change: Callable, n_packets: int = 5000) -> Path:
    """Writes the start of a .rec with its timestamps changed in place.

    `change` gets the uint32 timestamps of the first `n_packets` packets.
    """
    reader = open_rec(FIRST_FILE)
    packets = np.array(reader._raw_memmap[:n_packets])
    columns = slice(reader._timestamp_byte, reader._timestamp_byte + 4)
    timestamps = packets[:, columns].copy().view(np.uint32)[:, 0]
    change(timestamps)
    packets[:, columns] = timestamps[:, np.newaxis].view(np.uint8)
    with open(data_path / FIRST_FILE, "rb") as file:
        header = file.read(reader._raw_memmap.offset)
    path = folder / FIRST_FILE
    path.write_bytes(header + packets.tobytes())
    return path


@pytest.mark.parametrize("filename", REC_FILES)
def test_times_match_the_system_clock(filename):
    reader = open_rec(filename)
    n_packets = reader._raw_memmap.shape[0]
    rows = np.array([0, n_packets // 2, n_packets - 1])
    sys_clock = reader.get_sys_clock(0, None)[rows] / 1e9

    times = reader.times_from_creation(rows)

    np.testing.assert_allclose(times, sys_clock, rtol=0, atol=2e-3)
    assert reader.first_time_from_creation() == times[0]


@pytest.mark.parametrize("filename", REC_FILES)
def test_times_of_a_part_match_the_system_clock(filename):
    reader = open_rec(filename)
    n_packets = reader._raw_memmap.shape[0]
    start = n_packets // 2

    part = SpikeGadgetsRawIOPartial(reader, start_index=start, stop_index=n_packets)

    sys_clock = reader.get_sys_clock(start, start + 1) / 1e9
    times = part.get_systime_from_trodes_timestamps(0, 1)
    np.testing.assert_allclose(times, sys_clock, rtol=0, atol=2e-3)


@pytest.mark.parametrize(
    "packet", [-1000, 1000], ids=["before the data", "in the data"]
)
def test_times_do_not_depend_on_a_wrap(tmp_path, packet):
    original = open_rec(FIRST_FILE)
    expected = original.times_from_creation(slice(0, 5000))
    at_creation = int(original.timestamp_at_creation)
    timestamp_at_wrap = first_timestamp(original) + packet
    assert timestamp_at_wrap > at_creation
    added = 2**32 - timestamp_at_wrap

    def add(timestamps):
        timestamps += np.uint32(added)

    reader = open_rec(write_changed_copy(tmp_path, add))
    reader.timestamp_at_creation = str(at_creation + added)

    times = reader.times_from_creation(slice(None))
    np.testing.assert_allclose(times, expected, rtol=0, atol=1e-6)
    assert reader.first_time_from_creation() == times[0]


@pytest.mark.parametrize("corrupt", [0, 2**31 + 7, 2**32 - 1])
def test_a_corrupt_first_packet_moves_no_other_packet(tmp_path, corrupt):
    expected = open_rec(FIRST_FILE).times_from_creation(slice(0, 5000))

    def corrupt_first(timestamps):
        timestamps[0] = corrupt

    reader = open_rec(write_changed_copy(tmp_path, corrupt_first))

    assert reader.first_time_from_creation() == expected[0]
    np.testing.assert_array_equal(
        reader.times_from_creation(slice(1, None)), expected[1:]
    )


def test_first_time_reads_only_the_first_packets(monkeypatch):
    reader = open_rec(FIRST_FILE)
    n_read = []
    read_column = reader._timestamp_column

    def counting_column(i_start, i_stop):
        values = read_column(i_start, i_stop)
        n_read.append(len(values))
        return values

    monkeypatch.setattr(reader, "_timestamp_column", counting_column)

    reader.first_time_from_creation()

    assert sum(n_read) <= 100
    assert reader._packet_clock is None


@pytest.mark.parametrize("method", ["first_time_from_creation", "times_from_creation"])
def test_first_packet_before_the_creation_raises(method):
    """It looks as if the counter had nearly wrapped since the creation."""
    reader = open_rec(FIRST_FILE)
    reader.timestamp_at_creation = str(first_timestamp(reader) + 10_000)
    arguments = [slice(0, 10)] if method == "times_from_creation" else []

    with pytest.raises(ValueError, match=f"{FIRST_FILE}.*is not after"):
        getattr(reader, method)(*arguments)


@pytest.mark.parametrize("timestamp_at_creation", ["0", "-1"])
@pytest.mark.parametrize("method", ["first_time_from_creation", "times_from_creation"])
def test_no_timestamp_at_creation_raises(method, timestamp_at_creation):
    reader = open_rec(FIRST_FILE)
    reader.timestamp_at_creation = timestamp_at_creation
    arguments = [slice(0, 10)] if method == "times_from_creation" else []

    with pytest.raises(ValueError, match=f"{FIRST_FILE}.*timestampAtCreation"):
        getattr(reader, method)(*arguments)


@pytest.mark.parametrize("max_iterator_size", [100_000, 10**9])
def test_late_first_packet_without_a_system_clock_warns(
    monkeypatch, caplog, max_iterator_size
):
    """The first packets come 2.2 and 10.8 s after the creation of the files."""
    remove_system_clock(monkeypatch)
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)
    files = [str(data_path / name) for name in REC_FILES[:2]]
    nwbfile = mock_NWBFile()

    with caplog.at_level(logging.WARNING, logger="convert"):
        add_sample_count(nwbfile, RecFileDataChunkIterator(files, stream_id="trodes"))

    description = nwbfile.processing["sample_count"]["sample_count"].description
    first_line, warning = description.split("\n")
    assert first_line == "acquisition system sample count"
    assert warning.startswith(
        f"{REC_FILES[1]}: the times of this file may all be wrong"
    )
    assert "its first packet comes 10.8 s after that" in warning
    assert [record.getMessage() for record in caplog.records] == [warning]
