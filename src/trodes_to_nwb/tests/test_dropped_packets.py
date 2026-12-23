"""A recording with packets missing, against the same one with all its packets.

The other test recordings have every packet.
"""

from pathlib import Path

import numpy as np
import pytest
from pynwb import NWBHDF5IO

from trodes_to_nwb import (
    convert_ephys,
    convert_rec_header,
    convert_yaml,
    spike_gadgets_raw_io,
)
from trodes_to_nwb.convert_analog import _get_ecu_analog_channel_ids
from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator, add_raw_ephys
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO
from trodes_to_nwb.tests.test_convert_rec_header import default_test_xml_tree
from trodes_to_nwb.tests.utils import data_path

REC_FILE = data_path / "20230622_sample_01_a1.rec"
N_PACKETS = 60_000
PART_PACKETS = 20_000
BLOCK_PACKETS = 4096
# Single packets are filled in. Two of these have only one packet between them, one
# comes after exactly two blocks, and one after exactly one part.
BETWEEN_PARTS = 20_002
SINGLE = [1_234, 2 * BLOCK_PACKETS + 1, BETWEEN_PARTS, 30_001, 30_003, 45_000]
GAP = range(50_000, 50_040)  # not filled in
KEPT = np.setdiff1d(np.arange(N_PACKETS), [*SINGLE, *GAP])

TIME_TOLERANCE = 2e-6  # s; the clock is fitted to other packets


@pytest.fixture
def rec_files(tmp_path, monkeypatch) -> tuple[Path, Path]:
    """The start of a recording, and the same without some of its packets."""
    monkeypatch.setattr(spike_gadgets_raw_io, "COLUMN_BLOCK_PACKETS", BLOCK_PACKETS)
    reader = open_rec(REC_FILE)
    with open(REC_FILE, "rb") as file:
        header = file.read(reader._raw_memmap.offset)
    paths = tmp_path / "all_packets.rec", tmp_path / "dropped_packets.rec"
    for path, packets in zip(paths, (np.arange(N_PACKETS), KEPT)):
        path.write_bytes(header + np.array(reader._raw_memmap[packets]).tobytes())
    return paths


def open_rec(path: Path) -> SpikeGadgetsRawIO:
    reader = SpikeGadgetsRawIO(filename=str(path))
    reader.parse_header()
    return reader


def write_eseries(rec_file: Path) -> tuple[np.ndarray, np.ndarray]:
    """The e-series and its times, from the NWB file made for a recording."""
    metadata, probe_metadata = convert_yaml.load_metadata(
        data_path / "20230622_sample_metadata.yml", [data_path / "tetrode_12.5.yml"]
    )
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    spike_config = convert_rec_header.read_header(rec_file).find("SpikeConfiguration")
    convert_yaml.add_electrode_groups(
        nwbfile,
        metadata,
        probe_metadata,
        convert_rec_header.make_hw_channel_map(metadata, spike_config),
        convert_rec_header.make_ref_electrode_map(metadata, spike_config),
    )
    add_raw_ephys(nwbfile, [str(rec_file)], list(range(len(nwbfile.electrodes))))
    path = rec_file.with_suffix(".nwb")
    with NWBHDF5IO(path, "w") as io:
        io.write(nwbfile)
    with NWBHDF5IO(path, "r") as io:
        eseries = io.read().acquisition["e-series"]
        return eseries.data[:], eseries.timestamps[:]


@pytest.mark.parametrize("in_parts", [False, True])
def test_eseries_has_the_dropped_packets_filled_in(rec_files, monkeypatch, in_parts):
    """Each repeats the packet before it, and all others keep their data and time."""
    all_packets, dropped_packets = rec_files
    expected_data, expected_times = write_eseries(all_packets)
    not_filled = [*GAP]
    if in_parts:
        monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", PART_PACKETS)
        not_filled.append(BETWEEN_PARTS)
    packets = np.setdiff1d(np.arange(N_PACKETS), not_filled)
    sources = np.where(np.isin(packets, SINGLE), packets - 1, packets)

    data, times = write_eseries(dropped_packets)

    np.testing.assert_array_equal(data, expected_data[sources])
    np.testing.assert_allclose(
        times, expected_times[packets], rtol=0, atol=TIME_TOLERANCE
    )


@pytest.mark.parametrize("max_iterator_size", [PART_PACKETS, 10**9])
def test_analog_has_only_the_recorded_packets(
    rec_files, monkeypatch, max_iterator_size
):
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)
    data, times = [], []
    for path in map(str, rec_files):
        session = RecFileDataChunkIterator(
            [path], stream_id="trodes", keep_packet_headers=True
        )
        analog = RecFileDataChunkIterator(
            [path],
            stream_id="ECU_analog",
            is_analog=True,
            nwb_hw_channel_order=_get_ecu_analog_channel_ids(path),
            packet_clocks=session.packet_clocks,
            timestamps=session.timestamps,
        )
        data.append(analog._get_data(tuple(slice(0, int(n)) for n in analog.maxshape)))
        times.append(analog.timestamps[:])

    np.testing.assert_array_equal(data[1], data[0][KEPT])
    np.testing.assert_allclose(times[1], times[0][KEPT], rtol=0, atol=TIME_TOLERANCE)


def test_dio_changes_keep_their_times(rec_files):
    channels = open_rec(REC_FILE)._mask_channels_ids["ECU_digital"]
    all_packets, dropped_packets = (
        open_rec(path).get_digitalsignals("ECU_digital", channels) for path in rec_files
    )

    for (times, states), (expected_times, expected_states) in zip(
        dropped_packets, all_packets, strict=True
    ):
        np.testing.assert_array_equal(states, expected_states)
        np.testing.assert_allclose(times, expected_times, rtol=0, atol=TIME_TOLERANCE)
    assert max(len(states) for _, states in all_packets) > 1
