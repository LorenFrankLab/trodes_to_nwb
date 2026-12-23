import os

import numpy as np
import pytest
from pynwb import NWBHDF5IO

from trodes_to_nwb import convert_ephys
from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.convert_intervals import (
    add_epochs,
    add_sample_count,
    get_epoch_row,
)
from trodes_to_nwb.convert_yaml import initialize_nwb, load_metadata
from trodes_to_nwb.data_scanner import get_file_info
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO
from trodes_to_nwb.tests.test_convert_rec_header import default_test_xml_tree
from trodes_to_nwb.tests.test_timestamp_wrap import ignore_system_clock
from trodes_to_nwb.tests.utils import data_path

NANOSECONDS_PER_SECOND = 1e9


def test_add_epochs():
    metadata_path = data_path / "20230622_sample_metadata.yml"
    metadata, _ = load_metadata(metadata_path, [])
    nwbfile = initialize_nwb(metadata, default_test_xml_tree())
    file_info = get_file_info(data_path)
    file_info = file_info[file_info.animal == "sample"]
    file_info = file_info[file_info.date == 20230622]
    rec_to_nwb_file = data_path / "minirec20230622_.nwb"  # comparison file
    # get all streams for all files
    rec_dci = RecFileDataChunkIterator(
        file_info[file_info.file_extension == ".rec"].full_path.to_list(),
        stream_id="trodes",
    )
    add_epochs(nwbfile, file_info, rec_dci.neo_io)
    epochs_df = nwbfile.epochs.to_dataframe()
    # load old nwb version
    io = NWBHDF5IO(rec_to_nwb_file, "r")
    old_nwbfile = io.read()
    old_epochs_df = old_nwbfile.epochs.to_dataframe()

    assert len(epochs_df) == 2
    assert list(epochs_df.index) == [0, 1]
    assert list(epochs_df.tags) == [["01_a1"], ["02_a1"]]
    # from the first to the last packet, so that an epoch contains all its packets
    file_ends = np.cumsum([len(io.counter) for io in rec_dci.neo_io])
    file_starts = np.append(0, file_ends[:-1])
    np.testing.assert_array_equal(epochs_df.start_time, rec_dci.timestamps[file_starts])
    np.testing.assert_array_equal(
        epochs_df.stop_time, rec_dci.timestamps[file_ends - 1]
    )
    # rec_to_nwb took the system clock itself, not the fit to it
    np.testing.assert_allclose(
        epochs_df[["start_time", "stop_time"]],
        old_epochs_df[["start_time", "stop_time"]],
        rtol=0,
        atol=1e-3,
    )


@pytest.mark.parametrize("max_iterator_size", [100_000, 10**9])
@pytest.mark.parametrize("fill_dropped", [False, True])
def test_add_epochs_without_a_system_clock(
    monkeypatch, max_iterator_size, fill_dropped
):
    """Epochs still start and stop at the times of their first and last packets."""
    file_info = get_file_info(data_path)
    file_info = file_info[(file_info.animal == "sample") & (file_info.date == 20230622)]
    rec_files = sorted(file_info[file_info.file_extension == ".rec"].full_path)
    clock_times = []
    for file in rec_files:
        io = SpikeGadgetsRawIO(filename=file)
        io.parse_header()
        clock_times.append(io.get_sys_clock(0, None)[[0, -1]] / NANOSECONDS_PER_SECOND)
    ignore_system_clock(monkeypatch)
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)
    rec_dci = RecFileDataChunkIterator(
        rec_files, stream_id="trodes", interpolate_dropped_packets=fill_dropped
    )
    metadata, _ = load_metadata(data_path / "20230622_sample_metadata.yml", [])
    nwbfile = initialize_nwb(metadata, default_test_xml_tree())

    add_epochs(nwbfile, file_info, rec_dci.neo_io)

    epochs = nwbfile.epochs.to_dataframe().sort_values("start_time")
    epochs = epochs[["start_time", "stop_time"]].to_numpy()
    times = rec_dci.timestamps[:]
    second_file = np.argmax(np.diff(times)) + 1  # after the longest gap
    np.testing.assert_array_equal(
        epochs, [times[[0, second_file - 1]], times[[second_file, -1]]]
    )
    np.testing.assert_allclose(epochs, clock_times, rtol=0, atol=2e-3)


def test_add_sample_count():
    metadata_path = data_path / "20230622_sample_metadata.yml"
    metadata, _ = load_metadata(metadata_path, [])
    nwbfile = initialize_nwb(metadata, default_test_xml_tree())
    recfile = [
        data_path / "20230622_sample_01_a1.rec",
        data_path / "20230622_sample_02_a1.rec",
    ]
    rec_to_nwb_file = data_path / "minirec20230622_.nwb"  # comparison file

    # make recfile data chunk iterator
    rec_dci = RecFileDataChunkIterator(recfile, stream_id="trodes")

    # add sample counts
    trodes_sample = add_sample_count(nwbfile, rec_dci)
    # returned as an array, not the H5DataIO it is wrapped in for writing
    assert trodes_sample.dtype == np.uint32
    assert trodes_sample.shape == rec_dci.timestamps.shape

    assert "sample_count" in nwbfile.processing

    filename = "test_add_sample_count.nwb"
    with NWBHDF5IO(filename, "w") as io:
        io.write(nwbfile)
    with NWBHDF5IO(filename, "r", load_namespaces=True) as io:
        read_nwbfile = io.read()
        with NWBHDF5IO(rec_to_nwb_file, "r", load_namespaces=True) as io2:
            old_nwbfile = io2.read()

            assert (
                read_nwbfile.processing["sample_count"]["sample_count"].data[:]
                == old_nwbfile.processing["sample_count"]["sample_count"].data[:]
            ).all()
            assert np.allclose(
                read_nwbfile.processing["sample_count"]["sample_count"].timestamps[:]
                * NANOSECONDS_PER_SECOND,  # Account for error in old file timestamps
                old_nwbfile.processing["sample_count"]["sample_count"].timestamps[:],
                rtol=0,
                atol=(1.0 / 30000) * 1e9,
            )
    os.remove(filename)


def test_get_epoch_row():
    nwbfile = initialize_nwb(
        load_metadata(data_path / "20230622_sample_metadata.yml", [])[0],
        default_test_xml_tree(),
    )
    with pytest.raises(ValueError, match="Epoch 2 .from opto.yaml. has no row"):
        get_epoch_row(nwbfile, 2, "opto.yaml")  # no epochs table yet
    nwbfile.add_epoch(1.0, 2.0, "03_a1")
    nwbfile.add_epoch(3.0, 4.0, "100_b1")
    nwbfile.add_epoch(5.0, 6.0, "00_c1")
    assert get_epoch_row(nwbfile, 100, "x").tags == ["100_b1"]
    row = get_epoch_row(nwbfile, 0, "x")
    assert (row.start_time, row.stop_time, row.tags) == (5.0, 6.0, ["00_c1"])
    with pytest.raises(
        ValueError, match=r"(?s)Epoch 1 .from x. has no row.*Add the .rec file"
    ):
        get_epoch_row(nwbfile, 1, "x")
    nwbfile.add_epoch(7.0, 8.0, "03_a2")
    with pytest.raises(ValueError, match="Epoch 3 .from x. matches 2 rows"):
        get_epoch_row(nwbfile, 3, "x")
