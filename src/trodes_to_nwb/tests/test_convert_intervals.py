import os

import numpy as np
import pytest
from pynwb import NWBHDF5IO

from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.convert_intervals import (
    add_epochs,
    add_sample_count,
    get_epoch_row,
)
from trodes_to_nwb.convert_yaml import initialize_nwb, load_metadata
from trodes_to_nwb.data_scanner import get_file_info
from trodes_to_nwb.tests.test_convert_rec_header import default_test_xml_tree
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
    assert list(epochs_df.start_time) == [1687474797.888, 1687474821.109]
    assert list(epochs_df.stop_time) == list(old_epochs_df.stop_time)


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
            np.testing.assert_array_equal(
                read_nwbfile.processing["sample_count"]["sample_count"].data[:],
                trodes_sample,
            )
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
