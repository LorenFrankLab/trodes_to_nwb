import os
import shutil

import h5py
import numpy as np
import pynwb
import pytest

from trodes_to_nwb import convert_analog, convert_rec_header, convert_yaml
from trodes_to_nwb.convert_analog import (
    add_analog_data,
    get_analog_channel_names,
    update_analog_data,
)
from trodes_to_nwb.convert_ephys import MAX_READ_THREADS, RecFileDataChunkIterator
from trodes_to_nwb.tests.utils import data_path


def test_add_analog_data():
    # load metadata yml and make nwb file
    metadata_path = data_path / "20230622_sample_metadata.yml"
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    rec_file = data_path / "20230622_sample_01_a1.rec"
    rec_to_nwb_file = data_path / "20230622_155936.nwb"  # comparison file
    rec_header = convert_rec_header.read_header(rec_file)
    # make file with data
    nwbfile = convert_yaml.initialize_nwb(metadata, rec_header)
    get_analog_channel_names(rec_header)
    add_analog_data(nwbfile, [rec_file])
    # save file
    filename = "test_add_analog.nwb"
    with pynwb.NWBHDF5IO(filename, "w") as io:
        io.write(nwbfile)
    # read new and rec_to_nwb_file. Compare.
    with pynwb.NWBHDF5IO(filename, "r", load_namespaces=True) as io:
        read_nwbfile = io.read()
        assert "analog" in read_nwbfile.processing
        assert "analog" in read_nwbfile.processing["analog"].data_interfaces
        assert "analog" in read_nwbfile.processing["analog"]["analog"].time_series
        assert read_nwbfile.processing["analog"]["analog"]["analog"].data.chunks == (
            16384,
            22,
        )

        with pynwb.NWBHDF5IO(rec_to_nwb_file, "r", load_namespaces=True) as io2:
            old_nwbfile = io2.read()

            # get index mapping of channels
            id_order = read_nwbfile.processing["analog"]["analog"][
                "analog"
            ].description.split("   ")[:-1]
            old_id_order = old_nwbfile.processing["analog"]["analog"][
                "analog"
            ].description.split("   ")[:-1]
            index_order = [old_id_order.index(id) for id in id_order]
            # TODO check that all the same channels are present

            # compare data
            assert (
                read_nwbfile.processing["analog"]["analog"]["analog"].data.shape
                == old_nwbfile.processing["analog"]["analog"]["analog"].data.shape
            )
            # compare matching for first timepoint
            assert (
                read_nwbfile.processing["analog"]["analog"]["analog"].data[0, :]
                == old_nwbfile.processing["analog"]["analog"]["analog"].data[0, :][
                    index_order
                ]
            ).all()
            # compare one channel across all timepoints
            test_index = 14  # channel with non-zero data
            assert (
                read_nwbfile.processing["analog"]["analog"]["analog"].data[
                    :, test_index
                ]
                == old_nwbfile.processing["analog"]["analog"]["analog"].data[
                    :, index_order[test_index]
                ]
            ).all()
    # cleanup
    # os.remove(filename)


def test_update_analog_data():
    """Test that update_analog_data correctly overwrites data in an existing NWB file."""
    rec_files = [
        data_path / "20230622_sample_01_a1.rec",
        data_path / "20230622_sample_02_a1.rec",
    ]

    metadata_path = data_path / "20230622_sample_metadata.yml"
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    rec_header = convert_rec_header.read_header(rec_files[0])

    # make file with data
    nwbfile = convert_yaml.initialize_nwb(metadata, rec_header)
    get_analog_channel_names(rec_header)
    add_analog_data(nwbfile, rec_files)

    # save file
    ref_filename = "correctly_added_analog.nwb"
    with pynwb.NWBHDF5IO(ref_filename, "w") as io:
        io.write(nwbfile)

    # Copy the reference NWB file so we don't modify the original
    buggy_filename = "test_update_analog_buggy.nwb"
    shutil.copy(ref_filename, buggy_filename)

    # Zero out the analog data in the copy to simulate the pre-fix (buggy) state
    with h5py.File(buggy_filename, "r+") as f:
        analog_hdf5_path = "processing/analog/analog/analog/data"
        f[analog_hdf5_path][...] = np.zeros_like(f[analog_hdf5_path][()])

    # Confirm data was zeroed out
    with pynwb.NWBHDF5IO(buggy_filename, "r", load_namespaces=True) as io:
        buggy_nwbfile = io.read()
        buggy_data = buggy_nwbfile.processing["analog"]["analog"]["analog"].data[:]
    assert (buggy_data == 0).all(), "Buggy data should be all zeros before update"

    # Run the update function (timestamps default to those already in the NWB file)
    update_analog_data(buggy_filename, rec_files)

    print("buggy file name: \n", buggy_filename)
    with pynwb.NWBHDF5IO(ref_filename, "r", load_namespaces=True) as io:
        correct_nwbfile = io.read()
        correct_data = correct_nwbfile.processing["analog"]["analog"]["analog"].data[:]

    with pynwb.NWBHDF5IO(buggy_filename, "r", load_namespaces=True) as io:
        updated_nwbfile = io.read()
        updated_data = updated_nwbfile.processing["analog"]["analog"]["analog"].data[:]

    # Map channel indices from the updated file into the correct file's ordering
    assert correct_data.shape == updated_data.shape
    # compare one non-zero multiplexed channel across all timepoints
    test_index = 14
    assert (correct_data[:, test_index] == updated_data[:, test_index]).all()

    # cleanup
    os.remove(buggy_filename)
    os.remove(ref_filename)


def test_selection_of_multiplexed_data():
    rec_file = data_path / "20230622_sample_01_a1.rec"
    rec_header = convert_rec_header.read_header(rec_file)
    hconf = rec_header.find("HardwareConfiguration")
    ecu_conf = None
    for conf in hconf:
        if conf.attrib["name"] == "ECU":
            ecu_conf = conf
            break
    analog_channel_ids = []
    for channel in ecu_conf:
        if channel.attrib["dataType"] == "analog":
            analog_channel_ids.append(channel.attrib["id"])
    assert (len(analog_channel_ids)) == 12
    rec_dci = RecFileDataChunkIterator(
        [rec_file],
        nwb_hw_channel_order=analog_channel_ids,
        stream_index=2,
        is_analog=True,
    )
    assert len(rec_dci.neo_io[0].multiplexed_channel_xml.keys()) == 10
    slice_ind = [(0, 4), (0, 30), (1, 15), (5, 15), (20, 25)]
    expected_channels = [4, 22, 14, 10, 2]
    for ind, expected in zip(slice_ind, expected_channels, strict=True):
        data = rec_dci._get_data(
            (
                slice(0, 100, None),
                slice(ind[0], ind[1], None),
            )
        )
        assert data.shape[1] == expected


def test_update_analog_data_passes_n_read_threads_to_its_iterator(monkeypatch):
    real_iterator_class = convert_analog.RecFileDataChunkIterator

    class StopAfterIterator(Exception):
        pass

    def build_then_stop(*args, **kwargs):
        raise StopAfterIterator(real_iterator_class(*args, **kwargs).n_read_threads)

    monkeypatch.setattr(convert_analog, "RecFileDataChunkIterator", build_then_stop)
    # above the default's cap, so that it cannot be the default on any machine
    n_read_threads = MAX_READ_THREADS + 1

    with pytest.raises(StopAfterIterator) as stopped:
        # with timestamps given, the NWB file is not opened before the iterator
        update_analog_data(
            "not_opened.nwb",
            [str(data_path / "20230622_sample_01_a1.rec")],
            timestamps=np.arange(2.0),
            n_read_threads=n_read_threads,
        )

    assert stopped.value.args == (n_read_threads,)
