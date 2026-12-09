import os

import numpy as np
from pynwb import NWBHDF5IO

from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.convert_intervals import add_epochs, add_sample_count
from trodes_to_nwb.convert_yaml import initialize_nwb, load_metadata
from trodes_to_nwb.data_scanner import get_file_info
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO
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
    # Each epoch spans exactly its first to last data timestamp (regressed
    # SysClock), so it contains every sample it labels -- not from the
    # header's systemTimeAtCreation (1687474797.888 and 1687474821.109),
    # which precedes the first sample.
    file_ends = np.cumsum([io._raw_memmap.shape[0] for io in rec_dci.neo_io])
    file_starts = np.concatenate([[0], file_ends[:-1]])
    timestamps = np.asarray(rec_dci.timestamps)
    np.testing.assert_array_equal(epochs_df.start_time, timestamps[file_starts])
    np.testing.assert_array_equal(epochs_df.stop_time, timestamps[file_ends - 1])
    # rec_to_nwb used the raw SysClock, which differs by microseconds
    np.testing.assert_allclose(
        epochs_df[["start_time", "stop_time"]],
        old_epochs_df[["start_time", "stop_time"]],
        rtol=0,
        atol=1e-3,
    )


def test_add_epochs_without_sysclock():
    """Without SysClock, epochs start and stop exactly at the first and last
    samples' times from Trodes timestamps, which match SysClock."""
    file_info = get_file_info(data_path)
    file_info = file_info[(file_info.animal == "sample") & (file_info.date == 20230622)]
    rec_paths = file_info[file_info.file_extension == ".rec"].full_path.to_list()
    neo_io = []
    sysclock_bounds = []  # (first, last) sample SysClock time of each file
    data_bounds = []  # (first, last) sample time without SysClock
    for path in sorted(rec_paths):
        io = SpikeGadgetsRawIO(filename=path)
        io.parse_header()
        sysclock = io.get_sys_clock(0, None) / NANOSECONDS_PER_SECOND
        sysclock_bounds.append((sysclock[0], sysclock[-1]))
        io.sysClock_byte = 0  # treat as a recording without SysClock
        systime = io.get_systime_from_trodes_timestamps(0, None)
        data_bounds.append((systime[0], systime[-1]))
        neo_io.append(io)
    metadata, _ = load_metadata(data_path / "20230622_sample_metadata.yml", [])
    nwbfile = initialize_nwb(metadata, default_test_xml_tree())

    add_epochs(nwbfile, file_info, neo_io)

    epochs = nwbfile.epochs.to_dataframe().sort_values("start_time")
    epochs = epochs[["start_time", "stop_time"]].to_numpy()
    np.testing.assert_array_equal(epochs, np.array(data_bounds))
    np.testing.assert_allclose(epochs, np.array(sysclock_bounds), rtol=0, atol=2e-3)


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
    add_sample_count(nwbfile, rec_dci)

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
