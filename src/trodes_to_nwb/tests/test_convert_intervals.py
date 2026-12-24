import os
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO, NWBFile

from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.convert_intervals import add_epochs, add_sample_count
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
    assert list(epochs_df.rec_files) == [
        ["20230622_sample_01_a1.rec"],
        ["20230622_sample_02_a1.rec"],
    ]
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


def test_epochs_are_in_epoch_order_with_their_recordings():
    """Epochs 8 and 1 (whose set order is not sorted); epoch 1 has two .rec files,
    the first of them read in two parts."""
    session_df = pd.DataFrame(
        [(1, "a", ".rec", "01_z.rec"), (1, "b", ".rec", "01_a.rec")]
        + [(8, "s", ".rec", "08_s.rec")],
        columns=["epoch", "tag", "file_extension", "full_path"],
    )
    neo_io = [
        SimpleNamespace(
            filename=name,
            system_time_at_creation=str(1000 * start),
            _raw_memmap=np.empty((1, 1)),
            sysClock_byte=False,
            get_systime_from_trodes_timestamps=lambda *_, stop=start + 0.5: [stop],
        )
        for start, name in enumerate(["01_z.rec", "01_z.rec", "01_a.rec", "08_s.rec"])
    ]
    nwbfile = NWBFile("test", "test", datetime(2025, 6, 18, tzinfo=timezone.utc))

    add_epochs(nwbfile, session_df, neo_io)

    epochs = nwbfile.epochs.to_dataframe()
    assert list(epochs.tags) == [["01_a"], ["08_s"]]
    assert list(epochs.rec_files) == [["01_z.rec", "01_a.rec"], ["08_s.rec"]]
    assert list(epochs.start_time) == [0.0, 3.0]
    assert list(epochs.stop_time) == [2.5, 3.5]
