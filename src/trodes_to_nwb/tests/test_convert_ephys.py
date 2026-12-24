import os
from pathlib import Path
import threading

import h5py
import numpy as np
import pynwb
import pynwb.testing.mock.file
import pytest

from trodes_to_nwb import convert_ephys, convert_rec_header, convert_yaml
from trodes_to_nwb.convert_analog import add_analog_data
from trodes_to_nwb.convert_ephys import (
    COMPRESSION,
    DEFAULT_CHUNK_1D,
    RecFileDataChunkIterator,
    add_raw_ephys,
    chunked_data_io,
    compress_1d,
)
from trodes_to_nwb.convert_intervals import add_sample_count
from trodes_to_nwb.parallel_compression import (
    fill_deferred_writes,
    write_compressed_chunks,
)
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO
from trodes_to_nwb.tests.test_convert_rec_header import default_test_xml_tree
from trodes_to_nwb.tests.utils import (
    LARGE_DATASETS,
    data_path,
    empty_blosc2_dataset,
    hdf5_filters,
)

MICROVOLTS_PER_VOLT = 1e6


def test_compress_1d_writes_empty_array(tmp_path):
    """An empty array cannot be chunked, so it is written unchunked and uncompressed."""
    nwbfile = pynwb.testing.mock.file.mock_NWBFile()
    nwbfile.add_acquisition(
        pynwb.TimeSeries(
            name="empty",
            data=compress_1d(np.zeros(0, dtype=np.int16), compress=True),
            unit="n/a",
            timestamps=compress_1d(np.zeros(0), compress=True),
        )
    )
    filename = tmp_path / "empty.nwb"
    with pynwb.NWBHDF5IO(filename, "w") as io:
        io.write(nwbfile)

    with pynwb.NWBHDF5IO(filename, "r") as io:
        series = io.read().acquisition["empty"]
        for dataset in (series.data, series.timestamps):
            assert dataset.shape == (0,)
            assert dataset.chunks is None
            assert hdf5_filters(dataset) == {}


def test_compress_1d_defers_a_compressed_array():
    data = np.arange(10.0)
    deferred_writes = []

    data_io = compress_1d(data, compress=True, deferred_writes=deferred_writes)

    # created empty, with the layout of the array, to be filled afterwards
    assert data_io.data is None
    assert data_io.shape == (10,)
    assert data_io.dtype == np.dtype("float64")
    assert data_io.io_settings["chunks"] == (10,)
    assert len(deferred_writes) == 1
    assert deferred_writes[0][0] is data_io
    assert deferred_writes[0][1] is data


@pytest.mark.parametrize(
    "data, compress",
    [(np.arange(10.0), False), (np.zeros(0), True)],
    ids=["uncompressed", "empty"],
)
def test_compress_1d_does_not_defer_what_is_not_compressed(data, compress):
    deferred_writes = []

    assert compress_1d(data, compress, deferred_writes=deferred_writes) is data
    assert deferred_writes == []


def nwbfile_with_electrodes(rec_file: Path) -> pynwb.NWBFile:
    """An NWB file with the electrodes of the sample metadata, to add data to."""
    metadata, probe_metadata = convert_yaml.load_metadata(
        data_path / "20230622_sample_metadata.yml", [data_path / "tetrode_12.5.yml"]
    )
    rec_header = convert_rec_header.read_header(rec_file)
    nwbfile = convert_yaml.initialize_nwb(metadata, rec_header)
    spike_config = rec_header.find("SpikeConfiguration")
    convert_yaml.add_electrode_groups(
        nwbfile,
        metadata,
        probe_metadata,
        convert_rec_header.make_hw_channel_map(metadata, spike_config),
        convert_rec_header.make_ref_electrode_map(metadata, spike_config),
    )
    return nwbfile


def _write_large_datasets(filename, compress, deferred_writes=None) -> int:
    """Writes the e-series, analog and sample count of one .rec file.

    With a list for ``deferred_writes``, their data and timestamps are written
    as ``_create_nwb`` writes them: after the file, in compressed chunks.
    Returns the number of datasets written that way.
    """
    recfile = [data_path / "20230622_sample_01_a1.rec"]
    nwbfile = nwbfile_with_electrodes(recfile[0])
    add_raw_ephys(
        nwbfile,
        recfile,
        list(range(len(nwbfile.electrodes))),
        compress=compress,
        deferred_writes=deferred_writes,
    )
    add_analog_data(
        nwbfile, recfile, compress=compress, deferred_writes=deferred_writes
    )
    add_sample_count(
        nwbfile,
        RecFileDataChunkIterator(recfile, stream_id="trodes"),
        compress=compress,
        deferred_writes=deferred_writes,
    )
    n_deferred = len(deferred_writes or [])
    with pynwb.NWBHDF5IO(filename, "w") as io:
        io.write(nwbfile)
        fill_deferred_writes(deferred_writes or [])
    return n_deferred


@pytest.fixture(scope="module")
def large_dataset_files(tmp_path_factory) -> dict[str, Path]:
    """The large datasets written through the filter and written uncompressed."""
    directory = tmp_path_factory.mktemp("large_datasets")
    files = {
        "through_filter": directory / "through_filter.nwb",
        "uncompressed": directory / "uncompressed.nwb",
    }
    _write_large_datasets(files["through_filter"], compress=True)
    _write_large_datasets(files["uncompressed"], compress=False)
    return files


def test_compression_is_lossless(large_dataset_files):
    """Every compressed dataset reads back equal to the uncompressed one."""
    compressed = large_dataset_files["through_filter"]
    uncompressed = large_dataset_files["uncompressed"]

    with h5py.File(compressed, "r") as fc, h5py.File(uncompressed, "r") as fu:
        for name in LARGE_DATASETS:
            assert list(hdf5_filters(fc[name])) == [COMPRESSION.filter_id], name
            assert hdf5_filters(fu[name]) == {}, name
            assert fc[name].dtype == fu[name].dtype, name
            if fc[name].ndim == 1:
                chunks = (min(len(fc[name]), DEFAULT_CHUNK_1D),)
                assert fc[name].chunks == fu[name].chunks == chunks, name
            np.testing.assert_array_equal(fc[name][:], fu[name][:], err_msg=name)


def test_deferred_compressed_write_matches_the_filter_write(
    tmp_path, large_dataset_files
):
    """Chunks compressed by threads give the file that the HDF5 filter gives."""
    deferred = tmp_path / "deferred.nwb"
    through_filter = large_dataset_files["through_filter"]
    deferred_writes = []
    n_deferred = _write_large_datasets(
        deferred, compress=True, deferred_writes=deferred_writes
    )

    # the data and the timestamps of the e-series, analog and sample count
    assert n_deferred == len(LARGE_DATASETS) == 6
    with h5py.File(deferred, "r") as fd, h5py.File(through_filter, "r") as ff:
        for name in LARGE_DATASETS:
            assert fd[name].shape == ff[name].shape, name
            assert fd[name].dtype == ff[name].dtype, name
            assert fd[name].chunks == ff[name].chunks, name
            assert fd[name].maxshape == ff[name].maxshape, name
            assert hdf5_filters(fd[name]) == hdf5_filters(ff[name]), name
            assert fd[name].id.get_num_chunks() == ff[name].id.get_num_chunks(), name
            assert set(fd[name].attrs) == set(ff[name].attrs), name
            for attribute in set(fd[name].attrs) - {"object_id"}:
                assert fd[name].attrs[attribute] == ff[name].attrs[attribute], name
            np.testing.assert_array_equal(fd[name][:], ff[name][:], err_msg=name)


def test_chunked_data_io_does_not_defer_what_is_not_compressed():
    data = np.zeros((10, 4), dtype=np.int16)
    deferred_writes = []

    data_io = chunked_data_io(
        data, chunks=(5, 4), compress=False, deferred_writes=deferred_writes
    )

    # written with the rest of the file, chunked and unfiltered
    assert data_io.data is data
    assert data_io.io_settings == {"chunks": (5, 4)}
    assert deferred_writes == []


def test_rec_files_read_in_several_buffers_fill_the_dataset(tmp_path):
    """Reads ahead of the compression cross the boundary between two .rec files."""
    recfiles = [
        data_path / "20230622_sample_01_a1.rec",
        data_path / "20230622_sample_02_a1.rec",
    ]
    kwargs = {"stream_id": "trodes", "interpolate_dropped_packets": True}
    whole = RecFileDataChunkIterator(recfiles, **kwargs)
    expected = whole._get_data(tuple(slice(0, n) for n in whole.maxshape))
    # three chunks of rows per buffer
    rec_dci = RecFileDataChunkIterator(
        recfiles, chunk_shape=(16384, 32), buffer_shape=(3 * 16384, 128), **kwargs
    )
    first_file_rows = rec_dci.n_time[0]
    # the boundary is inside a buffer, not at its edge
    assert first_file_rows % (3 * 16384) not in (0, 1)
    assert rec_dci.maxshape[0] > 2 * 3 * 16384

    with h5py.File(tmp_path / "direct.h5", "w") as file:
        dataset = empty_blosc2_dataset(
            file, rec_dci.maxshape, rec_dci.dtype, (16384, 32)
        )
        write_compressed_chunks(dataset, rec_dci)

        np.testing.assert_array_equal(dataset[:], expected)


def test_rows_next_to_the_boundary_between_rec_files_are_read():
    """Rows that end with the first row of a file, or are a single row, are all
    read: the length of a recording decides where the pieces written fall."""
    rec_dci = RecFileDataChunkIterator(
        [
            data_path / "20230622_sample_01_a1.rec",
            data_path / "20230622_sample_02_a1.rec",
        ],
        stream_id="trodes",
        interpolate_dropped_packets=True,
    )
    n_rows, n_channels = rec_dci.maxshape
    channels = slice(0, n_channels)
    expected = rec_dci._get_data((slice(0, n_rows), channels))
    assert expected.shape == (n_rows, n_channels)
    boundary = rec_dci.n_time[0]
    for start, stop in [
        (boundary - 3, boundary),
        (boundary - 3, boundary + 1),
        (boundary, boundary + 1),
        (boundary - 1, boundary + 2),
        (0, 1),
        (n_rows - 1, n_rows),
    ]:
        rows = rec_dci._get_data((slice(start, stop), channels))
        np.testing.assert_array_equal(rows, expected[start:stop])


def test_no_more_threads_read_than_asked_for(tmp_path, monkeypatch):
    """Data with few columns has many rows in 16 MB: each piece is still read
    on the thread that asks for it, not by more threads."""
    monkeypatch.setattr(convert_ephys, "READ_BLOCK_TIME_DIM", 4 * 1024)
    rec_dci = RecFileDataChunkIterator(
        [data_path / "20230622_sample_01_a1.rec"],
        nwb_hw_channel_order=np.arange(8),
        stream_id="trodes",
        chunk_shape=(1024, 8),
        n_read_threads=2,
    )
    reading_threads = set()
    read = SpikeGadgetsRawIO.get_analogsignal_chunk

    def record_thread(self, *args, **kwargs):
        reading_threads.add(threading.get_ident())
        return read(self, *args, **kwargs)

    monkeypatch.setattr(SpikeGadgetsRawIO, "get_analogsignal_chunk", record_thread)
    with h5py.File(tmp_path / "out.h5", "w") as file:
        dataset = empty_blosc2_dataset(file, rec_dci.maxshape, rec_dci.dtype, (1024, 8))
        write_compressed_chunks(dataset, rec_dci, n_read_threads=2)
    assert len(reading_threads) <= 2


def test_add_raw_ephys_single_rec():
    # load metadata yml and make nwb file
    metadata_path = data_path / "20230622_sample_metadata.yml"
    probe_metadata = [data_path / "tetrode_12.5.yml"]
    metadata, probe_metadata = convert_yaml.load_metadata(metadata_path, probe_metadata)
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    # create the hw_channel map using the reconfig header
    trodesconf_file = data_path / "20230622_sample_01_a1.rec"
    # "reconfig_probeDevice.trodesconf"
    rec_header = convert_rec_header.read_header(trodesconf_file)

    hw_channel_map = convert_rec_header.make_hw_channel_map(
        metadata, rec_header.find("SpikeConfiguration")
    )
    ref_electrode_map = convert_rec_header.make_ref_electrode_map(
        metadata, rec_header.find("SpikeConfiguration")
    )

    convert_yaml.add_electrode_groups(
        nwbfile, metadata, probe_metadata, hw_channel_map, ref_electrode_map
    )

    recfile = [data_path / "20230622_sample_01_a1.rec"]
    rec_to_nwb_file = data_path / "20230622_155936.nwb"  # comparison file

    map_row_ephys_data_to_row_electrodes_table = list(range(len(nwbfile.electrodes)))

    add_raw_ephys(
        nwbfile,
        recfile,
        map_row_ephys_data_to_row_electrodes_table,
    )

    filename = "test_add_raw_ephys_single_rec.nwb"
    with pynwb.NWBHDF5IO(filename, "w") as io:
        io.write(nwbfile)

    with pynwb.NWBHDF5IO(filename, "r", load_namespaces=True) as io:
        read_nwbfile = io.read()
        assert "e-series" in read_nwbfile.acquisition
        eseries = read_nwbfile.acquisition["e-series"]
        assert eseries.data.chunks == (16384, 32)

        with pynwb.NWBHDF5IO(rec_to_nwb_file, "r", load_namespaces=True) as io2:
            old_nwbfile = io2.read()
            # check ordering worked correctly
            conversion = (
                read_nwbfile.acquisition["e-series"].conversion * MICROVOLTS_PER_VOLT
            )
            assert (
                (read_nwbfile.acquisition["e-series"].data[0, :] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[0, :]
            ).all()
            # check data shapes match
            assert (
                read_nwbfile.acquisition["e-series"].data.shape
                == old_nwbfile.acquisition["e-series"].data.shape
            )
            # check all values of one of the streams
            assert (
                (read_nwbfile.acquisition["e-series"].data[:, 0] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[:, 0]
            ).all()
            # check that timestamps are less than one sample different
            assert np.allclose(
                read_nwbfile.acquisition["e-series"].timestamps[:],
                old_nwbfile.acquisition["e-series"].timestamps[:],
                rtol=0,
                atol=1.0 / 30000,
            )
    os.remove(filename)


def test_add_raw_ephys_single_rec_probe_configuration():
    # load metadata yml and make nwb file
    metadata_path = data_path / "20230622_sample_metadataProbeReconfig.yml"
    probe_metadata = [data_path / "128c-4s6mm6cm-15um-26um-sl.yml"]
    metadata, probe_metadata = convert_yaml.load_metadata(metadata_path, probe_metadata)
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    # create the hw_channel map using the reconfig header
    trodesconf_file = data_path / "reconfig_probeDevice.trodesconf"
    rec_header = convert_rec_header.read_header(trodesconf_file)

    hw_channel_map = convert_rec_header.make_hw_channel_map(
        metadata, rec_header.find("SpikeConfiguration")
    )
    ref_electrode_map = convert_rec_header.make_ref_electrode_map(
        metadata, rec_header.find("SpikeConfiguration")
    )

    convert_yaml.add_electrode_groups(
        nwbfile, metadata, probe_metadata, hw_channel_map, ref_electrode_map
    )

    recfile = [data_path / "20230622_sample_01_a1.rec"]
    rec_to_nwb_file = (
        data_path / "probe_reconfig_20230622_155936.nwb"
    )  # comparison file

    map_row_ephys_data_to_row_electrodes_table = list(range(len(nwbfile.electrodes)))

    add_raw_ephys(
        nwbfile,
        recfile,
        map_row_ephys_data_to_row_electrodes_table,
    )

    filename = "test_add_raw_ephys_single_rec.nwb"
    with pynwb.NWBHDF5IO(filename, "w") as io:
        io.write(nwbfile)

    with pynwb.NWBHDF5IO(filename, "r", load_namespaces=True) as io:
        read_nwbfile = io.read()
        assert "e-series" in read_nwbfile.acquisition
        assert read_nwbfile.acquisition["e-series"].data.chunks == (16384, 32)

        with pynwb.NWBHDF5IO(rec_to_nwb_file, "r", load_namespaces=True) as io2:
            old_nwbfile = io2.read()
            # check ordering worked correctly
            conversion = (
                read_nwbfile.acquisition["e-series"].conversion * MICROVOLTS_PER_VOLT
            )
            assert (
                (read_nwbfile.acquisition["e-series"].data[0, :] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[0, :]
            ).all()
            # check data shapes match
            assert (
                read_nwbfile.acquisition["e-series"].data.shape
                == old_nwbfile.acquisition["e-series"].data.shape
            )
            # check all values of one of the streams
            assert (
                (read_nwbfile.acquisition["e-series"].data[:, 0] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[:, 0]
            ).all()
            # check that timestamps are less than one sample different
            assert np.allclose(
                read_nwbfile.acquisition["e-series"].timestamps[:],
                old_nwbfile.acquisition["e-series"].timestamps[:],
                rtol=0,
                atol=1.0 / 30000,
            )

    os.remove(filename)


def test_add_raw_ephys_two_epoch():
    # load metadata yml and make nwb file
    metadata_path = data_path / "20230622_sample_metadata.yml"
    probe_metadata = [data_path / "tetrode_12.5.yml"]
    metadata, probe_metadata = convert_yaml.load_metadata(metadata_path, probe_metadata)
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    # create the hw_channel map using the reconfig header
    trodesconf_file = data_path / "20230622_sample_01_a1.rec"
    rec_header = convert_rec_header.read_header(trodesconf_file)

    hw_channel_map = convert_rec_header.make_hw_channel_map(
        metadata, rec_header.find("SpikeConfiguration")
    )
    ref_electrode_map = convert_rec_header.make_ref_electrode_map(
        metadata, rec_header.find("SpikeConfiguration")
    )

    convert_yaml.add_electrode_groups(
        nwbfile, metadata, probe_metadata, hw_channel_map, ref_electrode_map
    )

    recfile = [
        data_path / "20230622_sample_01_a1.rec",
        data_path / "20230622_sample_02_a1.rec",
    ]
    rec_to_nwb_file = data_path / "minirec20230622_.nwb"  # comparison file

    map_row_ephys_data_to_row_electrodes_table = list(range(len(nwbfile.electrodes)))

    add_raw_ephys(
        nwbfile,
        recfile,
        map_row_ephys_data_to_row_electrodes_table,
    )

    filename = "test_add_raw_ephys_single_rec.nwb"
    with pynwb.NWBHDF5IO(filename, "w") as io:
        io.write(nwbfile)

    with pynwb.NWBHDF5IO(filename, "r", load_namespaces=True) as io:
        read_nwbfile = io.read()
        assert "e-series" in read_nwbfile.acquisition
        assert read_nwbfile.acquisition["e-series"].data.chunks == (16384, 32)

        with pynwb.NWBHDF5IO(rec_to_nwb_file, "r", load_namespaces=True) as io2:
            old_nwbfile = io2.read()
            print(
                read_nwbfile.acquisition["e-series"].data.shape,
                old_nwbfile.acquisition["e-series"].data.shape,
            )

            # check ordering worked correctly
            conversion = (
                read_nwbfile.acquisition["e-series"].conversion * MICROVOLTS_PER_VOLT
            )
            assert (
                (read_nwbfile.acquisition["e-series"].data[0, :] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[0, :]
            ).all()
            # check data shapes match
            assert (
                read_nwbfile.acquisition["e-series"].data.shape
                == old_nwbfile.acquisition["e-series"].data.shape
            )
            # check all values of one of the streams
            assert (
                (read_nwbfile.acquisition["e-series"].data[:, 0] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[:, 0]
            ).all()
            # check that timestamps are less than one sample different
            assert np.allclose(
                read_nwbfile.acquisition["e-series"].timestamps[:],
                old_nwbfile.acquisition["e-series"].timestamps[:],
                rtol=0,
                atol=1.0 / 30000,
            )

    os.remove(filename)
