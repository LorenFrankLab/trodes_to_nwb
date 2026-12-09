import os

import numpy as np
import pytest
from pynwb import NWBHDF5IO

from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.convert_intervals import (
    _TrodesSampleCountIterator,
    add_epochs,
    add_sample_count,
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


def test_trodes_sample_count_iterator_matches_concatenation():
    # The streaming iterator must yield exactly the values, in order, that the old
    # np.concatenate over the per-file Trodes sample counts produced -- including
    # across the file boundary (issue #47).
    recfile = [
        data_path / "20230622_sample_01_a1.rec",
        data_path / "20230622_sample_02_a1.rec",
    ]
    rec_dci = RecFileDataChunkIterator(recfile, stream_id="trodes")
    expected = np.concatenate(
        [io.get_analogsignal_timestamps(0, None) for io in rec_dci.neo_io]
    )

    iterator = _TrodesSampleCountIterator(rec_dci.neo_io)
    assert iterator.maxshape == (expected.shape[0],)
    assert iterator.dtype == np.uint32

    # a chunk straddling the file boundary reads the right values
    boundary = rec_dci.neo_io[0]._raw_memmap.shape[0]
    np.testing.assert_array_equal(
        iterator._get_data((slice(boundary - 5, boundary + 5),)),
        expected[boundary - 5 : boundary + 5],
    )

    # full streamed reconstruction equals the concatenation
    materialized = np.empty(expected.shape, dtype=np.uint32)
    for chunk in iterator:
        materialized[chunk.selection] = chunk.data
    np.testing.assert_array_equal(materialized, expected)


def test_trodes_sample_count_iterator_is_subscriptable():
    # The non-PTP position path indexes the stored sample counts by epoch range
    # (convert_position._get_position_timestamps_no_ptp slices `sample_count`).
    # The streaming iterator must therefore support slice/int access and return
    # exactly what the old np.concatenate array would (issue #47).
    recfile = [
        data_path / "20230622_sample_01_a1.rec",
        data_path / "20230622_sample_02_a1.rec",
    ]
    rec_dci = RecFileDataChunkIterator(recfile, stream_id="trodes")
    expected = np.concatenate(
        [io.get_analogsignal_timestamps(0, None) for io in rec_dci.neo_io]
    )

    iterator = _TrodesSampleCountIterator(rec_dci.neo_io)

    # leading slice (reading the first few stored counts, e.g. `sample_count.data[:5]`)
    np.testing.assert_array_equal(iterator[:5], expected[:5])
    # a slice straddling the file boundary
    boundary = rec_dci.neo_io[0]._raw_memmap.shape[0]
    np.testing.assert_array_equal(
        iterator[boundary - 5 : boundary + 5], expected[boundary - 5 : boundary + 5]
    )
    # full slice equals the concatenation
    np.testing.assert_array_equal(iterator[:], expected)
    # integer access (including negative, and numpy ints from np.digitize)
    assert iterator[0] == expected[0]
    assert iterator[-1] == expected[-1]
    assert iterator[np.int64(0)] == expected[0]

    # unsupported access fails loudly rather than returning a wrong answer:
    # a non-unit step would silently yield a contiguous (wrong) array, an
    # out-of-bounds int has no value, and a non-int/slice key is undefined.
    with pytest.raises(ValueError):
        iterator[0:20:2]
    with pytest.raises(IndexError):
        iterator[iterator.maxshape[0]]
    with pytest.raises(TypeError):
        iterator[[0, 1]]


def test_trodes_sample_count_iterator_edge_slices_match_numpy():
    # Reversed, empty, out-of-range, and open-ended step-1 slices must follow
    # numpy's slicing semantics (e.g. a reversed slice is empty, not an error).
    recfile = [
        data_path / "20230622_sample_01_a1.rec",
        data_path / "20230622_sample_02_a1.rec",
    ]
    rec_dci = RecFileDataChunkIterator(recfile, stream_id="trodes")
    expected = np.concatenate(
        [io.get_analogsignal_timestamps(0, None) for io in rec_dci.neo_io]
    )
    iterator = _TrodesSampleCountIterator(rec_dci.neo_io)
    n = expected.shape[0]

    keys = [
        slice(10, 5),  # reversed
        slice(-5, -10),  # reversed, negative bounds
        slice(n, 0),  # reversed, full span
        slice(5, 5),  # empty
        slice(n, n + 5),  # starts at the end
        slice(n + 10, None),  # starts past the end
        slice(-n - 10, 5),  # starts before the beginning
        slice(None, -3),
        slice(-3, None),
        slice(None, None),
        slice(0, n + 100, 1),  # explicit unit step, stop past the end
    ]
    for key in keys:
        got = iterator[key]
        assert got.dtype == expected.dtype, key
        np.testing.assert_array_equal(got, expected[key], err_msg=str(key))


def test_trodes_sample_count_iterator_streams_in_chunks():
    # Force a small buffer so the iterator yields many chunks: this exercises the
    # actual streaming path (issue #47) and the cross-chunk reconstruction, which
    # the default buffer (one chunk for the bundled data) would not.
    recfile = [
        data_path / "20230622_sample_01_a1.rec",
        data_path / "20230622_sample_02_a1.rec",
    ]
    rec_dci = RecFileDataChunkIterator(recfile, stream_id="trodes")
    expected = np.concatenate(
        [io.get_analogsignal_timestamps(0, None) for io in rec_dci.neo_io]
    )

    iterator = _TrodesSampleCountIterator(
        rec_dci.neo_io, chunk_shape=(10_000,), buffer_shape=(10_000,)
    )
    chunks = list(iterator)
    assert len(chunks) > 1  # genuinely streamed, not one resident array

    materialized = np.empty(expected.shape, dtype=np.uint32)
    for chunk in chunks:
        materialized[chunk.selection] = chunk.data
    np.testing.assert_array_equal(materialized, expected)


def test_trodes_sample_count_iterator_rejects_empty():
    # An empty session must fail loudly at construction with an actionable
    # message rather than dying later with an opaque ZeroDivisionError from hdmf.
    with pytest.raises(ValueError):
        _TrodesSampleCountIterator([])


def test_trodes_sample_count_iterator_len_and_slices_match_concatenation():
    # The non-PTP position path slices the streamed sample counts directly
    # (sample_count[epoch_start:epoch_stop]); a bare GenericDataChunkIterator is
    # not subscriptable, so the iterator exposes __len__/__getitem__ that match
    # the materialized concatenation (issue #47, step 3).
    recfile = [
        data_path / "20230622_sample_01_a1.rec",
        data_path / "20230622_sample_02_a1.rec",
    ]
    rec_dci = RecFileDataChunkIterator(recfile, stream_id="trodes")
    expected = np.concatenate(
        [io.get_analogsignal_timestamps(0, None) for io in rec_dci.neo_io]
    )
    iterator = _TrodesSampleCountIterator(rec_dci.neo_io)
    boundary = rec_dci.neo_io[0]._raw_memmap.shape[0]

    assert len(iterator) == expected.shape[0]

    # slices: interior, cross-file-boundary, full, and the open-ended forms used
    # by the position code
    for s in [
        slice(0, 10),
        slice(boundary - 5, boundary + 5),
        slice(100, 100),  # empty
        slice(expected.shape[0] - 3, expected.shape[0]),
        slice(None, None),
        slice(boundary, None),
    ]:
        np.testing.assert_array_equal(iterator[s], expected[s])

    # a backward slice returns empty, like numpy (rather than crashing)
    np.testing.assert_array_equal(iterator[5:1], expected[5:1])

    # scalar access, including negative indexing
    assert iterator[0] == expected[0]
    assert iterator[boundary] == expected[boundary]
    assert iterator[-1] == expected[-1]

    with pytest.raises(IndexError):
        iterator[expected.shape[0]]
    with pytest.raises(TypeError):
        iterator[1.5]
    # a non-unit step would silently drop data, so it is rejected rather than
    # quietly returning a contiguous (wrong) range
    with pytest.raises(ValueError):
        iterator[0:10:2]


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
