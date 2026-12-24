import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from unittest.mock import patch

import h5py
import hdf5plugin
import numpy as np
import pytest
from pynwb import NWBHDF5IO

from unittest.mock import MagicMock

from trodes_to_nwb import (
    convert,
    convert_analog,
    convert_ephys,
    convert_position,
    parallel_compression,
    spike_gadgets_raw_io,
)
from trodes_to_nwb.convert import (
    check_file_timing,
    create_nwbs,
    get_included_device_metadata_paths,
    setup_logger,
)
from trodes_to_nwb.convert_position import VideoCopies
from trodes_to_nwb.data_scanner import get_file_info
from trodes_to_nwb.packet_times import CounterRuns
from trodes_to_nwb.spike_gadgets_raw_io import PacketHeaders, SpikeGadgetsRawIO
from trodes_to_nwb.tests.utils import (
    LARGE_DATASETS,
    NOT_THE_DEFAULT_THREADS,
    StopAfterIterator,
    data_path,
    hdf5_filters,
    stop_after_iterator,
)

MICROVOLTS_PER_VOLT = 1e6


def test_get_file_info():
    path_df = get_file_info(data_path)
    path_df = path_df[
        path_df.animal == "sample"
    ]  # restrict to exclude truncated rec files

    for file_type in [
        ".h264",
        ".stateScriptLog",
        ".cameraHWSync",
        ".videoTimeStamps",
        ".videoPositionTracking",
        ".rec",
        ".trackgeometry",
        ".stateScriptLog",
    ]:
        assert len(path_df[path_df.file_extension == file_type]) == 2

    assert set(path_df.animal) == {"sample"}
    assert set(path_df.date) == {20230622}
    assert set(path_df.epoch) == {1, 2}
    assert (set(path_df.tag) == {"a1"}) or (
        set(path_df.tag) == {"a1", "NA"}
    )  # yamlfiles only added in local testing
    for file in path_df.full_path:
        assert Path(file).exists()


def test_get_included_device_metadata_paths():
    probes = list(get_included_device_metadata_paths())
    assert len(probes) == 20
    assert all(probe.exists() for probe in probes)


def convert_sample_session(output_dir: Path, compress: bool = True, **kwargs) -> Path:
    """Convert the sample session, writing the NWB file and videos to ``output_dir``.

    Returns the path of the NWB file.
    """
    exclude_reconfig_yaml = str(data_path / "20230622_sample_metadataProbeReconfig.yml")
    create_nwbs(
        path=data_path,
        device_metadata_paths=get_included_device_metadata_paths(),
        output_dir=str(output_dir),
        video_directory=str(output_dir),
        n_workers=1,
        query_expression=f"animal == 'sample' and full_path != '{exclude_reconfig_yaml}'",
        fs_gui_dir=data_path,
        compress=compress,
        **kwargs,
    )
    return output_dir / "sample20230622.nwb"


@pytest.fixture(scope="module")
def sample_nwb_files(tmp_path_factory) -> dict[bool, Path]:
    """The sample session converted with (True) and without (False) compression."""
    return {
        compress: convert_sample_session(
            tmp_path_factory.mktemp(f"compress_{compress}"), compress
        )
        for compress in (True, False)
    }


@pytest.mark.parametrize("compress", [True, False])
def test_convert_full(sample_nwb_files, compress):
    check_sample_nwb_file(sample_nwb_files[compress], compress)


def test_videos_are_copied(sample_nwb_files):
    directory = sample_nwb_files[True].parent
    copies = {path.name: path.read_bytes() for path in directory.glob("*.h264")}
    assert set(copies) == {f"20230622_sample_0{epoch}_a1.1.h264" for epoch in (1, 2)}
    for name, data in copies.items():
        assert data == (data_path / name).read_bytes()
    assert not list(directory.glob(".*"))  # partial files


def test_compressed_conversion_stores_the_uncompressed_data(sample_nwb_files):
    """Every large dataset, filled after the file is written, holds all its data."""
    with (
        h5py.File(sample_nwb_files[True], "r") as compressed,
        h5py.File(sample_nwb_files[False], "r") as uncompressed,
    ):
        for name in LARGE_DATASETS:
            np.testing.assert_array_equal(
                compressed[name][:], uncompressed[name][:], err_msg=name
            )


def check_sample_nwb_file(output_file_path: Path, compress: bool) -> None:
    """Check a conversion of the sample session against the rec_to_nwb file."""
    assert output_file_path.exists()

    with h5py.File(output_file_path, "r") as file:
        for name in LARGE_DATASETS:
            filters = hdf5_filters(file[name])
            if compress:
                # Blosc2 options 4 to 6: level 6, bit shuffle (2), zstd (5)
                assert list(filters) == [hdf5plugin.BLOSC2_ID], name
                assert filters[hdf5plugin.BLOSC2_ID][4:7] == (6, 2, 5), name
            else:
                assert filters == {}, name
        # the analog series is timed by the same clock as the e-series
        np.testing.assert_array_equal(
            file["processing/analog/analog/analog/timestamps"][:],
            file["acquisition/e-series/timestamps"][:],
        )

    rec_to_nwb_file = data_path / "minirec20230622_.nwb"
    with NWBHDF5IO(output_file_path) as io:
        nwbfile = io.read()
        with NWBHDF5IO(rec_to_nwb_file) as io2:
            old_nwbfile = io2.read()
            # run nwb comparison
            compare_nwbfiles(nwbfile, old_nwbfile)

    output_report_path = (
        output_file_path.parent / "sample20230622_nwbinspector_report.txt"
    )
    assert os.path.isfile(output_report_path)


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_failed_write_keeps_an_earlier_output_file(tmp_path, mocker, caplog, error):
    """An incomplete file never has the output file's name, and is removed.

    It would open as a complete NWB file and read zeros where the datasets were
    not filled. The log names the dataset that failed and holds the traceback.
    """
    output_path = tmp_path / "sample20230622.nwb"
    output_path.write_bytes(b"an earlier conversion")
    write_compressed_chunks = parallel_compression.write_compressed_chunks
    filled = []

    def failing_write_compressed_chunks(dataset, data, **kwargs):
        # what is left if the process is killed now
        assert output_path.read_bytes() == b"an earlier conversion"
        if len(filled) == 2:
            raise error("the .rec file could not be read")
        write_compressed_chunks(dataset, data, **kwargs)
        filled.append(dataset.name)

    mocker.patch(
        "trodes_to_nwb.parallel_compression.write_compressed_chunks",
        failing_write_compressed_chunks,
    )

    with pytest.raises(error, match="the .rec file could not be read"):
        convert_sample_session(tmp_path)

    # the failure came after some datasets were filled
    assert len(filled) == 2
    assert output_path.read_bytes() == b"an earlier conversion"
    assert not list(tmp_path.glob(".*.partial"))
    messages = [record.getMessage() for record in caplog.records]
    fills = [message for message in messages if message.startswith("FILLING")]
    # the e-series data and timestamps, then the analog data, which failed
    assert fills[-1] == "FILLING /processing/analog/analog/analog/data"
    assert len(fills) == 3
    failure = caplog.records[-1]
    assert "The conversion failed" in failure.getMessage()
    assert failure.exc_info[0] is error


def test_failed_open_keeps_existing_output_file(tmp_path):
    """A file the conversion cannot open for writing is left as it was."""
    existing = tmp_path / "sample20230622.nwb"
    existing.write_bytes(b"an earlier conversion")
    existing.chmod(0o444)

    with pytest.raises(PermissionError):
        convert_sample_session(tmp_path)

    assert existing.read_bytes() == b"an earlier conversion"


def test_convert_full_partial_iterators(tmp_path):
    with patch("trodes_to_nwb.convert_ephys.MAXIMUM_ITERATOR_SIZE", new=5000):
        check_sample_nwb_file(convert_sample_session(tmp_path), compress=True)


@pytest.mark.parametrize("module", [convert, convert_ephys, convert_analog])
def test_create_nwbs_passes_n_read_threads_to_the_iterators(
    tmp_path, monkeypatch, module
):
    """The session, e-series and analog iterators get the count given to create_nwbs."""
    stop_after_iterator(monkeypatch, module)
    # the conversion log is written to the working directory
    monkeypatch.chdir(tmp_path)

    exclude_reconfig_yaml = str(data_path / "20230622_sample_metadataProbeReconfig.yml")
    with pytest.raises(StopAfterIterator) as stopped:
        create_nwbs(
            path=data_path,
            device_metadata_paths=get_included_device_metadata_paths(),
            output_dir=str(tmp_path),
            video_directory=str(tmp_path),
            fs_gui_dir=data_path,
            n_workers=1,
            query_expression=(
                f"animal == 'sample' and full_path != '{exclude_reconfig_yaml}'"
            ),
            n_read_threads=NOT_THE_DEFAULT_THREADS,
        )
    assert stopped.value.args == (NOT_THE_DEFAULT_THREADS,)


def test_create_nwbs_passes_n_read_threads_to_dio_and_the_writer(tmp_path, mocker):
    """The reads of the DIO, and of each dataset filled after the write."""
    spies = [
        mocker.spy(convert, "add_dios"),
        mocker.spy(parallel_compression, "write_compressed_chunks"),
    ]

    convert_sample_session(tmp_path, n_read_threads=NOT_THE_DEFAULT_THREADS)

    for spy in spies:
        n_threads = {call.kwargs["n_read_threads"] for call in spy.call_args_list}
        assert n_threads == {NOT_THE_DEFAULT_THREADS}


def test_convert_full_with_inspector_error(mocker):
    def do_nothing(nwbfile, metadata_dict):
        pass

    mocker.patch("trodes_to_nwb.convert.add_subject", do_nothing)

    device_metadata = get_included_device_metadata_paths()

    video_directory = data_path / "temp_video_directory_full_convert"
    if not os.path.exists(video_directory):
        os.makedirs(video_directory)

    exclude_reconfig_yaml = str(data_path / "20230622_sample_metadataProbeReconfig.yml")
    create_nwbs(
        path=data_path,
        device_metadata_paths=device_metadata,
        output_dir=str(data_path),
        fs_gui_dir=data_path,
        n_workers=1,
        query_expression=f"animal == 'sample' and full_path != '{exclude_reconfig_yaml}'",
    )

    output_file_path = data_path / "sample20230622.nwb"

    output_report_path = data_path / "sample20230622_nwbinspector_report.txt"
    assert os.path.isfile(output_report_path)

    with open(output_report_path) as f:
        assert "Importance.CRITICAL: check_subject_exists" in f.read()

    # TODO check that the error is printed to stdout
    # 0.0  Importance.CRITICAL: check_subject_exists - 'NWBFile' object at location '/'
    #    Message: Subject is missing.

    # cleanup
    os.remove(output_file_path)
    os.remove(output_report_path)
    shutil.rmtree(video_directory)


def check_module_entries(test, reference):
    todo = [
        "camera_sample_frame_counts",
        # "video_files",
    ]  # TODO: known missing entries
    for entry in reference:
        if entry in todo:
            continue
        assert entry in test


def compare_nwbfiles(nwbfile, old_nwbfile, truncated_size=False):
    """Compare two nwbfiles, checking that all the same entries are present and that the data matches

    Parameters
    ----------
    nwbfile : pynwb.NWBFile
        The nwbfile to be tested
    old_nwbfile : pynwb.NWBFile
        The reference nwbfile (generated by rec_to_nwb)
    truncated_size : bool, optional
        Whether the new nwbfile only contains a subset of the data, by default False
    """

    # check existence of contents
    check_module_entries(nwbfile.processing, old_nwbfile.processing)
    check_module_entries(nwbfile.acquisition, old_nwbfile.acquisition)
    check_module_entries(nwbfile.devices, old_nwbfile.devices)
    assert nwbfile.subject
    assert nwbfile.session_description
    assert nwbfile.session_id
    assert nwbfile.session_start_time
    assert nwbfile.electrodes
    assert nwbfile.experiment_description
    assert nwbfile.experimenter
    assert nwbfile.file_create_date
    assert nwbfile.identifier
    assert nwbfile.institution
    assert nwbfile.lab

    # check ephys data values
    conversion = nwbfile.acquisition["e-series"].conversion * MICROVOLTS_PER_VOLT
    assert (
        (nwbfile.acquisition["e-series"].data[0, :] * conversion).astype("int16")
        == old_nwbfile.acquisition["e-series"].data[0, :]
    ).all()
    # check data shapes match if untruncated
    assert (
        nwbfile.acquisition["e-series"].data.shape
        == old_nwbfile.acquisition["e-series"].data.shape
    ) or truncated_size
    ephys_size = nwbfile.acquisition["e-series"].data.shape[0]
    # check all values of one of the streams
    old_data = old_nwbfile.acquisition["e-series"].data[:, 0]
    ind = np.where(np.abs(old_data[:ephys_size]) > 0)[
        0
    ]  # Ignore the artifact zero valued points from rec_to_nwb_conversion
    assert (
        (nwbfile.acquisition["e-series"].data[ind, 0] * conversion).astype("int16")
        == old_data[ind]
    ).all()
    # check that timestamps are less than one sample different
    assert np.allclose(
        nwbfile.acquisition["e-series"].timestamps[:],
        old_nwbfile.acquisition["e-series"].timestamps[:ephys_size],
        rtol=0,
        atol=1.0 / 30000,
    )

    # check analog data
    # get index mapping of channels
    id_order = nwbfile.processing["analog"]["analog"]["analog"].description.split(
        "   "
    )[:-1]
    old_id_order = old_nwbfile.processing["analog"]["analog"][
        "analog"
    ].description.split("   ")[:-1]
    # TODO check that all the same channels are present
    if (
        old_nwbfile.processing["analog"]["analog"]["analog"].data.size > 0
    ):  # analog data not included in all old files. Shouldn't fail because we include it now
        # compare analog data on channels present in rec conversion
        if "timestamps" in old_id_order:
            old_id_order.remove("timestamps")
        index_order = [id_order.index(id) for id in old_id_order]

        assert (
            nwbfile.processing["analog"]["analog"]["analog"].data.shape[0]
            == old_nwbfile.processing["analog"]["analog"]["analog"].data.shape[0]
        ) or truncated_size
        analog_size = nwbfile.processing["analog"]["analog"]["analog"].data.shape[0]
        # compare matching for first timepoint
        assert (
            nwbfile.processing["analog"]["analog"]["analog"].data[0, :][index_order]
            == old_nwbfile.processing["analog"]["analog"]["analog"].data[0, :]
        ).all()
        # compare one channel across all timepoints
        assert (
            nwbfile.processing["analog"]["analog"]["analog"].data[:, index_order[0]]
            == old_nwbfile.processing["analog"]["analog"]["analog"].data[
                :analog_size, 0
            ]
        ).all()

    # compare dio data
    for dio_name in old_nwbfile.processing["behavior"]["behavioral_events"].time_series:
        old_dio = old_nwbfile.processing["behavior"]["behavioral_events"][dio_name]
        current_dio = nwbfile.processing["behavior"]["behavioral_events"][dio_name]
        # check that timeseries match
        dio_size = current_dio.data.shape[0]
        np.testing.assert_array_equal(current_dio.data[:], old_dio.data[:dio_size])
        assert np.allclose(
            current_dio.timestamps[:],
            old_dio.timestamps[:dio_size],
            rtol=0,
            atol=1.0 / 30000,
        )
        # unit is now "N/A" and the description records the header channel id +
        # input flag (#116, #117), so neither still matches the old rec_to_nwb
        # reference; the data/timestamp equivalence above is the real check.
        assert current_dio.unit == "N/A"
        assert ", input=" in current_dio.description

    # Compare position data
    for series in nwbfile.processing["behavior"]["position"].spatial_series:
        # check series in new nwbfile
        assert series in nwbfile.processing["behavior"]["position"].spatial_series
        # find the corresponding data in the old file
        validated = False
        for old_series in old_nwbfile.processing["behavior"]["position"].spatial_series:
            # check that led number matches
            if series.split("_")[1] != old_series.split("_")[1]:
                continue
            # check if timestamps end the same
            timestamps = nwbfile.processing["behavior"]["position"][series].timestamps[
                :
            ]
            old_timestamps = old_nwbfile.processing["behavior"]["position"][
                old_series
            ].timestamps[:]
            if np.allclose(
                timestamps[-30:],
                old_timestamps[-30:],
                rtol=0,
                atol=np.mean(np.diff(old_timestamps[-30:])),
            ):
                pos = nwbfile.processing["behavior"]["position"][series].data[:]
                old_pos = old_nwbfile.processing["behavior"]["position"][
                    old_series
                ].data[:]
                # check that the data is the same
                assert np.allclose(pos[-30:], old_pos[-30:], rtol=0, atol=1e-6)
                validated = True
                break
        assert validated, f"Could not find matching series for {series}"


def _make_mock_io(start_ns, end_ns, filename="file.rec", sys_clock=True):
    """Helper to create a mock SpikeGadgetsRawIO-like object."""
    mock_io = MagicMock()
    mock_io.get_sys_clock.side_effect = lambda start, end: (
        [start_ns] if end == 1 else [end_ns]
    )
    mock_io._raw_memmap.shape = (100, 1)
    mock_io._raw_memmap.filename = filename
    mock_io.sysClock_byte = sys_clock
    mock_io.system_time_at_creation = start_ns / 1e6  # in milliseconds
    return mock_io


def test_check_file_timing_valid_single_file():
    """check_file_timing should not raise for a single valid file."""
    start_ns = int(1e18)  # ~31 years in nanoseconds, valid Unix time in seconds
    end_ns = start_ns + int(60 * 1e9)  # 60 seconds later
    mock_io = _make_mock_io(start_ns, end_ns)

    with patch("trodes_to_nwb.convert.SpikeGadgetsRawIO") as MockRawIO:
        MockRawIO.return_value = mock_io
        # Should not raise
        check_file_timing(["file.rec"], setup_logger("test", "test.log"))


def test_check_file_timing_valid_multiple_files():
    """check_file_timing should not raise for multiple ordered valid files."""
    base_ns = int(1e18)
    mock_io1 = _make_mock_io(base_ns, base_ns + int(60 * 1e9), "file1.rec")
    mock_io2 = _make_mock_io(
        base_ns + int(120 * 1e9), base_ns + int(180 * 1e9), "file2.rec"
    )

    with patch("trodes_to_nwb.convert.SpikeGadgetsRawIO") as MockRawIO:
        MockRawIO.side_effect = [mock_io1, mock_io2]
        # Should not raise
        check_file_timing(["file1.rec", "file2.rec"], setup_logger("test", "test.log"))


def test_check_file_timing_valid_multiple_files_no_sys_clock():
    """check_file_timing should not raise for multiple ordered valid files."""
    base_ns = int(1e18)
    mock_io1 = _make_mock_io(
        base_ns, base_ns + int(60 * 1e9), "file1.rec", sys_clock=False
    )
    mock_io2 = _make_mock_io(
        base_ns + int(120 * 1e9), base_ns + int(180 * 1e9), "file2.rec", sys_clock=False
    )

    with patch("trodes_to_nwb.convert.SpikeGadgetsRawIO") as MockRawIO:
        MockRawIO.side_effect = [mock_io1, mock_io2]
        # Should not raise
        check_file_timing(["file1.rec", "file2.rec"], setup_logger("test", "test.log"))


def test_check_file_timing_negative_duration_raises():
    """check_file_timing should raise ValueError when end time is before start time."""
    start_ns = int(1e18)
    end_ns = start_ns - int(10 * 1e9)  # end before start
    mock_io = _make_mock_io(start_ns, end_ns)

    with patch("trodes_to_nwb.convert.SpikeGadgetsRawIO") as MockRawIO:
        MockRawIO.return_value = mock_io
        try:
            check_file_timing(["file.rec"], logger=setup_logger("test", "test.log"))
            assert False, "Expected ValueError for negative duration"
        except ValueError:
            pass


def test_check_file_timing_out_of_order_raises():
    """check_file_timing should raise ValueError when files are out of order."""
    base_ns = int(1e18)
    # file2 starts before file1 ends and before file1 starts
    mock_io1 = _make_mock_io(
        base_ns + int(120 * 1e9), base_ns + int(180 * 1e9), "file1.rec"
    )
    mock_io2 = _make_mock_io(base_ns, base_ns + int(60 * 1e9), "file2.rec")

    with patch("trodes_to_nwb.convert.SpikeGadgetsRawIO") as MockRawIO:
        MockRawIO.side_effect = [mock_io1, mock_io2]
        try:
            check_file_timing(
                ["file1.rec", "file2.rec"], logger=setup_logger("test", "test.log")
            )
            assert False, "Expected ValueError for out of order files"
        except ValueError:
            pass


def test_check_file_timing_equal_start_times_raises():
    """check_file_timing should raise ValueError when two files have the same start time."""
    base_ns = int(1e18)
    mock_io1 = _make_mock_io(base_ns, base_ns + int(60 * 1e9), "file1.rec")
    mock_io2 = _make_mock_io(base_ns, base_ns + int(120 * 1e9), "file2.rec")

    with patch("trodes_to_nwb.convert.SpikeGadgetsRawIO") as MockRawIO:
        MockRawIO.side_effect = [mock_io1, mock_io2]
        try:
            check_file_timing(
                ["file1.rec", "file2.rec"], logger=setup_logger("test", "test.log")
            )
            assert False, "Expected ValueError for equal start times"
        except ValueError:
            pass


def test_check_file_timing_empty_list():
    """check_file_timing should not raise for an empty list."""
    check_file_timing([], logger=setup_logger("test", "test.log"))


def test_check_file_timing_parses_header():
    """check_file_timing should call parse_header for each file."""
    base_ns = int(1e18)
    mock_io = _make_mock_io(base_ns, base_ns + int(60 * 1e9))

    with patch("trodes_to_nwb.convert.SpikeGadgetsRawIO") as MockRawIO:
        MockRawIO.return_value = mock_io
        check_file_timing(["file.rec"], logger=setup_logger("test", "test.log"))
        mock_io.parse_header.assert_called_once()


@pytest.mark.parametrize("max_iterator_size", [5000, 10**9])
def test_conversion_reads_packet_headers_once(tmp_path, monkeypatch, max_iterator_size):
    """Apart from the e-series data, a conversion goes through each .rec once.

    It never holds the time or the sample count of every packet either.
    """
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)
    monkeypatch.chdir(tmp_path)
    read_packet_clock = SpikeGadgetsRawIO._read_packet_clock
    copy_column = spike_gadgets_raw_io._copy_column
    packets_read = []

    def recording_read_packet_clock(self, keep_headers):
        packets_read.append(len(self._raw_memmap))
        return read_packet_clock(self, keep_headers)

    def recording_copy_column(column, n_threads):
        packets_read.append(len(column))
        return copy_column(column, n_threads)

    monkeypatch.setattr(
        SpikeGadgetsRawIO, "_read_packet_clock", recording_read_packet_clock
    )
    monkeypatch.setattr(spike_gadgets_raw_io, "_copy_column", recording_copy_column)
    sources = {"get_digitalsignals": set(), "_multiplexed_updates": set()}
    for name, seen in sources.items():
        method = getattr(SpikeGadgetsRawIO, name)

        def recording_method(self, *args, _method=method, _seen=seen, **kwargs):
            _seen.add(type(self._raw_memmap))
            return _method(self, *args, **kwargs)

        monkeypatch.setattr(SpikeGadgetsRawIO, name, recording_method)
    # write the timestamps in pieces that are small next to the sample session
    monkeypatch.setattr(parallel_compression, "MAX_BUFFER_BYTES", 2**20)
    read_counter = CounterRuns.__getitem__
    counter_reads = []

    def recording_read_counter(self, rows):
        values = read_counter(self, rows)
        counter_reads.append(len(values))
        return values

    monkeypatch.setattr(CounterRuns, "__getitem__", recording_read_counter)

    nwb_path = convert_sample_session(tmp_path)

    assert max(counter_reads) <= 2 * convert_ephys.DEFAULT_CHUNK_1D
    with NWBHDF5IO(nwb_path) as io:
        n_packets = len(io.read().processing["sample_count"]["sample_count"].data)
    # the checks of the start and end of each epoch read single packets
    assert sum(n for n in packets_read if n > 1) == n_packets
    assert sources == {name: {PacketHeaders} for name in sources}


@pytest.fixture
def slow_copies(monkeypatch, tmp_path):
    """Every video becomes a pipe that is closed after 30 s, so its copy takes as long."""
    start = VideoCopies.start
    writers = []

    def start_slow(self, file, video_directory):
        pipe = tmp_path / "pipes" / Path(file).name
        pipe.parent.mkdir(exist_ok=True)
        os.mkfifo(pipe)
        writers.append(subprocess.Popen(["sh", "-c", 'exec sleep 30 > "$0"', pipe]))
        start(self, str(pipe), video_directory)

    monkeypatch.setattr(VideoCopies, "start", start_slow)
    yield
    for writer in writers:
        writer.kill()
        writer.wait()


@pytest.mark.usefixtures("slow_copies")
def test_conversion_does_not_wait_for_videos_until_the_end(monkeypatch, tmp_path):
    """And one that fails stops the copies at once, and leaves no partial files."""
    seen = []

    def fail(self):
        seen.extend(copy.running() for copy in self._copies)
        raise RuntimeError("the end is reached")

    monkeypatch.setattr(VideoCopies, "wait", fail)
    output = tmp_path / "output"
    output.mkdir()
    with pytest.raises(RuntimeError, match="the end is reached"):
        convert_sample_session(output)
    assert seen == [True, True]
    assert list(output.iterdir()) == []


@pytest.mark.parametrize("found_before_the_write", [True, False])
def test_failed_video_copy_fails_the_conversion(
    monkeypatch, tmp_path, found_before_the_write
):
    start = VideoCopies.start
    monkeypatch.setattr(
        VideoCopies,
        "start",
        lambda self, file, directory: start(self, file + ".missing", directory),
    )
    if not found_before_the_write:  # as when it fails later
        monkeypatch.setattr(VideoCopies, "raise_if_failed", lambda self: None)
    write = MagicMock(side_effect=NWBHDF5IO.write, autospec=True)
    monkeypatch.setattr(convert.NWBHDF5IO, "write", lambda *args: write(*args))

    with pytest.raises(subprocess.CalledProcessError):
        convert_sample_session(tmp_path)
    assert write.called != found_before_the_write
    assert not list(tmp_path.glob("*.nwb"))


def test_nwb_file_gets_its_name_after_the_last_video_copy(
    monkeypatch, tmp_path, mocker
):
    """A copy that fails once the NWB file is filled stops the conversion.

    Until then an earlier file has the output name, also if the process is killed.
    """
    output_path = tmp_path / "sample20230622.nwb"
    output_path.write_bytes(b"an earlier conversion")
    is_filled = threading.Event()
    wait = VideoCopies.wait

    def copy_that_fails_late(file, video_directory, stop):
        assert is_filled.wait(timeout=60)
        time.sleep(0.2)  # so that the conversion has to wait for it
        assert output_path.read_bytes() == b"an earlier conversion"
        raise OSError("the video could not be copied")

    def recording_wait(self):
        is_filled.set()
        wait(self)

    monkeypatch.setattr(
        convert_position, "copy_video_to_directory", copy_that_fails_late
    )
    monkeypatch.setattr(VideoCopies, "wait", recording_wait)
    inspect = mocker.patch("trodes_to_nwb.convert._inspect_nwb")

    with pytest.raises(OSError, match="the video could not be copied"):
        convert_sample_session(tmp_path)

    assert output_path.read_bytes() == b"an earlier conversion"
    assert not list(tmp_path.glob(".*.partial"))
    inspect.assert_not_called()


def test_video_directory_that_cannot_be_written_stops_at_once(tmp_path):
    """Not after the .rec files have been read."""
    with VideoCopies() as copies, pytest.raises(PermissionError, match="missing"):
        copies.start("a.h264", str(tmp_path / "missing"))


def test_leaving_video_copies_waits_for_them_and_raises(monkeypatch, tmp_path):
    def failing_copy(file, video_directory, stop):
        time.sleep(0.2)
        raise OSError("the video could not be copied")

    monkeypatch.setattr(convert_position, "copy_video_to_directory", failing_copy)
    with pytest.raises(OSError, match="could not be copied"), VideoCopies() as copies:
        copies.start("a.h264", str(tmp_path))
