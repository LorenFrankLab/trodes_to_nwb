import functools
import os
import re
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml
from pynwb import NWBHDF5IO

from unittest.mock import MagicMock

from trodes_to_nwb import convert_yaml
from trodes_to_nwb.convert import (
    check_file_timing,
    create_nwbs,
    get_included_device_metadata_paths,
    setup_logger,
)
from trodes_to_nwb.convert_analog import _get_ecu_analog_channel_ids
from trodes_to_nwb.convert_ephys import (
    MAXIMUM_ITERATOR_SIZE,
    RecFileDataChunkIterator,
)
from trodes_to_nwb.convert_dios import add_dios
from trodes_to_nwb.data_scanner import get_file_info
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO
from trodes_to_nwb.tests.test_convert_rec_header import default_test_xml_tree
from trodes_to_nwb.tests.utils import data_path, session_data_path

MICROVOLTS_PER_VOLT = 1e6
SPLIT_BASE = "20230622_sample_01_a1"  # the recording that the tests split


def test_get_file_info():
    path_df = get_file_info(session_data_path)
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


def test_convert_full():
    device_metadata = get_included_device_metadata_paths()

    video_directory = data_path / "temp_video_directory_full_convert"
    if not os.path.exists(video_directory):
        os.makedirs(video_directory)

    exclude_reconfig_yaml = str(
        session_data_path / "20230622_sample_metadataProbeReconfig.yml"
    )
    create_nwbs(
        path=session_data_path,
        device_metadata_paths=device_metadata,
        output_dir=str(data_path),
        n_workers=1,
        query_expression=f"animal == 'sample' and full_path != '{exclude_reconfig_yaml}'",
        fs_gui_dir=data_path,
    )

    output_file_path = data_path / "sample20230622.nwb"
    assert output_file_path.exists()

    rec_to_nwb_file = data_path / "minirec20230622_.nwb"
    with NWBHDF5IO(output_file_path) as io:
        nwbfile = io.read()
        with NWBHDF5IO(rec_to_nwb_file) as io2:
            old_nwbfile = io2.read()
            # run nwb comparison
            compare_nwbfiles(nwbfile, old_nwbfile)

    output_report_path = data_path / "sample20230622_nwbinspector_report.txt"
    assert os.path.isfile(output_report_path)

    # cleanup
    os.remove(output_file_path)
    os.remove(output_report_path)
    shutil.rmtree(video_directory)


def test_convert_full_partial_iterators():
    with patch("trodes_to_nwb.convert_ephys.MAXIMUM_ITERATOR_SIZE", new=5000):
        test_convert_full()


def test_convert_full_with_inspector_error(mocker):
    def do_nothing(nwbfile, metadata_dict):
        pass

    mocker.patch("trodes_to_nwb.convert.add_subject", do_nothing)

    device_metadata = get_included_device_metadata_paths()

    video_directory = data_path / "temp_video_directory_full_convert"
    if not os.path.exists(video_directory):
        os.makedirs(video_directory)

    exclude_reconfig_yaml = str(
        session_data_path / "20230622_sample_metadataProbeReconfig.yml"
    )
    create_nwbs(
        path=session_data_path,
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


def _open_rec(path: Path) -> SpikeGadgetsRawIO:
    """A reader of a .rec file, with its header parsed."""
    io = SpikeGadgetsRawIO(filename=str(path))
    io.parse_header()
    return io


def _write_trodes_split(
    rec_path: Path, out_dir: Path, n_first: int, n_gap: int = 0
) -> None:
    """Write a .rec into out_dir the way older versions of Trodes split a recording.

    Trodes (``RecordThread::startNextFilePart``) ends ``<base>.rec`` and goes
    on in ``<base>.part2.rec``, which begins with a freshly written config
    header whose ``timestampAtCreation`` and ``systemTimeAtCreation`` are those
    of the split. Each file is the header followed by whole packets.

    Parameters
    ----------
    rec_path : Path
        The unsplit recording.
    out_dir : Path
        Folder to write ``<base>.rec`` and ``<base>.part2.rec`` into.
    n_first : int
        Number of packets in ``<base>.rec``; the rest go to part 2.
    n_gap : int, optional
        Number of packets after those to leave out, so that part 2 does not
        directly continue ``<base>.rec``. By default 0 (a Trodes split).

    """
    io = _open_rec(rec_path)
    packets = io._raw_memmap
    n_second_start = n_first + n_gap
    # Both files hold whole packets only (the recording has no partial tail).
    assert packets.offset + packets.nbytes == rec_path.stat().st_size
    with open(rec_path, "rb") as f:
        header = f.read(packets.offset).decode()

    timestamp = int(
        io.get_analogsignal_timestamps(n_second_start, n_second_start + 1)[0]
    )
    system_time_ms = (
        int(io.get_sys_clock(n_second_start, n_second_start + 1)[0]) // 1_000_000
    )
    part2_header, n_timestamp = re.subn(
        r'timestampAtCreation="\d+"', f'timestampAtCreation="{timestamp}"', header
    )
    part2_header, n_system_time = re.subn(
        r'systemTimeAtCreation="[ \d]+"',
        f'systemTimeAtCreation="{system_time_ms:20d}"',
        part2_header,
    )
    assert n_timestamp == n_system_time == 1

    base = rec_path.name.removesuffix(".rec")
    (out_dir / f"{base}.rec").write_bytes(header.encode() + packets[:n_first].tobytes())
    (out_dir / f"{base}.part2.rec").write_bytes(
        part2_header.encode() + packets[n_second_start:].tobytes()
    )


@pytest.fixture(scope="module")
def split_rec(tmp_path_factory):
    """Splits the first sample .rec after `n_first` packets, each split only once."""

    @functools.cache
    def split(n_first: int, n_gap: int = 0) -> list[Path]:
        out_dir = tmp_path_factory.mktemp("split")
        _write_trodes_split(data_path / f"{SPLIT_BASE}.rec", out_dir, n_first, n_gap)
        return [out_dir / f"{SPLIT_BASE}.rec", out_dir / f"{SPLIT_BASE}.part2.rec"]

    return split


def test_convert_split_recording_matches_unsplit(tmp_path, split_rec):
    """A recording Trodes split in two converts to the same NWB as unsplit."""
    base = SPLIT_BASE
    rec_path = data_path / f"{base}.rec"
    rec_io = _open_rec(rec_path)
    n_first = rec_io._raw_memmap.shape[0] // 2
    sampling_rate = rec_io._sampling_rate
    # The two files' times come from separate sysclock regressions (one per
    # file), so they agree with the unsplit times to well within a sample
    # (3.1 us = 0.1 sample measured), not exactly.
    time_tolerance = 0.25 / sampling_rate

    # Epoch 1 only, so each conversion reads one .rec: drop the epoch 2 entries
    # that need epoch 2 files.
    metadata = yaml.safe_load((data_path / "20230622_sample_metadata.yml").read_text())
    metadata["fs_gui_yamls"] = [
        entry for entry in metadata["fs_gui_yamls"] if entry["epochs"] == [1]
    ]
    metadata["associated_video_files"] = [
        entry
        for entry in metadata["associated_video_files"]
        if entry["task_epochs"] == 1
    ]

    device_metadata = list(get_included_device_metadata_paths())
    nwb_paths = {}
    for layout in ["unsplit", "split"]:
        session_dir = tmp_path / layout / "data"
        session_dir.mkdir(parents=True)
        (session_dir / "20230622_sample_metadata.yml").write_text(
            yaml.safe_dump(metadata)
        )
        for suffix in [
            ".stateScriptLog",
            ".1.h264",
            ".1.trackgeometry",
            ".1.videoPositionTracking",
            ".1.videoTimeStamps",
            ".1.videoTimeStamps.cameraHWSync",
        ]:
            (session_dir / f"{base}{suffix}").symlink_to(data_path / f"{base}{suffix}")
        for rec in [rec_path] if layout == "unsplit" else split_rec(n_first):
            (session_dir / rec.name).symlink_to(rec)
        output_dir = tmp_path / layout / "nwb"
        output_dir.mkdir()
        video_dir = tmp_path / layout / "video"
        video_dir.mkdir()
        create_nwbs(
            path=session_dir,
            device_metadata_paths=device_metadata,
            output_dir=str(output_dir),
            video_directory=str(video_dir),
            n_workers=1,
            fs_gui_dir=data_path,
        )
        nwb_paths[layout] = output_dir / "sample20230622.nwb"

    with (
        NWBHDF5IO(nwb_paths["unsplit"]) as unsplit_io,
        NWBHDF5IO(nwb_paths["split"]) as split_io,
    ):
        unsplit = unsplit_io.read()
        split = split_io.read()

        unsplit_ephys = unsplit.acquisition["e-series"]
        split_ephys = split.acquisition["e-series"]
        np.testing.assert_array_equal(split_ephys.data[:], unsplit_ephys.data[:])
        np.testing.assert_allclose(
            split_ephys.timestamps[:],
            unsplit_ephys.timestamps[:],
            rtol=0,
            atol=time_tolerance,
        )

        unsplit_analog = unsplit.processing["analog"]["analog"]["analog"]
        split_analog = split.processing["analog"]["analog"]["analog"]
        assert split_analog.description == unsplit_analog.description
        np.testing.assert_allclose(
            split_analog.timestamps[:],
            unsplit_analog.timestamps[:],
            rtol=0,
            atol=time_tolerance,
        )
        # Including the multiplexed channels (headstage accelerometer,
        # gyroscope, magnetometer), which hold their last part 1 value into
        # part 2 until their first update there.
        np.testing.assert_array_equal(split_analog.data[:], unsplit_analog.data[:])

        unsplit_events = unsplit.processing["behavior"]["behavioral_events"]
        split_events = split.processing["behavior"]["behavioral_events"]
        assert set(split_events.time_series) == set(unsplit_events.time_series)
        for name, unsplit_dio in unsplit_events.time_series.items():
            # Part 2's first state repeats the state part 1 ended on, so it is
            # no state change and adds no entry.
            np.testing.assert_array_equal(
                split_events[name].data[:], unsplit_dio.data[:]
            )
            np.testing.assert_allclose(
                split_events[name].timestamps[:],
                unsplit_dio.timestamps[:],
                rtol=0,
                atol=time_tolerance,
            )

        unsplit_epochs = unsplit.epochs.to_dataframe()
        split_epochs = split.epochs.to_dataframe()
        np.testing.assert_array_equal(
            split_epochs.start_time, unsplit_epochs.start_time
        )
        np.testing.assert_array_equal(split_epochs.stop_time, unsplit_epochs.stop_time)
        assert split_epochs.tags.tolist() == unsplit_epochs.tags.tolist() == [["01_a1"]]


def _read_multiplexed(rec_files: list[Path]) -> np.ndarray:
    """The multiplexed analog columns the analog iterator gives for rec_files."""
    analog_channel_ids = _get_ecu_analog_channel_ids(rec_files[0])
    rec_dci = RecFileDataChunkIterator(
        [str(rec_file) for rec_file in rec_files],
        nwb_hw_channel_order=analog_channel_ids,
        stream_id="ECU_analog",
        is_analog=True,
    )
    n_time, n_channel = rec_dci._get_maxshape()
    data = rec_dci._get_data((slice(0, n_time), slice(0, n_channel)))
    return data[:, len(analog_channel_ids) :]


@pytest.mark.parametrize(
    "max_iterator_size",
    [
        MAXIMUM_ITERATOR_SIZE,
        # Each file split into pieces. The pieces start on packets without a
        # multiplexed update: a piece's seed also replaces a channel updated in
        # its first packet (#177), which this test is not about.
        100_000,
    ],
)
@pytest.mark.parametrize("n_gap", [0, 100])
def test_multiplexed_analog_carries_into_continuing_file_only(
    split_rec, n_gap, max_iterator_size
):
    """Part 2 holds part 1's last multiplexed values only if it continues it."""
    rec_io = _open_rec(data_path / f"{SPLIT_BASE}.rec")
    n_first = rec_io._raw_memmap.shape[0] // 2
    part_paths = split_rec(n_first, n_gap)
    unsplit = rec_io.get_analogsignal_multiplexed()[n_first + n_gap :]
    restarted = _open_rec(part_paths[1]).get_analogsignal_multiplexed()
    # Holding the values and restarting them give different part 2 data.
    assert (unsplit != restarted).any()

    with patch(
        "trodes_to_nwb.convert_ephys.MAXIMUM_ITERATOR_SIZE", new=max_iterator_size
    ):
        multiplexed = _read_multiplexed(part_paths)

    np.testing.assert_array_equal(
        multiplexed[:n_first], rec_io.get_analogsignal_multiplexed()[:n_first]
    )
    # Across a gap the held values would be stale, so part 2 restarts them.
    expected = unsplit if n_gap == 0 else restarted
    np.testing.assert_array_equal(multiplexed[n_first:], expected)


def _read_dios(rec_files: list[Path]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each DIO series (states, timestamps) add_dios makes from rec_files."""
    metadata, _ = convert_yaml.load_metadata(
        data_path / "20230622_sample_metadata.yml", [data_path / "tetrode_12.5.yml"]
    )
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    add_dios(nwbfile, rec_files, metadata)
    events = nwbfile.processing["behavior"]["behavioral_events"]
    return {
        name: (np.asarray(series.data), np.asarray(series.timestamps))
        for name, series in events.time_series.items()
    }


@pytest.mark.parametrize(
    "cut, n_gap",
    [("middle", 0), ("at_light_2_change", 0), ("middle", 100)],
)
def test_dio_first_state_of_continuing_file(split_rec, cut, n_gap):
    """Part 2's first DIO state is an entry unless it continues part 1's state.

    Directly after part 1 it is an entry only if it differs from the state
    part 1 ended on (a change at the boundary packet); after a gap it is
    always one, as the start of a new recording.
    """
    rec_path = data_path / f"{SPLIT_BASE}.rec"
    rec_io = _open_rec(rec_path)
    sampling_rate = rec_io._sampling_rate
    n_first = rec_io._raw_memmap.shape[0] // 2
    if cut == "at_light_2_change":
        # Light_2 is Din2: start part 2 on the packet where it changes
        change_times, _ = rec_io.get_digitalsignal("ECU_digital", "ECU_Din2")
        change_index = np.searchsorted(
            rec_io.get_regressed_systime(0, None), change_times[1:]
        )
        n_first = int(change_index[np.argmin(np.abs(change_index - n_first))])
    part_paths = split_rec(n_first, n_gap)

    split = _read_dios(part_paths)
    if n_gap == 0:
        expected = _read_dios([rec_path])
    else:
        # As converting each part on its own and joining the two.
        part1 = _read_dios(part_paths[:1])
        part2 = _read_dios(part_paths[1:])
        expected = {
            name: (
                np.concatenate([part1[name][0], part2[name][0]]),
                np.concatenate([part1[name][1], part2[name][1]]),
            )
            for name in part1
        }
        # The kept entry repeats part 1's last state on every channel here.
        assert all(part2[name][0][0] == part1[name][0][-1] for name in part1)

    assert set(split) == set(expected)
    for name, (states, timestamps) in split.items():
        np.testing.assert_array_equal(states, expected[name][0])
        np.testing.assert_allclose(
            timestamps, expected[name][1], rtol=0, atol=0.25 / sampling_rate
        )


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
