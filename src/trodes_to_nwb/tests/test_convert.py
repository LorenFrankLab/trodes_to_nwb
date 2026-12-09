import logging
import os
import shutil
from pathlib import Path
from unittest.mock import patch

import nwbinspector
import numpy as np
import pytest
from pynwb import NWBHDF5IO

from unittest.mock import MagicMock

from trodes_to_nwb.convert import (
    check_file_timing,
    create_nwbs,
    get_included_device_metadata_paths,
    setup_logger,
)
from trodes_to_nwb.convert_position import read_trodes_datafile
from trodes_to_nwb.data_scanner import get_file_info
from trodes_to_nwb.tests.utils import data_path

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


def test_convert_full():
    device_metadata = get_included_device_metadata_paths()

    video_directory = data_path / "temp_video_directory_full_convert"
    if not os.path.exists(video_directory):
        os.makedirs(video_directory)

    exclude_reconfig_yaml = str(data_path / "20230622_sample_metadataProbeReconfig.yml")
    create_nwbs(
        path=data_path,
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


def _convert_sample(output_dir, **kwargs):
    exclude_reconfig_yaml = str(data_path / "20230622_sample_metadataProbeReconfig.yml")
    create_nwbs(
        path=data_path,
        device_metadata_paths=get_included_device_metadata_paths(),
        output_dir=str(output_dir),
        video_directory=str(output_dir),
        n_workers=1,
        query_expression=f"animal == 'sample' and full_path != '{exclude_reconfig_yaml}'",
        fs_gui_dir=data_path,
        **kwargs,
    )


def test_convert_ptp_offset_window(tmp_path, caplog):
    """create_nwbs passes ptp_offset_window down to the PTP camera check: the
    sample's offsets (about -50 ms) are outside a window that excludes them, so
    both cameras are timed from the .rec clock, listed as intervals, noted in
    the series descriptions and in the session's summary."""
    with caplog.at_level(logging.INFO, logger="convert"):
        _convert_sample(tmp_path, ptp_offset_window=(-0.03, 0.1))
    with NWBHDF5IO(tmp_path / "sample20230622.nwb", "r", load_namespaces=True) as io:
        nwbfile = io.read()
        intervals = nwbfile.intervals["camera_timing_fallback"].to_dataframe()
        position = nwbfile.processing["behavior"]["position"]
        videos = nwbfile.processing["video_files"]["video"]
        descriptions = [
            position["led_0_series_1"].description,
            videos["20230622_sample_02_a1.1.h264"].description,
        ]
    # one row per camera clock segment: before and after each camera's
    # timing pause, where its frame counter restarts
    assert list(intervals.method) == ["rec_time_at_arrival"] * 4
    assert sorted(intervals.camera_file) == [
        f"20230622_sample_0{epoch}_a1.1.videoTimeStamps.cameraHWSync"
        for epoch in (1, 1, 2, 2)
    ]
    for description in descriptions:
        assert (
            "Timestamps for all of this camera's frames come from the .rec clock"
            in (description)
        )
    summary = [
        record.message
        for record in caplog.records
        if record.message.startswith("Camera timing summary")
    ]
    assert len(summary) == 2
    assert all("for the whole file" in line for line in summary)
    # the table passes the NWB Inspector's DANDI checks; the only suggestion
    # is that its latency column is all NaN (no row here has a latency)
    messages = [
        message
        for message in nwbinspector.inspect_nwbfile(
            nwbfile_path=tmp_path / "sample20230622.nwb",
            config=nwbinspector.load_config("dandi"),
        )
        if "camera_timing_fallback" in f"{message.object_name} {message.location}"
    ]
    assert [message.check_function_name for message in messages] == [
        "check_col_not_nan"
    ]


def test_convert_non_ptp_without_camera_dio(tmp_path, caplog):
    """The sample's metadata lists no camera DIO channel. Converted without PTP,
    each camera's frames are timed by a line through their arrival times on
    the ephys time base, with no latency term, so they are late by the
    camera's frame latency against its HWTimestamp (on PTP time in the
    sample). Position and video share the times; each camera file is logged
    as one warning and listed in camera_timing_fallback, with no PTP summary."""
    with caplog.at_level(logging.INFO, logger="convert"):
        _convert_sample(tmp_path, disable_ptp=True)
    with NWBHDF5IO(tmp_path / "sample20230622.nwb", "r", load_namespaces=True) as io:
        nwbfile = io.read()
        intervals = nwbfile.intervals["camera_timing_fallback"].to_dataframe()
        for epoch in (1, 2):
            stem = f"20230622_sample_0{epoch}_a1.1"
            hw_s = (
                np.squeeze(
                    read_trodes_datafile(
                        data_path / f"{stem}.videoTimeStamps.cameraHWSync"
                    )["data"]["HWTimestamp"]
                )
                / 1e9
            )
            video = nwbfile.processing["video_files"]["video"][f"{stem}.h264"]
            times = np.asarray(video.timestamps)
            late = times - hw_s
            print(
                f"epoch {epoch}: video minus PTP camera time "
                f"{late.min() * 1e3:.1f} to {late.max() * 1e3:.1f} ms"
            )
            assert np.all(np.diff(times) > 0)
            assert np.all((late > 0.04) & (late < 0.1))
            # the frames after the timing pause (those with position) are one
            # line: its slope matches the PTP camera clock's rate
            frames = nwbfile.processing["position_frame_index"][f"series_{epoch}"]
            frame_ind = np.asarray(frames.data)
            np.testing.assert_array_equal(frames.timestamps[:], times[frame_ind])
            assert np.ptp(late[frame_ind]) < 0.001
            assert "no PTP and no camera DIO channel" in video.description
    # one row per camera clock segment: before and after each camera's timing
    # pause
    assert list(intervals.reason) == ["no_camera_dio"] * 4
    assert list(intervals.method) == ["rec_time_at_arrival"] * 4
    warnings = [
        record.message for record in caplog.records if record.levelname == "WARNING"
    ]
    for epoch in (1, 2):
        camera_file = f"20230622_sample_0{epoch}_a1.1.videoTimeStamps.cameraHWSync"
        assert [line for line in warnings if line.startswith(camera_file)] == [
            f"{camera_file}: no PTP, and no camera DIO channel ('camera ticks' in "
            "the metadata's behavioral_events) to align the camera with; all "
            "frames are timed by their arrival time at the recording computer "
            "(expected 40-100 ms late). See intervals/camera_timing_fallback."
        ]
    assert not any("Camera timing summary" in message for message in caplog.messages)


def test_convert_ptp_all_on_ptp_summary(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="convert"):
        _convert_sample(tmp_path)
    assert "Camera timing summary: All camera clocks on PTP time" in caplog.messages


def test_convert_on_ptp_mismatch_raise(tmp_path):
    """Strict mode lists every affected camera file in one error and writes no
    NWB file."""
    with pytest.raises(ValueError, match="in 2 camera file") as error:
        _convert_sample(
            tmp_path, ptp_offset_window=(-0.03, 0.1), on_ptp_mismatch="raise"
        )
    for epoch in (1, 2):
        assert f"20230622_sample_0{epoch}_a1.1.videoTimeStamps.cameraHWSync" in str(
            error.value
        )
    # no NWB file and no copied video
    assert not list(tmp_path.iterdir())


def test_convert_on_ptp_mismatch_invalid(tmp_path):
    with pytest.raises(ValueError, match="on_ptp_mismatch must be"):
        create_nwbs(path=data_path, output_dir=str(tmp_path), on_ptp_mismatch="warn")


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
