import logging
import os
from datetime import datetime, timezone
import shutil
import signal
import subprocess
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from pynwb import NWBHDF5IO, NWBFile, TimeSeries
from pynwb.behavior import BehavioralEvents, Position

from trodes_to_nwb import (
    convert,
    convert_position,
    convert_rec_header,
    convert_yaml,
)
from trodes_to_nwb.convert_position import (
    add_position,
    convert_datafile_to_pandas,
    convert_h264_to_mp4,
    copy_video_to_directory,
    correct_timestamps_for_camera_to_mcu_lag,
    detect_repeat_timestamps,
    detect_trodes_time_repeats_or_frame_jumps,
    estimate_camera_time_from_mcu_time,
    estimate_camera_to_mcu_lag,
    find_acquisition_timing_pause,
    find_large_frame_jumps,
    get_framerate,
    parse_dtype,
    read_trodes_datafile,
    remove_acquisition_timing_pause_non_ptp,
    wrapped_digitize,
)
from trodes_to_nwb.data_scanner import get_file_info
from trodes_to_nwb.packet_times import LazyConcatenation
from trodes_to_nwb.tests.utils import data_path


def test_wrapped_digitize():
    x = np.array([4, 5, 6, 0, 1, 2])
    bins = np.array([4, 5, 6, 0, 1, 2])
    expected = np.array([0, 1, 2, 3, 4, 5])
    assert np.array_equal(wrapped_digitize(x, bins), expected)
    # test case no wrapping
    assert np.array_equal(wrapped_digitize(expected, expected), expected)


def test_parse_dtype_standard():
    fieldstr = "<field1 uint32><field2 int32><field3 4*float64>"
    dtype = parse_dtype(fieldstr)
    expected_dtype = np.dtype(
        [("field1", np.uint32, 1), ("field2", np.int32, 1), ("field3", np.float64, 4)]
    )
    assert dtype == expected_dtype


def test_parse_dtype_no_repeat():
    fieldstr = "<field1 uint32><field2 int32>"
    dtype = parse_dtype(fieldstr)
    expected_dtype = np.dtype([("field1", np.uint32, 1), ("field2", np.int32, 1)])
    assert dtype == expected_dtype


def test_parse_dtype_invalid_dtype():
    fieldstr = "<time nonexisttype>"
    with pytest.raises(AttributeError):
        parse_dtype(fieldstr)


def test_parse_dtype_inverted_order():
    fieldstr = "<field1 uint32><field2 float64*4>"
    dtype = parse_dtype(fieldstr)
    expected_dtype = np.dtype([("field1", np.uint32, 1), ("field2", np.float64, 4)])
    assert dtype == expected_dtype


def test_read_trodes_datafile_correct_settings(tmp_path):
    filename = tmp_path / "test_file.bin"
    content = "<Start settings>\nClock rate: 30000\nfields: <field1 uint32><field2 int32>\n<End settings>\n"
    data = [1, 2, 3, 4]
    with open(filename, "wb") as file:
        file.write(content.encode())
        file.write(np.array(data, dtype=np.uint32).tobytes())

    result = read_trodes_datafile(filename)
    assert result["clock rate"] == "30000"

    expected_data = convert_datafile_to_pandas(result)
    assert expected_data["field1"].dtype == np.uint32
    assert expected_data["field2"].dtype == np.int32
    assert np.array_equal(expected_data.field1, np.array([1, 3], dtype=np.uint32))
    assert np.array_equal(expected_data.field2, np.array([2, 4], dtype=np.uint32))


def test_read_trodes_datafile_incorrect_settings(tmp_path):
    filename = tmp_path / "incorrect_test_file.bin"
    content = "Incorrect content\n"
    with open(filename, "wb") as file:
        file.write(content.encode())

    with pytest.raises(Exception, match="Settings format not supported"):
        read_trodes_datafile(filename)


def test_read_trodes_datafile_missing_fields(tmp_path):
    filename = tmp_path / "missing_fields_test_file.bin"
    content = "<Start settings>\n<End settings>\n"
    data = [1.0, 2.0, 3.0]
    with open(filename, "wb") as file:
        file.write(content.encode())
        file.write(np.array(data, dtype=np.float64).tobytes())

    result = read_trodes_datafile(filename)
    expected_data = np.array(data, dtype=np.float64)
    assert np.array_equal(result["data"], expected_data)


def test_find_large_frame_jumps():
    convert.setup_logger("convert", "testing.log")
    frame_count = np.array([5, 10, 30, 40, 70])
    jumps = find_large_frame_jumps(frame_count, min_frame_jump=15)
    assert np.array_equal(jumps, [False, False, True, False, True])


def test_detect_repeat_timestamps():
    timestamps = np.array([1, 2, 2, 3, 3, 3, 4])
    repeats = detect_repeat_timestamps(timestamps)
    assert np.array_equal(repeats, [False, False, True, False, True, True, False])


def test_detect_trodes_time_repeats_or_frame_jumps():
    convert.setup_logger("convert", "testing.log")
    trodes_time = np.array([1, 2, 2, 3, 4, 5])
    frame_count = np.array([0, 10, 20, 30, 40, 1000])
    (
        _,
        non_repeat_timestamp_labels_id,
    ) = detect_trodes_time_repeats_or_frame_jumps(trodes_time, frame_count)
    assert non_repeat_timestamp_labels_id.size == 1
    assert np.array_equal(non_repeat_timestamp_labels_id, np.array([1], dtype=np.int32))


def test_estimate_camera_time_from_mcu_time():
    position_timestamps = pd.DataFrame([10, 20, 30], index=[1, 2, 3])
    mcu_timestamps = pd.DataFrame([15, 25], index=[1, 3])
    camera_systime, is_valid = estimate_camera_time_from_mcu_time(
        position_timestamps, mcu_timestamps
    )
    assert np.array_equal(camera_systime.squeeze(), [15, 25])
    assert np.array_equal(is_valid, [True, False, True])


def test_estimate_camera_to_mcu_lag():
    convert.setup_logger("convert", "testing.log")
    camera_systime = np.array([1000, 2000, 3000])
    dio_systime = np.array([900, 1800, 2700])
    lag = estimate_camera_to_mcu_lag(camera_systime, dio_systime)
    assert np.isclose(lag, 200.0)
    lag = estimate_camera_to_mcu_lag(camera_systime, dio_systime, n_breaks=1)
    assert np.isclose(lag, 100.0)


def test_remove_acquisition_timing_pause_non_ptp():
    dio_systime = np.array([100, 200, 300])
    frame_count = np.array([5, 10, 15])
    camera_systime = np.array([50, 150, 250])
    is_valid_camera_time = np.array([True, True, True])
    pause_mid_time = 150
    results = remove_acquisition_timing_pause_non_ptp(
        dio_systime, frame_count, camera_systime, is_valid_camera_time, pause_mid_time
    )
    assert np.array_equal(results[0], [200, 300])
    assert np.array_equal(results[1], [15])
    assert np.array_equal(results[2], [False, False, True])
    assert np.array_equal(results[3], [250])


def test_get_framerate():
    timestamps = np.array([0, 1000000000, 2000000000, 3000000000])
    framerate = get_framerate(timestamps)
    assert framerate == 1.0


def test_find_acquisition_timing_pause():
    timestamps = np.array(
        [0, 1000000000, 1500000000, 2500000000, 3500000000, 4500000000]
    )
    pause_mid_time = find_acquisition_timing_pause(
        timestamps, min_duration=0.4, max_duration=1.0, n_search=100
    )
    assert pause_mid_time == 1250000000

    pause_mid_time = find_acquisition_timing_pause(
        timestamps, min_duration=0.4, max_duration=1.1, n_search=100
    )
    assert pause_mid_time == 500000000


def test_correct_timestamps_for_camera_to_mcu_lag():
    NANOSECONDS_PER_SECOND = 1e9
    frame_count = np.arange(5)
    camera_systime = np.array([10, 20, 30, 40, 50]) * NANOSECONDS_PER_SECOND
    camera_to_mcu_lag = np.ones((5,)) * 10 * NANOSECONDS_PER_SECOND

    corrected_camera_systime = correct_timestamps_for_camera_to_mcu_lag(
        frame_count, camera_systime, camera_to_mcu_lag
    )

    expected_corrected_camera_systime = np.arange(0, 50, 10)

    # Assert that the corrected timestamps are as expected
    np.allclose(corrected_camera_systime, expected_corrected_camera_systime)


def test_add_position(prior_position=False):
    probe_metadata = [data_path / "tetrode_12.5.yml"]

    # make session_df
    path_df = get_file_info(data_path)
    session_df = path_df[(path_df.animal == "sample")]

    # get metadata
    metadata_path = data_path / "20230622_sample_metadata.yml"
    probe_metadata = [data_path / "tetrode_12.5.yml"]
    metadata, probe_metadata = convert_yaml.load_metadata(metadata_path, probe_metadata)
    rec_file = session_df[
        (session_df.epoch == 1) & (session_df.file_extension == ".rec")
    ].full_path.to_list()[0]
    rec_header = convert_rec_header.read_header(rec_file)

    # make nwb file
    nwbfile = convert_yaml.initialize_nwb(metadata, rec_header)

    # Optional test: add position data to nwbfile before running add_position
    if prior_position:
        nwbfile.create_processing_module(
            name="behavior", description="Contains all behavior-related data"
        )
        position = Position(name="position")
        nwbfile.processing["behavior"].add(position)

    # run add_position and prerequisite functions
    convert_yaml.add_cameras(nwbfile, metadata)

    add_position(nwbfile, metadata, session_df, rec_header)

    # Check that the objects were properly added
    assert "position" in nwbfile.processing["behavior"].data_interfaces
    assert "non_repeat_timestamp_labels" in nwbfile.processing
    assert "position_frame_index" in nwbfile.processing

    # save the created file
    filename = data_path / "test_add_position.nwb"
    with NWBHDF5IO(filename, "w") as io:
        io.write(nwbfile)

    # Read the created file and its original counterpart
    with NWBHDF5IO(filename, "r", load_namespaces=True) as io:
        io.read()

        rec_to_nwb_file = data_path / "minirec20230622_.nwb"
        with NWBHDF5IO(rec_to_nwb_file, "r", load_namespaces=True) as io2:
            old_nwbfile = io2.read()

            # check the data series was added
            for series in [
                "led_0_series_1",
                "led_0_series_2",
                "led_1_series_1",
                "led_1_series_2",
            ]:
                # check series in new nwbfile
                assert (
                    series in nwbfile.processing["behavior"]["position"].spatial_series
                )
                # find the corresponding data in the old file
                validated = False
                for old_series in old_nwbfile.processing["behavior"][
                    "position"
                ].spatial_series:
                    # check that led number matches
                    if series.split("_")[1] != old_series.split("_")[1]:
                        continue
                    # check if timestamps end the same
                    timestamps = nwbfile.processing["behavior"]["position"][
                        series
                    ].timestamps[:]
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
    # cleanup
    os.remove(filename)


def test_add_position_preexisting():
    test_add_position(prior_position=True)


def test_add_position_non_ptp():
    # make session_df
    path_df = get_file_info(data_path)
    session_df = path_df[(path_df.animal == "ginny")]
    # get metadata
    metadata_path = data_path / "nonptp_metadata.yml"
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    # load the prepped non-ptp nwbfile
    with NWBHDF5IO(data_path / "non_ptp_prep.nwb", "a", load_namespaces=True) as io:
        nwbfile = io.read()
        add_position(
            nwbfile,
            metadata,
            session_df,
            ptp_enabled=False,
            rec_dci_timestamps=nwbfile.processing["sample_count"][
                "sample_count"
            ].timestamps[:]
            / 1e9,
            sample_count=nwbfile.processing["sample_count"]
            .data_interfaces["sample_count"]
            .data[:],
        )
        # read in position data to compare to
        ref_pos = pd.read_pickle(data_path / "position_df.pkl")
        # check that the data is the same
        for series in [
            "led_0_series_1",
            "led_0_series_2",
            "led_1_series_1",
            "led_1_series_2",
        ]:
            # check series in new nwbfile
            assert series in nwbfile.processing["behavior"]["position"].spatial_series
            # get the data for this series
            t_new = nwbfile.processing["behavior"]["position"][series].timestamps[:]
            pos_new = nwbfile.processing["behavior"]["position"][series].data[:]
            assert t_new.size == pos_new.shape[0]
            assert pos_new.shape[1] == 2
            validated = False
            for name in ref_pos.name.to_list():
                t_ref = ref_pos[ref_pos.name == name].timestamps.values[0]

                if t_new.size == t_ref.size and np.allclose(
                    t_ref, t_new, atol=1, rtol=0
                ):
                    pos_ref = ref_pos[ref_pos.name == name].data.to_list()[0]
                    if np.allclose(
                        pos_ref[:100, :2], pos_new[:100], atol=1e-6, rtol=0
                    ) or np.allclose(
                        pos_ref[:100, 2:], pos_new[:100], atol=1e-6, rtol=0
                    ):
                        validated = True
                        break
            assert validated, f"Could not find matching series for {series}"


@pytest.fixture(scope="module")
def non_ptp_prep():
    """Camera DIOs, sample count and epochs of the non-PTP ginny session."""
    with NWBHDF5IO(data_path / "non_ptp_prep.nwb", "r", load_namespaces=True) as io:
        prep = io.read()
        dios = {
            name: (series.data[:], series.timestamps[:])
            for name, series in prep.processing["behavior"][
                "behavioral_events"
            ].time_series.items()
        }
        sample_count = prep.processing["sample_count"]["sample_count"]
        return {
            "dios": dios,
            "sample_count": sample_count.data[:],
            "rec_dci_timestamps": sample_count.timestamps[:] / 1e9,
            "epochs": prep.epochs.to_dataframe(),
        }


def add_position_non_ptp_renumbered(non_ptp_prep, epoch_map, table_epochs=None):
    """Run non-PTP add_position on the ginny session with its epochs renumbered
    by ``epoch_map`` (old -> new; epochs left out are dropped from the session).

    The epochs table holds the epochs ``table_epochs`` (new numbers; default:
    all of them), tagged as add_epochs tags them.
    """
    session_df = get_file_info(data_path)
    session_df = session_df[
        (session_df.animal == "ginny") & session_df.epoch.isin(epoch_map)
    ]
    session_df = session_df.assign(epoch=session_df.epoch.map(epoch_map))
    metadata, _ = convert_yaml.load_metadata(data_path / "nonptp_metadata.yml", [])
    for task in metadata["tasks"]:
        task["task_epochs"] = [
            epoch_map[epoch] for epoch in task["task_epochs"] if epoch in epoch_map
        ]
    if table_epochs is None:
        table_epochs = list(epoch_map.values())

    nwbfile = NWBFile("test", "test", datetime(2021, 10, 27, tzinfo=timezone.utc))
    nwbfile.create_processing_module("behavior", "behavior").add(
        BehavioralEvents(
            name="behavioral_events",
            time_series=[
                TimeSeries(name=name, data=data, timestamps=timestamps, unit="N/A")
                for name, (data, timestamps) in non_ptp_prep["dios"].items()
            ],
        )
    )
    for row in non_ptp_prep["epochs"].itertuples():
        old_epoch, tag = row.tags[0].split("_")
        new_epoch = epoch_map.get(int(old_epoch))
        if new_epoch in table_epochs:
            nwbfile.add_epoch(row.start_time, row.stop_time, f"{new_epoch:02d}_{tag}")

    add_position(
        nwbfile,
        metadata,
        session_df,
        ptp_enabled=False,
        rec_dci_timestamps=non_ptp_prep["rec_dci_timestamps"],
        sample_count=non_ptp_prep["sample_count"],
    )
    return nwbfile.processing["behavior"]["position"]


@pytest.fixture(scope="module")
def non_ptp_position(non_ptp_prep):
    """Position of the ginny session with its own epoch numbers, 1 and 2."""
    return add_position_non_ptp_renumbered(non_ptp_prep, {1: 1, 2: 2})


@pytest.mark.parametrize(
    "epoch_map",
    [{1: 2, 2: 3}, {1: 0, 2: 1}, {2: 2}],
    ids=["epochs_2_3", "epochs_0_1", "epoch_2_only"],
)
def test_add_position_non_ptp_matches_epoch_by_number(
    non_ptp_prep, non_ptp_position, epoch_map
):
    """Each epoch's position is cut from its own epoch's interval, whatever
    the epochs are numbered."""
    expected = non_ptp_position
    position = add_position_non_ptp_renumbered(non_ptp_prep, epoch_map)
    assert len(position.spatial_series) == 2 * len(epoch_map)
    for old_epoch, new_epoch in epoch_map.items():
        for led in range(2):
            series = position[f"led_{led}_series_{new_epoch}"]
            expected_series = expected[f"led_{led}_series_{old_epoch}"]
            np.testing.assert_array_equal(
                series.timestamps[:], expected_series.timestamps[:]
            )
            np.testing.assert_array_equal(series.data[:], expected_series.data[:])


def test_add_position_non_ptp_reads_one_epoch_at_a_time(non_ptp_prep, non_ptp_position):
    """Lazy session arrays give the same position, read an epoch at most at once."""
    n_read = []

    def lazy(array):
        def read(rows):
            values = array[rows]
            n_read.append(len(values))
            return values

        # every row may be followed by a different step
        return LazyConcatenation(
            [read], [np.arange(len(array))], [len(array)], array.dtype
        )

    times = non_ptp_prep["rec_dci_timestamps"]
    lazy_times = lazy(times)
    # its check of the steps reads all the rows given as starts, here every one
    lazy_times.distinct_steps = lambda: np.diff(times)
    prep = {
        **non_ptp_prep,
        "rec_dci_timestamps": lazy_times,
        "sample_count": lazy(non_ptp_prep["sample_count"]),
    }

    position = add_position_non_ptp_renumbered(prep, {1: 1, 2: 2})

    for name, expected in non_ptp_position.spatial_series.items():
        np.testing.assert_array_equal(position[name].timestamps, expected.timestamps)
        np.testing.assert_array_equal(position[name].data, expected.data)
    epochs = non_ptp_prep["epochs"]
    in_epoch = [
        np.count_nonzero((times >= start) & (times <= stop))
        for start, stop in zip(epochs.start_time, epochs.stop_time)
    ]
    assert max(n_read) <= max(in_epoch) < len(times)


def test_add_position_non_ptp_raises_if_times_go_backwards(non_ptp_prep):
    times = non_ptp_prep["rec_dci_timestamps"].copy()
    times[1000:] -= 1
    prep = {**non_ptp_prep, "rec_dci_timestamps": times}
    with pytest.raises(ValueError, match="go backwards"):
        add_position_non_ptp_renumbered(prep, {1: 1, 2: 2})


def test_add_position_non_ptp_epoch_missing_from_epochs_table_raises(non_ptp_prep):
    """Position files for an epoch that add_epochs skipped (no .rec file)."""
    with pytest.raises(ValueError, match=r"Epoch 1 .*20211027_ginny_01_s1"):
        add_position_non_ptp_renumbered(non_ptp_prep, {1: 1, 2: 2}, table_epochs=[2])


H264_PATH = data_path / "20230622_sample_01_a1.1.h264"


def test_copy_video_to_directory_replaces_stale_and_reuses_complete(tmp_path, caplog):
    target = tmp_path / H264_PATH.name
    target.touch()  # 0-byte file left by an interrupted run

    with caplog.at_level(logging.INFO, logger="convert"):
        assert copy_video_to_directory(str(H264_PATH), str(tmp_path)) == str(target)
    assert "Replacing it" in caplog.text
    assert target.read_bytes() == H264_PATH.read_bytes()
    assert [path.name for path in tmp_path.iterdir()] == [target.name]

    caplog.clear()
    inode = target.stat().st_ino
    with caplog.at_level(logging.INFO, logger="convert"):
        assert copy_video_to_directory(str(H264_PATH), str(tmp_path)) == str(target)
    assert target.stat().st_ino == inode  # reused, not rewritten
    assert f"Video file {target} already exists" in caplog.text
    assert "Reusing it" in caplog.text


def test_copy_video_to_directory_keeps_a_larger_existing_video(tmp_path):
    """An interrupted copy is smaller than its source. A larger file is another
    video, or the source was cut short and this is the only good copy."""
    source = tmp_path / "source" / "a.h264"
    source.parent.mkdir()
    source.write_bytes(H264_PATH.read_bytes()[:1000])
    target = tmp_path / "a.h264"
    target.write_bytes(H264_PATH.read_bytes())

    with pytest.raises(FileExistsError, match=r"a\.h264.* is larger .*1000 bytes"):
        copy_video_to_directory(str(source), str(tmp_path))

    assert target.read_bytes() == H264_PATH.read_bytes()


def test_partial_files_of_a_stopped_copy_are_reported(tmp_path, caplog):
    """A killed process leaves its hidden partial file, which can be large. It
    is not removed, as another conversion may be writing it."""
    left = tmp_path / f".{H264_PATH.name}.0123abcd.partial"
    left.write_bytes(b"12345")
    (tmp_path / ".another.h264.0123abcd.partial").touch()

    with caplog.at_level(logging.WARNING, logger="convert"):
        copy_video_to_directory(str(H264_PATH), str(tmp_path))

    assert len(caplog.messages) == 1
    assert f"{left} (5 bytes)" in caplog.messages[0]
    assert left.exists()


def test_interrupted_copy_stops_the_copy_command(tmp_path):
    """As by Ctrl-C while the video is copied, which can take many minutes."""

    class Interrupt:
        def is_set(self):
            raise KeyboardInterrupt

    source = tmp_path / "a.h264"
    os.mkfifo(source)  # nothing writes to it, so that its copy never ends
    videos = tmp_path / "videos"
    videos.mkdir()
    processes = []
    popen = subprocess.Popen

    def recording_popen(*args, **kwargs):
        processes.append(popen(*args, **kwargs))
        return processes[-1]

    with patch("subprocess.Popen", recording_popen), pytest.raises(KeyboardInterrupt):
        copy_video_to_directory(str(source), str(videos), stop=Interrupt())

    assert processes[0].returncode == -signal.SIGKILL
    assert list(videos.iterdir()) == []


def _mp4_header_frame_count(video_path) -> int:
    """Frame count stored in an mp4 header (ffprobe nb_frames)."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return int(out)


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not on PATH",
)
def test_convert_h264_to_mp4_replaces_stale_and_reuses_complete(tmp_path, caplog):
    target = tmp_path / "20230622_sample_01_a1.1.mp4"
    target.touch()  # 0-byte file left by an interrupted run

    with caplog.at_level(logging.INFO, logger="convert"):
        assert convert_h264_to_mp4(str(H264_PATH), str(tmp_path)) == str(target)
    assert "Replacing it" in caplog.text
    # 270 frames in the source h264 (ffprobe -count_packets)
    assert _mp4_header_frame_count(target) == 270
    assert [path.name for path in tmp_path.iterdir()] == [target.name]

    caplog.clear()
    inode = target.stat().st_ino
    with caplog.at_level(logging.INFO, logger="convert"):
        assert convert_h264_to_mp4(str(H264_PATH), str(tmp_path)) == str(target)
    assert target.stat().st_ino == inode  # reused, not rewritten
    assert f"Video file {target} already exists" in caplog.text
    assert "Reusing it" in caplog.text


def _fake_frame_counts(monkeypatch, counts):
    monkeypatch.setattr(
        convert_position, "_count_video_frames", lambda path: counts[path.parent.name]
    )


@pytest.mark.parametrize("n_source", [5, None])
def test_convert_h264_to_mp4_keeps_an_existing_video_with_more_frames(
    tmp_path, monkeypatch, n_source
):
    """The source has fewer frames, or they cannot be counted."""
    (tmp_path / "source").mkdir()
    (tmp_path / "videos").mkdir()
    (tmp_path / "source" / "a.h264").touch()
    target = tmp_path / "videos" / "a.mp4"
    target.write_bytes(b"a longer video")
    _fake_frame_counts(monkeypatch, {"source": n_source, "videos": 10})

    with pytest.raises(FileExistsError, match=r"a\.mp4 already exists with 10 frames"):
        convert_h264_to_mp4(str(tmp_path / "source" / "a.h264"), target.parent)

    assert target.read_bytes() == b"a longer video"


def test_convert_h264_to_mp4_keeps_an_mp4_that_is_its_own_source(tmp_path, monkeypatch):
    """The video directory is the data folder, and ffprobe cannot read the file."""
    source = tmp_path / "a.mp4"
    source.write_bytes(b"video")
    _fake_frame_counts(monkeypatch, {tmp_path.name: None})

    assert convert_h264_to_mp4(str(source), str(tmp_path)) == str(source)

    assert source.read_bytes() == b"video"
