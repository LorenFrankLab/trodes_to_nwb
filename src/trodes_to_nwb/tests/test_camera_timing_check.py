import datetime
import logging
from pathlib import Path

import numpy as np
from pynwb import NWBHDF5IO, NWBFile
from pynwb.behavior import BehavioralEvents
from pynwb.image import ImageSeries
import pytest

from trodes_to_nwb import camera_timing_check, check_camera_timing
from trodes_to_nwb.convert import create_nwbs, get_included_device_metadata_paths
from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.convert_position import read_trodes_datafile
from trodes_to_nwb.tests.utils import data_path

HW_SYNC = "20230622_sample_0{}_a1.1.videoTimeStamps.cameraHWSync"
HOUR_NS = 3600 * 10**9
LATE_LOCK_FRAMES = 50  # camera clock in 1970 for the first 50 frames
SAMPLE = "animal == 'sample'"


def _hw_seconds(path):
    return read_trodes_datafile(path)["data"]["HWTimestamp"][:, 0] / 1e9


def _perturbed_folder(folder, perturb):
    """The sample session in `folder` with epoch 1's .cameraHWSync changed in
    place by `perturb(hw_ns, pos)`; the other files are links to the sample's."""
    for source in data_path.glob("20230622_sample_*"):
        if source.name != HW_SYNC.format(1):
            (folder / source.name).symlink_to(source)
    source = data_path / HW_SYNC.format(1)
    raw = source.read_bytes()
    end_of_header = raw.index(b"<End settings>\n") + len(b"<End settings>\n")
    data = read_trodes_datafile(source)["data"].copy()
    perturb(data["HWTimestamp"][:, 0], data["PosTimestamp"][:, 0])
    (folder / source.name).write_bytes(raw[:end_of_header] + data.tobytes())
    return folder


def _late_lock(hw_ns, pos):
    hw_ns[:LATE_LOCK_FRAMES] = hw_ns[:LATE_LOCK_FRAMES] - hw_ns[0] + HOUR_NS


@pytest.fixture(scope="module")
def late_lock_folder(tmp_path_factory):
    """Epoch 1's camera clock in 1970 for its first 50 frames."""
    return _perturbed_folder(tmp_path_factory.mktemp("late_lock"), _late_lock)


def _write_nwb(path, video_timestamps):
    """NWB file with only the given video series, as conversion names them."""
    nwbfile = NWBFile(
        session_description="test",
        identifier="test",
        session_start_time=datetime.datetime.now(datetime.timezone.utc),
    )
    module = nwbfile.create_processing_module(name="video_files", description="")
    video = BehavioralEvents(name="video")
    for name, timestamps in video_timestamps.items():
        video.add_timeseries(
            ImageSeries(
                name=name,
                timestamps=timestamps,
                external_file=[name],
                format="external",
                starting_frame=[0],
            )
        )
    module.add(video)
    with NWBHDF5IO(path, "w") as io:
        io.write(nwbfile)


def test_check_camera_timing_clean(caplog):
    with caplog.at_level(logging.ERROR):
        result = check_camera_timing(data_path, query_expression=SAMPLE)
    # no position tracking file is read, so nothing is logged as an error
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert list(result.camera_file) == [HW_SYNC.format(1), HW_SYNC.format(2)]
    assert list(result.epoch) == [1, 2]
    assert list(result.n_frames) == [270, 277]
    assert list(result.action) == ["none", "none"]
    assert list(result.n_bad) == [0, 0]
    assert list(result.bad_seconds) == [0, 0]
    assert list(result.reason) == ["", ""]
    assert list(result.error) == ["", ""]
    # frame-arrival lag of about -50 ms
    assert ((result.latency > -0.07) & (result.latency < -0.04)).all()
    assert (result.max_abs_offset < 0.07).all()
    # two cameras: each is half their latency difference from the median
    half_difference = (result.latency.iloc[0] - result.latency.iloc[1]) / 2
    np.testing.assert_allclose(
        result.latency_vs_session_median, [half_difference, -half_difference]
    )
    assert "nwb_max_abs_difference" not in result


def test_check_camera_timing_late_lock(late_lock_folder, tmp_path):
    """A camera clock in 1970 for the first 50 frames: partial fallback. An
    NWB file whose video has the camera clock times (what conversion wrote
    before the check) differs by decades for that camera only."""
    hw_1 = _hw_seconds(late_lock_folder / HW_SYNC.format(1))
    hw_2 = _hw_seconds(data_path / HW_SYNC.format(2))
    nwb_path = tmp_path / "old.nwb"
    _write_nwb(
        nwb_path,
        {
            "20230622_sample_01_a1.1.h264": hw_1,
            "20230622_sample_02_a1.1.h264": hw_2,
        },
    )
    result = check_camera_timing(late_lock_folder, SAMPLE, nwb_path=nwb_path)
    late, good = result.iloc[0], result.iloc[1]
    assert (late.action, late.reason) == ("partial_fallback", "clock_1970")
    assert (late.n_bad, late.n_stretches) == (LATE_LOCK_FRAMES, 1)
    assert late.bad_seconds > 0
    assert late.max_abs_offset > 1e9
    # times now on the .rec clock, decades after the 1970 camera clock, for
    # position frames (after the pause) too
    assert late.nwb_max_abs_difference > 1e9
    assert late.nwb_max_abs_difference_video > 1e9
    assert good.action == "none"
    assert good.nwb_max_abs_difference == good.nwb_max_abs_difference_video == 0


def test_check_camera_timing_matches_own_conversion(late_lock_folder, tmp_path):
    """Against an NWB file written by this conversion, nothing differs."""
    create_nwbs(
        path=late_lock_folder,
        device_metadata_paths=get_included_device_metadata_paths(),
        output_dir=str(tmp_path),
        video_directory=str(tmp_path),
        query_expression=(
            f"{SAMPLE} and full_path != "
            f"'{late_lock_folder / '20230622_sample_metadataProbeReconfig.yml'}'"
        ),
        fs_gui_dir=data_path,
    )
    result = check_camera_timing(
        late_lock_folder, SAMPLE, nwb_path=tmp_path / "sample20230622.nwb"
    )
    assert list(result.action) == ["partial_fallback", "none"]
    assert list(result.nwb_max_abs_difference) == [0, 0]
    assert list(result.nwb_max_abs_difference_video) == [0, 0]


def test_check_camera_timing_no_pause(tmp_path):
    """No timing pause: the row reports conversion's error and the timing."""

    def remove_pause(hw_ns, pos):
        diff = np.diff(pos.astype(np.int64))
        first = np.flatnonzero(diff > 0.4 * 30_000)[0] + 1
        shift = pos[first] - pos[first - 1] - (pos[first - 1] - pos[first - 2])
        pos[first:] -= shift
        # the camera clock too, so the frames stay on PTP time
        hw_ns[first:] -= np.uint64(int(shift) * 1_000_000_000 // 30_000)

    folder = _perturbed_folder(tmp_path, remove_pause)
    result = check_camera_timing(folder, f"{SAMPLE} and epoch == 1")
    assert result.error.iloc[0].startswith(
        f"{HW_SYNC.format(1)}: no acquisition timing pause"
    )
    assert result.action.iloc[0] in ("none", "partial_fallback")
    assert result.n_frames.iloc[0] == 270


def test_check_camera_timing_window():
    """A window that excludes the sample's offsets: no frame is on PTP time,
    so there is no latency to add and the file is untimed."""
    result = check_camera_timing(
        data_path,
        query_expression=f"{SAMPLE} and epoch == 1",
        ptp_offset_window=(-0.03, 0.1),
    )
    assert list(result.action) == ["untimed"]
    assert list(result.error) == [""]
    assert list(result.reason) == ["clock_offset"]


def test_check_camera_timing_nwb_path_needs_one_session(tmp_path):
    with pytest.raises(ValueError, match="sessions were found"):
        check_camera_timing(data_path, nwb_path=tmp_path / "x.nwb")


@pytest.mark.parametrize(
    ("rec_files", "behavior_only"),
    [
        (["20230622_sample_01_a1.rec", "20230622_sample_02_a1.rec"], False),
        (["behavior_only.rec"], True),
    ],
)
def test_rec_clock_matches_conversion(rec_files, behavior_only):
    """The checker reads the same packets, Trodes timestamps and SysClock as
    conversion's RecFileDataChunkIterator, for .rec files with and without
    ephys, without being told which."""
    rec_filepaths = [str(data_path / name) for name in rec_files]
    rec_dci = RecFileDataChunkIterator(
        rec_filepaths,
        interpolate_dropped_packets=False,
        stream_id="ECU_analog" if behavior_only else "trodes",
        behavior_only=behavior_only,
    )
    sample_count = np.concatenate(
        [neo_io.get_analogsignal_timestamps(0, None) for neo_io in rec_dci.neo_io]
    )
    sys_clock_s = (
        np.concatenate([neo_io.get_sys_clock(0, None) for neo_io in rec_dci.neo_io])
        / 1e9
    )
    rec_clock = camera_timing_check._rec_clock(rec_filepaths)
    assert rec_clock.has_sys_clock
    assert np.array_equal(rec_clock.sample_count, sample_count)
    packet_ind = np.linspace(0, len(sample_count) - 1, 1001).astype(int)
    assert np.array_equal(rec_clock.host_time(packet_ind), sys_clock_s[packet_ind])


def test_check_camera_timing_reads_only_camera_epochs(tmp_path, monkeypatch):
    """Only the .rec files of epochs with a camera file are read."""
    for source in data_path.glob("20230622_sample_*"):
        if source.name != HW_SYNC.format(1):
            (tmp_path / source.name).symlink_to(source)
    read = []

    def spy(rec_filepaths):
        read.append([Path(filepath).name for filepath in rec_filepaths])
        return rec_clock(rec_filepaths)

    rec_clock = camera_timing_check._rec_clock
    monkeypatch.setattr(camera_timing_check, "_rec_clock", spy)
    result = check_camera_timing(tmp_path, SAMPLE)
    assert read == [["20230622_sample_02_a1.rec"]]
    assert list(result.camera_file) == [HW_SYNC.format(2)]
    assert list(result.action) == ["none"]


def test_check_camera_timing_camera_epoch_without_rec(tmp_path):
    """A camera file whose epoch has no .rec file (the session's only .rec
    file is another epoch's): as in conversion, its camera clock is kept
    unchecked."""
    for source in data_path.glob("20230622_sample_*"):
        if source.name not in (HW_SYNC.format(1), "20230622_sample_02_a1.rec"):
            (tmp_path / source.name).symlink_to(source)
    result = check_camera_timing(tmp_path, SAMPLE)
    assert list(result.camera_file) == [HW_SYNC.format(2)]
    assert list(result.action) == ["not_checked"]
    assert list(result.error) == [""]
    assert list(result.reason) == ["outside_rec"]
    assert result.n_frames.iloc[0] > 0


def test_check_camera_timing_rec_files_out_of_order(tmp_path):
    """.rec files that conversion rejects (here out of order): every camera
    file's row gets conversion's error, and its frames are not timed."""
    for source in data_path.glob("20230622_sample_*"):
        if source.suffix != ".rec":
            (tmp_path / source.name).symlink_to(source)
    # epoch 1's .rec file is epoch 2's recording and vice versa
    (tmp_path / "20230622_sample_01_a1.rec").symlink_to(
        data_path / "20230622_sample_02_a1.rec"
    )
    (tmp_path / "20230622_sample_02_a1.rec").symlink_to(
        data_path / "20230622_sample_01_a1.rec"
    )
    result = check_camera_timing(tmp_path, SAMPLE)
    assert list(result.camera_file) == [HW_SYNC.format(1), HW_SYNC.format(2)]
    assert list(result.action) == ["error", "error"]
    assert all(error.startswith("Files are out of order") for error in result.error)
    assert result.n_frames.isna().all()
