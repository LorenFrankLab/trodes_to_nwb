import logging
from pathlib import Path

import h5py
import numpy as np
import pytest

from trodes_to_nwb import camera_timing_check
from trodes_to_nwb.camera_timing_check import check_camera_timing
from trodes_to_nwb.convert import create_nwbs, get_included_device_metadata_paths
from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.convert_position import read_trodes_datafile
from trodes_to_nwb.tests.test_convert_position import (
    SAMPLE_HW_SYNC,
    _camera_data,
    _remove_pause,
    _shift_to_1970,
    _write_camera_hw_sync,
)
from trodes_to_nwb.tests.utils import data_path

LATE_LOCK_FRAMES = 50  # camera clock in 1970 for the first 50 frames
SAMPLE = "animal == 'sample'"


def _link_sample(folder, *skip):
    """Links in `folder` to the sample session's files, except those in `skip`."""
    for source in data_path.glob("20230622_sample_*"):
        if source.name not in skip:
            (folder / source.name).symlink_to(source)


def _perturbed_folder(folder, perturb):
    """The sample session in `folder` with epoch 1's .cameraHWSync changed in
    place by `perturb(hw_ns, pos)`; the other files are links to the sample's."""
    source = data_path / SAMPLE_HW_SYNC[1]
    _link_sample(folder, source.name)
    data = read_trodes_datafile(source)["data"].copy()
    perturb(data["HWTimestamp"][:, 0], data["PosTimestamp"][:, 0])
    _write_camera_hw_sync(source, folder / source.name, data)
    return folder


@pytest.fixture(scope="module")
def late_lock_folder(tmp_path_factory):
    """Epoch 1's camera clock in 1970 for its first 50 frames."""
    return _perturbed_folder(
        tmp_path_factory.mktemp("late_lock"),
        lambda hw_ns, pos: _shift_to_1970(hw_ns, slice(LATE_LOCK_FRAMES)),
    )


def test_check_camera_timing_clean(caplog):
    with caplog.at_level(logging.ERROR):
        result = check_camera_timing(data_path, query_expression=SAMPLE)
    # no position tracking file is read, so nothing is logged as an error
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert list(result.camera_file) == [SAMPLE_HW_SYNC[1], SAMPLE_HW_SYNC[2]]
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


@pytest.mark.parametrize("video_path", ["processing/video_files/video", "acquisition"])
def test_check_camera_timing_late_lock(late_lock_folder, tmp_path, video_path):
    """A camera clock in 1970 for the first 50 frames: partial fallback. An
    NWB file whose video has the camera clock times (what conversion wrote
    before the check) differs by decades for that camera only."""
    nwb_path = tmp_path / "old.nwb"
    with h5py.File(nwb_path, "w") as nwb_file:
        for epoch, hw_sync in SAMPLE_HW_SYNC.items():
            hw_ns, _ = _camera_data(late_lock_folder / hw_sync)
            video = f"20230622_sample_0{epoch}_a1.1.h264"
            series = nwb_file.create_group(f"{video_path}/{video}")
            series["timestamps"] = hw_ns / 1e9
            series.attrs["neurodata_type"] = "ImageSeries"
        # not a video
        nwb_file["acquisition/e-series/timestamps"] = np.arange(3.0)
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
    folder = _perturbed_folder(tmp_path, _remove_pause)
    result = check_camera_timing(folder, f"{SAMPLE} and epoch == 1")
    assert result.error.iloc[0].startswith(
        f"{SAMPLE_HW_SYNC[1]}: no acquisition timing pause"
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
    _link_sample(tmp_path, SAMPLE_HW_SYNC[1])
    read = []

    def spy(rec_filepaths):
        read.append([Path(filepath).name for filepath in rec_filepaths])
        return rec_clock(rec_filepaths)

    rec_clock = camera_timing_check._rec_clock
    monkeypatch.setattr(camera_timing_check, "_rec_clock", spy)
    result = check_camera_timing(tmp_path, SAMPLE)
    assert read == [["20230622_sample_02_a1.rec"]]
    assert list(result.camera_file) == [SAMPLE_HW_SYNC[2]]
    assert list(result.action) == ["none"]


def test_check_camera_timing_camera_epoch_without_rec(tmp_path):
    """A camera file whose epoch has no .rec file (the session's only .rec
    file is another epoch's): as in conversion, its camera clock is kept
    unchecked."""
    _link_sample(tmp_path, SAMPLE_HW_SYNC[1], "20230622_sample_02_a1.rec")
    result = check_camera_timing(tmp_path, SAMPLE)
    assert list(result.camera_file) == [SAMPLE_HW_SYNC[2]]
    assert list(result.action) == ["not_checked"]
    assert list(result.error) == [""]
    assert list(result.reason) == ["outside_rec"]
    assert result.n_frames.iloc[0] > 0


def test_check_camera_timing_rec_files_out_of_order(tmp_path):
    """.rec files that conversion rejects (here out of order): every camera
    file's row gets conversion's error, and its frames are not timed."""
    _link_sample(tmp_path, "20230622_sample_01_a1.rec", "20230622_sample_02_a1.rec")
    # epoch 1's .rec file is epoch 2's recording and vice versa
    (tmp_path / "20230622_sample_01_a1.rec").symlink_to(
        data_path / "20230622_sample_02_a1.rec"
    )
    (tmp_path / "20230622_sample_02_a1.rec").symlink_to(
        data_path / "20230622_sample_01_a1.rec"
    )
    result = check_camera_timing(tmp_path, SAMPLE)
    assert list(result.camera_file) == [SAMPLE_HW_SYNC[1], SAMPLE_HW_SYNC[2]]
    assert list(result.action) == ["error", "error"]
    assert all(error.startswith("Files are out of order") for error in result.error)
    assert result.n_frames.isna().all()
