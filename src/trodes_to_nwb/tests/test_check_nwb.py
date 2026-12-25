import h5py
import numpy as np
import pytest

from trodes_to_nwb import check_nwb as cn
from trodes_to_nwb.tests.utils import data_path

N_PACKETS = 30_000
UPDATE_PERIOD = 300  # packets between multiplexed sensor updates (~100 Hz at 30 kHz)
SENSOR_NAMES = [f"Headstage_{s}{a}" for s in ("Accel", "Gyro") for a in "XYZ"]
ANALOG_NAMES = ["ECU_Ain1", *SENSOR_NAMES]
T0 = 1_700_000_000.0


def _multiplexed_stream():
    """Raw packets of a headstage that sends accel and gyro on the same bytes.

    Returns the raw int16 value bytes (n_packets, 3), and the update flags of accel (ID
    bit 3) and gyro (ID bit 2).
    """
    rng = np.random.default_rng(0)
    accel_upd = np.zeros(N_PACKETS, bool)
    gyro_upd = np.zeros(N_PACKETS, bool)
    accel_upd[::UPDATE_PERIOD] = True
    gyro_upd[UPDATE_PERIOD // 2 :: UPDATE_PERIOD] = True
    accel = rng.integers(-16_000, 16_000, (N_PACKETS, 3)).astype(np.int16)
    gyro = rng.integers(-2_000, 2_000, (N_PACKETS, 3)).astype(np.int16)
    raw = np.zeros((N_PACKETS, 3), np.int16)
    raw[accel_upd] = accel[accel_upd]
    raw[gyro_upd] = gyro[gyro_upd]
    return raw, accel_upd, gyro_upd


def _hold(raw, update):
    """Correct demux: take the value at update packets and hold it until the next."""
    idx = np.maximum.accumulate(np.where(update, np.arange(raw.shape[0]), 0))
    return raw[idx]


def _analog(sensors):
    """Analog table (n_packets, 7): one ECU input then the six sensor columns."""
    ain = np.arange(N_PACKETS, dtype=np.int16)[:, None] % 1000
    return np.concatenate([ain, sensors], axis=1)


def _correct_analog():
    raw, accel_upd, gyro_upd = _multiplexed_stream()
    return _analog(np.concatenate([_hold(raw, accel_upd), _hold(raw, gyro_upd)], 1))


def _demux_bug_analog():
    """#157 decode: the flag came from sync byte 0x55 (even bits set, odd bits clear).

    Accel (bit 3) never updates and keeps the first packet; gyro (bit 2) takes the raw
    bytes of every packet.
    """
    raw, _, _ = _multiplexed_stream()
    accel = np.repeat(raw[:1], N_PACKETS, axis=0)
    return _analog(np.concatenate([accel, raw], 1))


def _write_nwb(
    path,
    *,
    analog=None,
    names=ANALOG_NAMES,
    dio=None,
    video=None,
    acquisition_video=None,
    position=None,
    ts=None,
    has_ephys=True,
):
    """Write an HDF5 file with the trodes_to_nwb paths the checks read."""
    if ts is None:
        ts = T0 + np.arange(N_PACKETS) / 30_000
    with h5py.File(path, "w") as f:
        f[cn.SAMPLE_COUNT_TIMESTAMPS_PATH] = ts
        if has_ephys:
            f[cn.ESERIES_TIMESTAMPS_PATH] = ts
        if analog is not None:
            group = f.create_group(cn.ANALOG_PATH)
            group["data"] = analog
            group.attrs["description"] = "   ".join(names)
        for name, (channel, t, d) in (dio or {}).items():
            group = f.create_group(f"{cn.DIO_PATH}/{name}")
            group["timestamps"], group["data"] = t, np.asarray(d, np.uint8)
            group.attrs["description"] = f"{channel}, input=0 (digital output)"
        for name, t in (video or {}).items():
            f[f"{cn.VIDEO_PATH}/{name}/timestamps"] = t
        for name, t in (acquisition_video or {}).items():
            group = f.create_group(f"acquisition/{name}")
            group["timestamps"] = t
            group.attrs["neurodata_type"] = "ImageSeries"
        for name, t in (position or {}).items():
            f[f"{cn.POSITION_PATH}/{name}/timestamps"] = t
    return path


EVENTS_T = T0 + np.array([0.0, 1.0, 2.0, 3.0])
EVENTS_D = [0, 1, 0, 1]


@pytest.fixture
def clean_nwb(tmp_path):
    return _write_nwb(
        tmp_path / "clean.nwb",
        analog=_correct_analog(),
        dio={
            "pump": ("ECU_Dout17", EVENTS_T, EVENTS_D),
            "light": ("ECU_Dout25", EVENTS_T + 0.5, EVENTS_D),
        },
        video={"cam.h264": T0 + np.arange(10) / 30},
    )


def test_clean_file_has_no_defects(clean_nwb):
    assert cn.check_nwb(clean_nwb) == []


def test_demux_bug_is_reported(tmp_path):
    path = _write_nwb(tmp_path / "bug.nwb", analog=_demux_bug_analog())
    (defect,) = cn.check_nwb(path)
    assert defect.issue == "#157"
    assert defect.location == cn.ANALOG_PATH
    assert "update_analog_data" in defect.message


def test_demux_check_skips_unmatched_column_names(tmp_path):
    # rec_to_nwb files list a "timestamps" name that has no column
    path = _write_nwb(
        tmp_path / "old.nwb",
        analog=_demux_bug_analog(),
        names=["timestamps", *ANALOG_NAMES],
    )
    assert cn.check_nwb(path) == []


@pytest.mark.parametrize(
    ("wrong", "source"),
    [("ECU_Dout25", "ECU_Dout17"), ("Dout25", "Dout17"), ("ECU_Dout32", "ECU_Dout31")],
)
def test_dio_copied_from_shared_bit_is_reported(tmp_path, wrong, source):
    path = _write_nwb(
        tmp_path / "dio.nwb",
        dio={
            "light": (wrong, EVENTS_T, EVENTS_D),
            "pump": (source, EVENTS_T, EVENTS_D),
        },
    )
    (defect,) = cn.check_nwb(path)
    assert defect.issue == "#282"
    assert defect.location == f"{cn.DIO_PATH}/light"


def test_identical_dio_not_reported_without_changes_or_known_pair(tmp_path):
    path = _write_nwb(
        tmp_path / "dio.nwb",
        dio={
            # Dout25 equal to Dout17 but never changing: the NWB can't tell
            "light": ("ECU_Dout25", EVENTS_T[:1], [0]),
            "pump": ("ECU_Dout17", EVENTS_T[:1], [0]),
            # two outputs switched together by the same StateScript line
            "a": ("ECU_Dout1", EVENTS_T, EVENTS_D),
            "b": ("ECU_Dout2", EVENTS_T, EVENTS_D),
        },
    )
    assert cn.check_nwb(path) == []


@pytest.mark.parametrize("has_ephys", [True, False], ids=["ephys", "behavior_only"])
@pytest.mark.parametrize(
    ("argument", "location", "issue"),
    [
        ("video", cn.VIDEO_PATH, "#221"),
        ("acquisition_video", "acquisition", "#221"),
        ("position", cn.POSITION_PATH, "#263"),
    ],
    ids=["video", "acquisition_video", "position"],
)
def test_series_on_camera_clock_is_reported(
    tmp_path, argument, location, issue, has_ephys
):
    camera_clock = 12.5 + np.arange(5.0)
    partly = T0 + np.arange(5.0)
    partly[2:] = camera_clock[2:]  # the camera restarted without PTP
    series = {"good": T0 + np.arange(5.0), "all_1970": camera_clock, "partly": partly}
    path = _write_nwb(
        tmp_path / "camera.nwb", has_ephys=has_ephys, **{argument: series}
    )
    (defect,) = cn.check_nwb(path)
    assert (defect.issue, defect.location) == (issue, location)
    assert "2 of 3 series" in defect.message
    assert "all_1970, partly" in defect.message
    assert "good" not in defect.message


def test_backward_timestamps_are_reported_across_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(cn, "TIMESTAMP_CHUNK", 10)
    ts = T0 + np.arange(40) / 30_000
    ts[10] -= 1.0  # step into sample 10 crosses the first chunk boundary
    # two steps whose combined fall (1.6 s) spans chunks, like a file running backward
    ts[15:] -= 0.8
    ts[25:] -= 0.8
    path = _write_nwb(tmp_path / "ts.nwb", ts=ts)
    assert cn.check_nwb(path) == []  # the full scan is opt-in
    (defect,) = cn.check_nwb(path, check_timestamps=True)
    assert defect.issue == "#172"
    assert "3 backward step(s)" in defect.message  # into samples 10, 15 and 25
    assert "first into sample 10" in defect.message
    # the largest fall below an earlier time, computed over the whole array at once
    max_drop = np.max(np.maximum.accumulate(ts) - ts)
    assert f"up to {max_drop:.6f} s" in defect.message


def test_backward_timestamps_drop_is_from_the_latest_time(tmp_path, monkeypatch):
    """A 10 s fall, a chunk that only rises, then a 5 s fall: the drop is from the
    time before the first fall."""
    monkeypatch.setattr(cn, "TIMESTAMP_CHUNK", 10)
    ts = T0 + np.arange(40) / 1000
    ts[5:] -= 10.0
    ts[25:] -= 5.0
    path = _write_nwb(tmp_path / "ts.nwb", ts=ts)
    (defect,) = cn.check_nwb(path, check_timestamps=True)
    max_drop = float(np.max(np.maximum.accumulate(ts) - ts))
    assert defect.message.startswith("2 backward step(s)")
    assert f"fall up to {max_drop:.6f} s below" in defect.message


def test_command_line_exit_code(clean_nwb, tmp_path, capsys):
    bug = _write_nwb(tmp_path / "bug.nwb", analog=_demux_bug_analog())
    assert cn.main([str(clean_nwb)]) == 0
    assert cn.main([str(clean_nwb), str(bug)]) == 1
    out = capsys.readouterr().out
    assert "no known defects found" in out
    assert f"{bug}: #157" in out


def test_command_line_goes_on_after_a_file_it_cannot_read(clean_nwb, tmp_path, capsys):
    """A scan of a folder reports a damaged or missing file and checks the rest."""
    damaged, missing = tmp_path / "damaged.nwb", tmp_path / "missing.nwb"
    damaged.write_bytes(b"not an HDF5 file")

    assert cn.main([str(damaged), str(missing), str(clean_nwb)]) == 1

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(f"{damaged}: could not be checked: ")
    assert lines[1].startswith(f"{missing}: could not be checked: ")
    assert lines[2] == f"{clean_nwb}: no known defects found"


def test_command_line_goes_on_after_a_malformed_file(clean_nwb, tmp_path, capsys):
    """A readable HDF5 file without the expected layout does not stop the scan."""
    malformed = tmp_path / "malformed.nwb"
    with h5py.File(malformed, "w") as nwb:
        nwb.create_group(cn.ANALOG_PATH)  # no "data"

    assert cn.main([str(malformed), str(clean_nwb)]) == 1

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(f"{malformed}: could not be checked: KeyError")
    assert lines[1] == f"{clean_nwb}: no known defects found"


def test_command_line_timestamp_scan_is_opt_in(tmp_path):
    ts = T0 + np.arange(N_PACKETS) / 30_000
    ts[100] -= 1.0
    path = str(_write_nwb(tmp_path / "ts.nwb", ts=ts))
    assert cn.main([path]) == 0
    assert cn.main(["--timestamps", path]) == 1


def test_sample_nwb_has_no_defects():
    assert cn.check_nwb(data_path / "minirec20230622.nwb") == []
