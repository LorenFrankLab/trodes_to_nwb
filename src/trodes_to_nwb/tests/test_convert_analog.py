from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
import logging
from pathlib import Path
import re
import shutil
from xml.etree import ElementTree as ET

import h5py
import numpy as np
import pynwb
from pynwb import NWBFile
import pytest

from trodes_to_nwb import convert_analog, convert_ephys, convert_rec_header
from trodes_to_nwb.convert_analog import (
    SENSOR_TYPE_CONFIG,
    SensorConfig,
    _categorize_sensor_channels,
    add_analog_data,
    update_analog_data,
)
from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator, chunked_data_io
from trodes_to_nwb.parallel_compression import fill_deferred_writes
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO
from trodes_to_nwb.tests.utils import (
    NOT_THE_DEFAULT_THREADS,
    StopAfterIterator,
    data_path,
    hdf5_filters,
    open_rec,
    stop_after_iterator,
)

REC_FILES = [
    data_path / "20230622_sample_01_a1.rec",
    data_path / "20230622_sample_02_a1.rec",
]
AXES = {
    "accelerometer": ["Headstage_AccelX", "Headstage_AccelY", "Headstage_AccelZ"],
    "gyroscope": ["Headstage_GyroX", "Headstage_GyroY", "Headstage_GyroZ"],
}
ECU_INPUTS = [f"ECU_Ain{i}" for i in range(1, 9)]
ECU_OUTPUTS = [f"ECU_Aout{i}" for i in range(1, 5)]


def make_nwbfile() -> NWBFile:
    return NWBFile(
        session_description="test",
        identifier="test",
        session_start_time=datetime(2023, 6, 22, tzinfo=timezone.utc),
    )


def write_nwbfile(nwbfile: NWBFile, path: Path, deferred_writes=()) -> Path:
    with pynwb.NWBHDF5IO(path, "w") as io:
        io.write(nwbfile)
        fill_deferred_writes(list(deferred_writes))
    return path


def write_short_rec(
    path: Path, n_packets=3000, header_edits=(), edit_accelerometer=None
) -> Path:
    """Write the first packets of the sample recording, with an edited header.

    `header_edits` are (old, new) pairs of bytes. Each `old` is in the header once.
    `edit_accelerometer` gets the accelerometer's values, shape (n_packets / 300, 3),
    and returns those to write.
    """
    header_size = None
    with open(REC_FILES[0], "rb") as rec:
        while b"</Configuration>" not in rec.readline():
            pass
        header_size = rec.tell()
        rec.seek(0)
        header = rec.read(header_size)
    for old, new in header_edits:
        assert header.count(old) == 1
        header = header.replace(old, new)
    packets = np.array(open_rec(REC_FILES[0])._raw_memmap[:n_packets])
    # the sensors share the bytes 36-41; bit 3 of byte 34 marks the accelerometer
    is_accelerometer = (packets[:, 34] >> 3) & 1 == 1
    if edit_accelerometer is not None:
        values = packets[is_accelerometer, 36:42].copy().view("<i2")
        values = np.round(edit_accelerometer(values)).astype("<i2")
        packets[is_accelerometer, 36:42] = values.view(np.uint8)
    path.write_bytes(header + packets.tobytes())
    return path


def model_code(code: str) -> tuple[bytes, bytes]:
    """The header edit that gives the headstage another model code."""
    return b'"01504 00126"', f'"{code} 00126"'.encode()


def channel_tag(name: str) -> bytes:
    """The line of a channel in the header of the sample recording."""
    with open(REC_FILES[0], "rb") as rec:
        header = rec.read(200_000)
    return re.search(rb'<Channel [^>]*id="%s"[^>]*/>' % name.encode(), header)[0]


def without_channels(*names: str) -> list[tuple[bytes, bytes]]:
    """The header edits that remove some channels."""
    return [(channel_tag(name), b"") for name in names]


SENSORS = [
    f"Headstage_{kind}{axis}" for kind in ("Accel", "Gyro", "Mag") for axis in "XYZ"
]
# 120 values of the accelerometer: enough to find its scale
ENOUGH_PACKETS = 36_000


def add_recs(recs: list[Path]) -> NWBFile:
    """Convert recordings that follow each other without a pause."""
    n_packets = sum(len(open_rec(rec)._raw_memmap) for rec in recs)
    nwbfile = make_nwbfile()
    add_analog_data(nwbfile, recs, timestamps=np.arange(n_packets) / 30_000)
    return nwbfile


def channel_columns(series: pynwb.TimeSeries) -> dict[str, np.ndarray]:
    """The data of each channel that the description of a series names."""
    names = series.description.split(": ", 1)[1].split(", ")
    return {name: series.data[:, column] for column, name in enumerate(names)}


def decode_multiplexed_independently(rec_path, channel_ids):
    """Decode multiplexed channels from raw .rec bytes, without the package reader.

    Packet layout: a 0x55 sync byte, then each ``HardwareConfiguration`` device's
    ``numBytes`` in header order, a uint32 Trodes timestamp, then int16 samples
    for ``min(numChannels, n SpikeConfiguration channels)`` ephys channels.

    Returns
    -------
    packet_indices : np.ndarray, shape (n_updates,)
        Packets whose update flag is set for ``channel_ids`` (which must share it).
    values : np.ndarray, shape (n_updates, len(channel_ids)), int16
    n_packets : int
    """
    with open(rec_path, "rb") as f:
        while b"</Configuration>" not in f.readline():
            pass
        header_size = f.tell()
        f.seek(0)
        root = ET.fromstring(f.read(header_size))
    hconf = root.find("HardwareConfiguration")
    offset, device_start = 1, {}
    for device in hconf:
        device_start[device.attrib["name"]] = offset
        offset += int(device.attrib["numBytes"])
    n_spike = sum(len(ntrode) for ntrode in root.find("SpikeConfiguration"))
    packet_size = offset + 4 + 2 * min(int(hconf.attrib["numChannels"]), n_spike)
    raw = np.fromfile(rec_path, dtype=np.uint8, offset=header_size)
    raw = raw[: raw.size // packet_size * packet_size].reshape(-1, packet_size)
    assert np.all(raw[:, 0] == 0x55)  # every packet starts with the sync byte

    channels = {
        ch.attrib["id"]: (device_start[device.attrib["name"]], ch.attrib)
        for device in hconf
        for ch in device
    }
    flags, values = [], []
    for name in channel_ids:
        start, attrib = channels[name]
        flag_byte = raw[:, start + int(attrib["interleavedDataIDByte"])]
        flags.append((flag_byte >> int(attrib["interleavedDataIDBit"])) & 1)
        byte = start + int(attrib["startByte"])
        values.append(raw[:, byte : byte + 2].copy().view("<i2")[:, 0])
    assert all(np.array_equal(flags[0], f) for f in flags)
    packet_indices = np.flatnonzero(flags[0])
    return packet_indices, np.stack(values, axis=1)[packet_indices], raw.shape[0]


def test_ecu_series_match_the_rec_to_nwb_file(tmp_path):
    """Every ECU channel, at the full rate, equals the file made by rec_to_nwb."""
    nwbfile = make_nwbfile()
    add_analog_data(nwbfile, REC_FILES[:1])
    path = write_nwbfile(nwbfile, tmp_path / "analog.nwb")

    with (
        pynwb.NWBHDF5IO(path, "r") as io,
        pynwb.NWBHDF5IO(
            data_path / "20230622_155936.nwb", "r", load_namespaces=True
        ) as old_io,
    ):
        nwbfile = io.read()
        assert "analog" not in nwbfile.processing
        inputs = channel_columns(nwbfile.acquisition["analog_input"])
        outputs = channel_columns(nwbfile.acquisition["analog_output"])
        assert list(inputs) == ECU_INPUTS
        assert list(outputs) == ECU_OUTPUTS
        old = old_io.read().processing["analog"]["analog"]["analog"]
        old_names = old.description.split("   ")[:-1]
        for name, values in (inputs | outputs).items():
            np.testing.assert_array_equal(values, old.data[:, old_names.index(name)])
        # one copy of the times, which both series use
        outputs, inputs = (
            nwbfile.acquisition[name] for name in ("analog_output", "analog_input")
        )
        assert outputs.timestamps == inputs.timestamps
        assert len(inputs.timestamps) == len(inputs.data)


@pytest.mark.parametrize("compress", [True, False])
def test_deferred_and_direct_writes_store_the_same(tmp_path, compress):
    """Series filled after the file is written equal those written with it."""
    direct, deferred, deferred_writes = make_nwbfile(), make_nwbfile(), []
    add_analog_data(direct, REC_FILES, compress=compress)
    add_analog_data(
        deferred, REC_FILES, compress=compress, deferred_writes=deferred_writes
    )
    # the data of both ECU series, and the times that they share
    assert len(deferred_writes) == (3 if compress else 0)
    paths = [
        write_nwbfile(direct, tmp_path / "direct.nwb"),
        write_nwbfile(deferred, tmp_path / "deferred.nwb", deferred_writes),
    ]
    with h5py.File(paths[0], "r") as a, h5py.File(paths[1], "r") as b:
        assert set(a["acquisition"]) == {*AXES, "analog_input", "analog_output"}
        for name in a["acquisition"]:
            for dataset in ("data", "timestamps"):
                first, second = (f[f"acquisition/{name}/{dataset}"] for f in (a, b))
                assert first.dtype == second.dtype
                np.testing.assert_array_equal(first[:], second[:])
        assert a["acquisition/analog_input/data"][:].any()
        for name in ("analog_input", "analog_output"):
            assert bool(hdf5_filters(b[f"acquisition/{name}/data"])) == compress


# as one reader per file, and with each file split into parts
@pytest.mark.parametrize("max_iterator_size", [10**9, 5000])
def test_sensors_match_independent_decode(monkeypatch, max_iterator_size):
    """The sensors hold the packets whose flag is set, at the times of the packets.

    The packets come from the raw flag bits, not from the reader under test, so a
    wrong flag, byte or file offset in the reader would show up here.
    """
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)
    packet_times = RecFileDataChunkIterator(
        [str(path) for path in REC_FILES], stream_id="ECU_analog", is_analog=True
    ).timestamps[:]
    nwbfile = make_nwbfile()
    add_analog_data(nwbfile, REC_FILES)

    for name, axes in AXES.items():
        indices, values, file_start = [], [], 0
        for rec in REC_FILES:
            packets, sent, n_packets = decode_multiplexed_independently(rec, axes)
            indices.append(packets + file_start)
            values.append(sent)
            file_start += n_packets
        assert file_start == len(packet_times)
        indices, values = np.concatenate(indices), np.concatenate(values)
        # the sensor is slower than its transmission, so some rows repeat the one
        # before; they are kept
        assert np.any(np.all(np.diff(values, axis=0) == 0, axis=1))

        series = nwbfile.acquisition[name]
        assert series.data.dtype == np.int16
        np.testing.assert_array_equal(series.data, values)
        np.testing.assert_array_equal(series.timestamps, packet_times[indices])
        # this headstage sends 100 times per second, not at the 30 kHz of the packets
        assert 90 < 1 / np.median(np.diff(series.timestamps)) < 110


def test_series_units():
    """Only the accelerometer has a known scale; the others are raw counts."""
    nwbfile = make_nwbfile()
    add_analog_data(nwbfile, REC_FILES[:1])
    assert nwbfile.acquisition["accelerometer"].unit == "m/s^2"
    for name in ("gyroscope", "analog_input", "analog_output"):
        # as the DIO series
        assert nwbfile.acquisition[name].unit == "N/A"
        assert nwbfile.acquisition[name].conversion == 1.0


def older(values):
    """The values as an older headstage sends them, 256 counts per g."""
    return values / 64


@pytest.mark.parametrize(
    "edit, code, g_per_count", [(None, "01504", 0.000061), (older, "00000", 1 / 256)]
)
def test_accelerometer_scale_is_the_one_that_makes_gravity_1_g(
    tmp_path, edit, code, g_per_count
):
    """Older headstages send 256 counts per g, newer ones 16384."""
    rec = write_short_rec(
        tmp_path / "scaled.rec", ENOUGH_PACKETS, [model_code(code)], edit
    )
    accelerometer = add_recs([rec]).acquisition["accelerometer"]
    assert accelerometer.unit == "m/s^2"
    assert accelerometer.conversion == pytest.approx(g_per_count * 9.80665)
    size = np.linalg.norm(accelerometer.data * accelerometer.conversion, axis=1)
    assert np.median(size) == pytest.approx(9.80665, rel=0.25)
    # the data stay as they were sent
    _, values, _ = decode_multiplexed_independently(rec, AXES["accelerometer"])
    np.testing.assert_array_equal(accelerometer.data, values)


def test_accelerometer_scale_ignores_strong_movement_and_very_short_files(tmp_path):
    """A quarter of the values at the limit, and a file with 10 values."""

    def shaken(values):
        values = values.copy()
        values[::4] = 32767
        return values

    recs = [
        write_short_rec(
            tmp_path / "long.rec", ENOUGH_PACKETS, edit_accelerometer=shaken
        ),
        write_short_rec(tmp_path / "tail.rec", edit_accelerometer=older),
    ]
    accelerometer = add_recs(recs).acquisition["accelerometer"]
    assert accelerometer.conversion == pytest.approx(0.000061 * 9.80665)


def noise(values):
    """Values without gravity, of the size that an older headstage would send."""
    return np.random.default_rng(0).normal(scale=170, size=values.shape)


@pytest.mark.parametrize(
    "files, named",
    [
        # (packets, edit of the accelerometer, model code) of each file
        ([(ENOUGH_PACKETS, lambda values: values / 2, "01504")], "0.rec"),
        ([(ENOUGH_PACKETS, lambda values: values * 0, "01504")], "0.rec"),
        ([(ENOUGH_PACKETS, noise, "-1")], "0.rec"),
        ([(ENOUGH_PACKETS, older, "01504")], "0.rec"),
        ([(3000, None, "01504")], "fewer than 100"),
        (
            [(ENOUGH_PACKETS, None, "01504"), (ENOUGH_PACKETS, older, "00000")],
            "1.rec",
        ),
        (
            [(ENOUGH_PACKETS, None, "01504"), (ENOUGH_PACKETS, noise, "01504")],
            "no known scale in 1.rec",
        ),
    ],
    ids=[
        "half of gravity",
        "zeros",
        "noise",
        "older scale of a newer model",
        "too few values",
        "files differ",
        "one file is noise",
    ],
)
def test_accelerometer_without_a_clear_scale_is_raw_counts(
    tmp_path, caplog, files, named
):
    recs = [
        write_short_rec(tmp_path / f"{i}.rec", n_packets, [model_code(code)], edit)
        for i, (n_packets, edit, code) in enumerate(files)
    ]
    with caplog.at_level(logging.WARNING, logger="convert"):
        accelerometer = add_recs(recs).acquisition["accelerometer"]
    assert (accelerometer.unit, accelerometer.conversion) == ("N/A", 1.0)
    assert "raw counts" in accelerometer.description
    (message,) = [r.getMessage() for r in caplog.records if "scale" in r.getMessage()]
    assert "accelerometer" in message
    assert named in message
    # and in the file, for those who do not see the log
    assert named in accelerometer.comments


def test_accelerometer_scale_is_judged_for_a_whole_file(tmp_path, monkeypatch):
    """Not for the parts in which a long file is read."""
    rec = write_short_rec(tmp_path / "long.rec", ENOUGH_PACKETS)
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", 5000)
    assert add_recs([rec]).acquisition["accelerometer"].unit == "m/s^2"


@pytest.mark.parametrize(
    "codes, edit, scale, other_scale",
    [
        (["01504"], None, "0.0153 deg/s", "0.070"),
        (["01505"], None, "0.0153 deg/s", "0.070"),
        (["01203"], None, "0.070 deg/s", "0.0153"),
        (["01803"], None, "0.070 deg/s", "0.0153"),
        # an older headstage has no model code, but 256 counts per g
        (["00000"], older, "0.070 deg/s", "0.0153"),
        # some files of a session do not name the headstage
        (["-1", "01505", "00000"], None, "0.0153 deg/s", "0.070"),
    ],
)
def test_gyroscope_description_has_the_scale(tmp_path, codes, edit, scale, other_scale):
    """An unconfirmed scale is for people to read, not for tools to apply."""
    recs = [
        write_short_rec(tmp_path / f"{i}.rec", ENOUGH_PACKETS, [model_code(code)], edit)
        for i, code in enumerate(codes)
    ]
    gyroscope = add_recs(recs).acquisition["gyroscope"]
    assert (gyroscope.unit, gyroscope.conversion) == ("N/A", 1.0)
    assert scale in gyroscope.description
    assert other_scale not in gyroscope.description
    assert "not confirmed by SpikeGadgets" in gyroscope.description
    assert ("opposite" in gyroscope.description) == (edit is older)
    assert list(channel_columns(gyroscope)) == AXES["gyroscope"]


@pytest.mark.parametrize(
    "files",
    [
        [("00000", None)],
        [("00801", None)],
        [("01504", None), ("01203", None)],
        [("01504", None), ("00000", older)],
        [("00000", None), ("00000", older)],
    ],
)
def test_gyroscope_of_an_unknown_headstage_has_no_single_scale(tmp_path, files):
    """A code that is missing or was not measured, or files that differ."""
    recs = [
        write_short_rec(tmp_path / f"{i}.rec", ENOUGH_PACKETS, [model_code(code)], edit)
        for i, (code, edit) in enumerate(files)
    ]
    description = add_recs(recs).acquisition["gyroscope"].description
    assert "0.0153" in description and "0.070" in description
    assert "differs between headstage models" in description
    assert "opposite" not in description


@pytest.mark.parametrize("missing", [0, 1])
def test_file_without_the_sensors_is_named(tmp_path, caplog, missing):
    """Its header does not list them; the other file's values are kept."""
    recs = [
        write_short_rec(
            tmp_path / f"{i}.rec",
            ENOUGH_PACKETS,
            without_channels(*SENSORS) if i == missing else (),
        )
        for i in range(2)
    ]
    with caplog.at_level(logging.WARNING, logger="convert"):
        nwbfile = add_recs(recs)
    for sensor, axes in AXES.items():
        packets, values, _ = decode_multiplexed_independently(recs[1 - missing], axes)
        series = nwbfile.acquisition[sensor]
        np.testing.assert_array_equal(series.data, values)
        first = 0 if missing == 1 else ENOUGH_PACKETS
        np.testing.assert_allclose(series.timestamps, (first + packets) / 30_000)
        assert f"No values in {missing}.rec" in series.comments
        assert any(
            sensor in r.getMessage() and f"no values in {missing}.rec" in r.getMessage()
            for r in caplog.records
        )
    assert nwbfile.acquisition["accelerometer"].unit == "m/s^2"


@pytest.mark.parametrize("bare", [0, 1])
def test_files_that_name_the_sensors_differently(tmp_path, caplog, bare):
    """Trodes versions write "Headstage_AccelX" or "AccelX" for the same channel."""
    edits = [
        (channel_tag(name), channel_tag(name).replace(b"Headstage_", b""))
        for name in SENSORS
    ]
    recs = [
        write_short_rec(
            tmp_path / f"{i}.rec", ENOUGH_PACKETS, edits if i == bare else ()
        )
        for i in range(2)
    ]
    with caplog.at_level(logging.WARNING, logger="convert"):
        nwbfile = add_recs(recs)
    for sensor, axes in AXES.items():
        _, values, _ = decode_multiplexed_independently(recs[1 - bare], axes)
        # both files hold the same packets
        np.testing.assert_array_equal(
            nwbfile.acquisition[sensor].data, np.tile(values, (2, 1))
        )
        assert nwbfile.acquisition[sensor].comments == "no comments"
    assert "no values in" not in caplog.text


def test_file_with_some_axes_of_a_sensor_raises(tmp_path):
    recs = [
        write_short_rec(tmp_path / "whole.rec"),
        write_short_rec(
            tmp_path / "two_axes.rec",
            header_edits=without_channels("Headstage_AccelZ"),
        ),
    ]
    with pytest.raises(ValueError, match=r"two_axes\.rec.*Headstage_AccelZ"):
        add_recs(recs)


def test_sensor_that_sends_nothing_is_left_out(tmp_path, caplog):
    """The magnetometer of the sample recording is switched off."""
    nwbfile = make_nwbfile()
    with caplog.at_level(logging.WARNING, logger="convert"):
        add_analog_data(nwbfile, [write_short_rec(tmp_path / "short.rec")])
    assert "magnetometer" not in nwbfile.acquisition
    (message,) = [r.getMessage() for r in caplog.records if "Mag" in r.getMessage()]
    assert "magnetometer" in message and "sent no values" in message


@pytest.mark.parametrize("compress", [True, False])
def test_recording_shorter_than_a_chunk(tmp_path, compress):
    rec = write_short_rec(tmp_path / "short.rec", n_packets=50)
    nwbfile, deferred_writes = make_nwbfile(), []
    add_analog_data(nwbfile, [rec], compress=compress, deferred_writes=deferred_writes)
    path = write_nwbfile(nwbfile, tmp_path / "short.nwb", deferred_writes)
    expected = open_rec(rec).get_analogsignal_chunk(
        stream_index=2, channel_names=ECU_INPUTS
    )
    with h5py.File(path, "r") as file:
        stored = file["acquisition/analog_input/data"][:]
    assert stored.shape == (50, 8)
    np.testing.assert_array_equal(stored, expected[:, :8])


def test_controller_input_is_its_own_series(tmp_path):
    """Controller_Ain1 is sent like the sensors, unlike the ECU's analog inputs."""
    rec = write_short_rec(
        tmp_path / "controller.rec",
        # it sends nothing in the sample recording; give it the accelerometer's flag
        header_edits=[
            (
                b'id="Controller_Ain1" interleavedDataIDBit="5"',
                b'id="Controller_Ain1" interleavedDataIDBit="3"',
            )
        ],
    )
    nwbfile = make_nwbfile()
    add_analog_data(nwbfile, [rec])
    packets, values, _ = decode_multiplexed_independently(rec, ["Controller_Ain1"])
    assert len(packets) == 10
    controller = nwbfile.acquisition["controller_analog_input"]
    assert controller.unit == "N/A"
    np.testing.assert_array_equal(controller.data, values)
    np.testing.assert_array_equal(
        controller.timestamps, nwbfile.acquisition["accelerometer"].timestamps
    )


def test_unknown_channels_are_stored_as_other(tmp_path, caplog):
    rec = write_short_rec(
        tmp_path / "unknown.rec",
        header_edits=[(b'"22" id="ECU_Ain8"', b'"22" id="ECU_Odd8"')],
    )
    nwbfile = make_nwbfile()
    with caplog.at_level(logging.WARNING, logger="convert"):
        add_analog_data(nwbfile, [rec])
    assert nwbfile.acquisition["other"].description.endswith(": ECU_Odd8")
    assert nwbfile.acquisition["other"].unit == "N/A"
    assert nwbfile.acquisition["analog_input"].description.endswith("ECU_Ain7")
    assert "ECU_Odd8" in caplog.text


def test_unknown_channels_of_both_devices_are_two_series(tmp_path):
    """The ECU's have a value in every packet, the headstage's in some."""
    rec = write_short_rec(
        tmp_path / "unknown.rec",
        header_edits=[
            (b'"22" id="ECU_Ain8"', b'"22" id="ECU_Odd8"'),
            # it sends nothing in the sample recording; give it the accelerometer's flag
            (
                b'id="Controller_Ain1" interleavedDataIDBit="5"',
                b'id="Controller_Odd1" interleavedDataIDBit="3"',
            ),
        ],
    )
    nwbfile = add_recs([rec])
    assert nwbfile.acquisition["other"].description.endswith(": ECU_Odd8")
    multiplexed = nwbfile.acquisition["other_multiplexed"]
    assert multiplexed.description.endswith(": Controller_Odd1")
    assert len(multiplexed.data) == 10


def test_axes_sent_in_different_packets_raise(tmp_path):
    """Stored as two series, a tool that looks up "accelerometer" would get only
    some of its axes."""
    rec = write_short_rec(
        tmp_path / "mixed_schedule.rec",
        header_edits=[
            (
                b'id="Headstage_AccelZ" interleavedDataIDBit="3"',
                b'id="Headstage_AccelZ" interleavedDataIDBit="4"',
            )
        ],
    )
    nwbfile = make_nwbfile()
    with pytest.raises(ValueError, match=r"mixed_schedule\.rec.*Headstage_AccelZ"):
        add_analog_data(nwbfile, [rec])


def test_sensor_times_that_go_back_are_kept_with_a_warning(tmp_path, caplog):
    """As for the ephys: converting again cannot mend the recording's clock."""
    recs = [write_short_rec(tmp_path / f"{name}.rec") for name in "ab"]
    # the clock of the second file starts again below the end of the first
    timestamps = np.tile(np.arange(3000) / 30_000, 2)
    nwbfile = make_nwbfile()
    with (
        caplog.at_level(logging.WARNING, logger="convert"),
        pytest.warns(UserWarning, match="not sequential"),
    ):
        add_analog_data(nwbfile, recs, timestamps=timestamps)
    packets, _, _ = decode_multiplexed_independently(recs[0], AXES["accelerometer"])
    accelerometer = nwbfile.acquisition["accelerometer"]
    np.testing.assert_array_equal(
        accelerometer.timestamps, np.tile(timestamps[packets], 2)
    )
    assert (
        "The times of the accelerometer do not increase at 1 of the 20 samples"
        in caplog.text
    )


def test_sensors_are_decoded_only_once_and_not_for_the_ecu(tmp_path, monkeypatch):
    """The ECU series never build the sensors at the full rate."""

    def fail(*args, **kwargs):
        raise AssertionError("the sensors were decoded for every packet")

    monkeypatch.setattr(SpikeGadgetsRawIO, "get_analogsignal_multiplexed", fail)
    nwbfile = make_nwbfile()
    add_analog_data(nwbfile, REC_FILES[:1])
    path = write_nwbfile(nwbfile, tmp_path / "analog.nwb")
    with h5py.File(path, "r") as file:
        assert file["acquisition/analog_input/data"].shape[1] == len(ECU_INPUTS)


@pytest.mark.parametrize("include_multiplexed", [True, False])
@pytest.mark.parametrize("max_iterator_size", [10**9, 5000])
def test_iterator_reads_some_of_the_ecu_channels(
    monkeypatch, include_multiplexed, max_iterator_size
):
    """Some channels, in another order, with or without the sensors behind them."""
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)
    channels = ["ECU_Aout2", "ECU_Ain3", "ECU_Ain1"]

    def read(channel_order, include_multiplexed):
        iterator = RecFileDataChunkIterator(
            [str(REC_FILES[0])],
            nwb_hw_channel_order=channel_order,
            stream_id="ECU_analog",
            is_analog=True,
            include_multiplexed=include_multiplexed,
        )
        values = np.empty(iterator.maxshape, dtype=np.int16)
        for chunk in iterator:
            values[chunk.selection] = chunk.data
        return values

    everything = read(ECU_INPUTS + ECU_OUTPUTS, True)
    columns = [(ECU_INPUTS + ECU_OUTPUTS).index(name) for name in channels]
    if include_multiplexed:
        columns += range(12, everything.shape[1])
    np.testing.assert_array_equal(
        read(channels, include_multiplexed), everything[:, columns]
    )


def test_sample_accelerometer_measures_gravity():
    """At rest an accelerometer measures 1 g, so its median size is near that."""
    nwbfile = make_nwbfile()
    add_analog_data(nwbfile, REC_FILES[:1])
    accelerometer = nwbfile.acquisition["accelerometer"]
    size = np.linalg.norm(accelerometer.data * accelerometer.conversion, axis=1)
    # 1.04 g in this recording; the limits catch a wrong factor
    assert 0.8 < np.median(size) / 9.80665 < 1.25


def test_old_channel_names():
    """Files from 2021 name the ECU channels without "ECU_"."""
    nwbfile = make_nwbfile()
    add_analog_data(nwbfile, [data_path / "20210710_j16_02_r1.rec"])
    assert "other" not in nwbfile.acquisition
    assert nwbfile.acquisition["analog_input"].description.endswith(
        ": Ain1, Ain2, Ain3, Ain4, Ain5, Ain6, Ain7, Ain8"
    )
    assert nwbfile.acquisition["analog_output"].description.endswith(
        ": Aout1, Aout2, Aout3, Aout4"
    )


def test_recording_without_ecu_raises(monkeypatch):
    root = ET.fromstring(
        "<Configuration><HardwareConfiguration>"
        '<Device name="headstageSensor"/>'
        "</HardwareConfiguration></Configuration>"
    )
    monkeypatch.setattr(convert_rec_header, "read_header", lambda path: root)
    with pytest.raises(ValueError, match=r"no_ecu\.rec.*no ECU device"):
        add_analog_data(make_nwbfile(), ["no_ecu.rec"])


def test_ecu_without_analog_channels_raises(tmp_path):
    rec = write_short_rec(
        tmp_path / "no_analog.rec",
        header_edits=without_channels(*ECU_INPUTS, *ECU_OUTPUTS),
    )
    with pytest.raises(ValueError, match=r"no_analog\.rec.*analog channels"):
        add_analog_data(make_nwbfile(), [rec])


def write_combined_analog(path: Path, compress: bool) -> Path:
    """Write the analog data as conversion did before it had a series per sensor."""
    channel_ids = ECU_INPUTS + ECU_OUTPUTS
    rec_dci = RecFileDataChunkIterator(
        [str(rec) for rec in REC_FILES],
        nwb_hw_channel_order=channel_ids,
        stream_id="ECU_analog",
        is_analog=True,
    )
    channel_ids = channel_ids + list(rec_dci.neo_io[0].multiplexed_channel_xml)
    nwbfile = make_nwbfile()
    module = nwbfile.create_processing_module(name="analog", description="analog")
    events = pynwb.behavior.BehavioralEvents(name="analog")
    events.add_timeseries(
        pynwb.TimeSeries(
            name="analog",
            description="   ".join(channel_ids) + "   ",
            data=chunked_data_io(rec_dci, (16384, len(channel_ids)), compress),
            timestamps=rec_dci.timestamps[:],
            unit="-1",
        )
    )
    module.add(events)
    return write_nwbfile(nwbfile, path)


@pytest.mark.parametrize("compress", [True, False])
def test_update_analog_data(tmp_path, compress):
    """update_analog_data writes the right values into a file of the old layout."""
    right = write_combined_analog(tmp_path / "right.nwb", compress)
    wrong = tmp_path / "wrong.nwb"
    shutil.copy(right, wrong)
    data_name = "processing/analog/analog/analog/data"
    with h5py.File(wrong, "r+") as file:
        file[data_name][...] = 0
        filters_before = hdf5_filters(file[data_name])

    update_analog_data(str(wrong), REC_FILES)

    with h5py.File(wrong, "r") as updated, h5py.File(right, "r") as expected:
        # the in-place update keeps the layout it found
        assert hdf5_filters(updated[data_name]) == filters_before
        assert expected[data_name][:].any()
        np.testing.assert_array_equal(updated[data_name][:], expected[data_name][:])


def test_update_analog_data_rejects_the_new_layout(tmp_path):
    path = write_nwbfile(make_nwbfile(), tmp_path / "new_layout.nwb")
    with pytest.raises(ValueError, match=r"new_layout\.nwb.*processing/analog"):
        update_analog_data(str(path), REC_FILES)


def test_update_analog_data_passes_n_read_threads_to_its_iterator(
    tmp_path, monkeypatch
):
    path = tmp_path / "combined.nwb"
    with h5py.File(path, "w") as file:
        file["processing/analog/analog/analog/data"] = np.zeros((2, 22), np.int16)
    stop_after_iterator(monkeypatch, convert_analog)

    with pytest.raises(StopAfterIterator) as stopped:
        update_analog_data(
            str(path),
            [str(REC_FILES[0])],
            timestamps=np.arange(2.0),
            n_read_threads=NOT_THE_DEFAULT_THREADS,
        )

    assert stopped.value.args == (NOT_THE_DEFAULT_THREADS,)


def test_selection_of_multiplexed_data():
    rec_file = data_path / "20230622_sample_01_a1.rec"
    rec_header = convert_rec_header.read_header(rec_file)
    hconf = rec_header.find("HardwareConfiguration")
    ecu_conf = None
    for conf in hconf:
        if conf.attrib["name"] == "ECU":
            ecu_conf = conf
            break
    analog_channel_ids = []
    for channel in ecu_conf:
        if channel.attrib["dataType"] == "analog":
            analog_channel_ids.append(channel.attrib["id"])
    assert (len(analog_channel_ids)) == 12
    rec_dci = RecFileDataChunkIterator(
        [rec_file],
        nwb_hw_channel_order=analog_channel_ids,
        stream_index=2,
        is_analog=True,
    )
    assert len(rec_dci.neo_io[0].multiplexed_channel_xml.keys()) == 10
    slice_ind = [(0, 4), (0, 30), (1, 15), (5, 15), (20, 25)]
    expected_channels = [4, 22, 14, 10, 2]
    for ind, expected in zip(slice_ind, expected_channels, strict=True):
        data = rec_dci._get_data(
            (
                slice(0, 100, None),
                slice(ind[0], ind[1], None),
            )
        )
        assert data.shape[1] == expected


def test_categorize_all_sensor_types():
    channels = [
        "Headstage_AccelX",
        "Headstage_AccelY",
        "Headstage_AccelZ",
        "Headstage_GyroX",
        "Headstage_GyroY",
        "Headstage_GyroZ",
        "Headstage_MagX",
        "Headstage_MagY",
        "Headstage_MagZ",
        "ECU_Ain1",
        "ECU_Aout1",
        "Controller_Ain2",
        "Foo_Bar",
    ]
    groups = _categorize_sensor_channels(channels)
    assert groups["accelerometer"] == [
        "Headstage_AccelX",
        "Headstage_AccelY",
        "Headstage_AccelZ",
    ]
    assert groups["gyroscope"] == [
        "Headstage_GyroX",
        "Headstage_GyroY",
        "Headstage_GyroZ",
    ]
    assert groups["magnetometer"] == [
        "Headstage_MagX",
        "Headstage_MagY",
        "Headstage_MagZ",
    ]
    # ECU and controller analog inputs are distinct sensor types (different
    # sources/sampling), so "analog_input" is unambiguously the ECU stream.
    assert groups["analog_input"] == ["ECU_Ain1"]
    assert groups["analog_output"] == ["ECU_Aout1"]
    assert groups["controller_analog_input"] == ["Controller_Ain2"]
    assert groups["other"] == ["Foo_Bar"]


def test_categorize_accepts_bare_imu_names():
    """Trodes' bare headstageSensor channel ids categorize like the prefixed ones."""
    channels = [
        "AccelX",
        "AccelY",
        "AccelZ",
        "GyroX",
        "GyroY",
        "GyroZ",
        "MagX",
        "MagY",
        "MagZ",
    ]
    groups = _categorize_sensor_channels(channels)
    assert groups["accelerometer"] == ["AccelX", "AccelY", "AccelZ"]
    assert groups["gyroscope"] == ["GyroX", "GyroY", "GyroZ"]
    assert groups["magnetometer"] == ["MagX", "MagY", "MagZ"]
    assert "other" not in groups


def test_categorize_ecu_analog_output_not_other():
    """ECU analog outputs are a known category, not warned-on 'other' channels."""
    groups = _categorize_sensor_channels(["ECU_Aout1", "ECU_Aout2"])
    assert groups["analog_output"] == ["ECU_Aout1", "ECU_Aout2"]
    assert "other" not in groups


def test_categorize_accepts_bare_ecu_names():
    """Older Trodes files name ECU channels ``Ain1``/``Aout1`` (no ``ECU_`` prefix)."""
    groups = _categorize_sensor_channels(["Ain1", "Ain8", "Aout1", "Controller_Ain1"])
    assert groups["analog_input"] == ["Ain1", "Ain8"]
    assert groups["analog_output"] == ["Aout1"]
    # the controller input is not swallowed by the (now optional-prefix) ECU pattern
    assert groups["controller_analog_input"] == ["Controller_Ain1"]
    assert "other" not in groups


def test_categorize_preserves_input_order():
    channels = ["Headstage_AccelY", "Headstage_AccelX", "Headstage_AccelZ"]
    groups = _categorize_sensor_channels(channels)
    # Order follows the input, not a sorted order.
    assert groups["accelerometer"] == channels


def test_categorize_patterns_anchored():
    channels = [
        "Headstage_AccelXfoo",
        "Headstage_Accel",
        "xHeadstage_AccelX",
        "ECU_Ain10",
    ]
    groups = _categorize_sensor_channels(channels)
    assert "accelerometer" not in groups
    assert groups["analog_input"] == ["ECU_Ain10"]
    assert sorted(groups["other"]) == [
        "Headstage_Accel",
        "Headstage_AccelXfoo",
        "xHeadstage_AccelX",
    ]


def test_categorize_empty_returns_empty():
    assert _categorize_sensor_channels([]) == {}


def test_categorize_no_other_when_all_known():
    groups = _categorize_sensor_channels(["Headstage_AccelX", "ECU_Ain1"])
    assert "other" not in groups


def test_sensor_config_patterns_are_valid():
    for sensor_type, config in SENSOR_TYPE_CONFIG.items():
        assert config.pattern is not None, f"{sensor_type} must have a pattern"
        re.compile(config.pattern)  # raises re.error if invalid


def test_sensor_config_is_immutable():
    with pytest.raises(FrozenInstanceError):
        SENSOR_TYPE_CONFIG["accelerometer"].conversion = 1.0


@pytest.mark.parametrize(
    "bad",
    [
        {"conversion": 0.0},
        {"conversion": float("nan")},
        {"conversion": float("inf")},
        {"unit": ""},
    ],
)
def test_sensor_config_rejects_invalid(bad):
    """__post_init__ rejects a non-finite/zero conversion or an empty unit."""
    kwargs = {"conversion": 1.0, "unit": "g", "description": "d", **bad}
    with pytest.raises(ValueError):
        SensorConfig(**kwargs)
