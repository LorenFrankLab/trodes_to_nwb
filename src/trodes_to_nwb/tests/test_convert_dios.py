import copy
import functools
import os
from pathlib import Path
import threading

import numpy as np
import pynwb
import pytest

from trodes_to_nwb import convert_yaml
from trodes_to_nwb.convert_dios import add_dios
from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO
from trodes_to_nwb.tests.test_convert_rec_header import default_test_xml_tree
from trodes_to_nwb.tests.utils import data_path


def test_add_dios_single_rec():
    # load metadata yml and make nwb file
    metadata_path = data_path / "20230622_sample_metadata.yml"
    probe_metadata = [data_path / "tetrode_12.5.yml"]
    metadata, _ = convert_yaml.load_metadata(metadata_path, probe_metadata)
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    recfile = [data_path / "20230622_sample_01_a1.rec"]
    rec_to_nwb_file = data_path / "20230622_155936.nwb"  # comparison file

    add_dios(nwbfile, recfile, metadata)

    filename = "test_add_dios_single_rec.nwb"
    with pynwb.NWBHDF5IO(filename, "w") as io:
        io.write(nwbfile)

    with pynwb.NWBHDF5IO(filename, "r", load_namespaces=True) as io:
        read_nwbfile = io.read()
        assert "behavior" in read_nwbfile.processing
        assert (
            "behavioral_events" in read_nwbfile.processing["behavior"].data_interfaces
        )
        expected_dios = ["Poke_1", "Light_1", "Light_2"]
        for name in expected_dios:
            assert (
                name
                in read_nwbfile.processing["behavior"]["behavioral_events"].time_series
            )

        with pynwb.NWBHDF5IO(rec_to_nwb_file, "r", load_namespaces=True) as io2:
            old_nwbfile = io2.read()
            for old_dio in old_nwbfile.processing["behavior"][
                "behavioral_events"
            ].time_series.values():
                current_dio = read_nwbfile.processing["behavior"]["behavioral_events"][
                    old_dio.name
                ]
                # check that timeseries match
                np.testing.assert_array_equal(current_dio.data[:], old_dio.data[:])
                assert np.allclose(
                    current_dio.timestamps[:],
                    old_dio.timestamps[:],
                    rtol=0,
                    atol=1.0 / 30000,
                )
                # unit is now "N/A" and the description records the header channel
                # id + input flag (#116, #117), so neither still matches the old
                # rec_to_nwb reference file.
                assert current_dio.unit == "N/A"
                assert ", input=" in current_dio.description

    os.remove(filename)


def test_add_dios_two_epoch():
    # load metadata yml and make nwb file
    metadata_path = data_path / "20230622_sample_metadata.yml"
    probe_metadata = [data_path / "tetrode_12.5.yml"]
    metadata, _ = convert_yaml.load_metadata(metadata_path, probe_metadata)
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    recfile = [
        data_path / "20230622_sample_01_a1.rec",
        data_path / "20230622_sample_02_a1.rec",
    ]
    rec_to_nwb_file = data_path / "minirec20230622_.nwb"  # comparison file

    add_dios(nwbfile, recfile, metadata)

    filename = "test_add_dios_two_epoch.nwb"
    with pynwb.NWBHDF5IO(filename, "w") as io:
        io.write(nwbfile)

    with pynwb.NWBHDF5IO(filename, "r", load_namespaces=True) as io:
        read_nwbfile = io.read()
        assert "behavior" in read_nwbfile.processing
        assert (
            "behavioral_events" in read_nwbfile.processing["behavior"].data_interfaces
        )
        expected_dios = ["Poke_1", "Light_1", "Light_2"]
        for name in expected_dios:
            assert (
                name
                in read_nwbfile.processing["behavior"]["behavioral_events"].time_series
            )

        with pynwb.NWBHDF5IO(rec_to_nwb_file, "r", load_namespaces=True) as io2:
            old_nwbfile = io2.read()
            for old_dio in old_nwbfile.processing["behavior"][
                "behavioral_events"
            ].time_series.values():
                current_dio = read_nwbfile.processing["behavior"]["behavioral_events"][
                    old_dio.name
                ]
                # check that timeseries match
                np.testing.assert_array_equal(current_dio.data, old_dio.data)
                assert np.allclose(
                    current_dio.timestamps[:],
                    old_dio.timestamps[:],
                    rtol=0,
                    atol=1.0 / 30000,
                )
                # unit is now "N/A" and the description records the header channel
                # id + input flag (#116, #117), so neither still matches the old
                # rec_to_nwb reference file.
                assert current_dio.unit == "N/A"
                assert ", input=" in current_dio.description

    os.remove(filename)


def test_add_dios_description_and_unit():
    # #116/#117: each DIO description carries the specific header channel id and
    # the input flag with its meaning, and the unit is "N/A".
    metadata_path = data_path / "20230622_sample_metadata.yml"
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    add_dios(nwbfile, [data_path / "20230622_sample_01_a1.rec"], metadata)

    events = nwbfile.processing["behavior"]["behavioral_events"]
    assert events["Light_1"].description == "ECU_Din1, input=1 (digital input)"
    assert events["Light_2"].description == "ECU_Din2, input=1 (digital input)"
    assert events["Poke_1"].description == "ECU_Dout2, input=0 (digital output)"
    assert all(ts.unit == "N/A" for ts in events.time_series.values())
    # the human-readable comments from the YAML are preserved, defaulting to
    # "no comments" when the field is absent (the common case in real metadata)
    assert events["Light_1"].comments == "Indicator for reward delivery"
    assert events["Light_2"].comments == "no comments"


def test_add_dios_without_behavioral_events():
    # the schema allows a session with no DIO events
    metadata_path = data_path / "20230622_sample_metadata.yml"
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    metadata["behavioral_events"] = []
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    add_dios(nwbfile, [data_path / "20230622_sample_01_a1.rec"], metadata)

    events = nwbfile.processing["behavior"]["behavioral_events"]
    assert len(events.time_series) == 0


def test_add_dios_reads_each_file_once_and_keeps_channel_names(monkeypatch):
    metadata_path = data_path / "20230622_sample_metadata.yml"
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    # channels with different histories, so that data under the wrong name shows
    metadata["behavioral_events"] = [
        {"description": "Din13", "name": "busy"},
        {"description": "Din2", "name": "light"},
        {"description": "Dout3", "name": "starts_high"},
        {"description": "Din1", "name": "quiet"},
    ]
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    recfile = data_path / "20230622_sample_01_a1.rec"
    channel_ids = ["ECU_Din13", "ECU_Din2", "ECU_Dout3", "ECU_Din1"]
    reader = SpikeGadgetsRawIO(filename=str(recfile))
    reader.parse_header()
    expected = {
        event["name"]: reader.get_digitalsignal("ECU_digital", channel_id)
        for event, channel_id in zip(
            metadata["behavioral_events"], channel_ids, strict=True
        )
    }
    histories = [tuple(states) for _, states in expected.values()]
    assert len(set(histories)) == len(histories)

    calls = []
    get_digitalsignals = SpikeGadgetsRawIO.get_digitalsignals

    def counting_get_digitalsignals(self, stream_id, channel_ids):
        calls.append((stream_id, list(channel_ids)))
        return get_digitalsignals(self, stream_id, channel_ids)

    monkeypatch.setattr(
        SpikeGadgetsRawIO, "get_digitalsignals", counting_get_digitalsignals
    )

    add_dios(nwbfile, [recfile], metadata)

    # one read of the file, for all the channels
    assert calls == [("ECU_digital", channel_ids)]
    events = nwbfile.processing["behavior"]["behavioral_events"]
    for name, (timestamps, states) in expected.items():
        np.testing.assert_array_equal(events[name].data, states)
        np.testing.assert_array_equal(events[name].timestamps, timestamps)


SAMPLE_REC_FILES = [
    data_path / "20230622_sample_01_a1.rec",
    data_path / "20230622_sample_02_a1.rec",
]


@functools.cache
def sample_metadata() -> dict:
    """The sample metadata, loaded once: validating it against the schema is slow."""
    metadata, _ = convert_yaml.load_metadata(
        data_path / "20230622_sample_metadata.yml", []
    )
    return metadata


def dio_series(recfile, **kwargs) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Times and states of each DIO series add_dios makes for the sample metadata."""
    metadata = copy.deepcopy(sample_metadata())
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    add_dios(nwbfile, recfile, metadata, **kwargs)
    events = nwbfile.processing["behavior"]["behavioral_events"]
    series = {
        name: (np.asarray(dio.timestamps), np.asarray(dio.data))
        for name, dio in events.time_series.items()
    }
    # more than the first state of each channel in each file
    assert sum(len(states) for _, states in series.values()) > 2 * len(series) * len(
        recfile
    )
    return series


def assert_same_series(actual, expected):
    assert actual.keys() == expected.keys()
    for name, (timestamps, states) in expected.items():
        np.testing.assert_array_equal(actual[name][0], timestamps)
        np.testing.assert_array_equal(actual[name][1], states)


def remove_system_clock(monkeypatch, file_name: str | None = None) -> None:
    """Read `file_name`, or every rec file, as if it had no system clock column."""
    parse_header = SpikeGadgetsRawIO._parse_header

    def parse_header_without_system_clock(self):
        parse_header(self)
        if file_name is None or Path(self.filename).name == file_name:
            self.sysClock_byte = False

    monkeypatch.setattr(
        SpikeGadgetsRawIO, "_parse_header", parse_header_without_system_clock
    )


@pytest.mark.parametrize(
    "file_without_clock", ["none", "all", *(f.name for f in SAMPLE_REC_FILES)]
)
def test_add_dios_times_are_those_of_the_packets(monkeypatch, file_without_clock):
    """Each file is timed by its system clock if it has one, as when read alone."""
    if file_without_clock != "none":
        remove_system_clock(
            monkeypatch, None if file_without_clock == "all" else file_without_clock
        )
    first_state_times, packet_times = [], []
    for file in SAMPLE_REC_FILES:
        io = SpikeGadgetsRawIO(filename=str(file))
        io.parse_header()
        method = "get_regressed_systime"
        if not io.sysClock_byte:
            method = "get_systime_from_trodes_timestamps"
        packet_times.append(getattr(io, method)(0, None))
        first_state_times.append(packet_times[-1][0])

    for times, _ in dio_series(SAMPLE_REC_FILES).values():
        assert np.all(np.isin(first_state_times, times))
        assert np.all(np.isin(times, np.concatenate(packet_times)))


def test_add_dios_reads_the_files_at_the_same_time(monkeypatch):
    expected = dio_series(SAMPLE_REC_FILES)
    # passes only when both files are being read at once
    both_reading = threading.Barrier(len(SAMPLE_REC_FILES), timeout=5)
    get_digitalsignals = SpikeGadgetsRawIO.get_digitalsignals

    def waiting_get_digitalsignals(self, *args, **kwargs):
        both_reading.wait()
        return get_digitalsignals(self, *args, **kwargs)

    monkeypatch.setattr(
        SpikeGadgetsRawIO, "get_digitalsignals", waiting_get_digitalsignals
    )

    actual = dio_series(SAMPLE_REC_FILES)

    assert_same_series(actual, expected)


def test_add_dios_from_packet_headers():
    """The DIO data taken from headers in memory equal those read from the files."""
    recfile = [
        data_path / "20230622_sample_01_a1.rec",
        data_path / "20230622_sample_02_a1.rec",
    ]
    session = RecFileDataChunkIterator(
        [str(path) for path in recfile], stream_id="trodes", keep_packet_headers=True
    )
    metadata, _ = convert_yaml.load_metadata(
        data_path / "20230622_sample_metadata.yml", [data_path / "tetrode_12.5.yml"]
    )
    series = []
    for packet_clocks in [None, session.packet_clocks]:
        nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
        add_dios(
            nwbfile,
            recfile,
            metadata,
            packet_clocks=packet_clocks,
        )
        events = nwbfile.processing["behavior"]["behavioral_events"]
        series.append(events.time_series)

    from_files, in_memory = series
    assert from_files.keys() == in_memory.keys()
    for name in from_files:
        np.testing.assert_array_equal(in_memory[name].data, from_files[name].data)
        np.testing.assert_array_equal(
            in_memory[name].timestamps, from_files[name].timestamps
        )
