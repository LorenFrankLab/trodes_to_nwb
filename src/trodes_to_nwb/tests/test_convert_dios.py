import logging
import os
import re
from xml.etree import ElementTree

import numpy as np
import pynwb
import pytest

from trodes_to_nwb import convert_yaml
from trodes_to_nwb.convert_dios import add_dios
from trodes_to_nwb.spike_gadgets_raw_io import DioBitCorrection, SpikeGadgetsRawIO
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


# --- ECU channels the header maps onto another channel's bit (#282) ---

ECU_DIO_REC_FILE = data_path / "20230622_sample_01_a1.rec"
N_ECU_DIO_PACKETS = 300
# Two on/off patterns over the packets: P on the true bit of the moved
# channel, Q on the bit the header gives it. Din1 carries P and Din2 carries
# Q in every test header, as references.
PATTERN_P = np.zeros(N_ECU_DIO_PACKETS, dtype=bool)
PATTERN_P[150:200] = PATTERN_P[250:260] = True
PATTERN_Q = np.zeros(N_ECU_DIO_PACKETS, dtype=bool)
PATTERN_Q[50:100] = True
# the initial state, then the state after each edge, as get_digitalsignal gives
STATES_P = [0, 1, 0, 1, 0]
STATES_Q = [0, 1, 0]


@pytest.fixture(scope="module")
def ecu_dio_source():
    """Header text, packets and ECU byte offset of a real Trodes 2.4.0 file.

    The header has the layout-A ECU mapping: ``ECU_Dout25`` on
    ``ECU_Dout17``'s bit (startByte 6, bit 0), with startByte 7 bit 0
    unmapped.
    """
    if not ECU_DIO_REC_FILE.exists():
        pytest.skip(f"Test data file not found: {ECU_DIO_REC_FILE}")
    with open(ECU_DIO_REC_FILE, "rb") as f:
        head = f.read(2_000_000)
    end = head.index(b"</Configuration>") + len(b"</Configuration>")
    end = head.index(b"\n", end) + 1  # the header ends with its line
    header = head[:end].decode("utf8")
    assert _ecu_position(header, "ECU_Dout17") == (6, 0)
    assert _ecu_position(header, "ECU_Dout25") == (6, 0)

    io = SpikeGadgetsRawIO(filename=str(ECU_DIO_REC_FILE))
    io._parse_header()
    packet_size = io._raw_memmap.shape[1]
    ecu_offset = _mask_positions(io)["ECU_Din1"][0]  # Din1 is at ECU byte 0
    with open(ECU_DIO_REC_FILE, "rb") as f:
        f.seek(end)
        packets = np.frombuffer(
            f.read(packet_size * N_ECU_DIO_PACKETS), dtype=np.uint8
        ).reshape(N_ECU_DIO_PACKETS, packet_size)
    return header, packets, ecu_offset


def _ecu_channel_pattern(channel_id: str) -> str:
    return rf'<Channel [^>]*id="{channel_id}"[^>]*/>'


def _ecu_position(header: str, channel_id: str) -> tuple[int, int]:
    (channel,) = re.findall(_ecu_channel_pattern(channel_id), header)
    return (
        int(re.search(r'startByte="(\d+)"', channel).group(1)),
        int(re.search(r'bit="(\d+)"', channel).group(1)),
    )


def _move(header: str, channel_id: str, start_byte: int, bit: int) -> str:
    """Set the header's startByte and bit of one channel."""

    def replace(match):
        channel = re.sub(r'startByte="\d+"', f'startByte="{start_byte}"', match[0])
        return re.sub(r'bit="\d+"', f'bit="{bit}"', channel)

    header, n = re.subn(_ecu_channel_pattern(channel_id), replace, header)
    assert n == 1
    return header


def _write_ecu_dio_rec(path, header, packets, ecu_offset, patterns):
    """Write a .rec file with ECU bytes 0-7 zero except for `patterns`.

    `patterns` maps ECU ``(startByte, bit)`` to a bool array over packets.
    """
    packets = packets.copy()
    packets[:, ecu_offset : ecu_offset + 8] = 0
    for (start_byte, bit), pattern in patterns.items():
        packets[:, ecu_offset + start_byte] |= pattern.astype(np.uint8) << bit
    path.write_bytes(header.encode("utf8") + packets.tobytes())
    return path


def _mask_positions(io: SpikeGadgetsRawIO) -> dict[str, tuple[int, int]]:
    """``{channel id: (packet byte, bit)}`` the reader reads ECU channels from."""
    stream = "ECU_digital"
    positions = {}
    for channel_id, byte_mask, bit_mask in zip(
        io._mask_channels_ids[stream],
        io._mask_channels_bytes[stream],
        io._mask_channels_bits[stream],
        strict=True,
    ):
        (byte,) = np.flatnonzero(byte_mask)
        (flipped_bit,) = np.flatnonzero(bit_mask)
        positions[channel_id] = (int(byte), 7 - int(flipped_bit))
    return positions


def _header_positions(header: str, ecu_offset: int) -> dict[str, tuple[int, int]]:
    """``{channel id: (packet byte, bit)}`` of the ECU channels in the header."""
    hardware = ElementTree.fromstring(header[header.index("<Configuration") :]).find(
        "HardwareConfiguration"
    )
    (ecu,) = [device for device in hardware if device.attrib["name"] == "ECU"]
    return {
        channel.attrib["id"]: (
            ecu_offset + int(channel.attrib["startByte"]),
            int(channel.attrib["bit"]),
        )
        for channel in ecu
        if channel.attrib["dataType"] == "digital"
    }


def _read(io: SpikeGadgetsRawIO, channel_id: str) -> tuple[np.ndarray, np.ndarray]:
    return io.get_digitalsignal("ECU_digital", channel_id)


def _assert_same_signal(io, channel_id, reference_id, expected_states):
    """`channel_id` reads the same edges as `reference_id`."""
    times, states = _read(io, channel_id)
    reference_times, reference_states = _read(io, reference_id)
    np.testing.assert_array_equal(states, expected_states)
    np.testing.assert_array_equal(states, reference_states)
    np.testing.assert_array_equal(times, reference_times)


def _ecu_warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "ECU digital" in r.getMessage()]


@pytest.mark.parametrize(
    "layout, prefix, moved, shared_with, header_position, true_position",
    [
        # layout A: Dout25 on Dout17's bit, startByte 7 bit 0 unmapped
        ("A", "ECU_", "Dout25", "Dout17", (6, 0), (7, 0)),
        # Trodes 1.x ids have no "ECU_" prefix
        ("A", "", "Dout25", "Dout17", (6, 0), (7, 0)),
        # layout C: Dout32 on Dout31's bit, startByte 7 bit 7 unmapped
        ("C", "ECU_", "Dout32", "Dout31", (7, 6), (7, 7)),
        # Din25 on Din17's bit, startByte 3 bit 0 unmapped
        ("Din", "ECU_", "Din25", "Din17", (2, 0), (3, 0)),
    ],
    ids=["layout_A", "layout_A_unprefixed_ids", "layout_C", "din25_on_din17"],
)
def test_ecu_dio_shared_bit_read_from_hardware_bit(
    ecu_dio_source,
    tmp_path,
    caplog,
    layout,
    prefix,
    moved,
    shared_with,
    header_position,
    true_position,
):
    """A channel on another channel's bit is read from its hardware bit."""
    header, packets, ecu_offset = ecu_dio_source
    if layout != "A":
        header = _move(header, "ECU_Dout25", 7, 0)  # fix layout A
        header = _move(header, f"ECU_{moved}", *header_position)
    if prefix == "":
        header = header.replace('id="ECU_D', 'id="D')
    moved, shared_with = prefix + moved, prefix + shared_with
    assert _ecu_position(header, moved) == header_position
    assert _ecu_position(header, shared_with) == header_position

    path = _write_ecu_dio_rec(
        tmp_path / "shared_bit.rec",
        header,
        packets,
        ecu_offset,
        {
            (0, 0): PATTERN_P,
            (0, 1): PATTERN_Q,
            true_position: PATTERN_P,
            header_position: PATTERN_Q,
        },
    )
    io = SpikeGadgetsRawIO(filename=str(path))
    with caplog.at_level(logging.INFO, logger="convert"):
        io._parse_header()

    assert io.dio_bit_corrections == {
        moved: DioBitCorrection(header_position, true_position, shared_with)
    }
    _assert_same_signal(io, moved, f"{prefix}Din1", STATES_P)
    _assert_same_signal(io, shared_with, f"{prefix}Din2", STATES_Q)
    # every other channel is read where the header puts it
    expected = _header_positions(header, ecu_offset)
    expected[moved] = (ecu_offset + true_position[0], true_position[1])
    assert _mask_positions(io) == expected
    # logged at info level, not as a warning
    assert [r.levelno for r in caplog.records if "ECU digital" in r.getMessage()] == [
        logging.INFO
    ]
    assert _ecu_warnings(caplog) == [
        f"{path}: ECU digital channel {moved} is mapped to startByte "
        f"{header_position[0]} bit {header_position[1]}, the bit of "
        f"{shared_with}; reading it from its hardware position startByte "
        f"{true_position[0]} bit {true_position[1]} instead (#282)."
    ]


def _assert_header_mapping_kept(io, header, ecu_offset):
    assert io.dio_bit_corrections == {}
    assert _mask_positions(io) == _header_positions(header, ecu_offset)


def test_ecu_dio_correct_mapping_unchanged(ecu_dio_source, tmp_path, caplog):
    """A header without shared bits (Trodes 2.6.0+ profile) is read as mapped."""
    header, packets, ecu_offset = ecu_dio_source
    header = _move(header, "ECU_Dout25", 7, 0)
    path = _write_ecu_dio_rec(
        tmp_path / "correct.rec",
        header,
        packets,
        ecu_offset,
        {(0, 0): PATTERN_P, (0, 1): PATTERN_Q, (7, 0): PATTERN_P, (6, 0): PATTERN_Q},
    )
    io = SpikeGadgetsRawIO(filename=str(path))
    with caplog.at_level(logging.WARNING, logger="convert"):
        io._parse_header()
    _assert_header_mapping_kept(io, header, ecu_offset)
    _assert_same_signal(io, "ECU_Dout25", "ECU_Din1", STATES_P)
    _assert_same_signal(io, "ECU_Dout17", "ECU_Din2", STATES_Q)
    assert _ecu_warnings(caplog) == []


def test_ecu_dio_trodes_2_6_header_unchanged(caplog):
    """A real Trodes 2.6.1 header, with Dout25 at startByte 7, is read as mapped."""
    path = data_path / "behavior_only.rec"
    if not path.exists():
        pytest.skip(f"Test data file not found: {path}")
    with open(path, "rb") as f:
        head = f.read(2_000_000)
    header = head[: head.index(b"</Configuration>")].decode("utf8")
    assert _ecu_position(header, "ECU_Dout25") == (7, 0)
    io = SpikeGadgetsRawIO(filename=str(path))
    with caplog.at_level(logging.WARNING, logger="convert"):
        io._parse_header()
    ecu_offset = _mask_positions(io)["ECU_Din1"][0]
    _assert_header_mapping_kept(io, header + "</Configuration>", ecu_offset)
    assert _ecu_warnings(caplog) == []


@pytest.mark.parametrize(
    "rename, move, warning",
    [
        (
            {},
            ("ECU_Dout26", 7, 0),  # onto Dout25's true bit
            "ECU digital channel ECU_Dout25 is mapped to startByte 6 bit 0, the "
            "bit of ECU_Dout17, but its hardware position startByte 7 bit 0 is "
            "used by another channel; keeping the header mapping, so both hold "
            "the same data (#282).",
        ),
        (
            {"ECU_Dout25": "ECU_Lick"},
            None,
            "ECU digital channel ECU_Lick is mapped to startByte 6 bit 0, the "
            "bit of ECU_Dout17, but its id is not [ECU_]DinN or [ECU_]DoutN; "
            "keeping the header mapping, so both hold the same data (#282).",
        ),
        (
            {"ECU_Dout17": "ECU_Lick"},
            None,
            "ECU digital channels ECU_Lick, ECU_Dout25 share startByte 6 bit 0 "
            "and none of them is at its hardware position; keeping the header "
            "mapping, so they hold the same data (#282).",
        ),
    ],
    ids=["true_bit_used", "moved_id_not_dio_name", "no_channel_at_its_bit"],
)
def test_ecu_dio_unresolvable_shared_bit_keeps_header(
    ecu_dio_source, tmp_path, caplog, rename, move, warning
):
    """A shared bit the hardware layout cannot resolve keeps the header mapping."""
    header, packets, ecu_offset = ecu_dio_source  # layout A
    for old_id, new_id in rename.items():
        header = header.replace(f'id="{old_id}"', f'id="{new_id}"')
    if move is not None:
        header = _move(header, *move)
    path = _write_ecu_dio_rec(
        tmp_path / "unresolvable.rec",
        header,
        packets,
        ecu_offset,
        {(0, 0): PATTERN_P, (0, 1): PATTERN_Q, (7, 0): PATTERN_P, (6, 0): PATTERN_Q},
    )
    io = SpikeGadgetsRawIO(filename=str(path))
    with caplog.at_level(logging.WARNING, logger="convert"):
        io._parse_header()
    _assert_header_mapping_kept(io, header, ecu_offset)
    channel_25 = rename.get("ECU_Dout25", "ECU_Dout25")
    _assert_same_signal(io, channel_25, "ECU_Din2", STATES_Q)  # Dout17's bit
    assert _ecu_warnings(caplog) == [f"{path}: {warning}"]


def test_add_dios_describes_corrected_channel(ecu_dio_source, tmp_path, caplog):
    """The NWB series of a corrected channel holds its true bit and says so."""
    header, packets, ecu_offset = ecu_dio_source
    path = _write_ecu_dio_rec(
        tmp_path / "layout_a.rec",
        header,
        packets,
        ecu_offset,
        {(0, 0): PATTERN_P, (0, 1): PATTERN_Q, (7, 0): PATTERN_P, (6, 0): PATTERN_Q},
    )
    metadata, _ = convert_yaml.load_metadata(
        data_path / "20230622_sample_metadata.yml", []
    )
    metadata["behavioral_events"] = [
        {"description": channel, "name": channel.lower()}
        for channel in ("Din1", "Din2", "Dout17", "Dout25")
    ]
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    with caplog.at_level(logging.WARNING, logger="convert"):
        add_dios(nwbfile, [path], metadata)

    # one warning, for the converted channel that was corrected
    assert [r.getMessage() for r in caplog.records if "#282" in r.getMessage()] == [
        "DIO channel ECU_Dout25: the .rec header maps it to ECU_Dout17's bit "
        "(startByte 6, bit 0), so it was read from its hardware bit (startByte 7, "
        "bit 0) (#282)."
    ]
    events = nwbfile.processing["behavior"]["behavioral_events"]
    assert events["dout25"].description == (
        "ECU_Dout25, input=0 (digital output); the .rec header maps it to "
        "ECU_Dout17's bit (startByte 6, bit 0), so it was read from its "
        "hardware bit (startByte 7, bit 0) (#282)"
    )
    assert events["dout17"].description == "ECU_Dout17, input=0 (digital output)"
    for channel, reference in (("dout25", "din1"), ("dout17", "din2")):
        np.testing.assert_array_equal(
            events[channel].data[:], events[reference].data[:]
        )
        np.testing.assert_array_equal(
            events[channel].timestamps[:], events[reference].timestamps[:]
        )
    assert not np.array_equal(events["dout25"].data[:], events["dout17"].data[:])


@pytest.mark.parametrize("prefix", ["ECU_", ""])
@pytest.mark.parametrize("shared_file", [0, 1])
def test_add_dios_files_with_different_headers(
    ecu_dio_source, tmp_path, shared_file, prefix
):
    """Two files of a session, only one of them with Dout25 on Dout17's bit."""
    header, packets, ecu_offset = ecu_dio_source
    headers = [_move(header, "ECU_Dout25", 7, 0)] * 2
    headers[shared_file] = header
    paths = [
        _write_ecu_dio_rec(
            tmp_path / f"{i}.rec",
            text.replace('id="ECU_D', f'id="{prefix}D'),
            packets,
            ecu_offset,
            {(7, 0): PATTERN_P, (6, 0): PATTERN_Q},
        )
        for i, text in enumerate(headers)
    ]
    metadata, _ = convert_yaml.load_metadata(
        data_path / "20230622_sample_metadata.yml", []
    )
    metadata["behavioral_events"] = [
        {"description": channel, "name": channel} for channel in ("Dout17", "Dout25")
    ]
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    add_dios(nwbfile, paths, metadata)

    events = nwbfile.processing["behavior"]["behavioral_events"]
    np.testing.assert_array_equal(events["Dout25"].data[:], STATES_P * 2)
    np.testing.assert_array_equal(events["Dout17"].data[:], STATES_Q * 2)
    assert (
        f"the .rec header of 1 of the 2 files maps it to {prefix}Dout17's bit"
        in events["Dout25"].description
    )
    assert "#282" not in events["Dout17"].description


def test_ecu_dio_two_shared_bits(ecu_dio_source, tmp_path):
    """A header with two shared bits: Din25 on Din17's, Dout25 on Dout17's."""
    header, packets, ecu_offset = ecu_dio_source
    path = _write_ecu_dio_rec(
        tmp_path / "two.rec",
        _move(header, "ECU_Din25", 2, 0),
        packets,
        ecu_offset,
        {(3, 0): PATTERN_P, (2, 0): PATTERN_Q, (7, 0): PATTERN_P, (6, 0): PATTERN_Q},
    )
    io = SpikeGadgetsRawIO(filename=str(path))
    io._parse_header()
    for line in ("Din", "Dout"):
        np.testing.assert_array_equal(_read(io, f"ECU_{line}25")[1], STATES_P)
        np.testing.assert_array_equal(_read(io, f"ECU_{line}17")[1], STATES_Q)
