import logging
from xml.etree import ElementTree

from ndx_franklab_novela import HeaderDevice
import pytest

from trodes_to_nwb import convert, convert_rec_header, convert_yaml
from trodes_to_nwb.tests.utils import data_path


def default_test_xml_tree() -> ElementTree:
    """Function to return a default xml tree for intial nwb generation

    Returns
    -------
    ElementTree
        root xml tree for intial nwb generation
    """
    trodesconf_file = data_path / "20230622_sample_01_a1.rec"
    # "reconfig_probeDevice.trodesconf"
    rec_header = convert_rec_header.read_header(trodesconf_file)
    return rec_header


def test_add_header_device():
    # Set up test data
    metadata_path = data_path / "20230622_sample_metadata.yml"
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    recfile = data_path / "20230622_sample_01_a1.rec"

    # Call the function to be tested
    convert_rec_header.add_header_device(
        nwbfile, convert_rec_header.read_header(recfile)
    )

    # Perform assertions to check the results
    # Check if the device was added correctly
    assert "header_device" in nwbfile.devices
    header_device = nwbfile.devices["header_device"]
    assert isinstance(header_device, HeaderDevice)

    # Check if the device attributes were set correctly
    assert header_device.headstage_serial == "01504 00126"
    assert header_device.headstage_smart_ref_on == "0"
    assert header_device.realtime_mode == "0"
    assert header_device.headstage_auto_settle_on == "0"
    assert header_device.timestamp_at_creation == "51493215"
    assert header_device.controller_firmware_version == "3.18"
    assert header_device.controller_serial == "65535 65535"
    assert header_device.save_displayed_chan_only == "1"
    assert header_device.headstage_firmware_version == "4.4"
    assert header_device.qt_version == "6.2.2"
    assert header_device.compile_date == "May 24 2023"
    assert header_device.compile_time == "10:59:15"
    assert header_device.file_prefix == ""
    assert header_device.headstage_gyro_sensor_on == "1"
    assert header_device.headstage_mag_sensor_on == "0"
    assert header_device.trodes_version == "2.4.0"
    assert header_device.headstage_accel_sensor_on == "1"
    assert header_device.commit_head == "heads/Release_2.4.0-0-g499429f3"
    assert header_device.system_time_at_creation == "       1687474797888"
    assert header_device.file_path == ""

    # Check if error raised if improper header file is passed
    recfile = data_path / "bad_header.trodesconf"
    with pytest.raises(
        ValueError,
        match="SpikeGadgets: the xml header does not contain '</Configuration>'",
    ):
        convert_rec_header.read_header(recfile)


def test_detect_ptp():
    convert.setup_logger("convert", "testing.log")
    assert convert_rec_header.detect_ptp_from_header(default_test_xml_tree())


def test_validate_yaml_header_electrode_map():
    # get metadata and rec_header
    metadata_path = data_path / "20230622_sample_metadata.yml"
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    recfile = data_path / "20230622_sample_01_a1.rec"
    rec_header = convert_rec_header.read_header(recfile)

    # correct matching
    convert_rec_header.validate_yaml_header_electrode_map(
        metadata, rec_header.find("SpikeConfiguration")
    )

    # check if error is raised when there is extra channel map
    new_map_entry = metadata["ntrode_electrode_group_channel_map"][0].copy()
    new_map_entry["ntrode_id"] = 33
    new_map_entry["electrode_group_id"] = 32
    metadata["ntrode_electrode_group_channel_map"].append(new_map_entry)
    with pytest.raises(IndexError, match="Ntrode count mismatch"):
        convert_rec_header.validate_yaml_header_electrode_map(
            metadata, rec_header.find("SpikeConfiguration")
        )
    # check if error is raised when there is missing channel map
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    metadata["ntrode_electrode_group_channel_map"].pop(0)
    with pytest.raises(
        KeyError, match="ntrode 1 is present in the rec/reconfig header"
    ):
        convert_rec_header.validate_yaml_header_electrode_map(
            metadata, rec_header.find("SpikeConfiguration")
        )
    # check if error is raised when channel map has wrong number of channels
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    metadata["ntrode_electrode_group_channel_map"][0]["map"]["4"] = 4
    with pytest.raises(
        ValueError,
        match="Channel count mismatch for ntrode 1",
    ):
        convert_rec_header.validate_yaml_header_electrode_map(
            metadata, rec_header.find("SpikeConfiguration")
        )


# 32 tetrodes -> 4 probes of 8 tetrodes (32 channels) each.
PROBE_GROUPS = convert_rec_header.group_ntrodes_uniformly(32, 8)


@pytest.fixture(scope="module")
def probe_reconfig_metadata() -> dict:
    """ProbeReconfig session metadata, shared read-only across tests."""
    metadata, _ = convert_yaml.load_metadata(
        data_path / "20230622_sample_metadataProbeReconfig.yml", []
    )
    return metadata


def _hwchans(ntrode):
    return [channel.attrib["hwChan"] for channel in ntrode]


def _refs(ntrode):
    return ntrode.attrib.get("refNTrodeID"), ntrode.attrib.get("refChan")


def _assert_ntrodes_equal(produced, expected):
    """Assert every SpikeNTrode and SpikeChannel attribute matches, in order."""
    for got, want in zip(produced, expected, strict=True):
        assert got.attrib == want.attrib
        assert [ch.attrib for ch in got] == [ch.attrib for ch in want]


def test_generate_reconfig_header_reproduces_handmade_reconfig():
    """Merging tetrodes into probes reproduces the hand-made reconfig exactly."""
    raw = default_test_xml_tree()

    new_header = convert_rec_header.generate_reconfig_header(raw, PROBE_GROUPS)
    new_ntrodes = list(new_header.find("SpikeConfiguration"))

    assert [nt.attrib["id"] for nt in new_ntrodes] == ["1", "2", "3", "4"]
    assert all(len(nt) == 32 for nt in new_ntrodes)
    handmade = convert_rec_header.read_header(
        data_path / "reconfig_probeDevice.trodesconf"
    )
    _assert_ntrodes_equal(new_ntrodes, handmade.find("SpikeConfiguration"))
    # The input header must not be mutated.
    assert len(list(raw.find("SpikeConfiguration"))) == 32


def test_generate_reconfig_header_supports_differing_contact_counts():
    """Merged ntrodes may have different channel counts."""
    raw = default_test_xml_tree()
    raw_ntrodes = list(raw.find("SpikeConfiguration"))
    # Unequal groups: sizes 4, 12, 12, 4 tetrodes -> 16, 48, 48, 16 channels
    ntrode_groups = [
        list(range(1, 5)),
        list(range(5, 17)),
        list(range(17, 29)),
        list(range(29, 33)),
    ]

    new_ntrodes = list(
        convert_rec_header.generate_reconfig_header(raw, ntrode_groups).find(
            "SpikeConfiguration"
        )
    )

    assert [len(nt) for nt in new_ntrodes] == [16, 48, 48, 16]
    # Each merged ntrode is the in-order concatenation of its source ntrodes.
    for produced, group in zip(new_ntrodes, ntrode_groups, strict=True):
        expected = [h for src in group for h in _hwchans(raw_ntrodes[src - 1])]
        assert _hwchans(produced) == expected


def _j16_header() -> ElementTree.Element:
    """Header whose ntrode ids are not contiguous: 1-24, then 33-96."""
    return convert_rec_header.read_header(data_path / "20210710_j16_02_r1.rec")


def test_generate_reconfig_header_identity_grouping_keeps_ids():
    """Single-ntrode groups keep their source id, so an identity grouping of
    j16 (ids 1-24, 33-96) reproduces its SpikeConfiguration exactly."""
    raw = _j16_header()
    source = list(raw.find("SpikeConfiguration"))
    groups = [[int(nt.attrib["id"])] for nt in source]

    produced = list(
        convert_rec_header.generate_reconfig_header(raw, groups).find(
            "SpikeConfiguration"
        )
    )

    assert len(produced) == len(source) == 88
    _assert_ntrodes_equal(produced, source)


def test_generate_reconfig_header_merged_ids_fill_lowest_free_ids():
    """Merged groups take, in order, the lowest ids no kept ntrode uses: on j16,
    shanks merged from 33-96 next to kept tetrodes 1-24 get ids 25-32."""
    raw = _j16_header()
    shanks = [list(range(start, start + 8)) for start in range(33, 97, 8)]
    tetrodes = [[i] for i in range(1, 25)]

    new_ntrodes = list(
        convert_rec_header.generate_reconfig_header(raw, shanks + tetrodes).find(
            "SpikeConfiguration"
        )
    )

    ids = [nt.attrib["id"] for nt in new_ntrodes]
    assert ids == [str(i) for i in range(25, 33)] + [str(i) for i in range(1, 25)]
    assert [len(nt) for nt in new_ntrodes] == [32] * 8 + [4] * 24
    # Every j16 ntrode references ntrode 3 (a kept tetrode), channel 1.
    assert {_refs(nt) for nt in new_ntrodes} == {("3", "1")}


def test_write_reconfig_trodesconf_roundtrips_into_converter_maps(
    tmp_path, probe_reconfig_metadata
):
    """A written reconfig .trodesconf, read back as create_nwbs reads one, keeps
    the other header sections, validates, and gives the same hardware and
    reference maps as the hand-made reconfig header."""
    out_path = tmp_path / "generated_reconfig.trodesconf"
    convert_rec_header.write_reconfig_trodesconf(
        data_path / "20230622_sample_01_a1.rec", out_path, PROBE_GROUPS
    )

    reread = convert_rec_header.read_header(out_path)
    spike_config = reread.find("SpikeConfiguration")
    assert len(list(spike_config)) == 4
    # GlobalConfiguration in particular is required by add_header_device.
    assert reread.find("GlobalConfiguration") is not None
    assert {child.tag for child in default_test_xml_tree()} == {
        child.tag for child in reread
    }

    handmade = convert_rec_header.read_header(
        data_path / "reconfig_probeDevice.trodesconf"
    ).find("SpikeConfiguration")
    metadata = probe_reconfig_metadata
    convert_rec_header.validate_yaml_header_electrode_map(metadata, spike_config)
    assert convert_rec_header.make_hw_channel_map(
        metadata, spike_config
    ) == convert_rec_header.make_hw_channel_map(metadata, handmade)
    assert convert_rec_header.make_ref_electrode_map(
        metadata, spike_config
    ) == convert_rec_header.make_ref_electrode_map(metadata, handmade)


@pytest.mark.parametrize(
    ("ntrode_groups", "error", "match"),
    [
        ([[1, 2]], ValueError, "not assigned"),
        ([[1], [1]], ValueError, "more than one"),
        ([[999]], KeyError, "not present"),
    ],
)
def test_write_reconfig_trodesconf_errors_name_source_file(
    tmp_path, ntrode_groups, error, match
):
    """Errors from write_reconfig_trodesconf name the source file."""
    source = data_path / "20230622_sample_01_a1.rec"
    with pytest.raises(error) as excinfo:
        convert_rec_header.write_reconfig_trodesconf(
            source, tmp_path / "out.trodesconf", ntrode_groups
        )
    assert str(source) in str(excinfo.value)
    assert match in str(excinfo.value)


def test_write_reconfig_trodesconf_out_of_range_refChan_warns_naming_file(
    tmp_path, caplog
):
    """An out-of-range refChan read from a file is warned about, naming the
    file, the ntrode and the header's reference."""
    raw = default_test_xml_tree()
    first = list(raw.find("SpikeConfiguration"))[0]
    first.attrib["refOn"] = "1"
    first.attrib["refNTrodeID"] = "2"
    first.attrib["refChan"] = "5"  # ntrode 2 has 4 channels
    source = tmp_path / "bad_refchan.trodesconf"
    ElementTree.ElementTree(raw).write(source, encoding="unicode")

    with caplog.at_level(logging.WARNING, logger="convert"):
        convert_rec_header.write_reconfig_trodesconf(
            source, tmp_path / "out.trodesconf", PROBE_GROUPS
        )
    # apart from the warning that the merged ntrodes have different references
    warnings = [
        message
        for message in (r.getMessage() for r in caplog.records)
        if "have different references" not in message
    ]
    assert len(warnings) == 1
    assert str(source) in warnings[0]
    assert "source ntrode 1 (refNTrodeID 2, refChan 5" in warnings[0]


def test_group_ntrodes_uniformly():
    """Consecutive 1-based ids are chunked into equal groups; non-uniform or
    non-positive inputs raise."""
    assert convert_rec_header.group_ntrodes_uniformly(32, 8) == [
        list(range(1, 9)),
        list(range(9, 17)),
        list(range(17, 25)),
        list(range(25, 33)),
    ]
    assert convert_rec_header.group_ntrodes_uniformly(8, 2) == [
        [1, 2],
        [3, 4],
        [5, 6],
        [7, 8],
    ]
    assert convert_rec_header.group_ntrodes_uniformly(4, 4) == [[1, 2, 3, 4]]

    with pytest.raises(ValueError, match="not a multiple"):
        convert_rec_header.group_ntrodes_uniformly(30, 8)
    with pytest.raises(ValueError, match="positive"):
        convert_rec_header.group_ntrodes_uniformly(0, 8)


def test_generate_reconfig_header_preserves_trivial_references():
    """The common ntrode 1 / channel 1 reference survives the merge unchanged."""
    new_header = convert_rec_header.generate_reconfig_header(
        default_test_xml_tree(), PROBE_GROUPS
    )
    for nt in new_header.find("SpikeConfiguration"):
        assert _refs(nt) == ("1", "1")


def test_generate_reconfig_header_retargets_references_to_merged_numbering(
    probe_reconfig_metadata,
):
    """refNTrodeID/refChan are rewritten to the merged ntrode and channel that
    hold the referenced channel, and resolve in make_ref_electrode_map."""
    raw = default_test_xml_tree()
    # Point every source ntrode's reference at source ntrode 5, channel 3 (1-based).
    for nt in raw.find("SpikeConfiguration"):
        nt.attrib["refOn"] = "1"
        nt.attrib["refNTrodeID"] = "5"
        nt.attrib["refChan"] = "3"

    new_header = convert_rec_header.generate_reconfig_header(raw, PROBE_GROUPS)
    # Source ntrode 5 lives in merged ntrode 1 (group [1..8]); the 4 source
    # tetrodes before it contribute 16 channels, so its channel 3 becomes channel
    # 16 + 3 = 19 of merged ntrode 1.
    for nt in new_header.find("SpikeConfiguration"):
        assert _refs(nt) == ("1", "19")

    ref_map = convert_rec_header.make_ref_electrode_map(
        probe_reconfig_metadata, new_header.find("SpikeConfiguration")
    )
    assert {ref_group for ref_group, _ in ref_map.values()} == {"0"}


@pytest.mark.parametrize("ref_on", ["1", "0"])
def test_generate_reconfig_header_warns_about_different_references(ref_on, caplog):
    """A merged ntrode can hold one reference, its first source ntrode's. If the
    others have a different one, a warning names them; not if referencing is off."""
    raw = default_test_xml_tree()
    ntrodes = {nt.attrib["id"]: nt for nt in raw.find("SpikeConfiguration")}
    for nt in ntrodes.values():
        nt.attrib.update(refOn=ref_on, refNTrodeID="5", refChan="3")
    ntrodes["2"].attrib["refChan"] = "4"
    ntrodes["7"].attrib["refNTrodeID"] = "6"

    with caplog.at_level(logging.WARNING, logger="convert"):
        new_header = convert_rec_header.generate_reconfig_header(
            raw, PROBE_GROUPS, header_path="synthetic.rec"
        )

    assert _refs(new_header.find("SpikeConfiguration")[0]) == ("1", "19")
    messages = [record.getMessage() for record in caplog.records]
    if ref_on == "0":
        assert not messages
        return
    (message,) = messages
    assert "synthetic.rec" in message
    assert "ntrode 1 (refNTrodeID 5, refChan 3)" in message
    assert "2 (refNTrodeID 5, refChan 4)" in message
    assert "7 (refNTrodeID 6, refChan 3)" in message


@pytest.mark.parametrize(
    ("first_ntrode_attrib", "match"),
    [
        pytest.param(
            {"refNTrode": "5", "refNTrodeID": None},
            r"source ntrode 1\b.*refNTrode",
            id="legacy-refNTrode",
        ),
        pytest.param(
            {"refNTrode": "5", "refNTrodeID": "5"},
            r"source ntrode 1\b.*refNTrode",
            id="legacy-refNTrode-with-refNTrodeID",
        ),
    ],
)
def test_generate_reconfig_header_rejects_legacy_reference(first_ntrode_attrib, match):
    """A legacy refNTrode reference cannot be retargeted, so it raises."""
    raw = default_test_xml_tree()
    first = list(raw.find("SpikeConfiguration"))[0]
    for key, value in first_ntrode_attrib.items():
        if value is None:
            del first.attrib[key]
        else:
            first.attrib[key] = value

    with pytest.raises(ValueError, match=match):
        convert_rec_header.generate_reconfig_header(raw, PROBE_GROUPS)


# PROBE_GROUPS merges 32 tetrodes into ntrodes 1-4 of 32 channels each.
@pytest.mark.parametrize(
    ("ref_attrib", "written_ref", "reason"),
    [
        # Ntrode 99 is in neither header: written through unchanged, so
        # conversion gives -1 and records it.
        pytest.param(
            {"refNTrodeID": "99", "refChan": "1"},
            ("99", "1"),
            "ntrode 99 is not in the header",
            id="reference-to-missing-ntrode",
        ),
        # refChan 0 is invalid in any ntrode: written through unchanged.
        pytest.param(
            {"refNTrodeID": "2", "refChan": "0"},
            ("2", "0"),
            "ntrode 2 has channels 1 to 4",
            id="refChan-zero",
        ),
        # Unchanged, refNTrodeID 2 / refChan 5 would name channel 5 of merged
        # ntrode 2 (source tetrode 10, channel 1): a valid but wrong channel.
        # So the reference is dropped.
        pytest.param(
            {"refNTrodeID": "2", "refChan": "5"},
            ("0", "5"),
            "ntrode 2 has channels 1 to 4",
            id="refChan-above-range-would-resolve-wrongly",
        ),
        # Unchanged, refNTrodeID 4 would name merged ntrode 4 (source tetrodes
        # 25-32), not source ntrode 4, which is absent here. So it is dropped.
        pytest.param(
            {"refNTrodeID": "4", "refChan": "1"},
            ("0", "1"),
            "ntrode 4 is not in the header",
            id="reference-to-missing-ntrode-would-resolve-wrongly",
        ),
    ],
)
@pytest.mark.parametrize("ref_on", ["1", "0"])
def test_generate_reconfig_header_unretargetable_reference_never_resolves_wrongly(
    ref_attrib, written_ref, reason, ref_on, caplog
):
    """A reference that cannot be retargeted no longer raises. It is written
    through unchanged when it cannot resolve in the merged header either, and
    dropped (refNTrodeID 0) when it would resolve to a different channel there.
    With referencing on, one warning names the source ntrode and its header
    reference; with referencing off (refOn="0") the reference is unused, so
    there is no warning."""
    raw = default_test_xml_tree()
    spike_config = raw.find("SpikeConfiguration")
    if ref_attrib["refNTrodeID"] == "4":
        # make ntrode 4 absent: relabel it 33 (it still merges as ntrode 33)
        list(spike_config)[3].attrib["id"] = "33"
    first = list(spike_config)[0]
    first.attrib.update(ref_attrib, refOn=ref_on)
    groups = [
        [33 if (i == 4 and ref_attrib["refNTrodeID"] == "4") else i for i in group]
        for group in PROBE_GROUPS
    ]

    with caplog.at_level(logging.WARNING, logger="convert"):
        new_header = convert_rec_header.generate_reconfig_header(
            raw, groups, header_path="synthetic.rec"
        )
    merged = list(new_header.find("SpikeConfiguration"))
    assert _refs(merged[0]) == written_ref
    # the other merged ntrodes keep their retargeted ntrode 1 / channel 1
    assert all(_refs(nt) == ("1", "1") for nt in merged[1:])
    # the written reference never names an existing channel of the merged header
    channels = {nt.attrib["id"]: len(nt) for nt in merged}
    ref_id, ref_chan = written_ref
    assert not (ref_id in channels and 1 <= int(ref_chan) <= channels[ref_id])

    # apart from the warning that the merged ntrodes have different references
    warnings = [
        message
        for message in (r.getMessage() for r in caplog.records)
        if "have different references" not in message
    ]
    if ref_on == "0":
        assert not warnings
    else:
        assert len(warnings) == 1
        assert "synthetic.rec" in warnings[0]
        header_ref = (
            f"refNTrodeID {ref_attrib['refNTrodeID']}, refChan {ref_attrib['refChan']}"
        )
        assert f"source ntrode 1 ({header_ref}: {reason})" in warnings[0]


@pytest.mark.parametrize(
    ("ref_ntrode_id", "ref_ntrode"), [("-1", None), ("0", None), ("0", "2")]
)
def test_generate_reconfig_header_preserves_no_reference_sentinel(
    ref_ntrode_id, ref_ntrode, probe_reconfig_metadata
):
    """refNTrodeID <= 0 ("no reference") keeps its reference attributes
    verbatim, even next to a legacy refNTrode."""
    raw = default_test_xml_tree()
    for nt in raw.find("SpikeConfiguration"):
        nt.attrib["refNTrodeID"] = ref_ntrode_id
        nt.attrib["refChan"] = "5"
        if ref_ntrode is not None:
            nt.attrib["refNTrode"] = ref_ntrode

    new_header = convert_rec_header.generate_reconfig_header(raw, PROBE_GROUPS)
    for nt in new_header.find("SpikeConfiguration"):
        assert nt.attrib["refNTrodeID"] == ref_ntrode_id
        assert nt.attrib["refChan"] == "5"
        assert nt.attrib.get("refNTrode") == ref_ntrode

    ref_map = convert_rec_header.make_ref_electrode_map(
        probe_reconfig_metadata, new_header.find("SpikeConfiguration")
    )
    assert set(ref_map.values()) == {(-1, -1)}


@pytest.mark.parametrize(
    ("make_header", "ntrode_groups", "match"),
    [
        pytest.param(default_test_xml_tree, [], "at least one group", id="empty"),
        pytest.param(default_test_xml_tree, [[1], []], "non-empty", id="empty-group"),
        pytest.param(
            lambda: ElementTree.Element("Configuration"),
            [[1]],
            "no SpikeConfiguration",
            id="no-SpikeConfiguration",
        ),
        pytest.param(
            default_test_xml_tree,
            [[1, 2], [2, 3]],
            "more than one",
            id="ntrode-in-two-groups",
        ),
        pytest.param(
            default_test_xml_tree, [[1, 1]], "more than one", id="ntrode-twice-in-group"
        ),
        pytest.param(
            default_test_xml_tree, [[1, 2]], "not assigned", id="unassigned-ntrodes"
        ),
    ],
)
def test_generate_reconfig_header_rejects_invalid_groups(
    make_header, ntrode_groups, match
):
    """Empty or non-partition groupings, and headers without a
    SpikeConfiguration, raise ValueError."""
    with pytest.raises(ValueError, match=match):
        convert_rec_header.generate_reconfig_header(make_header(), ntrode_groups)


def _two_ntrode_spike_config() -> ElementTree.Element:
    """Minimal SpikeConfiguration with two ntrodes (ids 1 and 2), two channels each."""
    return ElementTree.fromstring("""
        <SpikeConfiguration>
          <SpikeNTrode id="1"><SpikeChannel/><SpikeChannel/></SpikeNTrode>
          <SpikeNTrode id="2"><SpikeChannel/><SpikeChannel/></SpikeNTrode>
        </SpikeConfiguration>
        """)


def _two_ntrode_metadata() -> dict:
    """Metadata whose channel map matches `_two_ntrode_spike_config`."""
    return {
        "ntrode_electrode_group_channel_map": [
            {"ntrode_id": 1, "electrode_group_id": 0, "map": {"0": 0, "1": 1}},
            {"ntrode_id": 2, "electrode_group_id": 1, "map": {"0": 2, "1": 3}},
        ]
    }


def test_validate_yaml_header_electrode_map_error_messages():
    """Issue #107: validation errors should name both sources (rec/reconfig
    header vs. metadata YAML) and report the channel/ntrode counts of each so
    the mismatch can be diagnosed quickly.

    Hermetic: builds a synthetic SpikeConfiguration and metadata so the test
    does not depend on the bulk .rec data downloaded only in CI.
    """
    spike_config = _two_ntrode_spike_config()

    # Sanity check: the unperturbed pair validates without error.
    convert_rec_header.validate_yaml_header_electrode_map(
        _two_ntrode_metadata(), spike_config
    )

    # 1. Channel-count mismatch: header ntrode 1 has 2 channels, YAML lists 3.
    metadata = _two_ntrode_metadata()
    metadata["ntrode_electrode_group_channel_map"][0]["map"]["2"] = 4
    with pytest.raises(ValueError) as excinfo:
        convert_rec_header.validate_yaml_header_electrode_map(metadata, spike_config)
    msg = str(excinfo.value)
    assert "ntrode 1" in msg.lower()
    assert "header" in msg.lower()
    assert "yaml" in msg.lower()
    assert "2" in msg  # count from the header
    assert "3" in msg  # count from the metadata YAML

    # 2. Header has fewer ntrodes than the YAML defines: report both counts.
    metadata = _two_ntrode_metadata()
    metadata["ntrode_electrode_group_channel_map"].append(
        {"ntrode_id": 3, "electrode_group_id": 2, "map": {"0": 4, "1": 5}}
    )
    with pytest.raises(IndexError) as excinfo:
        convert_rec_header.validate_yaml_header_electrode_map(metadata, spike_config)
    msg = str(excinfo.value)
    assert "header" in msg.lower()
    assert "yaml" in msg.lower()
    assert "2" in msg  # ntrode count from the header
    assert "3" in msg  # ntrode count from the metadata YAML

    # 3. Header ntrode missing from the YAML: name both sources and the ntrode.
    metadata = _two_ntrode_metadata()
    metadata["ntrode_electrode_group_channel_map"].pop(0)  # drop ntrode 1
    with pytest.raises(KeyError) as excinfo:
        convert_rec_header.validate_yaml_header_electrode_map(metadata, spike_config)
    msg = str(excinfo.value)
    assert "1" in msg  # the ntrode id present in header but missing from YAML
    assert "header" in msg.lower()
    assert "yaml" in msg.lower()
