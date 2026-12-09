from xml.etree import ElementTree

from ndx_franklab_novela import HeaderDevice
import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO
import pytest
import yaml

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


def _hwchans(ntrode):
    return [channel.attrib["hwChan"] for channel in ntrode]


def test_generate_reconfig_header_reproduces_handmade_reconfig():
    """Issue #113: merging the per-tetrode ntrodes of a raw header into per-probe
    ntrodes should reproduce the hand-edited reconfig .trodesconf exactly."""
    raw = convert_rec_header.read_header(data_path / "20230622_sample_01_a1.rec")
    # 32 tetrodes -> 4 probes of 8 tetrodes (32 channels) each
    ntrode_groups = [list(range(i, i + 8)) for i in range(1, 33, 8)]

    new_header = convert_rec_header.generate_reconfig_header(raw, ntrode_groups)
    new_ntrodes = list(new_header.find("SpikeConfiguration"))

    assert [nt.attrib["id"] for nt in new_ntrodes] == ["1", "2", "3", "4"]
    assert all(len(nt) == 32 for nt in new_ntrodes)

    # Must match the real hand-made reconfig file exactly: every SpikeNTrode
    # attribute and every SpikeChannel attribute, in order -- not just hwChan.
    reference = list(
        convert_rec_header.read_header(
            data_path / "reconfig_probeDevice.trodesconf"
        ).find("SpikeConfiguration")
    )
    for produced, expected in zip(new_ntrodes, reference, strict=True):
        assert produced.attrib == expected.attrib
        produced_channels = list(produced)
        expected_channels = list(expected)
        assert len(produced_channels) == len(expected_channels)
        for produced_ch, expected_ch in zip(
            produced_channels, expected_channels, strict=True
        ):
            assert produced_ch.attrib == expected_ch.attrib

    # The input header must not be mutated.
    assert len(list(raw.find("SpikeConfiguration"))) == 32


def test_generate_reconfig_header_supports_differing_contact_counts():
    """Issue #113: probes can have differing numbers of contacts, so merged
    ntrodes may have different channel counts."""
    raw = convert_rec_header.read_header(data_path / "20230622_sample_01_a1.rec")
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
    """Issue #113 review #189: single-ntrode groups keep their source id. A
    metadata YAML is keyed on ntrode ids, so renumbering j16's ids 33-96 to
    25-88 would stop it matching. The identity grouping must reproduce the
    SpikeConfiguration exactly."""
    raw = _j16_header()
    source = list(raw.find("SpikeConfiguration"))
    groups = [[int(nt.attrib["id"])] for nt in source]

    produced = list(
        convert_rec_header.generate_reconfig_header(raw, groups).find(
            "SpikeConfiguration"
        )
    )

    assert len(produced) == len(source) == 88
    for got, expected in zip(produced, source, strict=True):
        assert got.attrib == expected.attrib
        assert [ch.attrib for ch in got] == [ch.attrib for ch in expected]


def test_generate_reconfig_header_merged_ids_fill_lowest_free_ids():
    """Issue #113 review #189: pass-through (single-ntrode) groups keep their
    source id; merged groups take, in order, the lowest positive ids that no
    pass-through ntrode uses. On j16, merging ids 33-96 into 8 shanks while
    keeping tetrodes 1-24 gives the shanks ids 25-32, whatever their position in
    ntrode_groups."""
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


def test_write_reconfig_trodesconf_roundtrips_and_validates(tmp_path):
    """Issue #113: a generated reconfig .trodesconf must be re-readable and pass
    the conversion's own header/metadata validation."""
    out_path = tmp_path / "generated_reconfig.trodesconf"
    # 32 tetrodes -> 4 probes of 8, via the uniform-grouping convenience.
    ntrode_groups = convert_rec_header.group_ntrodes_uniformly(32, 8)

    convert_rec_header.write_reconfig_trodesconf(
        data_path / "20230622_sample_01_a1.rec", out_path, ntrode_groups
    )
    assert out_path.exists()

    reread = convert_rec_header.read_header(out_path)
    spike_config = reread.find("SpikeConfiguration")
    assert len(list(spike_config)) == 4

    # Non-SpikeConfiguration sections must survive the write/read round-trip --
    # GlobalConfiguration in particular is required by add_header_device.
    source = convert_rec_header.read_header(data_path / "20230622_sample_01_a1.rec")
    assert reread.find("GlobalConfiguration") is not None
    assert {child.tag for child in source} == {child.tag for child in reread}

    # The generated header validates against the matching reconfig metadata.
    metadata, _ = convert_yaml.load_metadata(
        data_path / "20230622_sample_metadataProbeReconfig.yml", []
    )
    convert_rec_header.validate_yaml_header_electrode_map(metadata, spike_config)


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
    """Issue #113 review #189: errors from the file-level entry point must name
    the source file, so a batch of reconfigs shows which one failed."""
    source = data_path / "20230622_sample_01_a1.rec"
    with pytest.raises(error) as excinfo:
        convert_rec_header.write_reconfig_trodesconf(
            source, tmp_path / "out.trodesconf", ntrode_groups
        )
    assert str(source) in str(excinfo.value)
    assert match in str(excinfo.value)


def test_write_reconfig_trodesconf_out_of_range_refChan_names_file(tmp_path):
    """Issue #113 review #189: an out-of-range refChan read from a file raises a
    ValueError naming the file, the ntrode and the refChan."""
    raw = convert_rec_header.read_header(data_path / "20230622_sample_01_a1.rec")
    first = list(raw.find("SpikeConfiguration"))[0]
    first.attrib["refNTrodeID"] = "2"
    first.attrib["refChan"] = "5"  # ntrode 2 has 4 channels
    source = tmp_path / "bad_refchan.trodesconf"
    ElementTree.ElementTree(raw).write(source, encoding="unicode")

    with pytest.raises(ValueError) as excinfo:
        convert_rec_header.write_reconfig_trodesconf(
            source,
            tmp_path / "out.trodesconf",
            convert_rec_header.group_ntrodes_uniformly(32, 8),
        )
    msg = str(excinfo.value)
    assert str(source) in msg
    assert "source ntrode 1 " in msg
    assert "refChan=5" in msg


def test_create_nwbs_with_generated_reconfig_header(tmp_path):
    """Issue #113: converting with a generated reconfig .trodesconf gives the
    same electrodes table and ephys data as converting with the hand-made one."""
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    for path in data_path.glob("20230622_sample_0[12]_a1*"):
        (session_dir / path.name).symlink_to(path)
    with open(data_path / "20230622_sample_metadataProbeReconfig.yml") as stream:
        metadata = yaml.safe_load(stream)
    # The reconfig YAML lists placeholder videos (video1..video5) that are not in
    # the test data; use the per-tetrode YAML's entries for the real .h264 files.
    with open(data_path / "20230622_sample_metadata.yml") as stream:
        metadata["associated_video_files"] = yaml.safe_load(stream)[
            "associated_video_files"
        ]
    with open(session_dir / "20230622_sample_metadataProbeReconfig.yml", "w") as f:
        yaml.safe_dump(metadata, f)

    generated = convert_rec_header.write_reconfig_trodesconf(
        data_path / "20230622_sample_01_a1.rec",
        tmp_path / "generated.trodesconf",
        convert_rec_header.group_ntrodes_uniformly(32, 8),
    )
    headers = {
        "generated": generated,
        "handmade": data_path / "reconfig_probeDevice.trodesconf",
    }
    for label, header_path in headers.items():
        (tmp_path / label).mkdir()
        convert.create_nwbs(
            path=session_dir,
            header_reconfig_path=header_path,
            device_metadata_paths=convert.get_included_device_metadata_paths(),
            output_dir=str(tmp_path / label),
            video_directory=str(tmp_path),
            n_workers=1,
            query_expression="animal == 'sample'",
        )

    with (
        NWBHDF5IO(tmp_path / "generated" / "sample20230622.nwb", "r") as io_gen,
        NWBHDF5IO(tmp_path / "handmade" / "sample20230622.nwb", "r") as io_hand,
    ):
        nwb_gen, nwb_hand = io_gen.read(), io_hand.read()
        electrodes_gen = nwb_gen.electrodes.to_dataframe().drop(columns="group")
        electrodes_hand = nwb_hand.electrodes.to_dataframe().drop(columns="group")
        assert electrodes_gen.shape == (128, electrodes_hand.shape[1])
        pd.testing.assert_frame_equal(electrodes_gen, electrodes_hand)
        assert list(nwb_gen.electrode_groups) == list(nwb_hand.electrode_groups)

        eseries_gen = nwb_gen.acquisition["e-series"].data
        eseries_hand = nwb_hand.acquisition["e-series"].data
        assert eseries_gen.shape == eseries_hand.shape
        np.testing.assert_array_equal(eseries_gen[:1000], eseries_hand[:1000])


def test_group_ntrodes_uniformly():
    """Issue #113: uniform grouping chunks consecutive 1-based source ntrode ids
    into equal-size groups (the equal-shank-probe convenience)."""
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

    # Non-uniform / invalid inputs are rejected rather than guessing.
    with pytest.raises(ValueError, match="not a multiple"):
        convert_rec_header.group_ntrodes_uniformly(30, 8)
    with pytest.raises(ValueError, match="positive"):
        convert_rec_header.group_ntrodes_uniformly(0, 8)


def _refs(ntrode):
    return ntrode.attrib.get("refNTrodeID"), ntrode.attrib.get("refChan")


def test_generate_reconfig_header_preserves_trivial_references():
    """Issue #113 review #189: the common header has every ntrode referencing
    ntrode 1 / channel 1. Source ntrode 1 stays merged ntrode 1 and its channel 1
    stays channel 1, so the trivial reference must survive the merge unchanged."""
    raw = convert_rec_header.read_header(data_path / "20230622_sample_01_a1.rec")
    new_header = convert_rec_header.generate_reconfig_header(
        raw, convert_rec_header.group_ntrodes_uniformly(32, 8)
    )
    for nt in new_header.find("SpikeConfiguration"):
        assert _refs(nt) == ("1", "1")


def test_generate_reconfig_header_retargets_references_to_merged_numbering():
    """Issue #113 review #189: refNTrodeID names a *source* ntrode and refChan is
    a 1-based channel within it. After merging+renumbering, both must be rewritten
    to the merged ntrode/channel that now holds the referenced channel, otherwise
    the reference dangles (KeyError) or silently resolves to the wrong merged
    group in make_ref_electrode_map."""
    raw = convert_rec_header.read_header(data_path / "20230622_sample_01_a1.rec")
    # Point every source ntrode's reference at source ntrode 5, channel 3 (1-based).
    for nt in raw.find("SpikeConfiguration"):
        nt.attrib["refOn"] = "1"
        nt.attrib["refNTrodeID"] = "5"
        nt.attrib["refChan"] = "3"

    new_header = convert_rec_header.generate_reconfig_header(
        raw, convert_rec_header.group_ntrodes_uniformly(32, 8)
    )
    # Source ntrode 5 lives in merged ntrode 1 (group [1..8]); the 4 source
    # tetrodes before it contribute 16 channels, so its channel 3 becomes channel
    # 16 + 3 = 19 of merged ntrode 1.
    for nt in new_header.find("SpikeConfiguration"):
        assert _refs(nt) == ("1", "19")

    # Downstream resolution must now succeed instead of KeyError-ing, and every
    # group must reference merged ntrode 1's nwb electrode group.
    metadata, _ = convert_yaml.load_metadata(
        data_path / "20230622_sample_metadataProbeReconfig.yml", []
    )
    ref_map = convert_rec_header.make_ref_electrode_map(
        metadata, new_header.find("SpikeConfiguration")
    )
    assert {ref_group for ref_group, _ in ref_map.values()} == {"0"}


@pytest.mark.parametrize("ref_ntrode_id", [None, "5"])
def test_generate_reconfig_header_rejects_legacy_refNTrode(ref_ntrode_id):
    """Issue #113 review #189: ``refNTrode`` is a position in the workspace's
    ntrode order, but nothing documents whether it is 0- or 1-based, no test
    header carries it, and the converter ignores it. Merging moves positions, so
    it cannot be retargeted reliably. An active reference that carries it, alone
    or alongside ``refNTrodeID``, must raise instead of being guessed."""
    raw = convert_rec_header.read_header(data_path / "20230622_sample_01_a1.rec")
    first = list(raw.find("SpikeConfiguration"))[0]
    first.attrib["refNTrode"] = "5"
    if ref_ntrode_id is None:
        del first.attrib["refNTrodeID"]
    else:
        first.attrib["refNTrodeID"] = ref_ntrode_id

    with pytest.raises(ValueError, match=r"source ntrode 1\b.*refNTrode"):
        convert_rec_header.generate_reconfig_header(
            raw, convert_rec_header.group_ntrodes_uniformly(32, 8)
        )


@pytest.mark.parametrize("ref_chan", ["5", "0"])
def test_generate_reconfig_header_rejects_out_of_range_refChan(ref_chan):
    """Issue #113 review #189: refChan is 1-based within the referenced ntrode.
    A value outside 1..n_channels has no channel to retarget; shifting it by the
    merge offset would silently land on a neighbouring tetrode's channel (refChan=5
    on tetrode 2 would become merged channel 9, tetrode 3's first channel). The
    original header already fails in make_ref_electrode_map, so raise naming the
    ntrode and the refChan."""
    raw = convert_rec_header.read_header(data_path / "20230622_sample_01_a1.rec")
    first = list(raw.find("SpikeConfiguration"))[0]
    first.attrib["refNTrodeID"] = "2"  # a 4-channel tetrode
    first.attrib["refChan"] = ref_chan

    with pytest.raises(ValueError, match=rf"ntrode 1\b.*refChan={ref_chan}\b"):
        convert_rec_header.generate_reconfig_header(
            raw, convert_rec_header.group_ntrodes_uniformly(32, 8)
        )


def test_generate_reconfig_header_rejects_reference_to_missing_ntrode():
    """Issue #113 review #189: a reference to an ntrode id that is not in the
    header cannot be retargeted, so fail loudly rather than emit a dangling
    reference."""
    raw = convert_rec_header.read_header(data_path / "20230622_sample_01_a1.rec")
    first = list(raw.find("SpikeConfiguration"))[0]
    first.attrib["refOn"] = "1"
    first.attrib["refNTrodeID"] = "99"  # only ids 1-32 exist
    first.attrib["refChan"] = "1"

    with pytest.raises(ValueError, match="cannot be retargeted"):
        convert_rec_header.generate_reconfig_header(
            raw, convert_rec_header.group_ntrodes_uniformly(32, 8)
        )


@pytest.mark.parametrize(
    ("ref_ntrode_id", "ref_ntrode"), [("-1", None), ("0", None), ("0", "2")]
)
def test_generate_reconfig_header_preserves_no_reference_sentinel(
    ref_ntrode_id, ref_ntrode
):
    """Issue #113 review #189: refNTrodeID <= 0 means "no reference" to
    make_ref_electrode_map. The merged ntrode must keep its reference attributes
    verbatim, even when a legacy refNTrode is also present, rather than turning
    into a real reference."""
    raw = convert_rec_header.read_header(data_path / "20230622_sample_01_a1.rec")
    for nt in raw.find("SpikeConfiguration"):
        nt.attrib["refNTrodeID"] = ref_ntrode_id
        nt.attrib["refChan"] = "5"
        if ref_ntrode is not None:
            nt.attrib["refNTrode"] = ref_ntrode

    new_header = convert_rec_header.generate_reconfig_header(
        raw, convert_rec_header.group_ntrodes_uniformly(32, 8)
    )
    for nt in new_header.find("SpikeConfiguration"):
        assert nt.attrib["refNTrodeID"] == ref_ntrode_id
        assert nt.attrib["refChan"] == "5"
        assert nt.attrib.get("refNTrode") == ref_ntrode

    metadata, _ = convert_yaml.load_metadata(
        data_path / "20230622_sample_metadataProbeReconfig.yml", []
    )
    ref_map = convert_rec_header.make_ref_electrode_map(
        metadata, new_header.find("SpikeConfiguration")
    )
    assert set(ref_map.values()) == {(-1, -1)}


def test_generate_reconfig_header_validates_inputs():
    """Issue #113: empty groupings and headers without a SpikeConfiguration are
    caller errors and must fail loudly with actionable messages."""
    raw = convert_rec_header.read_header(data_path / "20230622_sample_01_a1.rec")
    with pytest.raises(ValueError, match="at least one group"):
        convert_rec_header.generate_reconfig_header(raw, [])
    with pytest.raises(ValueError, match="non-empty"):
        convert_rec_header.generate_reconfig_header(raw, [[1], []])
    with pytest.raises(ValueError, match="no SpikeConfiguration"):
        convert_rec_header.generate_reconfig_header(
            ElementTree.Element("Configuration"), [[1]]
        )


def test_generate_reconfig_header_rejects_duplicate_or_dropped_channels():
    """Issue #113 review: a non-partition ntrode_groups would silently duplicate
    or drop channels in the probe map, so it must fail loudly."""
    raw = convert_rec_header.read_header(data_path / "20230622_sample_01_a1.rec")

    # A source ntrode assigned to two groups (one channel -> two electrode groups)
    with pytest.raises(ValueError, match="more than one"):
        convert_rec_header.generate_reconfig_header(raw, [[1, 2], [2, 3]])
    # The same source ntrode twice within one group
    with pytest.raises(ValueError, match="more than one"):
        convert_rec_header.generate_reconfig_header(raw, [[1, 1]])
    # Leaving most of the 32 source ntrodes unassigned (their channels dropped)
    with pytest.raises(ValueError, match="not assigned"):
        convert_rec_header.generate_reconfig_header(raw, [[1, 2]])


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
