import logging
import os
import shutil
from datetime import datetime
from xml.etree import ElementTree

import pandas as pd
import pytest
import pynwb
from hdmf.common.table import DynamicTable, VectorData
from ndx_franklab_novela import CameraDevice, Probe, Shank, ShanksElectrode
from pynwb.file import ProcessingModule, Subject

from trodes_to_nwb import convert, convert_rec_header, convert_yaml
from trodes_to_nwb.convert_position import add_associated_video_files
from trodes_to_nwb.data_scanner import get_file_info
from trodes_to_nwb.tests.test_convert_rec_header import default_test_xml_tree
from trodes_to_nwb.tests.utils import data_path


def test_initial_nwb_creation():
    metadata_path = data_path / "20230622_sample_metadata.yml"
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    nwb_file = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    # check that things were added in
    assert nwb_file.experimenter == ["lastname, firstname", "lastname2, firstname2"]
    assert isinstance(nwb_file.session_start_time, datetime)
    assert isinstance(nwb_file.timestamps_reference_time, datetime)
    assert nwb_file.session_description == "test yaml insertion"
    assert nwb_file.session_id == "12345"
    assert nwb_file.lab == "Loren Frank Lab"
    assert nwb_file.experiment_description == "Test Conversion"
    assert nwb_file.institution == "UCSF"
    assert isinstance(nwb_file.identifier, str)
    # confirm that undefined fields are empty
    assert nwb_file.electrodes is None
    assert len(nwb_file.acquisition) == 0
    assert len(nwb_file.processing) == 0
    assert len(nwb_file.devices) == 0


def test_subject_creation():
    metadata_path = data_path / "20230622_sample_metadata.yml"
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    nwb_file = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    convert_yaml.add_subject(nwb_file, metadata)
    subject = nwb_file.subject
    assert isinstance(nwb_file.subject, Subject)
    assert subject.weight == "100 g"
    assert isinstance(subject.sex, str) and len(subject.sex)
    assert subject.description == "Long-Evans Rat"
    assert subject.species == "Rattus pyctoris"
    assert subject.genotype == "Obese Prone CD Rat"
    assert subject.subject_id == "54321"
    assert isinstance(subject.date_of_birth, datetime)


def test_camera_creation():
    metadata_path = data_path / "20230622_sample_metadata.yml"
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    nwb_file = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    convert_yaml.add_cameras(nwb_file, metadata)
    cameras = nwb_file.devices
    assert len(cameras) == 2
    name = "camera_device " + str(metadata["cameras"][0]["id"])
    assert cameras[name].meters_per_pixel == 0.001
    assert cameras[name].model.name == "model1"
    assert cameras[name].lens == "lens1"
    assert cameras[name].model.manufacturer == "Allied Vision"


def test_acq_device_creation():
    metadata_path = data_path / "20230622_sample_metadata.yml"
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    nwb_file = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    convert_yaml.add_acquisition_devices(nwb_file, metadata)
    devices = nwb_file.devices
    assert len(devices) == 1
    name = "dataacq_device0"
    assert devices[name].system == "SpikeGadgets"
    assert devices[name].amplifier == "Intan"
    assert devices[name].adc_circuit == "Intan"


def test_electrode_creation():
    # load metadata yml and make nwb file
    metadata_path = data_path / "20230622_sample_metadata.yml"
    probe_metadata = [data_path / "tetrode_12.5.yml"]
    metadata, probe_metadata = convert_yaml.load_metadata(metadata_path, probe_metadata)
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    # create the hw_channel map using rec data
    recfile = data_path / "20230622_sample_01_a1.rec"
    rec_header = convert_rec_header.read_header(recfile)
    hw_channel_map = convert_rec_header.make_hw_channel_map(
        metadata, rec_header.find("SpikeConfiguration")
    )
    ref_electrode_map, _ = convert_rec_header.make_ref_electrode_map(
        metadata, rec_header.find("SpikeConfiguration")
    )

    # Call the function to be tested
    convert_yaml.add_electrode_groups(
        nwbfile, metadata, probe_metadata, hw_channel_map, ref_electrode_map
    )

    # Perform assertions to check the results
    # Check if the electrode groups were added correctly
    assert len(nwbfile.electrode_groups) == len(metadata["electrode_groups"])
    for _i, group_metadata in enumerate(metadata["electrode_groups"]):
        group = nwbfile.electrode_groups[str(group_metadata["id"])]
        assert group.description == group_metadata["description"]
        assert group.location == group_metadata["location"]
        assert group.targeted_location == group_metadata["targeted_location"]
        assert group.targeted_x == group_metadata["targeted_x"]
        assert group.targeted_y == group_metadata["targeted_y"]
        assert group.targeted_z == group_metadata["targeted_z"]
        assert group.units == group_metadata["units"]

    # Check if the probes were added correctly
    assert len(nwbfile.devices) == len(metadata["electrode_groups"])
    probe = nwbfile.devices["probe 0"]
    probe_metadata = probe_metadata[0]

    assert isinstance(probe, Probe)
    assert probe.probe_type == probe_metadata["probe_type"]
    assert probe.units == probe_metadata["units"]
    assert probe.probe_description == probe_metadata["probe_description"]
    assert probe.contact_side_numbering == probe_metadata["contact_side_numbering"]
    assert probe.contact_size == probe_metadata["contact_size"]

    # Check if the shanks and electrodes were added correctly
    shank_meta_list = probe_metadata["shanks"]
    assert len(probe.shanks) == len(shank_meta_list)
    electrode_id = 0
    for j, shank_meta in enumerate(shank_meta_list):
        shank = probe.shanks[str(j)]
        assert isinstance(shank, Shank)
        assert len(shank.shanks_electrodes) == len(shank_meta["electrodes"])
        for _k, electrode_meta in enumerate(shank_meta["electrodes"]):
            electrode = shank.shanks_electrodes[str(electrode_id)]
            assert isinstance(electrode, ShanksElectrode)
            assert electrode.rel_x == float(electrode_meta["rel_x"])
            assert electrode.rel_y == float(electrode_meta["rel_y"])
            assert electrode.rel_z == float(electrode_meta["rel_z"])
            electrode_id += 1

    # Check if the electrode table was extended correctly
    assert len(nwbfile.electrodes.columns) == 18
    # Check that electrode table hwChan is correct
    assert list(nwbfile.electrodes.to_dataframe()["hwChan"][:4]) == [
        "29",
        "25",
        "28",
        "21",
    ]
    # The header has refOn="0" on every ntrode, so no reference electrode
    assert list(nwbfile.electrodes.to_dataframe()["ref_elect_id"][:4]) == [-1] * 4


def test_electrode_creation_reconfigured():
    # load metadata yml and make nwb file
    metadata_path = data_path / "20230622_sample_metadataProbeReconfig.yml"
    probe_metadata = [data_path / "128c-4s6mm6cm-15um-26um-sl.yml"]
    metadata, probe_metadata = convert_yaml.load_metadata(metadata_path, probe_metadata)
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    # swap two channels in the map to test hw channel mapping
    metadata["ntrode_electrode_group_channel_map"][-1]["map"]["30"] = 127
    metadata["ntrode_electrode_group_channel_map"][-1]["map"]["31"] = 126

    # create the hw_channel map using the reconfig header
    trodesconf_file = data_path / "reconfig_probeDevice.trodesconf"
    rec_header = convert_rec_header.read_header(trodesconf_file)
    hw_channel_map = convert_rec_header.make_hw_channel_map(
        metadata, rec_header.find("SpikeConfiguration")
    )
    ref_electrode_map, _ = convert_rec_header.make_ref_electrode_map(
        metadata, rec_header.find("SpikeConfiguration")
    )

    # Call the function to be tested
    convert_yaml.add_electrode_groups(
        nwbfile, metadata, probe_metadata, hw_channel_map, ref_electrode_map
    )

    # Perform assertions to check the results
    # Check if the electrode groups were added correctly
    assert len(nwbfile.electrode_groups) == len(metadata["electrode_groups"])
    for _i, group_metadata in enumerate(metadata["electrode_groups"]):
        group = nwbfile.electrode_groups[str(group_metadata["id"])]
        assert group.description == group_metadata["description"]
        assert group.location == group_metadata["location"]
        assert group.targeted_location == group_metadata["targeted_location"]
        assert group.targeted_x == group_metadata["targeted_x"]
        assert group.targeted_y == group_metadata["targeted_y"]
        assert group.targeted_z == group_metadata["targeted_z"]
        assert group.units == group_metadata["units"]

    # Check if the probes were added correctly
    assert len(nwbfile.devices) == len(metadata["electrode_groups"])
    probe = nwbfile.devices["probe 0"]
    probe_metadata = probe_metadata[0]

    assert isinstance(probe, Probe)
    assert probe.probe_type == probe_metadata["probe_type"]
    assert probe.units == probe_metadata["units"]
    assert probe.probe_description == probe_metadata["probe_description"]
    assert probe.contact_side_numbering == probe_metadata["contact_side_numbering"]
    assert probe.contact_size == probe_metadata["contact_size"]

    # Check if the shanks and electrodes were added correctly
    shank_meta_list = probe_metadata["shanks"]
    assert len(probe.shanks) == len(shank_meta_list)
    electrode_id = 0
    for j, shank_meta in enumerate(shank_meta_list):
        shank = probe.shanks[str(j)]
        assert isinstance(shank, Shank)
        assert len(shank.shanks_electrodes) == len(shank_meta["electrodes"])
        for electrode_meta in shank_meta["electrodes"]:
            electrode = shank.shanks_electrodes[str(electrode_id)]
            assert isinstance(electrode, ShanksElectrode)
            assert electrode.rel_x == float(electrode_meta["rel_x"])
            assert electrode.rel_y == float(electrode_meta["rel_y"])
            assert electrode.rel_z == float(electrode_meta["rel_z"])
            electrode_id += 1

    # Check if the electrode table was extended correctly
    assert len(nwbfile.electrodes.columns) == 18
    # Check that electrode table hwChan is correct
    assert list(nwbfile.electrodes.to_dataframe()["hwChan"][:4]) == [
        "29",
        "25",
        "28",
        "21",
    ]
    # The header has refOn="0" on every ntrode, so no reference electrode
    assert list(nwbfile.electrodes.to_dataframe()["ref_elect_id"][:4]) == [-1] * 4
    # check that hw channel mapping from channel_map is correct
    assert list(nwbfile.electrodes.to_dataframe()["hwChan"][-2:]) == ["115", "107"]


def test_no_reference_electrode():
    metadata_path = data_path / "20230622_sample_metadata.yml"
    probe_metadata = [data_path / "tetrode_12.5.yml"]
    metadata, probe_metadata = convert_yaml.load_metadata(metadata_path, probe_metadata)
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    # create the hw_channel map using rec data
    recfile = data_path / "20230622_sample_01_a1.rec"
    rec_header = convert_rec_header.read_header(recfile)
    hw_channel_map = convert_rec_header.make_hw_channel_map(
        metadata, rec_header.find("SpikeConfiguration")
    )
    # turn referencing on, so ntrodes keep their refNTrodeID 1, refChan 1
    for ntrode in rec_header.find("SpikeConfiguration"):
        ntrode.attrib["refOn"] = "1"
    # set ntrode 1, the only ntrode of electrode group 0, to no reference
    rec_header.find("SpikeConfiguration/SpikeNTrode[@id='1']").attrib[
        "refNTrodeID"
    ] = "0"
    ref_electrode_map, _ = convert_rec_header.make_ref_electrode_map(
        metadata, rec_header.find("SpikeConfiguration")
    )
    convert_yaml.add_electrode_groups(
        nwbfile, metadata, probe_metadata, hw_channel_map, ref_electrode_map
    )
    df = nwbfile.electrodes.to_dataframe()
    assert (df[df["group_name"] == "0"].ref_elect_id.unique() == -1).all()
    assert (df[df["group_name"] != "0"].ref_elect_id.unique() == 0).all()


def _load_reconfig() -> tuple[dict, list[dict], ElementTree.Element]:
    """Metadata, probe metadata and SpikeConfiguration of the reconfig sample:
    one 128-channel probe split into 4 ntrodes."""
    metadata, probe_metadata = convert_yaml.load_metadata(
        data_path / "20230622_sample_metadataProbeReconfig.yml",
        [data_path / "128c-4s6mm6cm-15um-26um-sl.yml"],
    )
    spike_config = convert_rec_header.read_header(
        data_path / "reconfig_probeDevice.trodesconf"
    ).find("SpikeConfiguration")
    return metadata, probe_metadata, spike_config


def _electrodes_df(
    metadata: dict, probe_metadata: list[dict], spike_config: ElementTree.Element
) -> pd.DataFrame:
    """Electrodes table that add_electrode_groups builds from these inputs."""
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    convert_yaml.add_electrode_groups(
        nwbfile,
        metadata,
        probe_metadata,
        convert_rec_header.make_hw_channel_map(metadata, spike_config),
        convert_rec_header.make_ref_electrode_map(metadata, spike_config)[0],
    )
    return nwbfile.electrodes.to_dataframe()


def test_electrode_ntrode_ids_reconfigured_match_reference():
    """Each electrode on a probe split into 4 ntrodes gets its own ntrode's id,
    and bad channels of a later ntrode are flagged on the probe electrode they map to.
    """
    metadata, probe_metadata, spike_config = _load_reconfig()
    # ntrode 3 maps local channel "5" to probe electrode 69
    metadata["ntrode_electrode_group_channel_map"][2]["bad_channels"] = [5]
    df = _electrodes_df(metadata, probe_metadata, spike_config)

    with pynwb.NWBHDF5IO(
        data_path / "probe_reconfig_20230622_155936.nwb", "r", load_namespaces=True
    ) as io:
        reference_df = io.read().electrodes.to_dataframe()
    assert list(df["ntrode_id"]) == list(reference_df["ntrode_id"])
    # The header has refOn="0" on every ntrode, so no reference electrode. The
    # reference NWB predates reading refOn and holds the placeholder reference.
    assert (df["ref_elect_id"] == -1).all()
    assert list(df.index[df["bad_channel"]]) == [69]


def test_reference_per_ntrode_reconfigured():
    """Ntrodes sharing one electrode group each keep their own reference.

    Ntrode k (1-4) references its own channel k + 1, which is probe electrode
    33 * (k - 1) + 1 (ntrode k maps local channel i to electrode 32 * (k - 1) + i).
    """
    metadata, probe_metadata, spike_config = _load_reconfig()
    for ntrode in spike_config:
        ntrode_id = int(ntrode.attrib["id"])
        ntrode.attrib["refOn"] = "1"
        ntrode.attrib["refNTrodeID"] = str(ntrode_id)
        ntrode.attrib["refChan"] = str(ntrode_id + 1)
    df = _electrodes_df(metadata, probe_metadata, spike_config)

    expected = {1: 1, 2: 34, 3: 67, 4: 100}
    assert set(df["ntrode_id"]) == set(expected)
    assert list(df["ref_elect_id"]) == [expected[n] for n in df["ntrode_id"]]


def _synthetic_probe_metadata(n_electrodes: int = 4) -> list[dict]:
    return [
        {
            "probe_type": "synthetic-probe",
            "units": "um",
            "probe_description": "synthetic single-shank probe",
            "contact_side_numbering": True,
            "contact_size": 10.0,
            "shanks": [
                {
                    "shank_id": 0,
                    "electrodes": [
                        {"id": i, "rel_x": 0.0, "rel_y": float(i), "rel_z": 0.0}
                        for i in range(n_electrodes)
                    ],
                }
            ],
        }
    ]


_SYNTHETIC_SESSION = {
    "session_description": "synthetic",
    "experimenter_name": ["a, b"],
    "lab": "lab",
    "institution": "inst",
    "session_id": "1",
    "experiment_description": "synthetic",
}


def _synthetic_metadata(channel_maps: list[dict]) -> dict:
    return {
        "electrode_groups": [
            {
                "id": 0,
                "device_type": "synthetic-probe",
                "description": "synthetic group",
                "location": "CA1",
                "targeted_location": "CA1",
                "targeted_x": 0.0,
                "targeted_y": 0.0,
                "targeted_z": 0.0,
                "units": "mm",
            }
        ],
        "ntrode_electrode_group_channel_map": [
            {"electrode_group_id": 0, **channel_map} for channel_map in channel_maps
        ],
    }


def _add_synthetic_electrodes(
    metadata: dict,
    ref_electrode_map: dict | None = None,
    n_electrodes: int = 4,
    **kwargs,
) -> pd.DataFrame:
    """Run add_electrode_groups on synthetic metadata; hwChan of electrode i is 100 + i.

    By default no ntrode has a reference.
    """
    return _synthetic_electrodes_nwbfile(
        metadata, ref_electrode_map, n_electrodes, **kwargs
    ).electrodes.to_dataframe()


def _synthetic_electrodes_nwbfile(
    metadata: dict,
    ref_electrode_map: dict | None = None,
    n_electrodes: int = 4,
    **kwargs,
) -> pynwb.NWBFile:
    """NWB file that ``_add_synthetic_electrodes`` builds."""
    if ref_electrode_map is None:
        ref_electrode_map = {
            str(channel_map["ntrode_id"]): (-1, -1)
            for channel_map in metadata["ntrode_electrode_group_channel_map"]
        }
    nwbfile = convert_yaml.initialize_nwb(
        _SYNTHETIC_SESSION,
        default_test_xml_tree(),
    )
    probe_metadata = _synthetic_probe_metadata(n_electrodes)
    hw_channel_map = {
        0: {
            str(electrode["id"]): str(100 + electrode["id"])
            for electrode in probe_metadata[0]["shanks"][0]["electrodes"]
        }
    }
    convert_yaml.add_electrode_groups(
        nwbfile,
        metadata,
        probe_metadata,
        hw_channel_map,
        ref_electrode_map,
        **kwargs,
    )
    return nwbfile


def _synthetic_spike_config(ntrodes: list[dict]) -> ElementTree.Element:
    """SpikeConfiguration with one SpikeNTrode per entry.

    Each entry gives the SpikeNTrode attributes plus ``n_channels`` (default 2).
    """
    spike_config = ElementTree.Element("SpikeConfiguration")
    for ntrode in ntrodes:
        attributes = {k: v for k, v in ntrode.items() if k != "n_channels"}
        element = ElementTree.SubElement(spike_config, "SpikeNTrode", attributes)
        for _ in range(ntrode.get("n_channels", 2)):
            ElementTree.SubElement(element, "SpikeChannel")
    return spike_config


# Three ntrodes on one electrode group. Ntrode 2's map is not the identity, so
# its local channel "1" (refChan 2) is probe electrode 2.
_THREE_NTRODE_MAPS = [
    {"ntrode_id": 1, "bad_channels": [], "map": {"0": 0, "1": 1}},
    {"ntrode_id": 2, "bad_channels": [], "map": {"0": 3, "1": 2}},
    {"ntrode_id": 3, "bad_channels": [], "map": {"0": 4, "1": 5}},
]


def test_reference_per_ntrode_on_one_group():
    metadata = _synthetic_metadata(_THREE_NTRODE_MAPS)
    spike_config = _synthetic_spike_config(
        [
            # ntrode 1 -> ntrode 2, refChan 2 -> local "1" -> electrode 2
            {"id": "1", "refNTrodeID": "2", "refChan": "2"},
            # ntrode 2 -> ntrode 1, refChan 1 -> local "0" -> electrode 0
            {"id": "2", "refNTrodeID": "1", "refChan": "1"},
            # refNTrodeID 0: no reference
            {"id": "3", "refNTrodeID": "0", "refChan": "1"},
        ]
    )
    ref_electrode_map, _ = convert_rec_header.make_ref_electrode_map(
        metadata, spike_config
    )
    df = _add_synthetic_electrodes(metadata, ref_electrode_map, n_electrodes=6)
    assert list(df["ntrode_id"]) == [1, 1, 2, 2, 3, 3]
    assert list(df["ref_elect_id"]) == [2, 2, 0, 0, -1, -1]


def test_reference_on_another_electrode_group():
    """The reference is found by electrode group and the probe's own electrode
    ids, which are neither table ids nor positions on the probe."""
    metadata = _synthetic_metadata(
        [{"ntrode_id": 1, "bad_channels": [], "map": {"0": 7, "1": 5}}]
    )
    metadata["electrode_groups"].append({**metadata["electrode_groups"][0], "id": 1})
    metadata["ntrode_electrode_group_channel_map"].append(
        {
            "electrode_group_id": 1,
            "ntrode_id": 2,
            "bad_channels": [],
            "map": {"0": 5, "1": 7},
        }
    )
    probe_metadata = _synthetic_probe_metadata(2)
    for electrode, electrode_id in zip(
        probe_metadata[0]["shanks"][0]["electrodes"], (7, 5)
    ):
        electrode["id"] = electrode_id
    spike_config = _synthetic_spike_config(
        [
            {"id": "1", "refNTrodeID": "2", "refChan": "1"},
            {"id": "2", "refNTrodeID": "1", "refChan": "2"},
        ]
    )
    for hw_chan, channel in enumerate(spike_config.iter("SpikeChannel")):
        channel.attrib["hwChan"] = str(100 + hw_chan)

    df = _electrodes_df(
        {**_SYNTHETIC_SESSION, **metadata}, probe_metadata, spike_config
    )

    # rows: electrodes 7 and 5 of group 0, then 7 and 5 of group 1
    assert list(df["hwChan"]) == ["100", "101", "103", "102"]
    # both references are electrode 5: of group 1 (row 3) and of group 0 (row 1)
    assert list(df["ref_elect_id"]) == [3, 3, 1, 1]


def test_missing_ref_chan_is_channel_1():
    """Trodes reads a header without refChan as refChan 1."""
    metadata = _synthetic_metadata(_THREE_NTRODE_MAPS)
    spike_config = _synthetic_spike_config(
        [
            {"id": "1", "refNTrodeID": "2"},
            {"id": "2", "refNTrodeID": "0"},
            {"id": "3", "refNTrodeID": "0"},
        ]
    )
    ref_electrode_map, note = convert_rec_header.make_ref_electrode_map(
        metadata, spike_config
    )
    # ntrode 2, local "0" -> electrode 3
    assert ref_electrode_map == {"1": ("0", 3), "2": (-1, -1), "3": (-1, -1)}
    assert note == ""


def test_make_ref_electrode_map_duplicate_ntrode_raises():
    metadata = _synthetic_metadata(_THREE_NTRODE_MAPS)
    spike_config = _synthetic_spike_config(
        [
            {"id": "1", "refNTrodeID": "0"},
            {"id": "1", "refNTrodeID": "2", "refChan": "1"},
        ]
    )
    with pytest.raises(
        ValueError, match=r"(?s)synthetic\.rec.*ntrode 1.*header_reconfig_path"
    ):
        convert_rec_header.make_ref_electrode_map(
            metadata, spike_config, header_path="synthetic.rec"
        )


# Ntrode 1's reference cannot be resolved; ntrode 2's resolves to electrode 1
# (ntrode 1, refChan 2 -> local "1"); ntrode 3 has none.
@pytest.mark.parametrize(
    "ref_attributes, expected_reason",
    [
        # reference ntrode not in the recording (e.g. a workspace subset)
        (
            {"refNTrodeID": "9", "refChan": "1"},
            "refNTrodeID 9, refChan 1: ntrode 9 is not in this recording",
        ),
        # refChan past the reference ntrode's 2 channels
        (
            {"refNTrodeID": "2", "refChan": "3"},
            "refNTrodeID 2, refChan 3: ntrode 2 has channels 1 to 2",
        ),
        # refChan 0 (Trodes channels are 1-based)
        (
            {"refNTrodeID": "2", "refChan": "0"},
            "refNTrodeID 2, refChan 0: ntrode 2 has channels 1 to 2",
        ),
        # common average of a group of channels, whatever refNTrodeID says
        (
            {
                "groupRefOn": "1",
                "refGroup": "3",
                "refNTrodeID": "2",
                "refChan": "1",
            },
            "common-average reference group 3: not a single electrode",
        ),
        (
            {"refOn": "1", "groupRefOn": "1", "refGroup": "3"},
            "common-average reference group 3: not a single electrode",
        ),
    ],
)
def test_reference_that_cannot_be_stored_is_minus_one_noted_and_warned(
    ref_attributes, expected_reason, caplog
):
    metadata = _synthetic_metadata(_THREE_NTRODE_MAPS)
    spike_config = _synthetic_spike_config(
        [
            {"id": "1", **ref_attributes},
            {"id": "2", "refNTrodeID": "1", "refChan": "2"},
            {"id": "3", "refNTrodeID": "0"},
        ]
    )
    with caplog.at_level(logging.WARNING, logger="convert"):
        ref_electrode_map, note = convert_rec_header.make_ref_electrode_map(
            metadata, spike_config, header_path="synthetic.rec"
        )
    assert ref_electrode_map == {"1": (-1, -1), "2": ("0", 1), "3": (-1, -1)}
    assert note.endswith(f": ntrode 1 ({expected_reason})")
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "synthetic.rec" in warnings[0]
    assert f"ntrode 1 ({expected_reason})" in warnings[0]

    # the NWB file records it: -1 for ntrode 1's electrodes, and the header's
    # reference in the ref_elect_id description
    nwbfile = _synthetic_electrodes_nwbfile(
        metadata,
        ref_electrode_map,
        n_electrodes=6,
        ref_note=note,
    )
    df = nwbfile.electrodes.to_dataframe()
    assert list(df["ntrode_id"]) == [1, 1, 2, 2, 3, 3]
    assert list(df["ref_elect_id"]) == [-1, -1, 1, 1, -1, -1]
    description = nwbfile.electrodes["ref_elect_id"].description
    assert f"ntrode 1 ({expected_reason})" in description
    assert "ntrode 2" not in description.replace("ntrode 2 has", "")


def test_no_note_leaves_ref_description_plain():
    nwbfile = _synthetic_electrodes_nwbfile(
        _synthetic_metadata(_THREE_NTRODE_MAPS),
        n_electrodes=6,
    )
    assert (
        nwbfile.electrodes["ref_elect_id"].description
        == "Experimenter selected reference electrode id"
    )


@pytest.mark.parametrize(
    "ref_attributes",
    [
        # valid reference
        {"refNTrodeID": "2", "refChan": "2"},
        # refNTrodeID not in the metadata: no error
        {"refNTrodeID": "9", "refChan": "1"},
        # common-average group: no error
        {"groupRefOn": "1", "refGroup": "1", "refNTrodeID": "2", "refChan": "1"},
    ],
)
def test_make_ref_electrode_map_ref_off_is_no_reference(ref_attributes, caplog):
    metadata = _synthetic_metadata(_THREE_NTRODE_MAPS)
    spike_config = _synthetic_spike_config(
        [
            {"id": "1", "refOn": "0", **ref_attributes},
            {"id": "2", "refNTrodeID": "0"},
            {"id": "3", "refNTrodeID": "0"},
        ]
    )
    with caplog.at_level(logging.WARNING, logger="convert"):
        ref_electrode_map, _ = convert_rec_header.make_ref_electrode_map(
            metadata, spike_config
        )
    assert ref_electrode_map == {"1": (-1, -1), "2": (-1, -1), "3": (-1, -1)}
    # referencing off is not a missing reference: nothing to warn about
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_make_ref_electrode_map_ref_on_resolves():
    metadata = _synthetic_metadata(_THREE_NTRODE_MAPS)
    spike_config = _synthetic_spike_config(
        [
            # explicit refOn="1" and groupRefOn="0": ntrode 2, refChan 2 -> electrode 2
            {
                "id": "1",
                "refOn": "1",
                "groupRefOn": "0",
                "refGroup": "1",
                "refNTrodeID": "2",
                "refChan": "2",
            },
            {"id": "2", "refNTrodeID": "0"},
            {"id": "3", "refNTrodeID": "0"},
        ]
    )
    ref_electrode_map, _ = convert_rec_header.make_ref_electrode_map(
        metadata, spike_config
    )
    assert ref_electrode_map == {"1": ("0", 2), "2": (-1, -1), "3": (-1, -1)}


@pytest.mark.parametrize(
    "on, off, bands",
    [
        ({"lfpRefOn": "1"}, {"lfpRefOn": "0"}, "LFP band"),
        ({"rawRefOn": "1", "lfpRefOn": "0"}, {"rawRefOn": "0"}, "raw band"),
        ({"lfpRefOn": "1", "rawRefOn": "1"}, {}, "LFP and raw bands"),
    ],
)
def test_reference_of_other_bands_only_is_noted(on, off, bands, caplog):
    """Trodes applies the reference to each band whose switch is on.
    ref_elect_id is the spike band's, so it is -1, but the reference is noted."""
    spike_config = _synthetic_spike_config(
        [
            {"id": "1", "refOn": "0", **on, "refNTrodeID": "2", "refChan": "2"},
            {"id": "2", "refOn": "0", **on, "refNTrodeID": "0"},
            {"id": "3", "refOn": "0", **off, "refNTrodeID": "2", "refChan": "2"},
        ]
    )
    with caplog.at_level(logging.WARNING, logger="convert"):
        ref_electrode_map, note = convert_rec_header.make_ref_electrode_map(
            _synthetic_metadata(_THREE_NTRODE_MAPS), spike_config
        )
    assert ref_electrode_map == {"1": (-1, -1), "2": (-1, -1), "3": (-1, -1)}
    assert note.endswith(
        f": ntrode 1 (refNTrodeID 2, refChan 2, used for the {bands} only)"
    )
    assert len(caplog.records) == 1


def test_ref_note_lists_ntrodes_with_the_same_reference_together():
    spike_config = _synthetic_spike_config(
        [
            {"id": "1", "refNTrodeID": "9", "refChan": "1"},
            {"id": "2", "refNTrodeID": "8", "refChan": "1"},
            {"id": "3", "refNTrodeID": "9", "refChan": "1"},
        ]
    )
    _, note = convert_rec_header.make_ref_electrode_map(
        _synthetic_metadata(_THREE_NTRODE_MAPS), spike_config
    )
    assert note.endswith(
        ": ntrodes 1, 3 (refNTrodeID 9, refChan 1: ntrode 9 is not in this "
        "recording); ntrode 2 (refNTrodeID 8, refChan 1: ntrode 8 is not in this "
        "recording)"
    )


def test_electrode_groups_ntrode_without_reference_entry_raises():
    metadata = _synthetic_metadata(_THREE_NTRODE_MAPS)
    with pytest.raises(ValueError, match=r"(?s)synthetic_metadata\.yml.*ntrode 3"):
        _add_synthetic_electrodes(
            metadata,
            {"1": (-1, -1), "2": (-1, -1)},
            n_electrodes=6,
            metadata_path="synthetic_metadata.yml",
        )


def test_electrode_groups_reference_not_on_probe_raises():
    metadata = _synthetic_metadata(_THREE_NTRODE_MAPS)
    with pytest.raises(ValueError, match=r"(?s)synthetic_metadata\.yml.*electrode 9"):
        _add_synthetic_electrodes(
            metadata,
            {"1": ("0", 9), "2": (-1, -1), "3": (-1, -1)},
            n_electrodes=6,
            metadata_path="synthetic_metadata.yml",
        )


def test_electrode_groups_two_ntrodes_on_one_group():
    metadata = _synthetic_metadata(
        [
            {"ntrode_id": 1, "bad_channels": [], "map": {"0": 0, "1": 1}},
            {"ntrode_id": 2, "bad_channels": [1], "map": {"0": 2, "1": 3}},
        ]
    )
    df = _add_synthetic_electrodes(metadata)
    assert list(df["ntrode_id"]) == [1, 1, 2, 2]
    assert list(df["bad_channel"]) == [False, False, False, True]
    assert list(df["hwChan"]) == ["100", "101", "102", "103"]


def test_electrode_groups_bad_channel_uses_ntrode_map():
    # ntrode-local channel 0 is probe electrode 2
    metadata = _synthetic_metadata(
        [
            {
                "ntrode_id": 1,
                "bad_channels": [0],
                "map": {"0": 2, "1": 0, "2": 3, "3": 1},
            }
        ]
    )
    df = _add_synthetic_electrodes(metadata)
    assert list(df["bad_channel"]) == [False, False, True, False]


@pytest.mark.parametrize(
    "channel_maps, match",
    [
        # probe electrode 1 is in two ntrodes
        (
            [
                {"ntrode_id": 1, "bad_channels": [], "map": {"0": 0, "1": 1}},
                {"ntrode_id": 2, "bad_channels": [], "map": {"0": 1, "1": 2, "2": 3}},
            ],
            "electrode 1",
        ),
        # probe electrode 3 is in no ntrode
        (
            [{"ntrode_id": 1, "bad_channels": [], "map": {"0": 0, "1": 1, "2": 2}}],
            "electrode 3",
        ),
        # bad channel 4 is not a key of the ntrode's map
        (
            [
                {
                    "ntrode_id": 1,
                    "bad_channels": [4],
                    "map": {"0": 0, "1": 1, "2": 2, "3": 3},
                }
            ],
            r"bad channel\(s\) \['4'\]",
        ),
    ],
)
def test_electrode_groups_inconsistent_channel_map_raises(channel_maps, match):
    metadata = _synthetic_metadata(channel_maps)
    with pytest.raises(ValueError, match=rf"(?s)synthetic_metadata\.yml.*{match}"):
        _add_synthetic_electrodes(metadata, metadata_path="synthetic_metadata.yml")


def test_add_tasks():
    # Set up test data
    metadata_path = data_path / "20230622_sample_metadata.yml"
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    # Call the function to be tested
    convert_yaml.add_tasks(nwbfile, metadata)

    # Perform assertions to check the results
    # Check if the processing module was added correctly
    assert "tasks" in nwbfile.processing
    tasks_module = nwbfile.processing["tasks"]
    assert isinstance(tasks_module, ProcessingModule)
    assert tasks_module.name == "tasks"
    assert tasks_module.description == "Contains all tasks information"

    # Check if the tasks were added correctly
    assert len(tasks_module.data_interfaces) == len(metadata["tasks"])
    for i, task_metadata in enumerate(metadata["tasks"]):
        task = tasks_module.data_interfaces[f"task_{i}"]
        assert isinstance(task, DynamicTable)
        assert task.name == f"task_{i}"
        assert task.description == ""
        assert len(task.columns) == 5

        # Check if the task metadata columns were added correctly
        for val in task.columns:
            assert isinstance(val, VectorData)
        for a, b in zip(
            task.colnames,
            (
                "task_name",
                "task_description",
                "camera_id",
                "task_epochs",
                "task_environment",
            ),
        ):
            assert a == b

        # Check if the task metadata values were added correctly
        task_df = task.to_dataframe()
        assert task_df["task_name"][0] == task_metadata["task_name"]
        assert task_df["task_description"][0] == task_metadata["task_description"]
        assert task_df["camera_id"][0] == [int(id) for id in task_metadata["camera_id"]]
        assert task_df["task_epochs"][0] == [
            int(epoch) for epoch in task_metadata["task_epochs"]
        ]
        assert task_df["task_environment"][0] == task_metadata["task_environment"]


def test_add_associated_files(capsys):
    # Create a logger
    logger = convert.setup_logger("convert", "testing.log")
    # Set up test data
    metadata_path = data_path / "20230622_sample_metadata.yml"
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    # Change path of files to be relative to this directory
    for assoc_meta in metadata["associated_files"]:
        assoc_meta["path"] = str(data_path / assoc_meta["name"])
    # call the function to test
    convert_yaml.add_associated_files(nwbfile, metadata)
    assert "associated_files" in nwbfile.processing
    assert len(nwbfile.processing["associated_files"].data_interfaces) == len(
        metadata["associated_files"]
    )
    assert "associated1.txt" in nwbfile.processing["associated_files"].data_interfaces
    assert (
        nwbfile.processing["associated_files"]["associated1.txt"].description
        == "good file"
    )
    assert (
        nwbfile.processing["associated_files"]["associated1.txt"].task_epochs == "1, "
    )
    assert (
        nwbfile.processing["associated_files"]["associated1.txt"].content
        == "test file 1"
    )

    # Test printed errormessage for missing file
    # Change path of files to be relative to this directory
    metadata["associated_files"][0]["path"] = "bad_path.txt"
    metadata["associated_files"][0]["name"] = "bad_path.txt"
    metadata["associated_files"].pop(1)
    convert_yaml.add_associated_files(nwbfile, metadata)
    printed_warning = False
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            log_file_path = handler.baseFilename
            with open(log_file_path) as log_file:
                for line in log_file.readlines():
                    if "ERROR: associated file bad_path.txt does not exist" in line:
                        printed_warning = True
                    break
    assert printed_warning


def test_add_associated_video_files():
    # Set up test data
    metadata_path = data_path / "20230622_sample_metadata.yml"
    metadata, _ = convert_yaml.load_metadata(metadata_path, [])
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    convert_yaml.add_cameras(nwbfile, metadata)

    # make session_df
    path_df = get_file_info(data_path)
    session_df = path_df[(path_df.animal == "sample")]

    # make temp video directory
    video_directory = data_path / "temp_video_directory"
    if not os.path.exists(video_directory):
        os.makedirs(video_directory)

    # Call the function to be tested
    add_associated_video_files(
        nwbfile, metadata, session_df, video_directory=str(video_directory)
    )
    assert "video_files" in nwbfile.processing
    assert "video" in nwbfile.processing["video_files"].data_interfaces
    assert len(nwbfile.processing["video_files"]["video"].time_series) == 2

    for video, video_meta in zip(
        nwbfile.processing["video_files"]["video"].time_series,
        metadata["associated_video_files"],
    ):
        video = nwbfile.processing["video_files"]["video"][video]
        assert video.name == video_meta["name"]
        assert video.format == "external"
        assert video.timestamps_unit == "seconds"
        assert video.timestamps is not None
        assert isinstance(video.device, CameraDevice)
        assert (video_directory / video.external_file[0]).exists()

    # cleanup
    shutil.rmtree(video_directory)
