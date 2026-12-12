import logging
import os
from xml.etree import ElementTree

import numpy as np
import pynwb
import pytest

from trodes_to_nwb import convert_rec_header, convert_yaml
from trodes_to_nwb.convert_ephys import add_raw_ephys, get_raw_scaling_to_uv
from trodes_to_nwb.tests.test_convert_rec_header import default_test_xml_tree
from trodes_to_nwb.tests.utils import data_path

MICROVOLTS_PER_VOLT = 1e6


def test_add_raw_ephys_single_rec():
    # load metadata yml and make nwb file
    metadata_path = data_path / "20230622_sample_metadata.yml"
    probe_metadata = [data_path / "tetrode_12.5.yml"]
    metadata, probe_metadata = convert_yaml.load_metadata(metadata_path, probe_metadata)
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    # create the hw_channel map using the reconfig header
    trodesconf_file = data_path / "20230622_sample_01_a1.rec"
    # "reconfig_probeDevice.trodesconf"
    rec_header = convert_rec_header.read_header(trodesconf_file)

    hw_channel_map = convert_rec_header.make_hw_channel_map(
        metadata, rec_header.find("SpikeConfiguration")
    )
    ref_electrode_map = convert_rec_header.make_ref_electrode_map(
        metadata, rec_header.find("SpikeConfiguration")
    )

    convert_yaml.add_electrode_groups(
        nwbfile, metadata, probe_metadata, hw_channel_map, ref_electrode_map
    )

    recfile = [data_path / "20230622_sample_01_a1.rec"]
    rec_to_nwb_file = data_path / "20230622_155936.nwb"  # comparison file

    map_row_ephys_data_to_row_electrodes_table = list(range(len(nwbfile.electrodes)))

    add_raw_ephys(
        nwbfile,
        recfile,
        map_row_ephys_data_to_row_electrodes_table,
    )

    filename = "test_add_raw_ephys_single_rec.nwb"
    with pynwb.NWBHDF5IO(filename, "w") as io:
        io.write(nwbfile)

    with pynwb.NWBHDF5IO(filename, "r", load_namespaces=True) as io:
        read_nwbfile = io.read()
        assert "e-series" in read_nwbfile.acquisition
        assert read_nwbfile.acquisition["e-series"].data.chunks == (16384, 32)

        with pynwb.NWBHDF5IO(rec_to_nwb_file, "r", load_namespaces=True) as io2:
            old_nwbfile = io2.read()
            # check ordering worked correctly
            conversion = (
                read_nwbfile.acquisition["e-series"].conversion * MICROVOLTS_PER_VOLT
            )
            assert (
                (read_nwbfile.acquisition["e-series"].data[0, :] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[0, :]
            ).all()
            # check data shapes match
            assert (
                read_nwbfile.acquisition["e-series"].data.shape
                == old_nwbfile.acquisition["e-series"].data.shape
            )
            # check all values of one of the streams
            assert (
                (read_nwbfile.acquisition["e-series"].data[:, 0] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[:, 0]
            ).all()
            # check that timestamps are less than one sample different
            assert np.allclose(
                read_nwbfile.acquisition["e-series"].timestamps[:],
                old_nwbfile.acquisition["e-series"].timestamps[:],
                rtol=0,
                atol=1.0 / 30000,
            )
    os.remove(filename)


def test_add_raw_ephys_single_rec_probe_configuration():
    # load metadata yml and make nwb file
    metadata_path = data_path / "20230622_sample_metadataProbeReconfig.yml"
    probe_metadata = [data_path / "128c-4s6mm6cm-15um-26um-sl.yml"]
    metadata, probe_metadata = convert_yaml.load_metadata(metadata_path, probe_metadata)
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    # create the hw_channel map using the reconfig header
    trodesconf_file = data_path / "reconfig_probeDevice.trodesconf"
    rec_header = convert_rec_header.read_header(trodesconf_file)

    hw_channel_map = convert_rec_header.make_hw_channel_map(
        metadata, rec_header.find("SpikeConfiguration")
    )
    ref_electrode_map = convert_rec_header.make_ref_electrode_map(
        metadata, rec_header.find("SpikeConfiguration")
    )

    convert_yaml.add_electrode_groups(
        nwbfile, metadata, probe_metadata, hw_channel_map, ref_electrode_map
    )

    recfile = [data_path / "20230622_sample_01_a1.rec"]
    rec_to_nwb_file = (
        data_path / "probe_reconfig_20230622_155936.nwb"
    )  # comparison file

    map_row_ephys_data_to_row_electrodes_table = list(range(len(nwbfile.electrodes)))

    add_raw_ephys(
        nwbfile,
        recfile,
        map_row_ephys_data_to_row_electrodes_table,
    )

    filename = "test_add_raw_ephys_single_rec.nwb"
    with pynwb.NWBHDF5IO(filename, "w") as io:
        io.write(nwbfile)

    with pynwb.NWBHDF5IO(filename, "r", load_namespaces=True) as io:
        read_nwbfile = io.read()
        assert "e-series" in read_nwbfile.acquisition
        assert read_nwbfile.acquisition["e-series"].data.chunks == (16384, 32)

        with pynwb.NWBHDF5IO(rec_to_nwb_file, "r", load_namespaces=True) as io2:
            old_nwbfile = io2.read()
            # check ordering worked correctly
            conversion = (
                read_nwbfile.acquisition["e-series"].conversion * MICROVOLTS_PER_VOLT
            )
            assert (
                (read_nwbfile.acquisition["e-series"].data[0, :] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[0, :]
            ).all()
            # check data shapes match
            assert (
                read_nwbfile.acquisition["e-series"].data.shape
                == old_nwbfile.acquisition["e-series"].data.shape
            )
            # check all values of one of the streams
            assert (
                (read_nwbfile.acquisition["e-series"].data[:, 0] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[:, 0]
            ).all()
            # check that timestamps are less than one sample different
            assert np.allclose(
                read_nwbfile.acquisition["e-series"].timestamps[:],
                old_nwbfile.acquisition["e-series"].timestamps[:],
                rtol=0,
                atol=1.0 / 30000,
            )

    os.remove(filename)


def test_add_raw_ephys_two_epoch():
    # load metadata yml and make nwb file
    metadata_path = data_path / "20230622_sample_metadata.yml"
    probe_metadata = [data_path / "tetrode_12.5.yml"]
    metadata, probe_metadata = convert_yaml.load_metadata(metadata_path, probe_metadata)
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    # create the hw_channel map using the reconfig header
    trodesconf_file = data_path / "20230622_sample_01_a1.rec"
    rec_header = convert_rec_header.read_header(trodesconf_file)

    hw_channel_map = convert_rec_header.make_hw_channel_map(
        metadata, rec_header.find("SpikeConfiguration")
    )
    ref_electrode_map = convert_rec_header.make_ref_electrode_map(
        metadata, rec_header.find("SpikeConfiguration")
    )

    convert_yaml.add_electrode_groups(
        nwbfile, metadata, probe_metadata, hw_channel_map, ref_electrode_map
    )

    recfile = [
        data_path / "20230622_sample_01_a1.rec",
        data_path / "20230622_sample_02_a1.rec",
    ]
    rec_to_nwb_file = data_path / "minirec20230622_.nwb"  # comparison file

    map_row_ephys_data_to_row_electrodes_table = list(range(len(nwbfile.electrodes)))

    add_raw_ephys(
        nwbfile,
        recfile,
        map_row_ephys_data_to_row_electrodes_table,
    )

    filename = "test_add_raw_ephys_single_rec.nwb"
    with pynwb.NWBHDF5IO(filename, "w") as io:
        io.write(nwbfile)

    with pynwb.NWBHDF5IO(filename, "r", load_namespaces=True) as io:
        read_nwbfile = io.read()
        assert "e-series" in read_nwbfile.acquisition
        assert read_nwbfile.acquisition["e-series"].data.chunks == (16384, 32)

        with pynwb.NWBHDF5IO(rec_to_nwb_file, "r", load_namespaces=True) as io2:
            old_nwbfile = io2.read()
            print(
                read_nwbfile.acquisition["e-series"].data.shape,
                old_nwbfile.acquisition["e-series"].data.shape,
            )

            # check ordering worked correctly
            conversion = (
                read_nwbfile.acquisition["e-series"].conversion * MICROVOLTS_PER_VOLT
            )
            assert (
                (read_nwbfile.acquisition["e-series"].data[0, :] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[0, :]
            ).all()
            # check data shapes match
            assert (
                read_nwbfile.acquisition["e-series"].data.shape
                == old_nwbfile.acquisition["e-series"].data.shape
            )
            # check all values of one of the streams
            assert (
                (read_nwbfile.acquisition["e-series"].data[:, 0] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[:, 0]
            ).all()
            # check that timestamps are less than one sample different
            assert np.allclose(
                read_nwbfile.acquisition["e-series"].timestamps[:],
                old_nwbfile.acquisition["e-series"].timestamps[:],
                rtol=0,
                atol=1.0 / 30000,
            )

    os.remove(filename)


def _spike_config(*raw_scaling_to_uv: str | None) -> ElementTree.Element:
    """A SpikeConfiguration with one ntrode per ``rawScalingToUv`` value (None:
    attribute absent)."""
    spike_config = ElementTree.Element("SpikeConfiguration")
    for ntrode_id, value in enumerate(raw_scaling_to_uv, start=1):
        attrib = {"id": str(ntrode_id)}
        if value is not None:
            attrib["rawScalingToUv"] = value
        ElementTree.SubElement(spike_config, "SpikeNTrode", attrib)
    return spike_config


def test_raw_scaling_from_header_without_yaml_value():
    assert get_raw_scaling_to_uv(_spike_config("0.195"), {}, "a.rec") == 0.195


def test_raw_scaling_falls_back_to_yaml():
    metadata = {"raw_data_to_volts": 1.95e-7}
    scaling = get_raw_scaling_to_uv(_spike_config(None), metadata, "a.rec")
    assert scaling == pytest.approx(0.195)


def test_raw_scaling_missing_everywhere_raises_naming_file():
    with pytest.raises(ValueError, match=r"old\.rec.*raw_data_to_volts"):
        get_raw_scaling_to_uv(_spike_config(None), {}, "old.rec")


def test_raw_scaling_header_wins_and_warns_on_yaml_mismatch(caplog):
    metadata = {"raw_data_to_volts": 1.0}
    with caplog.at_level(logging.WARNING, logger="convert"):
        scaling = get_raw_scaling_to_uv(_spike_config("0.195"), metadata, "a.rec")
    assert scaling == 0.195
    assert "raw_data_to_volts" in caplog.text


@pytest.mark.parametrize(
    "values",
    [("0.195", "0.195", "0.38"), ("0.195", None)],
    ids=["different", "partly_missing"],
)
def test_raw_scaling_ntrodes_disagree_raises(values):
    with pytest.raises(ValueError, match=r"a\.rec.*different rawScalingToUv"):
        get_raw_scaling_to_uv(
            _spike_config(*values), {"raw_data_to_volts": 1.95e-7}, "a.rec"
        )


@pytest.mark.parametrize("yaml_volts", [0.0, -1.95e-7])
def test_raw_scaling_yaml_fallback_not_positive_raises(yaml_volts):
    with pytest.raises(ValueError, match=r"old\.rec.*raw_data_to_volts"):
        get_raw_scaling_to_uv(
            _spike_config(None), {"raw_data_to_volts": yaml_volts}, "old.rec"
        )


def test_raw_scaling_ntrodes_agree():
    scaling = get_raw_scaling_to_uv(_spike_config("0.195", "0.195"), {}, "a.rec")
    assert scaling == 0.195


def test_raw_scaling_yaml_fallback_warns_when_not_trodes_default(caplog):
    """Without rawScalingToUv Trodes uses about 0.195 uV; a YAML value of 1 (V)
    would scale the data by 10**6 relative to that, so it warns (and is used)."""
    with caplog.at_level(logging.WARNING, logger="convert"):
        scaling = get_raw_scaling_to_uv(
            _spike_config(None), {"raw_data_to_volts": 1.0}, "old.rec"
        )
    assert scaling == pytest.approx(1e6)
    assert "old.rec" in caplog.text and "0.195" in caplog.text


def test_raw_scaling_yaml_fallback_trodes_default_does_not_warn(caplog):
    with caplog.at_level(logging.WARNING, logger="convert"):
        get_raw_scaling_to_uv(
            _spike_config(None), {"raw_data_to_volts": 1.95e-7}, "old.rec"
        )
    assert caplog.text == ""


def test_raw_scaling_matching_yaml_value_does_not_warn(caplog):
    metadata = {"raw_data_to_volts": 1.95e-7}
    with caplog.at_level(logging.WARNING, logger="convert"):
        get_raw_scaling_to_uv(_spike_config("0.19500000000000001"), metadata, "a.rec")
    assert caplog.text == ""
