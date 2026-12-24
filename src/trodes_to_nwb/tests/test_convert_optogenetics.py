import numpy as np
import pytest
from ndx_franklab_novela import CameraDevice
from ndx_ophys_devices import (
    ExcitationSource,
    ExcitationSourceModel,
    OpticalFiber,
    OpticalFiberModel,
    ViralVector,
    ViralVectorInjection,
)
from ndx_optogenetics import (
    OptogeneticEpochsTable,
    OptogeneticViruses,
    OptogeneticVirusInjections,
)
from pynwb import NWBHDF5IO, TimeSeries

from trodes_to_nwb import convert, convert_optogenetics, convert_yaml
from trodes_to_nwb.convert_dios import add_dios
from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.convert_intervals import add_epochs
from trodes_to_nwb.data_scanner import get_file_info
from trodes_to_nwb.tests.test_convert_rec_header import default_test_xml_tree
from trodes_to_nwb.tests.utils import data_path


def test_add_optogenetic_devices():
    metadata_path = data_path / "20230622_sample_metadata.yml"
    device_paths = convert.get_included_device_metadata_paths()
    metadata, device_metadata = convert_yaml.load_metadata(metadata_path, device_paths)
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    convert_optogenetics.add_optogenetics(nwbfile, metadata, device_metadata)
    assert "optogenetic_experiment_metadata" in nwbfile.lab_meta_data
    opto_data = nwbfile.lab_meta_data["optogenetic_experiment_metadata"]
    assert isinstance(opto_data.optogenetic_viruses, OptogeneticViruses)
    assert isinstance(opto_data.optogenetic_viruses["demo_virus_1"], ViralVector)
    assert isinstance(
        opto_data.optogenetic_virus_injections,
        OptogeneticVirusInjections,
    )
    assert isinstance(
        opto_data.optogenetic_virus_injections["Injection 1"], ViralVectorInjection
    )
    assert isinstance(
        nwbfile.device_models["Omicron LuxX+ 488-100"], ExcitationSourceModel
    )
    assert isinstance(nwbfile.devices["Omicron LuxX+ Blue"], ExcitationSource)
    assert isinstance(nwbfile.device_models["demo fiber device"], OpticalFiberModel)
    assert isinstance(nwbfile.devices["Fiber 1"], OpticalFiber)


@pytest.fixture(scope="module")
def nwbfile_with_optogenetic_epochs():
    """Build an in-memory NWB file for the sample session with opto epochs added.

    The two fs_gui protocols differ in geometry shape: theta has 1 region of 7
    nodes, ripple has 3 regions of 4 nodes, so both rows are padded to (3, 7, 2).
    """
    metadata_path = data_path / "20230622_sample_metadata.yml"
    device_paths = convert.get_included_device_metadata_paths()
    metadata, device_metadata = convert_yaml.load_metadata(metadata_path, device_paths)
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    file_info = get_file_info(data_path)
    file_info = file_info[file_info.animal == "sample"]
    file_info = file_info[file_info.date == 20230622]
    rec_dci = RecFileDataChunkIterator(
        file_info[file_info.file_extension == ".rec"].full_path.to_list(),
        stream_id="trodes",
    )
    add_epochs(nwbfile, file_info, rec_dci.neo_io)
    recfile = [
        data_path / "20230622_sample_01_a1.rec",
        data_path / "20230622_sample_02_a1.rec",
    ]
    add_dios(nwbfile, recfile, metadata)
    convert_yaml.add_subject(nwbfile, metadata)
    convert_yaml.add_tasks(nwbfile, metadata)
    convert_yaml.add_cameras(nwbfile, metadata)
    convert_optogenetics.add_optogenetics(nwbfile, metadata, device_metadata)
    convert_optogenetics.add_optogenetic_epochs(nwbfile, metadata, data_path)
    return nwbfile


def test_add_optogenetic_epochs(nwbfile_with_optogenetic_epochs):
    nwbfile = nwbfile_with_optogenetic_epochs
    # test added info
    assert isinstance(nwbfile.intervals["optogenetic_epochs"], OptogeneticEpochsTable)
    opto_df = nwbfile.intervals["optogenetic_epochs"].to_dataframe()
    np.allclose(opto_df.start_time.values, np.array([1.68747480e09, 1.68747482e09]))
    np.allclose(opto_df.stop_time.values, np.array([1.68747481e09, 1.68747484e09]))
    assert opto_df.stimulation_on.values[0]
    assert opto_df.spatial_filter_region_node_coordinates_in_pixels.values[0].shape == (
        3,
        7,
        2,
    )
    assert isinstance(opto_df.spatial_filter_cameras.values[0][0], CameraDevice)
    assert opto_df.spatial_filter_cameras.values[0][0].name == "camera_device 0"
    assert opto_df.spatial_filter_cameras_cm_per_pixel.values[0][0] == 0.1
    stim_obj = opto_df.stimulus_signal.values[0]
    assert isinstance(stim_obj, TimeSeries)
    assert stim_obj.name == "Light_1"
    assert np.allclose(stim_obj.timestamps, np.array([1.68747480e09, 1.68747483e09]))
    assert np.allclose(opto_df.wavelength_in_nm.values, np.array([488.0, 500.0]))


def test_compile_geometry_filters_pads_short_regions():
    # zone 52 has 4 nodes and zone 56 has 7 in the sample track geometry
    filters = [
        {
            "trackgeometry": {
                "filename": str(data_path / "fsgui_geometry.trackgeometry"),
                "zone_id": zone_id,
            },
            "cameraWidth": 1000,
            "cameraHeight": 500,
        }
        for zone_id in (52, 56)
    ]
    nodes = convert_optogenetics.compile_geometry_filters(filters)[
        "spatial_filter_region_node_coordinates_in_pixels"
    ]
    assert nodes.shape == (2, 7, 2)
    assert np.all(nodes[0, 4:] == -1)
    assert np.all(nodes[0, :4] >= 0)
    assert np.all(nodes[1] >= 0)


def test_optogenetic_epochs_node_padding_round_trip(
    tmp_path, nwbfile_with_optogenetic_epochs
):
    """Padding written to the integer column reads back as -1, not a pixel."""
    nwb_path = tmp_path / "opto_padding.nwb"
    with NWBHDF5IO(nwb_path, "w") as io:
        io.write(nwbfile_with_optogenetic_epochs)

    with NWBHDF5IO(nwb_path, "r", load_namespaces=True) as io:
        nodes = (
            io.read()
            .intervals["optogenetic_epochs"][
                "spatial_filter_region_node_coordinates_in_pixels"
            ]
            .data[:]
        )

    assert np.issubdtype(nodes.dtype, np.integer)
    assert nodes.shape == (2, 3, 7, 2)
    # -1 is the padding value documented by the ndx-franklab-novela spec
    # epoch 1 (theta): one 7-node region, then two padded regions
    assert np.all(nodes[0, 0] >= 0)
    assert np.all(nodes[0, 1:] == -1)
    # epoch 2 (ripple): three 4-node regions, each padded to 7 nodes
    assert np.all(nodes[1, :, :4] >= 0)
    assert np.all(nodes[1, :, 4:] == -1)
