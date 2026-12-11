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
from pynwb import TimeSeries
from pynwb.behavior import BehavioralEvents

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


def test_add_optogenetic_epochs():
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


@pytest.fixture(scope="module")
def sample_session():
    """Metadata, file info and neo_io of the 20230622 sample session."""
    metadata, _ = convert_yaml.load_metadata(
        data_path / "20230622_sample_metadata.yml", []
    )
    file_info = get_file_info(data_path)
    file_info = file_info[(file_info.animal == "sample") & (file_info.date == 20230622)]
    rec_dci = RecFileDataChunkIterator(
        file_info[file_info.file_extension == ".rec"].full_path.to_list(),
        stream_id="trodes",
    )
    return metadata, file_info, rec_dci.neo_io


def compile_theta_opto_rows(
    sample_session, epoch_map, opto_epochs, epochs_without_rec=()
):
    """Compile the theta-trigger opto rows for the sample session with its
    epochs renumbered by ``epoch_map`` and the .rec files of
    ``epochs_without_rec`` (new numbers) left out of the session.

    Returns the epochs table built by add_epochs and the compiled rows.
    """
    metadata, file_info, neo_io = sample_session
    session_df = file_info.assign(epoch=file_info.epoch.map(epoch_map))
    session_df = session_df[
        ~(
            session_df.epoch.isin(epochs_without_rec)
            & (session_df.file_extension == ".rec")
        )
    ]
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    add_epochs(nwbfile, session_df, neo_io)
    convert_yaml.add_cameras(nwbfile, metadata)
    nwbfile.create_processing_module("behavior", "behavior").add(
        BehavioralEvents(
            name="behavioral_events",
            time_series=[
                TimeSeries(
                    name="Light_1", data=[0, 1], timestamps=[0.0, 1.0], unit="N/A"
                )
            ],
        )
    )
    fs_gui_metadata = {**metadata["fs_gui_yamls"][0], "epochs": opto_epochs}
    rows = convert_optogenetics.compile_opto_entries(
        fs_gui_metadata, nwbfile, data_path
    )
    return nwbfile.epochs.to_dataframe(), rows


@pytest.mark.parametrize(
    "epoch_map", [{1: 2, 2: 3}, {1: 0, 2: 1}], ids=["epochs_2_3", "epochs_0_1"]
)
def test_opto_epochs_matched_by_epoch_number(sample_session, epoch_map):
    """Each opto row takes the times and name of its own epoch, whatever the
    epochs are numbered."""
    epochs = sorted(epoch_map.values())
    epoch_df, rows = compile_theta_opto_rows(sample_session, epoch_map, epochs)
    assert [row["epoch_number"] for row in rows] == epochs
    for row in rows:
        tag = f"{row['epoch_number']:02d}_a1"
        epoch_row = epoch_df[epoch_df.tags.str[0] == tag].iloc[0]
        assert row["epoch_name"] == tag
        assert row["start_time"] == epoch_row.start_time
        assert row["stop_time"] == epoch_row.stop_time


def test_opto_epoch_after_epoch_without_rec(sample_session):
    """add_epochs skips an epoch with no .rec file; later epochs still match."""
    epoch_df, rows = compile_theta_opto_rows(
        sample_session, {1: 1, 2: 2}, [2], epochs_without_rec=[1]
    )
    assert list(epoch_df.tags.str[0]) == ["02_a1"]
    assert rows[0]["epoch_name"] == "02_a1"
    assert rows[0]["start_time"] == epoch_df.start_time.iloc[0]
    assert rows[0]["stop_time"] == epoch_df.stop_time.iloc[0]


@pytest.mark.parametrize(
    "missing_epoch, epochs_without_rec",
    [(1, [1]), (0, [])],
    ids=["epoch_without_rec", "epoch_0"],
)
def test_opto_epoch_missing_from_epochs_table_raises(
    sample_session, missing_epoch, epochs_without_rec
):
    with pytest.raises(
        ValueError, match=rf"Epoch {missing_epoch} .*fsgui_theta_trigger\.yaml"
    ):
        compile_theta_opto_rows(
            sample_session,
            {1: 1, 2: 2},
            [missing_epoch],
            epochs_without_rec=epochs_without_rec,
        )
