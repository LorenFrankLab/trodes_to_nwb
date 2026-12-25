import copy
import re
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import yaml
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
from pynwb.behavior import BehavioralEvents

from trodes_to_nwb import convert, convert_optogenetics, convert_yaml
from trodes_to_nwb.convert_dios import add_dios
from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.convert_intervals import add_epochs
from trodes_to_nwb.data_scanner import get_file_info
from trodes_to_nwb.tests.test_convert_rec_header import default_test_xml_tree
from trodes_to_nwb.tests.utils import data_path


def test_add_optogenetic_devices():
    metadata, device_metadata = _sample_metadata()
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
    metadata, device_metadata = _sample_metadata()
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
    convert_optogenetics.add_optogenetic_epochs(
        nwbfile, metadata, data_path, sampling_rate=30_000
    )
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
    # the scripts give the lockout in ms: 80 (theta) and 250 (ripple); at 30 kHz
    assert opto_df.theta_filter_lockout_period_in_samples.tolist() == [2400, -1]
    assert opto_df.ripple_filter_lockout_period_in_samples.tolist() == [-1, 7500]
    # both have zones as a condition, and the lockout holds for them too
    assert opto_df.spatial_filter_lockout_period_in_samples.tolist() == [2400, 7500]


def test_compile_opto_entries_missing_yaml_names_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match=re.escape(str(tmp_path))):
        convert_optogenetics.compile_opto_entries(
            fs_gui_metadata={"name": "fsgui_theta_trigger.yaml"},
            nwbfile=None,
            file_dir=tmp_path,
            sampling_rate=30_000,
        )


ZONE_7 = "Zone id: 7\nnodes_x: 0.1 0.2 0.3\nnodes_y: 0.5 0.6 0.7\n"


def _geometry_filter(filename):
    return {
        "trackgeometry": {"filename": filename, "zone_id": 7},
        "cameraWidth": 100,
        "cameraHeight": 10,
    }


def test_geometry_file_is_found_next_to_fs_gui_yaml(tmp_path):
    """The yaml names the file by its path on the recording computer. The name used
    here is that of a sample file with other zones, which must not be read."""
    name = "fsgui_geometry.trackgeometry"
    (tmp_path / name).write_text(ZONE_7)
    nodes = convert_optogenetics.compile_geometry_filters(
        [_geometry_filter(f"/not/on/this/computer/{name}")], tmp_path
    )["spatial_filter_region_node_coordinates_in_pixels"]
    np.testing.assert_allclose(nodes, [[[10, 5], [20, 6], [30, 7]]])


def _nwbfile_with_epochs(metadata, n_epochs):
    """An NWB file with the metadata's cameras, ``n_epochs`` epochs and the DIO
    channel that the sample's stimulation scripts drive."""
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    for epoch in range(1, n_epochs + 1):
        nwbfile.add_epoch(float(epoch), epoch + 0.5, [f"{epoch:02d}"])
    light = TimeSeries(name="Light_1", data=[1], unit="N/A", timestamps=[1.0])
    behavior = nwbfile.create_processing_module("behavior", "behavior")
    behavior.add(BehavioralEvents(name="behavioral_events", time_series=light))
    convert_yaml.add_cameras(nwbfile, metadata)
    return nwbfile


@lru_cache(maxsize=1)
def _loaded_sample_metadata():
    return convert_yaml.load_metadata(
        data_path / "20230622_sample_metadata.yml",
        convert.get_included_device_metadata_paths(),
    )


def _sample_metadata():
    """The sample's metadata, read once; a copy, as conversions change it."""
    return copy.deepcopy(_loaded_sample_metadata())


def test_geometry_file_is_found_next_to_fs_gui_yaml_outside_file_dir(tmp_path):
    """The metadata may give the yaml's full path, in a folder of its own."""
    metadata, _ = _sample_metadata()
    script = metadata["fs_gui_yamls"][1] | {
        "name": str(data_path / "fsgui_ripple_trigger.yaml")
    }
    (row,) = convert_optogenetics.compile_opto_entries(
        script,
        _nwbfile_with_epochs(metadata, 2),
        file_dir=tmp_path,
        sampling_rate=30_000,
    )
    nodes = row["spatial_filter_region_node_coordinates_in_pixels"]
    assert nodes.shape == (3, 4, 2)


def test_script_without_lockout_time_names_script_and_field(tmp_path):
    metadata, _ = _sample_metadata()
    script = yaml.safe_load((data_path / "fsgui_ripple_trigger.yaml").read_text())
    for node in script["nodes"]:
        node.pop("lockout_time", None)
    path = tmp_path / "no_lockout.yaml"
    path.write_text(yaml.safe_dump(script))
    with pytest.raises(ValueError, match=rf"{path}.*lockout_time"):
        convert_optogenetics.compile_opto_entries(
            metadata["fs_gui_yamls"][1] | {"name": str(path)},
            _nwbfile_with_epochs(metadata, 2),
            file_dir=tmp_path,
            sampling_rate=30_000,
        )


@pytest.mark.parametrize(
    "location", ["metadata/fsgui/BOX.trackgeometry", "metadata/box.trackgeometry"]
)
def test_geometry_file_with_other_case_or_in_the_folder_above(tmp_path, location):
    script_dir = tmp_path / "metadata" / "fsgui"
    script_dir.mkdir(parents=True)
    (tmp_path / location).write_text(ZONE_7)
    found = convert_optogenetics._find_geometry_file(
        "/not/here/box.trackgeometry", script_dir
    )
    assert found.samefile(tmp_path / location)


def test_geometry_file_with_the_exact_name_is_preferred(tmp_path):
    """A file named exactly as in the script, in the folder above, is used before
    one in the script's folder whose name differs in case."""
    script_dir = tmp_path / "fsgui"
    script_dir.mkdir()
    (script_dir / "BOX.trackgeometry").write_text(ZONE_7)
    if (script_dir / "box.trackgeometry").is_file():
        pytest.skip("the file system ignores case")
    (tmp_path / "box.trackgeometry").write_text(ZONE_7)
    found = convert_optogenetics._find_geometry_file("box.trackgeometry", script_dir)
    assert found == tmp_path / "box.trackgeometry"


def test_geometry_file_in_the_folder_above_a_relative_script_folder(
    tmp_path, monkeypatch
):
    """The script's folder can be given relative to the current one, as ".."."""
    (tmp_path / "session" / "fsgui" / "run").mkdir(parents=True)
    path = tmp_path / "session" / "box.trackgeometry"
    path.write_text(ZONE_7)
    monkeypatch.chdir(tmp_path / "session" / "fsgui" / "run")
    found = convert_optogenetics._find_geometry_file("box.trackgeometry", Path(".."))
    assert found.samefile(path)


def test_geometry_files_that_differ_only_in_case_are_ambiguous(tmp_path):
    names = ["BOX.trackgeometry", "Box.trackgeometry"]
    for name in names:
        (tmp_path / name).write_text(ZONE_7)
    if len(list(tmp_path.iterdir())) == 1:
        pytest.skip("the file system ignores case")
    with pytest.raises(FileNotFoundError, match="box.trackgeometry"):
        convert_optogenetics.compile_geometry_filters(
            [_geometry_filter("box.trackgeometry")], tmp_path
        )


@pytest.fixture
def write_script(tmp_path):
    """Write the sample's ripple script with other filters, in the folder of its
    track geometry file.

    The sample's stimulation is triggered by a ripple, on the condition that the
    animal is slow and in one of three zones.
    """
    shutil.copy(data_path / "fsgui_geometry.trackgeometry", tmp_path)
    protocol = yaml.safe_load((data_path / "fsgui_ripple_trigger.yaml").read_text())
    (action,) = [x for x in protocol["nodes"] if "action-type" in x["type_id"]]
    speed, zones = action["condition_id"]["children"]
    ripple_trigger = action["trigger_id"]
    # a node that is no filter
    (camera_id,) = [
        x["instance_id"]
        for x in protocol["nodes"]
        if x["type_id"] == "trodes-camera-data-type"
    ]
    camera = {"data": {"value": camera_id}, "children": []}

    def write(name, trigger="ripple", conditions=()):
        action["trigger_id"] = {
            "zone": zones["children"][0],
            "ripple": ripple_trigger,
            "speed": speed,
            "camera": camera,
        }[trigger]
        children = [
            {"speed": speed, "zones": zones, "camera": camera}[x] for x in conditions
        ]
        action["condition_id"] = {"data": {"value": "gate-and"}, "children": children}
        if not children:
            action["condition_id"] = None
        path = tmp_path / name
        path.write_text(yaml.safe_dump(protocol))
        return str(path)

    return write


def _written_epochs(tmp_path, scripts):
    """The optogenetic epochs table of an NWB file, with one script per epoch."""
    metadata, device_metadata = _sample_metadata()
    metadata["fs_gui_yamls"] = [
        metadata["fs_gui_yamls"][1] | {"name": script, "epochs": [epoch]}
        for epoch, script in enumerate(scripts, start=1)
    ]
    nwbfile = _nwbfile_with_epochs(metadata, len(scripts))
    convert_yaml.add_subject(nwbfile, metadata)
    convert_optogenetics.add_optogenetics(nwbfile, metadata, device_metadata)
    convert_optogenetics.add_optogenetic_epochs(
        nwbfile, metadata, tmp_path, sampling_rate=20_000
    )
    path = tmp_path / "opto.nwb"
    with NWBHDF5IO(path, "w") as io:
        io.write(nwbfile)
    with NWBHDF5IO(path, "r") as io:
        return io.read().intervals["optogenetic_epochs"].to_dataframe()


def test_zone_trigger_is_recorded_as_spatial_filter(tmp_path, write_script):
    epochs = _written_epochs(tmp_path, [write_script("zone.yaml", trigger="zone")])

    (row,) = epochs.itertuples()
    assert row.spatial_filter_on
    assert not row.ripple_filter_on and not row.theta_filter_on
    assert np.isnan(row.theta_filter_phase_in_deg)
    assert row.spatial_filter_lockout_period_in_samples == 5000  # 250 ms at 20 kHz
    # only zone 54, the trigger's
    assert row.spatial_filter_region_node_coordinates_in_pixels.shape == (1, 4, 2)
    assert [camera.name for camera in row.spatial_filter_cameras] == ["camera_device 0"]


def test_epochs_with_and_without_filters(tmp_path, write_script):
    """The epoch without filters is written whether it is before or after the other."""
    unfiltered = write_script("none.yaml")
    filtered = write_script("both.yaml", conditions=["speed", "zones"])
    epochs = _written_epochs(tmp_path, [unfiltered, filtered, unfiltered])

    first, middle, last = epochs.itertuples()
    assert middle.speed_filter_on and middle.spatial_filter_on
    assert middle.speed_filter_threshold_in_cm_per_s == 8.0
    assert len(middle.spatial_filter_cameras) == 1
    assert np.all(middle.spatial_filter_region_node_coordinates_in_pixels >= 0)
    for row in (first, last):
        assert not row.speed_filter_on and not row.spatial_filter_on
        assert np.isnan(row.speed_filter_threshold_in_cm_per_s)
        assert not row.speed_filter_on_above_threshold
        assert len(row.spatial_filter_cameras) == 0
        assert len(row.spatial_filter_cameras_cm_per_pixel) == 0
        nodes = row.spatial_filter_region_node_coordinates_in_pixels
        assert nodes.shape == (3, 4, 2)
        assert np.all(nodes == -1)


def test_trigger_zone_that_is_also_a_condition_is_one_region(tmp_path, write_script):
    script = write_script("zone.yaml", trigger="zone", conditions=["zones"])
    (row,) = _written_epochs(tmp_path, [script]).itertuples()
    # the trigger's zone 54, then the other two of the condition
    assert row.spatial_filter_region_node_coordinates_in_pixels.shape == (3, 4, 2)
    assert np.all(row.spatial_filter_region_node_coordinates_in_pixels >= 0)


def test_each_zone_is_read_from_its_own_file_and_scaled_by_its_own_camera(tmp_path):
    (tmp_path / "a.trackgeometry").write_text(ZONE_7)
    (tmp_path / "b.trackgeometry").write_text(
        "Zone id: 7\nnodes_x: 0.4 0.5\nnodes_y: 0.1 0.2\n"
    )
    filters = [_geometry_filter(f"{name}.trackgeometry") for name in "ab"]
    filters[1] |= {"cameraWidth": 10, "cameraHeight": 20}
    nodes = convert_optogenetics.compile_geometry_filters(filters, tmp_path)[
        "spatial_filter_region_node_coordinates_in_pixels"
    ]
    assert nodes[1].tolist() == [[4, 2], [5, 4], [-1, -1]]


def test_zone_that_is_not_in_the_geometry_file_raises(tmp_path):
    (tmp_path / "a.trackgeometry").write_text(ZONE_7)
    zone_99 = _geometry_filter("a.trackgeometry")
    zone_99["trackgeometry"]["zone_id"] = 99
    with pytest.raises(ValueError, match=r"\[99\].*a\.trackgeometry"):
        convert_optogenetics.compile_geometry_filters([zone_99], tmp_path)


def test_speed_trigger_is_recorded_as_speed_filter(tmp_path, write_script):
    epochs = _written_epochs(tmp_path, [write_script("speed.yaml", trigger="speed")])
    (row,) = epochs.itertuples()
    assert row.speed_filter_on
    assert row.speed_filter_threshold_in_cm_per_s == 8.0
    assert not row.ripple_filter_on and not row.theta_filter_on


@pytest.mark.parametrize("filters", [{"trigger": "camera"}, {"conditions": ["camera"]}])
def test_filter_that_cannot_be_recorded_warns(tmp_path, write_script, caplog, filters):
    _written_epochs(tmp_path, [write_script("camera.yaml", **filters)])
    assert "'trodes-camera-data-type', which cannot be recorded" in caplog.text


def test_epochs_without_filters_have_no_filter_columns(tmp_path, write_script):
    epochs = _written_epochs(tmp_path, [write_script("none.yaml")])
    assert not [name for name in epochs if name.startswith(("speed", "spatial"))]


def test_missing_geometry_file_names_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match=re.escape(str(tmp_path))):
        convert_optogenetics.compile_geometry_filters(
            [_geometry_filter("fsgui_geometry.trackgeometry")], tmp_path
        )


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
    nodes = convert_optogenetics.compile_geometry_filters(filters, data_path)[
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
