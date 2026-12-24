"""Handles the conversion of optogenetic stimulation data and metadata from
state script logs and metadata files into NWB optogenetics extension objects.
Manages virus injections, optical fibers, and stimulation epoch tracking.
"""

import logging
import os
from pathlib import Path

import numpy as np
import yaml
from ndx_franklab_novela import FrankLabOptogeneticEpochsTable
from ndx_ophys_devices import (
    Effector,
    ExcitationSource,
    ExcitationSourceModel,
    FiberInsertion,
    OpticalFiber,
    OpticalFiberModel,
    ViralVector,
    ViralVectorInjection,
)
from ndx_optogenetics import (
    OptogeneticEffectors,
    OptogeneticExperimentMetadata,
    OptogeneticSitesTable,
    OptogeneticViruses,
    OptogeneticVirusInjections,
)
from pynwb import NWBFile

# Values of the optional filter columns for an epoch that does not use the filter
# (the node coordinates are padded in `add_optogenetic_epochs`)
UNUSED_FILTER_VALUES = {
    "speed_filter_on": False,
    "speed_filter_threshold_in_cm_per_s": np.nan,
    "speed_filter_on_above_threshold": False,
    "spatial_filter_on": False,
    "spatial_filter_lockout_period_in_samples": -1,
    "spatial_filter_cameras": [],
    "spatial_filter_cameras_cm_per_pixel": [],
}

# Fill value for unused (x, y) entries of
# `spatial_filter_region_node_coordinates_in_pixels`, which pads regions with
# fewer nodes (and epochs with fewer regions) up to a common shape. The column
# is integer-typed, so NaN cannot be stored; the ndx-franklab-novela spec
# documents (-1, -1) as the padding value.
NODE_COORDINATE_PADDING_VALUE = -1


def add_optogenetics(nwbfile: NWBFile, metadata: dict, device_metadata: list[dict]):
    """
    Add optogenetics data to the NWB file.

    Parameters
    ----------
    nwbfile : NWBFile
        The NWB file to which the optogenetics data will be added.
    metadata : dict
        Metadata containing information about the optogenetics data.
    device_metadata : list
        List of dictionaries containing metadata for devices used in the experiment.
    """
    logger = logging.getLogger("convert")
    necessary_metadata = [
        "virus_injection",
        "opto_excitation_source",
        "optical_fiber",
        "optogenetic_stimulation_software",
    ]

    if not (
        all(((x in metadata) and len(metadata[x]) > 0) for x in necessary_metadata)
    ):
        logger.info("No available optogenetic metadata")
        return

    # Add optogenetic experiment metadata
    logger.info("Adding optogenetic experiment metadata")
    virus, virus_injection, virus_effectors = make_virus_injection(
        metadata.get("virus_injection"), device_metadata
    )
    excitation_metadata = metadata.get("opto_excitation_source")
    if len(excitation_metadata) > 1:
        raise ValueError(
            "Multiple optogenetic sources are not supported. "
            "Please provide a single optogenetic source "
            "or submit request for new feature."
        )
    excitation_metadata = excitation_metadata[0]
    excitation_source = make_optogenetic_source(
        nwbfile, excitation_metadata, device_metadata
    )
    fiber_table = make_optical_fiber(
        nwbfile,
        metadata.get("optical_fiber"),
        excitation_source,
        list(virus_effectors.effectors.values())[0],
        device_metadata,
    )

    # add them combined metadata to the nwb file
    # Create experiment metadata container
    optogenetic_experiment_metadata = OptogeneticExperimentMetadata(
        optogenetic_sites_table=fiber_table,
        optogenetic_viruses=virus,
        optogenetic_virus_injections=virus_injection,
        optogenetic_effectors=virus_effectors,
        stimulation_software=metadata["optogenetic_stimulation_software"],
    )
    nwbfile.add_lab_meta_data(optogenetic_experiment_metadata)


def make_optogenetic_source(
    nwbfile: NWBFile, source_metadata: dict, device_metadata: list[dict]
) -> ExcitationSource:
    """Create an ExcitationSource object and add it to the NWB file.

    Parameters:
    ----------
        nwbfile (NWBFile): The NWB file to which the excitation source will be added.
        source_metadata (dict): Metadata for the excitation source.
        device_metadata (List[dict]): Metadata for the excitation device used in the experiment.

    Returns:
    -------
        ExcitationSource: The created ExcitationSource object.
    """
    model_metadata = get_optogenetic_source_device(
        source_metadata["model_name"], device_metadata
    )
    excitation_source_model = ExcitationSourceModel(
        name=source_metadata["model_name"],
        description=model_metadata["description"],
        manufacturer=model_metadata["manufacturer"],
        source_type=model_metadata.get(
            "source_type", model_metadata.get("illumination_type", "unknown")
        ),  # dual option to maintain backwards compatibility
        excitation_mode=model_metadata.get(
            "excitation_mode", "unknown"
        ),  # default option to maintain backwards compatibility
        wavelength_range_in_nm=model_metadata["wavelength_range_in_nm"],
    )
    excitation_source = ExcitationSource(
        name=source_metadata["name"],
        model=excitation_source_model,
        power_in_W=float(source_metadata["power_in_W"]),
        intensity_in_W_per_m2=float(source_metadata["intensity_in_W_per_m2"]),
    )
    nwbfile.add_device_model(excitation_source_model)
    nwbfile.add_device(excitation_source)
    return excitation_source


def make_optical_fiber(
    nwbfile: NWBFile,
    fiber_metadata_list: dict,
    excitation_source: ExcitationSource,
    effector: Effector,
    device_metadata: list[dict],
) -> OpticalFiber:
    """Create an OptogeneticSitesTable and populate it with optical fiber site data.

    Note: Currently assumes all fibers have the same optogenetic source and effector.
    Please submit a feature request if this is not the case.

    Parameters:
    ----------
        nwbfile (NWBFile): The NWB file to which the optogenetic sites table will be added.
        fiber_metadata_list (dict): Metadata for the optical fibers.
        excitation_source (ExcitationSource): The excitation source associated with the optical fibers.
        effector (Effector): The effector associated with the optical fibers.
        device_metadata (List[dict]): list of available device metadata for lookup.

    Returns:
    -------
        OptogeneticSitesTable: The created OptogeneticSitesTable object.
    """
    # make the sites table
    optogenetic_sites_table = OptogeneticSitesTable(
        description="Information about optogenetic stimulation sites",
    )

    added_fiber_models = {}
    for fiber_metadata in fiber_metadata_list:
        model_name = fiber_metadata["hardware_name"]
        if model_name in added_fiber_models:
            optical_fiber_model = added_fiber_models[model_name]
        else:
            # get device metadata
            fiber_model_metadata = get_fiber_device(model_name, device_metadata)
            # make the fiber objects
            optical_fiber_model = OpticalFiberModel(
                name=fiber_metadata["hardware_name"],
                description=fiber_model_metadata["description"],
                model_number=fiber_model_metadata["fiber_model"],
                manufacturer=fiber_model_metadata["manufacturer"],
                numerical_aperture=float(fiber_model_metadata["numerical_aperture"]),
                core_diameter_in_um=float(fiber_model_metadata["core_diameter_in_um"]),
                active_length_in_mm=float(fiber_model_metadata["active_length_in_mm"]),
                ferrule_name=fiber_model_metadata["ferrule_name"],
                ferrule_diameter_in_mm=float(
                    fiber_model_metadata["ferrule_diameter_in_mm"]
                ),
            )
            added_fiber_models[model_name] = optical_fiber_model
            nwbfile.add_device_model(optical_fiber_model)

        fiber_insertion = FiberInsertion(
            insertion_position_ap_in_mm=float(fiber_metadata["ap_in_mm"]),
            insertion_position_ml_in_mm=float(fiber_metadata["ml_in_mm"]),
            insertion_position_dv_in_mm=float(fiber_metadata["dv_in_mm"]),
            insertion_angle_roll_in_deg=float(fiber_metadata["roll_in_deg"]),
            insertion_angle_pitch_in_deg=float(fiber_metadata["pitch_in_deg"]),
            insertion_angle_yaw_in_deg=float(fiber_metadata["yaw_in_deg"]),
            position_reference=fiber_metadata["reference"],
            hemisphere=fiber_metadata["hemisphere"],
            depth_in_mm=float(fiber_metadata.get("depth_in_mm", np.nan)),
        )

        # make the fiber object
        optical_fiber = OpticalFiber(
            name=fiber_metadata["name"],
            description=fiber_metadata["location"],
            model=optical_fiber_model,
            fiber_insertion=fiber_insertion,
        )
        # add the fiber to the NWB file
        nwbfile.add_device(optical_fiber)

        optogenetic_sites_table.add_row(
            excitation_source=excitation_source,
            optical_fiber=optical_fiber,
            effector=effector,
        )

    return optogenetic_sites_table


def make_virus_injection(
    virus_injection_metadata_list: list[dict], device_metadata: list[dict]
) -> tuple[OptogeneticViruses, OptogeneticVirusInjections]:
    """
    Add virus injection data to the NWB file.

    Parameters
    ----------
    virus_injection_metadata : dict
        Metadata containing information about the virus injection.
    device_metadata : list
        List of dictionaries containing metadata for virus "devices" used in the experiment.

    Returns
    -------
    Tuple[OptogeneticViruses, OptogeneticVirusInjections, OptogeneticEffectors]
        A tuple containing the OptogeneticViruses, OptogeneticVirusInjections,
        and OptogeneticEffectors objects.
    """
    included_viruses = {}
    injections_list = []
    effectors_list = []
    for virus_injection_metadata in virus_injection_metadata_list:
        # get virus "device"
        virus_name = virus_injection_metadata["virus_name"]
        if virus_name in included_viruses:
            virus = included_viruses[virus_name]
        else:
            virus_metadata = get_virus_device(
                virus_name,
                device_metadata=device_metadata,
            )
            # make the virus object
            virus = ViralVector(
                name=virus_name,
                construct_name=virus_metadata["construct_name"],
                description=virus_metadata["description"],
                manufacturer=virus_metadata["manufacturer"],
                titer_in_vg_per_ml=float(
                    virus_injection_metadata["titer_in_vg_per_ml"]
                ),
            )
            included_viruses[virus_name] = virus

        # validation
        hemisphere = virus_injection_metadata["hemisphere"].lower()
        if hemisphere not in ["left", "right"]:
            raise ValueError(
                f"Invalid hemisphere '{hemisphere}' in virus injection metadata. "
                "Expected 'left' or 'right'."
            )

        # make the injection object referencing the virus
        virus_injection = ViralVectorInjection(
            name=virus_injection_metadata["name"],
            description=virus_injection_metadata["description"],
            hemisphere=hemisphere,
            location=virus_injection_metadata["location"],
            ap_in_mm=float(virus_injection_metadata["ap_in_mm"]),
            ml_in_mm=float(virus_injection_metadata["ml_in_mm"]),
            dv_in_mm=float(virus_injection_metadata["dv_in_mm"]),
            roll_in_deg=float(virus_injection_metadata["roll_in_deg"]),
            pitch_in_deg=float(virus_injection_metadata["pitch_in_deg"]),
            yaw_in_deg=float(virus_injection_metadata["yaw_in_deg"]),
            reference=virus_injection_metadata["reference"],
            viral_vector=virus,
            volume_in_uL=float(virus_injection_metadata["volume_in_uL"]),
        )
        injections_list.append(virus_injection)

        effector = Effector(
            name=virus_injection.name,
            description=virus_injection.description,
            label=f"{virus_injection.name} {virus_injection.location}",
        )
        effectors_list.append(effector)

    # make the compiled objects
    optogenetic_viruses = OptogeneticViruses(
        viral_vectors=list(included_viruses.values())
    )
    optogenetic_virus_injections = OptogeneticVirusInjections(
        viral_vector_injections=injections_list
    )
    optogenetic_effectors = OptogeneticEffectors(effectors=effectors_list)

    return optogenetic_viruses, optogenetic_virus_injections, optogenetic_effectors


def get_virus_device(virus_name, device_metadata) -> dict:
    for device in device_metadata:
        if device.get("virus_name", None) == virus_name:
            return device
    raise ValueError(f"Virus with name '{virus_name}' not found in device metadata.")


def get_fiber_device(fiber_name, device_metadata) -> dict:
    for device in device_metadata:
        if device.get("hardware_name", None) == fiber_name:
            return device
    raise ValueError(
        f"Optical fiber model with name '{fiber_name}' not found in device metadata."
    )


def get_optogenetic_source_device(source_name, device_metadata) -> dict:
    for device in device_metadata:
        if device.get("model_name", None) == source_name:
            return device
    raise ValueError(
        f"Optogenetic source with name '{source_name}' not found in device metadata."
    )


def add_optogenetic_epochs(
    nwbfile: NWBFile,
    metadata: dict,
    file_dir: str,
    sampling_rate: float,
):
    """
    Add optogenetic epochs to the NWB file.

    Notes:
    - Assumes all epochs are stimulated with the same wavelength unless otherwise specified
    - Assumes that all optogenetic sites are included in each epoch
    If not, please submit a feature request.

    Parameters
    ----------
    nwbfile : NWBFile
        The NWB file to which the optogenetic epochs will be added.
    metadata : dict
        Metadata containing information about the optogenetic epochs.
    file_dir : str
        Directory containing the fs_gui yamls named in the metadata.
    sampling_rate : float
        Sampling rate (Hz) of the recording, for the lockout periods: fs_gui gives
        them in ms, and the table has them in samples.
    """
    logger = logging.getLogger("convert")
    opto_epochs_metadata = metadata.get("fs_gui_yamls", [])
    if len(opto_epochs_metadata) == 0:
        logger.info("No optogenetic epochs found in metadata.")
        return
    logger.info(f"Adding {len(opto_epochs_metadata)} optogenetic epochs.")

    sites_table = nwbfile.lab_meta_data[
        "optogenetic_experiment_metadata"
    ].optogenetic_sites_table
    opto_epochs_table = FrankLabOptogeneticEpochsTable(
        name="optogenetic_epochs",
        description="Metadata about optogenetic stimulation parameters per epoch",
        target_tables={"optogenetic_sites": sites_table},
    )

    # add the opto_sites and wavelength to each epoch metadata if not present
    opto_source = metadata.get("opto_excitation_source", [None])[0]
    default_wavelength = (
        opto_source.get("wavelength_in_nm", None) if opto_source else None
    )
    default_sites = np.arange(len(sites_table)).tolist()
    for fs_gui_metadata in opto_epochs_metadata:
        if "wavelength_in_nm" not in fs_gui_metadata:
            if default_wavelength is not None:
                fs_gui_metadata["wavelength_in_nm"] = default_wavelength
            else:
                raise ValueError(
                    "wavelength_in_nm not specified in either the fsgui yaml script or "
                    + "the experiment metadata yaml."
                )
        if "optogenetic_sites" not in fs_gui_metadata:
            fs_gui_metadata["optogenetic_sites"] = default_sites

    # loop through each fsgui script, which can apply to multiple epochs
    rows = []
    for fs_gui_metadata in opto_epochs_metadata:
        new_rows = compile_opto_entries(
            fs_gui_metadata=fs_gui_metadata,
            nwbfile=nwbfile,
            file_dir=file_dir,
            sampling_rate=sampling_rate,
        )
        rows.extend(new_rows)

    # every row needs the same columns: mark filters as off where only other rows
    # use them
    for column, value in UNUSED_FILTER_VALUES.items():
        if any(column in row for row in rows):
            for row in rows:
                row.setdefault(column, value)

    # ensure spatial geometry nodes have same shape in each row
    max_shape = [0, 0, 0]  # n_regions, n_nodes, 2 (x,y)
    for row in rows:
        nodes = row.get("spatial_filter_region_node_coordinates_in_pixels", None)
        if nodes is not None:
            max_shape = [
                max(max_shape[0], nodes.shape[0]),
                max(max_shape[1], nodes.shape[1]),
                max(max_shape[2], nodes.shape[2]),
            ]
    if max_shape != [0, 0, 0]:
        for row in rows:
            nodes = row.get("spatial_filter_region_node_coordinates_in_pixels", None)
            if nodes is None:
                row["spatial_filter_region_node_coordinates_in_pixels"] = np.full(
                    max_shape, NODE_COORDINATE_PADDING_VALUE, dtype=int
                )
            else:
                nodes = np.pad(
                    nodes,
                    (
                        (0, max_shape[0] - nodes.shape[0]),
                        (0, max_shape[1] - nodes.shape[1]),
                        (0, max_shape[2] - nodes.shape[2]),
                    ),
                    mode="constant",
                    constant_values=NODE_COORDINATE_PADDING_VALUE,
                )
                row["spatial_filter_region_node_coordinates_in_pixels"] = nodes

    for row in rows:
        opto_epochs_table.add_row(**row)

    nwbfile.add_time_intervals(opto_epochs_table)


def compile_opto_entries(
    fs_gui_metadata: dict,
    nwbfile: NWBFile,
    file_dir: str,
    sampling_rate: float,
) -> list[dict]:
    """
    Compile an entry for the optogenetic epochs table.

    Parameters
    ----------
    opto_epoch_metadata : dict
        Metadata containing information about the optogenetic epochs.
    nwbfile : NWBFile
        The NWB file to which the optogenetic epochs will be added.
    file_dir : str
        Directory containing the fs_gui yamls named in the metadata.
    sampling_rate : float
        Sampling rate (Hz) of the recording, for the lockout periods: fs_gui gives
        them in ms, and the table has them in samples.

    Returns
    -------
    List[dict]
        A list of dictionaries containing the compiled entries for the optogenetic epochs table.

    Raises
    ------
    FileNotFoundError
        If the fs_gui yaml is not in ``file_dir``; the message names the directory.
    """
    # load the fs_gui yaml
    fs_gui_path = Path(file_dir) / fs_gui_metadata["name"]
    if not fs_gui_path.is_file():
        raise FileNotFoundError(
            f"fs_gui yaml {fs_gui_metadata['name']!r} not found in "
            f"{Path(file_dir).absolute()}; pass the directory containing it to "
            "create_nwbs as fs_gui_dir"
        )
    protocol_metadata = None
    with open(fs_gui_path) as stream:
        protocol_metadata = yaml.safe_load(stream)
    protocol_metadata = {
        x["instance_id"]: x for x in protocol_metadata["nodes"]
    }  # dictionary of instance_ids to matadata

    # Find the opto metadata item
    opto_metadata = [
        x for x in protocol_metadata.values() if "action-type" in x["type_id"]
    ]
    if len(opto_metadata) == 0:
        raise ValueError(f"No opto metadata found in {fs_gui_path}")
    if len(opto_metadata) > 1:
        raise ValueError(f"More than one opto metadata found in {fs_gui_path}")
    opto_metadata = opto_metadata[0]

    lockout_in_samples = round(opto_metadata["lockout_time"] * sampling_rate / 1000)

    epoch_df = nwbfile.epochs.to_dataframe()

    new_rows = []
    # make a new row entry for each epoch this protocol was run
    for epoch in fs_gui_metadata["epochs"]:
        # info about the stimulus and epoch
        epoch_dict = {
            "pulse_length_in_ms": float(
                get_epoch_info_entry(opto_metadata, fs_gui_metadata, "pulseLength")
            ),
            "number_pulses_per_pulse_train": get_epoch_info_entry(
                opto_metadata, fs_gui_metadata, "nPulses"
            ),
            "period_in_ms": float(
                get_epoch_info_entry(opto_metadata, fs_gui_metadata, "sequencePeriod")
            ),
            "number_trains": get_epoch_info_entry(
                opto_metadata, fs_gui_metadata, "nOutputTrains"
            ),
            "intertrain_interval_in_ms": float(
                get_epoch_info_entry(opto_metadata, fs_gui_metadata, "trainInterval")
            ),
            "power_in_mW": float(fs_gui_metadata["power_in_mW"]),
            "stimulation_on": True,
            "start_time": epoch_df.start_time.values[
                epoch - 1
            ],  # get from nwbfile for epoch
            "stop_time": epoch_df.stop_time.values[epoch - 1],
            "epoch_name": epoch_df.tags.values[epoch - 1][0],
            "epoch_number": epoch,
            "convenience_code": opto_metadata["nickname"],
            "epoch_type": "optogenetic",
            "stimulus_signal": nwbfile.processing["behavior"]["behavioral_events"][
                fs_gui_metadata["dio_output_name"]
            ],
            "wavelength_in_nm": float(fs_gui_metadata.get("wavelength_in_nm", np.nan)),
            "optogenetic_sites": fs_gui_metadata.get("optogenetic_sites", []),
        }
        # info about the trigger condition
        trigger_dict = {
            "ripple_filter_on": False,
            "ripple_filter_num_above_threshold": -1,
            "ripple_filter_threshold_sd": -1,
            "ripple_filter_lockout_period_in_samples": -1,
            "theta_filter_on": False,
            "theta_filter_lockout_period_in_samples": -1,
            "theta_filter_phase_in_deg": np.nan,
            "theta_filter_reference_ntrode": -1,
        }
        geometry_filter_metadata_list = []  # from the trigger and the conditions
        if "trigger_id" in opto_metadata:
            trigger_id = opto_metadata["trigger_id"]["data"]["value"]
            trigger_metadata = protocol_metadata[trigger_id]
            # ripple trigger
            if "ripple" in trigger_metadata["type_id"]:
                trigger_dict["ripple_filter_on"] = True
                trigger_dict["ripple_filter_num_above_threshold"] = trigger_metadata[
                    "n_above_threshold"
                ]
                trigger_dict["ripple_filter_threshold_sd"] = trigger_metadata[
                    "sd_threshold"
                ]
                trigger_dict["ripple_filter_lockout_period_in_samples"] = (
                    lockout_in_samples
                )
            # theta trigger
            elif "theta" in trigger_metadata["type_id"]:
                trigger_dict["theta_filter_on"] = True
                trigger_dict["theta_filter_lockout_period_in_samples"] = (
                    lockout_in_samples
                )
                trigger_dict["theta_filter_phase_in_deg"] = trigger_metadata[
                    "theta_filter_degrees"
                ]
                trigger_dict["theta_filter_reference_ntrode"] = trigger_metadata[
                    "reference_ntrode"
                ]
            # stimulation while the animal is in a zone: what the NWB format calls
            # the spatial filter
            elif trigger_metadata["type_id"] == "geometry-filter-type":
                geometry_filter_metadata_list.append(trigger_metadata)
            else:
                logging.getLogger("convert").warning(
                    f"{fs_gui_path}: the stimulation is triggered by a "
                    f"{trigger_metadata['type_id']!r}, which cannot be recorded; epoch "
                    f"{epoch} is written without its trigger"
                )
        else:
            print("WARNING: Trigger info can not be pulled from statescript")

        # conditions for trigger activation (can be multiple)
        condition_dict = {}
        condition_ids = get_condition_ids(opto_metadata.get("condition_id", None))
        condition_ids.extend(get_condition_ids(opto_metadata.get("filter_id", None)))
        for condition_id in condition_ids:
            condition_metadata = protocol_metadata[condition_id]

            if condition_metadata["type_id"] == "geometry-filter-type":
                # all geometry filters must be compiled at once per epoch
                # log this one and add with rest at the end
                geometry_filter_metadata_list.append(condition_metadata)
                continue

            elif condition_metadata["type_id"] == "speed-filter-type":
                condition_dict["speed_filter_on"] = True
                condition_dict["speed_filter_threshold_in_cm_per_s"] = float(
                    condition_metadata["threshold"]
                )
                condition_dict["speed_filter_on_above_threshold"] = condition_metadata[
                    "threshold_above"
                ]
        # the script's own folder: the metadata may give its full path
        geometry_dict = compile_geometry_filters(
            geometry_filter_metadata_list, fs_gui_path.parent
        )
        if geometry_dict:
            geometry_dict["spatial_filter_lockout_period_in_samples"] = (
                lockout_in_samples
            )

        # add camera information if speed or spatial filter is on
        if "speed_filter_on" in condition_dict or "spatial_filter_on" in geometry_dict:
            print("ADDING CAMERA INFO")
            if (camera_id := fs_gui_metadata.get("camera_id")) is None:
                raise ValueError(
                    "Camera ID not found in metadata. "
                    "Please provide a camera_id for speed or spatial filters."
                )
            camera_name = f"camera_device {camera_id}"
            camera_device = nwbfile.devices.get(camera_name, None)
            if camera_device is None:
                raise ValueError(
                    f"Camera device '{camera_name}' not found in NWB file. "
                    "Please ensure the camera is defined in the metadata yaml."
                )
            condition_dict["spatial_filter_cameras"] = [camera_device]
            condition_dict["spatial_filter_cameras_cm_per_pixel"] = [
                camera_device.meters_per_pixel * 100
            ]
        # compile row
        row = {**epoch_dict, **trigger_dict, **condition_dict, **geometry_dict}
        new_rows.append(row)
    return new_rows


def get_epoch_info_entry(
    opto_metadata: dict,
    fs_gui_metadata: dict,
    key: str,
):
    """
    Get the value for a specific key from the opto_metadata or fs_gui_metadata.

    Parameters
    ----------
    opto_metadata : dict
        Metadata containing information about the optogenetic epochs.
    fs_gui_metadata : dict
        Metadata containing information about the fs_gui script.
    key : str
        The key for which to retrieve the value.

    Returns
    -------
    Any
        The value corresponding to the specified key, or None if not found.
    """
    value = opto_metadata.get(key, fs_gui_metadata.get(key))
    if value is None:
        raise ValueError(
            f"Key '{key}' not found in either the fsgui yaml script or the experiment "
            + "metadata yaml."
        )
    return value


def compile_geometry_filters(
    geometry_filter_metadata_list: list[dict], file_dir: str
) -> dict:
    if len(geometry_filter_metadata_list) == 0:
        return {}

    zones_per_file = {}
    for filter_metadata in geometry_filter_metadata_list:
        geometry = filter_metadata["trackgeometry"]
        zones_per_file.setdefault(geometry["filename"], []).append(geometry["zone_id"])
    zones_info = {
        filename: get_geometry_zones_info(filename, zone_ids, file_dir)
        for filename, zone_ids in zones_per_file.items()
    }

    # the trigger's zone can also be a condition: one region per zone
    regions = {}
    for filter_metadata in geometry_filter_metadata_list:
        geometry = filter_metadata["trackgeometry"]
        filename, zone_id = geometry["filename"], geometry["zone_id"]
        zone = zones_info[filename][zone_id]
        regions[filename, zone_id] = np.column_stack(
            (
                np.array(zone["nodes_x"]) * filter_metadata["cameraWidth"],
                np.array(zone["nodes_y"]) * filter_metadata["cameraHeight"],
            )
        )

    node_data = np.full(
        (len(regions), max(len(nodes) for nodes in regions.values()), 2),
        NODE_COORDINATE_PADDING_VALUE,
        dtype=int,
    )
    for region_data, nodes in zip(node_data, regions.values()):
        region_data[: len(nodes)] = nodes

    return {
        "spatial_filter_on": True,
        "spatial_filter_region_node_coordinates_in_pixels": node_data,
    }


def _find_geometry_file(geometry_file_path: str, script_dir: Path) -> Path:
    """Find the track geometry file that an fs_gui yaml names.

    The yaml often gives the file's path on the recording computer. If there is no
    file at that path, look for its name in the yaml's folder and then in the folder
    above. If neither has it, look in both again, ignoring upper and lower case.

    Parameters
    ----------
    geometry_file_path : str
        Path to the geometry file, as given in the fs_gui yaml.
    script_dir : Path
        Directory containing the fs_gui yaml.

    Returns
    -------
    Path

    Raises
    ------
    FileNotFoundError
        If there is no such file, or several whose names differ only in case.
    """
    given_path = script_dir / geometry_file_path
    if given_path.is_file():
        return given_path
    name = given_path.name
    # abspath, as the parent of ".." must be the folder above it
    script_dir = Path(os.path.abspath(script_dir))
    if (script_dir / name).is_file():
        return script_dir / name
    any_case = [
        path
        for folder in (script_dir, script_dir.parent)
        for path in folder.iterdir()
        if path.name.lower() == name.lower()
    ]
    for found in (
        [path for path in any_case if path.name == name],
        [path for path in any_case if path.parent == script_dir],
        any_case,
    ):
        if len(found) == 1:
            logging.getLogger("convert").warning(
                f"Track geometry file {given_path} not found; using {found[0]}"
            )
            return found[0]
    raise FileNotFoundError(
        f"Track geometry file {given_path} not found, nor one file named {name!r} in "
        f"{script_dir} or the folder above; put it in the directory containing the "
        "fs_gui yaml"
    )


def get_geometry_zones_info(geometry_file_path, target_zones, file_dir):
    """
    Extracts zone information from a geometry file for specified zones.

    Parameters:
    - geometry_file_path: Path to the geometry file, as given in the fs_gui yaml.
    - target_zones: List of zone IDs to extract information for.
    - file_dir: Directory containing the fs_gui yaml.

    Returns:
    - A dictionary with zone IDs as keys and their respective node relative coordinates.

    Raises:
    - ValueError: if the file lacks a zone or its nodes.
    """
    zones = {i: {} for i in target_zones}
    geometry_file_path = _find_geometry_file(geometry_file_path, Path(file_dir))

    with open(geometry_file_path, encoding="utf-8") as f:
        zone_id = None
        for line in f:
            if line.startswith("Zone id:"):
                zone_id = int(line.split(":")[1].strip())
                continue
            if zone_id is None or zone_id not in target_zones:
                continue

            if line.startswith("nodes_x"):
                nodes_x = [float(x) for x in line.split(":")[1].strip().split(" ")]
                zones[zone_id]["nodes_x"] = nodes_x
                continue
            if line.startswith("nodes_y"):
                nodes_y = [float(x) for x in line.split(":")[1].strip().split(" ")]
                zones[zone_id]["nodes_y"] = nodes_y
                continue

    missing = [zone_id for zone_id, nodes in zones.items() if len(nodes) < 2]
    if missing:
        raise ValueError(
            f"Zone ids {missing} of the fs_gui yaml are not in the track geometry file "
            f"{geometry_file_path}, or have no nodes_x or nodes_y there"
        )
    return zones


def get_condition_ids(metadata_dict: dict) -> list[str]:
    """
    Recursively extracts condition IDs from a metadata dictionary.

    Parameters:
    ----------
        metadata_dict (dict): A dictionary containing metadata, which may
        include nested children.
    Returns:
    -------
        List[str]: A list of condition IDs extracted from the metadata. Corresponds
        to the extracted keys in the protocol_metadata
    """
    if metadata_dict is None or "data" not in metadata_dict:
        return []
    condition_ids = []
    if len(metadata_dict["children"]):
        for child in metadata_dict["children"]:
            condition_ids.extend(get_condition_ids(child))
    else:
        condition_ids.append(metadata_dict["data"]["value"])
    return condition_ids
