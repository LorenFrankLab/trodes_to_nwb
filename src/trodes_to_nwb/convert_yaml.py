"""Module for loading, processing, and adding metadata from user-provided YAML files
(session metadata, probe geometry) to the NWB file during conversion. Handles
initial NWB file setup, subject info, device entries, electrode tables, etc.
"""

import logging
import uuid
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd
import yaml
from dateutil.tz import tzutc
from hdmf.common.table import DynamicTable, VectorData
from ndx_franklab_novela import (
    AssociatedFiles,
    CameraDevice,
    DataAcqDevice,
    NwbElectrodeGroup,
    Probe,
    Shank,
    ShanksElectrode,
)
from pynwb import NWBFile
from pynwb.device import DeviceModel
from pynwb.file import ProcessingModule, Subject

import trodes_to_nwb.metadata_validation
from trodes_to_nwb import __version__
from trodes_to_nwb.convert_rec_header import format_unresolved_references


def load_metadata(
    metadata_path: str,
    device_metadata_paths: list[str],
) -> tuple[dict, list[dict]]:
    """Loads metadata files as dictionaries.

    Parameters
    ----------
    metadata_path : str
        Path to file made by yaml generator.
    device_metadata_paths : list[str]
        List of paths to yaml files with information on standard devices (e.g. probes,
        optical fibers, viruses).

    Returns
    -------
    tuple[dict, list[dict]]
        The yaml generator metadata and list of device metadatas.
    """
    metadata = None
    with open(metadata_path) as stream:
        metadata = yaml.safe_load(stream)
    (
        is_metadata_valid,
        metadata_errors,
    ) = trodes_to_nwb.metadata_validation.validate(metadata)
    if not is_metadata_valid:
        logger = logging.getLogger("convert")
        logger.exception("".join(metadata_errors))
    device_metadata = []
    for path in device_metadata_paths:
        with open(path) as stream:
            device_metadata.append(yaml.safe_load(stream))
    if metadata["associated_files"] is not None:
        for file in metadata["associated_files"]:
            file["task_epochs"] = [file["task_epochs"]]
    if metadata["associated_video_files"] is not None:
        for file in metadata["associated_video_files"]:
            file["task_epochs"] = [file["task_epochs"]]
    return metadata, device_metadata


def initialize_nwb(metadata: dict, first_epoch_config: ElementTree) -> NWBFile:
    """constructs an NWBFile with basic session data

    Parameters
    ----------
    metadata : dict
        metadata from the yaml generator
    first_epoch_config : ElementTree
        xml tree of the first epoch's trodes rec file

    Returns
    -------
    NWBFile
        nwb file with basic session information
    """
    gconf = first_epoch_config.find("GlobalConfiguration")
    nwbfile = NWBFile(
        session_description=metadata["session_description"],
        experimenter=metadata["experimenter_name"],
        lab=metadata["lab"],
        institution=metadata["institution"],
        session_start_time=datetime.fromtimestamp(
            int(gconf.attrib["systemTimeAtCreation"].strip()) / 1000
        ),
        timestamps_reference_time=datetime.fromtimestamp(0, tz=tzutc()),
        identifier=str(uuid.uuid1()),
        session_id=metadata["session_id"],
        # notes=self.link_to_notes, TODO
        experiment_description=metadata["experiment_description"],
        source_script="trodes_to_nwb " + __version__,
        source_script_file_name="convert.py",
    )
    return nwbfile


def add_subject(nwbfile: NWBFile, metadata: dict) -> None:
    """Inserts Subject information into nwbfile

    Parameters
    ----------
    nwbfile : NWBFile
        nwb file being assembled
    metadata : dict
        metadata from the yaml generator
    """
    subject_metadata = deepcopy(metadata["subject"])
    # Convert weight to string and add units
    subject_metadata.update({"weight": f"{subject_metadata['weight']} g"})
    # Add the subject information to the file
    nwbfile.subject = Subject(**subject_metadata)


def add_cameras(nwbfile: NWBFile, metadata: dict) -> None:
    """Add information about each camera device to the nwb file

    Parameters
    ----------
    nwbfile : NWBFile
        nwb file being assembled
    metadata : dict
        metadata from the yaml generator
    """
    # add each camera device to the nwb
    for camera_metadata in metadata["cameras"]:
        model_obj = nwbfile.device_models.get(camera_metadata["model"], None)
        if model_obj is None:
            model_obj = DeviceModel(
                name=camera_metadata["model"],
                manufacturer=camera_metadata["manufacturer"],
            )
            nwbfile.add_device_model(model_obj)
        nwbfile.add_device(
            CameraDevice(
                name="camera_device " + str(camera_metadata["id"]),
                meters_per_pixel=camera_metadata["meters_per_pixel"],
                model=model_obj,
                lens=camera_metadata["lens"],
                camera_name=camera_metadata["camera_name"],
            )
        )


def add_acquisition_devices(nwbfile: NWBFile, metadata: dict) -> None:
    """Add information about each acquisition device to the nwb file

    Parameters
    ----------
    nwbfile : NWBFile
        nwb file being assembled
    metadata : dict
        metadata from the yaml generator
    """
    # add each acquisition device to the nwb
    for i, acq_metadata in enumerate(metadata["data_acq_device"]):
        # NOTE: naming convention taken from the old rec_to_nwb"
        nwbfile.add_device(
            DataAcqDevice(
                name=f"dataacq_device{i}",
                system=acq_metadata["system"],
                amplifier=acq_metadata["amplifier"],
                adc_circuit=acq_metadata["adc_circuit"],
            )
        )


def _map_electrodes_to_ntrodes(
    metadata: dict, electrode_group_id: int, metadata_path: str | Path | None
) -> dict[str, tuple[int, bool]]:
    """Map each probe electrode id of an electrode group to its ntrode.

    Each ``ntrode_electrode_group_channel_map`` entry maps ntrode-local channel
    keys to probe electrode ids, and its ``bad_channels`` are ntrode-local keys.

    Parameters
    ----------
    metadata : dict
        metadata from the yaml generator
    electrode_group_id : int
        id of the electrode group
    metadata_path : str or Path or None
        path of the metadata file, used in error messages

    Returns
    -------
    dict[str, tuple[int, bool]]
        {probe electrode id (as str) -> (ntrode_id, is bad channel)}

    Raises
    ------
    ValueError
        If a probe electrode is mapped more than once, or a bad channel is not a
        key of its ntrode's map.
    """
    electrode_to_ntrode = {}
    for channel_map in metadata["ntrode_electrode_group_channel_map"]:
        if channel_map["electrode_group_id"] != electrode_group_id:
            continue
        ntrode_id = channel_map["ntrode_id"]
        bad_channels = {str(channel) for channel in channel_map["bad_channels"]}
        if not_keys := bad_channels - channel_map["map"].keys():
            raise ValueError(
                f"Metadata file {metadata_path}: ntrode {ntrode_id} lists bad "
                f"channel(s) {sorted(not_keys)}, which are not keys of its 'map' "
                f"(bad_channels are ntrode-local channel keys)."
            )
        for channel, electrode_id in channel_map["map"].items():
            electrode_key = str(electrode_id)
            if electrode_key in electrode_to_ntrode:
                raise ValueError(
                    f"Metadata file {metadata_path}: probe electrode {electrode_key} "
                    f"of electrode group {electrode_group_id} is mapped more than "
                    f"once in 'ntrode_electrode_group_channel_map' (ntrodes "
                    f"{electrode_to_ntrode[electrode_key][0]} and {ntrode_id})."
                )
            electrode_to_ntrode[electrode_key] = (
                ntrode_id,
                str(channel) in bad_channels,
            )
    return electrode_to_ntrode


def add_electrode_groups(
    nwbfile: NWBFile,
    metadata: dict,
    probe_metadata: list[dict],
    hw_channel_map: dict,
    ref_electrode_map: dict,
    metadata_path: str | Path | None = None,
    unresolved_references: dict[str, str] | None = None,
) -> None:
    """Adds electrode groups, probes, shanks, and electrodes to nwb file

    Each electrode's ``ntrode_id``, ``bad_channel`` and ``ref_elect_id`` come
    from the ``ntrode_electrode_group_channel_map`` entry whose ``map``
    contains that probe electrode; ``bad_channels`` are keys of that ``map``.
    ``ref_elect_id`` is the electrodes-table id of that ntrode's reference
    electrode, or -1 (see ``make_ref_electrode_map``). Ntrodes whose header
    reference could not be resolved are listed, with that reference, in the
    ``ref_elect_id`` column description.

    Parameters
    ----------
    nwbfile : NWBFile
        nwb file being assembled
    metadata : dict
        metadata from the yaml generator
    probe_metadata : list[dict]
        list of metadata about each probe type in the experiment
    hw_channel_map: dict
        A dictionary of dictionaries mapping {nwb_group_id->{nwb_electrode_id->hwChan}}
    ref_electrode_map : dict
        {ntrode_id (str) -> (ref nwb_group_id, ref probe electrode id) or
        (-1, -1)}, from ``make_ref_electrode_map``
    metadata_path : str or Path, optional
        path of the metadata file, named in error messages
    unresolved_references : dict, optional
        {ntrode_id (str) -> the header's reference and why it was not
        resolved}, from ``make_ref_electrode_map``

    Raises
    ------
    ValueError
        If a probe electrode is in no ntrode map or in more than one, a bad
        channel is not a key of its ntrode's map, an ntrode has no entry in
        ``ref_electrode_map``, or a reference electrode is not in the table.
    """

    electrode_rows = []  # non-default electrode data, added to the table at the end
    electrode_keys = []  # (electrode group id, probe electrode id) of each row
    # loop through the electrode groups
    for egroup_metadata in metadata["electrode_groups"]:
        electrode_to_ntrode = _map_electrodes_to_ntrodes(
            metadata, egroup_metadata["id"], metadata_path
        )
        # find the probe corresponding to the device type
        probe_meta = None
        for test_meta in probe_metadata:
            if test_meta.get("probe_type", None) == egroup_metadata["device_type"]:
                probe_meta = test_meta
                break
        if probe_meta is None:
            raise FileNotFoundError(
                f"No probe metadata found for {egroup_metadata['device_type']}"
            )
        # Build the relevant Probe
        probe = Probe(
            id=egroup_metadata["id"],
            name=f"probe {egroup_metadata['id']}",
            probe_type=probe_meta["probe_type"],
            units=probe_meta["units"],
            probe_description=probe_meta["probe_description"],
            contact_side_numbering=probe_meta["contact_side_numbering"],
            contact_size=probe_meta["contact_size"],
        )
        # make the electrode group with the probe (Do it here so have
        # electrodeGroup object to reference when making electrodes)
        e_group = NwbElectrodeGroup(
            name=str(egroup_metadata["id"]),
            description=egroup_metadata["description"],
            location=egroup_metadata["location"],
            targeted_location=egroup_metadata["targeted_location"],
            targeted_x=float(egroup_metadata["targeted_x"]),
            targeted_y=float(egroup_metadata["targeted_y"]),
            targeted_z=float(egroup_metadata["targeted_z"]),
            units=egroup_metadata["units"],
            device=probe,
        )
        nwbfile.add_electrode_group(e_group)
        # add Shanks to Probe
        electrode_counter_probe = 0
        for shank_counter, shank_meta in enumerate(probe_meta["shanks"]):
            # build the shank and add
            shank = Shank(
                name=str(shank_meta["shank_id"]),
            )
            # add the shank's electrodes based on metadata
            for electrode_meta in shank_meta["electrodes"]:
                shank.add_shanks_electrode(
                    ShanksElectrode(
                        name=str(electrode_meta["id"]),
                        rel_x=float(electrode_meta["rel_x"]),
                        rel_y=float(electrode_meta["rel_y"]),
                        rel_z=float(electrode_meta["rel_z"]),
                    )
                )
                # add the default electrode info to the nwb electrode table
                nwbfile.add_electrode(
                    location=egroup_metadata["targeted_location"],
                    group=e_group,
                    rel_x=float(electrode_meta["rel_x"]),
                    rel_y=float(electrode_meta["rel_y"]),
                    rel_z=float(electrode_meta["rel_z"]),
                    x=0.0,
                    y=0.0,
                    z=0.0,
                    imp=0.0,
                    filtering="None",
                )
                # track additional electrode data
                electrode_key = str(electrode_meta["id"])
                if electrode_key not in electrode_to_ntrode:
                    raise ValueError(
                        f"Metadata file {metadata_path}: probe "
                        f"electrode {electrode_key} of electrode group "
                        f"{egroup_metadata['id']} is not in the 'map' of any "
                        f"'ntrode_electrode_group_channel_map' entry."
                    )
                ntrode_id, is_bad_channel = electrode_to_ntrode[electrode_key]
                electrode_keys.append((str(egroup_metadata["id"]), electrode_key))
                electrode_rows.append(
                    {
                        "hwChan": hw_channel_map[egroup_metadata["id"]][electrode_key],
                        "ntrode_id": ntrode_id,
                        "channel_id": electrode_counter_probe,
                        "bad_channel": is_bad_channel,
                        "probe_shank": shank_counter,
                        "probe_electrode": electrode_counter_probe,
                    }
                )
                electrode_counter_probe += 1
            # add the shank to the probe
            probe.add_shank(shank)
        # add the completed probe to the nwb as a device
        nwbfile.add_device(probe)
    # add the electrode table information
    extend_electrode_table(nwbfile, pd.DataFrame(electrode_rows))
    # define the ref electrode for each row in the table: the electrodes-table
    # id of the reference of the electrode's own ntrode (-1: no reference)
    # (done separately because the reference may be a later row)
    table_id = dict(zip(electrode_keys, nwbfile.electrodes.id[:], strict=True))
    ntrode_ref_id = {}  # {ntrode_id -> electrodes-table id of its reference}
    for ntrode_id in dict.fromkeys(row["ntrode_id"] for row in electrode_rows):
        if str(ntrode_id) not in ref_electrode_map:
            raise ValueError(
                f"Metadata file {metadata_path}: ntrode {ntrode_id} has no "
                f"reference entry; it is not an ntrode of the rec/reconfig header."
            )
        ref_group, ref_electrode = ref_electrode_map[str(ntrode_id)]
        if ref_group == -1:
            ntrode_ref_id[ntrode_id] = -1
            continue
        ref_key = (str(ref_group), str(ref_electrode))
        if ref_key not in table_id:
            raise ValueError(
                f"Metadata file {metadata_path}: the reference of ntrode "
                f"{ntrode_id} is probe electrode {ref_electrode} of electrode "
                f"group {ref_group}, which is not in the electrodes table."
            )
        ntrode_ref_id[ntrode_id] = table_id[ref_key]
    ref_description = "Experimenter selected reference electrode id"
    if unresolved_references:
        ref_description += (
            ". -1 for these ntrodes, whose reference in the rec/reconfig header "
            "could not be resolved: "
            + format_unresolved_references(unresolved_references)
        )
    nwbfile.electrodes.add_column(
        name="ref_elect_id",
        description=ref_description,
        data=[ntrode_ref_id[row["ntrode_id"]] for row in electrode_rows],
    )


def extend_electrode_table(nwbfile, electrode_df):
    nwbfile.electrodes.add_column(
        name="hwChan",
        description="SpikeGadgets Hardware channel",
        data=list(electrode_df["hwChan"]),
    )
    nwbfile.electrodes.add_column(
        name="ntrode_id",
        description="Experimenter defined ID for this probe",
        data=list(electrode_df["ntrode_id"]),
    )
    nwbfile.electrodes.add_column(
        name="channel_id",
        description="Channel number of electrode within the probe",
        data=list(electrode_df["channel_id"]),
    )
    nwbfile.electrodes.add_column(
        name="bad_channel",
        description="True if noisy or disconnected",
        data=list(electrode_df["bad_channel"]),
    )
    nwbfile.electrodes.add_column(
        name="probe_shank",
        description="The shank of the probe this channel is located on",
        data=list(electrode_df["probe_shank"]),
    )
    nwbfile.electrodes.add_column(
        name="probe_electrode",
        description="the number of this electrode with respect to the probe",
        data=list(electrode_df["probe_electrode"]),
    )


def add_tasks(nwbfile: NWBFile, metadata: dict) -> None:
    """Creates processing module for tasks and adds their metadata info

    Parameters
    ----------
    nwbfile : NWBFile
        nwb file being assembled
    metadata : dict
        metadata from the yaml generator
    """
    # make a processing module for task data
    nwbfile.add_processing_module(
        ProcessingModule(name="tasks", description="Contains all tasks information")
    )
    # loop through tasks in the metadata and add them
    for i, task_metadata in enumerate(metadata["tasks"]):
        task_name = VectorData(
            name="task_name",
            description="the name of the task",
            data=[task_metadata["task_name"]],
        )
        task_description = VectorData(
            name="task_description",
            description="a description of the task",
            data=[task_metadata["task_description"]],
        )
        camera_id = VectorData(
            name="camera_id",
            description="the ID number of the camera used for video",
            data=[[int(camera_id) for camera_id in task_metadata["camera_id"]]],
        )
        task_epochs = VectorData(
            name="task_epochs",
            description="the temporal epochs where the animal was exposed to this task",
            data=[[int(epoch) for epoch in task_metadata["task_epochs"]]],
        )
        # NOTE: rec_to_nwb checked that this value existed and filed with none otherwise. Do we require this in yaml?
        task_environment = VectorData(
            name="task_environment",
            description="the environment in which the animal performed the task",
            data=[task_metadata["task_environment"]],
        )
        task = DynamicTable(
            name=f"task_{i}",  # NOTE: Do we want this name to match the descriptive name entered?
            description="",
            columns=[
                task_name,
                task_description,
                camera_id,
                task_epochs,
                task_environment,
            ],
        )
        nwbfile.processing["tasks"].add(task)


def add_associated_files(nwbfile: NWBFile, metadata: dict) -> None:
    """Adds associated files processing module. Reads in file referenced in metadata and stores in processing

    Parameters
    ----------
    nwbfile : NWBFile
        nwb file being assembled
    metadata : dict
        metadata from the yaml generator
    """
    if "associated_files" not in metadata:
        return

    logger = logging.getLogger("convert")
    associated_files = []
    for file in metadata["associated_files"]:
        # read file content
        content = ""
        try:
            with open(file["path"]) as open_file:
                content = open_file.read()
        except FileNotFoundError as err:
            logger.info(f"ERROR: associated file {file['path']} does not exist")
            logger.info(str(err))
        except OSError as err:
            logger.info(f"ERROR: Cannot read file at {file['path']}")
            logger.info(str(err))
        # convert task epoch values into strings
        task_epochs = "".join([str(element) + ", " for element in file["task_epochs"]])
        associated_files.append(
            AssociatedFiles(
                name=file["name"],
                description=file["description"],
                content=content,
                task_epochs=task_epochs,
            )
        )
    if "associated_files" not in nwbfile.processing:
        nwbfile.create_processing_module(
            name="associated_files", description="Contains all associated files data"
        )
    nwbfile.processing["associated_files"].add(associated_files)
