"""Provides functions for reading, parsing, and interpreting the XML header
information embedded within Trodes .rec files. Extracts hardware configuration,
electrode mappings, and other essential metadata.
"""

import logging
from pathlib import Path
from xml.etree import ElementTree

from ndx_franklab_novela import HeaderDevice
from pynwb import NWBFile


def read_header(recfile: Path | str) -> ElementTree.Element:
    """Read XML header from rec file.

    Parameters
    ----------
    recfile : Path or str
        Path to rec file.

    Returns
    -------
    ElementTree.Element
        XML header element.

    Raises
    ------
    ValueError
        If the XML header does not contain '</Configuration>'.
    """
    header_size = None
    with open(recfile, mode="rb") as f:
        line = f.readline()
        while line:
            if b"</Configuration>" in line:
                header_size = f.tell()
                break
            line = f.readline()

        if header_size is None:
            raise ValueError(
                "SpikeGadgets: the xml header does not contain '</Configuration>'"
            )

        f.seek(0)
        header_txt = f.read(header_size).decode("utf8")

    return ElementTree.fromstring(header_txt)


def add_header_device(nwbfile: NWBFile, rec_header: ElementTree.Element) -> None:
    """Reads global configuration from rec file and inserts into a header device within the nwbfile

    Parameters
    ----------
    nwbfile : NWBFile
        nwb file being assembled
    recfile : ElementTree.Element
        xml header from rec file
    """

    global_configuration = rec_header.find("GlobalConfiguration")

    nwbfile.add_device(
        HeaderDevice(
            name="header_device",
            headstage_serial=global_configuration.attrib["headstageSerial"],
            headstage_smart_ref_on=global_configuration.attrib["headstageSmartRefOn"],
            realtime_mode=global_configuration.attrib["realtimeMode"],
            headstage_auto_settle_on=global_configuration.attrib[
                "headstageAutoSettleOn"
            ],
            timestamp_at_creation=global_configuration.attrib["timestampAtCreation"],
            controller_firmware_version=global_configuration.attrib[
                "controllerFirmwareVersion"
            ],
            controller_serial=global_configuration.attrib["controllerSerial"],
            save_displayed_chan_only=global_configuration.attrib[
                "saveDisplayedChanOnly"
            ],
            headstage_firmware_version=global_configuration.attrib[
                "headstageFirmwareVersion"
            ],
            qt_version=global_configuration.attrib["qtVersion"],
            compile_date=global_configuration.attrib["compileDate"],
            compile_time=global_configuration.attrib["compileTime"],
            file_prefix=global_configuration.attrib["filePrefix"],
            headstage_gyro_sensor_on=global_configuration.attrib[
                "headstageGyroSensorOn"
            ],
            headstage_mag_sensor_on=global_configuration.attrib["headstageMagSensorOn"],
            trodes_version=global_configuration.attrib["trodesVersion"],
            headstage_accel_sensor_on=global_configuration.attrib[
                "headstageAccelSensorOn"
            ],
            commit_head=global_configuration.attrib["commitHead"],
            system_time_at_creation=global_configuration.attrib["systemTimeAtCreation"],
            file_path=global_configuration.attrib["filePath"],
        )
    )


def _channel_maps_by_ntrode(metadata: dict) -> dict[str, dict]:
    """Index ``ntrode_electrode_group_channel_map`` by ntrode id (as str).

    If an ntrode id appears more than once, its first entry is kept.
    """
    channel_maps = {}
    for channel_map in metadata["ntrode_electrode_group_channel_map"]:
        channel_maps.setdefault(str(channel_map["ntrode_id"]), channel_map)
    return channel_maps


def validate_yaml_header_electrode_map(
    metadata: dict, spike_config: ElementTree.Element
) -> None:
    """checks that the channel and grouping defined by the yaml matches that found in the header file

    Parameters
    ----------
    metadata : dict
        metadata from the yaml generator
    spike_config : xml.etree.ElementTree.Element
        Information from the xml header on ntrode grouping of channels
    """
    # validate every ntrode in header corresponds with egroup in yaml
    validated_channel_maps = []
    channel_maps = _channel_maps_by_ntrode(metadata)
    for group in spike_config:
        ntrode_id = group.attrib["id"]
        channel_map = channel_maps.get(ntrode_id)
        if channel_map is None:
            raise KeyError(
                f"ntrode {ntrode_id} is present in the rec/reconfig header but has no "
                f"matching entry in the metadata YAML 'ntrode_electrode_group_channel_map'. "
                f"Add an entry with ntrode_id {ntrode_id} to the YAML, or use a (re)config "
                f"header whose ntrodes match the YAML."
            )
        elif not len(group) == len(channel_map["map"]):
            raise ValueError(
                f"Channel count mismatch for ntrode {ntrode_id}: the rec/reconfig header "
                f"defines {len(group)} channel(s), but the metadata YAML "
                f"'ntrode_electrode_group_channel_map' lists {len(channel_map['map'])}. "
                f"Verify the metadata YAML matches the (re)config header used for this conversion."
            )
        else:
            # add this channel map to the validated list
            validated_channel_maps.append(channel_map)

    n_yaml_ntrodes = len(metadata["ntrode_electrode_group_channel_map"])
    n_header_ntrodes = len(validated_channel_maps)
    if n_header_ntrodes < n_yaml_ntrodes:
        raise IndexError(
            f"Ntrode count mismatch: the metadata YAML "
            f"'ntrode_electrode_group_channel_map' defines {n_yaml_ntrodes} ntrode(s), "
            f"but the rec/reconfig header contains {n_header_ntrodes}. "
            f"Verify the metadata YAML matches the (re)config header used for this conversion."
        )


def make_hw_channel_map(
    metadata: dict, spike_config: ElementTree.Element
) -> dict[dict]:
    """Generates the mappings from an electrode id in a electrode group to it's hwChan in the header file

    Parameters
    ----------
    metadata : dict
        metadata from the yaml generator
    spike_config : xml.etree.ElementTree.Element
        Information from the xml header on ntrode grouping of channels and hwChan info for each

    Returns
    -------
    hw_channel_map: dict
        A dictionary of dictionaries mapping {nwb_group_id->{nwb_electrode_id->hwChan}}
    """
    hw_channel_map = {}  # {nwb_group_id->{nwb_electrode_id->hwChan}}
    channel_maps = _channel_maps_by_ntrode(metadata)
    for group in spike_config:
        channel_map = channel_maps[group.attrib["id"]]
        nwb_group_id = channel_map["electrode_group_id"]
        # make a dictinary for the nwbgroup to map nwb_electrode_id -> hwchan, may not be necessary for probes with multiple ntrode groups per nwb group
        if nwb_group_id not in hw_channel_map:
            hw_channel_map[nwb_group_id] = {}
        # add each nwb_electrode_id to dictionary mapping to its hardware channel
        for config_electrode_id, channel in enumerate(group):
            # find nwb_electrode_id for this stream in the config file
            nwb_electrode_id = channel_map["map"][str(config_electrode_id)]
            hw_channel_map[nwb_group_id][str(nwb_electrode_id)] = channel.attrib[
                "hwChan"
            ]
    return hw_channel_map


def make_ref_electrode_map(
    metadata: dict,
    spike_config: ElementTree.Element,
    header_path: str | Path | None = None,
) -> tuple[dict[str, tuple], dict[str, str]]:
    """Map each ntrode to its reference electrode (nwb_group_id, electrode_id).

    The .rec file stores unreferenced data. This map records the reference
    configured in Trodes for display and spike detection, which becomes the
    electrodes table's ``ref_elect_id``.

    For each ntrode in ``spike_config``:

    - If ``refOn`` is ``"0"`` (spike-band referencing off), the reference is
      ``(-1, -1)``, whatever ``refNTrodeID`` and ``refChan`` say. A missing
      ``refOn`` counts as on, as in Trodes.
    - If referencing is on and ``groupRefOn`` is ``"1"`` with ``refGroup`` > 0,
      the ntrode uses common-average referencing to a group, which cannot be
      stored as one reference electrode, so a ``ValueError`` is raised.
    - Otherwise the reference is channel ``refChan`` (1-based) of ntrode
      ``refNTrodeID``, resolved to a probe electrode through that ntrode's
      ``map`` in ``ntrode_electrode_group_channel_map``. A ``refNTrodeID``
      that is absent or <= 0 gives ``(-1, -1)``.
    - A reference that cannot be resolved gives ``(-1, -1)`` and is listed in
      ``unresolved_references``: a ``refNTrodeID`` > 0 that is not one of the
      header's ntrodes (e.g. a workspace subset that left out the reference
      ntrode), or a ``refChan`` outside the reference ntrode's channels (e.g.
      a workspace whose reference ntrode was later shrunk). Trodes itself does
      not check ``refChan``: it indexes the reference ntrode's ``hw_chan``
      list (a ``QList``) with it unchecked, which is undefined behaviour
      (``Trodes/src-threads/streamProcessorThread.cpp``,
      ``refOfIndex(nt)->hw_chan[...->refChan]``, at Release_2.4.0 499429f3 and
      Release_2.5.3 295ecadb, the builds of the lab headers with such a
      ``refChan``), so there is no Trodes behaviour to follow. One warning lists all unresolved references.

    Expects a header and metadata already checked by
    ``validate_yaml_header_electrode_map``, so every header ntrode has a
    metadata entry.

    ``(-1, -1)`` therefore means referencing was off, no reference is set, or
    the reference could not be resolved (then the ntrode is in
    ``unresolved_references``).

    Parameters
    ----------
    metadata : dict
        metadata from the yaml generator
    spike_config : xml.etree.ElementTree.Element
        Information from the xml header on ntrode grouping of channels and hwChan info for each
    header_path : str or Path, optional
        path of the rec/reconfig header file, named in messages

    Returns
    -------
    ref_electrode_map : dict
        {ntrode_id (str) -> (ref nwb_group_id (str), ref probe electrode id)}
    unresolved_references : dict
        {ntrode_id (str) -> the header's reference and why it was not
        resolved}, for ``add_electrode_groups`` to record in the NWB file

    Raises
    ------
    ValueError
        If an ntrode id appears more than once in the header, an ntrode uses a
        common-average reference group, or a reference has no ``refChan``.
    """
    ref_electrode_map = {}
    unresolved_references = {}
    channel_maps = _channel_maps_by_ntrode(metadata)
    for group in spike_config:
        ntrode_id = group.attrib["id"]
        if ntrode_id in ref_electrode_map:
            raise ValueError(
                f"Header {header_path}: ntrode {ntrode_id} appears more than once "
                "in SpikeConfiguration. Save a header with unique ntrode ids "
                "(e.g. from the Trodes workspace) and pass it to create_nwbs as "
                "`header_reconfig_path`."
            )
        # spike-band referencing off: no reference, whatever refNTrodeID says
        if group.attrib.get("refOn") == "0":
            ref_electrode_map[ntrode_id] = (-1, -1)
            continue
        ref_group = group.attrib.get("refGroup", "0")
        if group.attrib.get("groupRefOn") == "1" and int(ref_group) > 0:
            raise ValueError(
                f"Header {header_path}: ntrode {ntrode_id} uses common-average "
                f"reference group {ref_group}, which cannot be stored as one "
                f"reference electrode."
            )
        ref_ntrode_id = group.attrib.get("refNTrodeID")
        # no reference, or reference defined on the null ntrode
        if ref_ntrode_id is None or int(ref_ntrode_id) <= 0:
            ref_electrode_map[ntrode_id] = (-1, -1)
            continue
        ref_chan = group.attrib.get("refChan")
        header_reference = f"refNTrodeID {ref_ntrode_id}, refChan {ref_chan}"
        # every header ntrode has a metadata entry, so a missing one is not
        # in the recording
        ref_channel_map = channel_maps.get(ref_ntrode_id)
        if ref_channel_map is None:
            unresolved_references[ntrode_id] = (
                f"{header_reference}: ntrode {ref_ntrode_id} is not in this "
                f"recording"
            )
            ref_electrode_map[ntrode_id] = (-1, -1)
            continue
        if ref_chan is None:
            raise ValueError(
                f"Header {header_path}: ntrode {ntrode_id} has refNTrodeID "
                f"{ref_ntrode_id} but no refChan."
            )
        # refChan is 1-based; map keys are 0-based ntrode-local channels
        ref_channel = str(int(ref_chan) - 1)
        if ref_channel not in ref_channel_map["map"]:
            unresolved_references[ntrode_id] = (
                f"{header_reference}: ntrode {ref_ntrode_id} has channels 1 to "
                f"{len(ref_channel_map['map'])}"
            )
            ref_electrode_map[ntrode_id] = (-1, -1)
            continue
        ref_electrode_map[ntrode_id] = (
            str(ref_channel_map["electrode_group_id"]),
            ref_channel_map["map"][ref_channel],
        )
    if unresolved_references:
        logging.getLogger("convert").warning(
            f"Header {header_path}: the reference of {len(unresolved_references)} "
            f"ntrode(s) cannot be resolved, so their ref_elect_id is -1: "
            f"{format_unresolved_references(unresolved_references)}. Spyglass "
            f"users should pass `references` explicitly."
        )
    return ref_electrode_map, unresolved_references


def format_unresolved_references(unresolved_references: dict[str, str]) -> str:
    """Format ``make_ref_electrode_map``'s unresolved references as one line.

    Parameters
    ----------
    unresolved_references : dict
        {ntrode_id (str) -> the header's reference and why it was not resolved}

    Returns
    -------
    str
        e.g. ``"ntrode 1 (refNTrodeID 2, refChan 3: ntrode 2 has channels 1 to
        2)"``, entries separated by ``"; "``
    """
    return "; ".join(
        f"ntrode {ntrode_id} ({reason})"
        for ntrode_id, reason in unresolved_references.items()
    )


def detect_ptp_from_header(header: ElementTree.ElementTree) -> bool:
    VALID_CAMERA_MODULE_NAMES = ["cameraModule", "./cameraModule"]

    mconf = header.find("ModuleConfiguration")
    ptp_enabled = False
    for smconf in mconf.findall("SingleModuleConfiguration"):
        if smconf.get("moduleName") in VALID_CAMERA_MODULE_NAMES:
            for arg in smconf.findall("Argument"):
                ptp_enabled = "-ptpEnabled" in arg.attrib.values()
                if ptp_enabled:
                    break
            if ptp_enabled:
                break
    logging.getLogger("convert").info("PTP enabled: " + str(ptp_enabled))
    return ptp_enabled
