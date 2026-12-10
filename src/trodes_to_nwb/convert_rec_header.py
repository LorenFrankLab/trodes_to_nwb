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
    for group in spike_config:
        ntrode_id = group.attrib["id"]
        # find appropriate channel map metadata
        channel_map = None
        for test_meta in metadata["ntrode_electrode_group_channel_map"]:
            if str(test_meta["ntrode_id"]) == ntrode_id:
                channel_map = test_meta
                break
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
    for group in spike_config:
        ntrode_id = group.attrib["id"]
        # find appropriate channel map metadata
        channel_map = None
        for test_meta in metadata["ntrode_electrode_group_channel_map"]:
            if str(test_meta["ntrode_id"]) == ntrode_id:
                channel_map = test_meta
                break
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
) -> dict[str, tuple]:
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
      that is absent or <= 0 gives ``(-1, -1)``. A ``refNTrodeID`` > 0 that is
      not one of the header's ntrodes (e.g. a workspace subset that left out
      the reference ntrode) gives ``(-1, -1)`` and logs a warning; one that is
      in the header but not in the metadata raises a ``ValueError``.

    ``(-1, -1)`` therefore means referencing was off, no reference is set, or
    the reference ntrode is not in the recording.

    Parameters
    ----------
    metadata : dict
        metadata from the yaml generator
    spike_config : xml.etree.ElementTree.Element
        Information from the xml header on ntrode grouping of channels and hwChan info for each
    header_path : str or Path, optional
        path of the rec/reconfig header file, named in error messages

    Returns
    -------
    ref_electrode_map: dict
        {ntrode_id (str) -> (ref nwb_group_id (str), ref probe electrode id)}

    Raises
    ------
    ValueError
        If an ntrode id appears more than once in the header, an ntrode with
        referencing on uses a common-average reference group, an ntrode's
        reference ntrode is in the header but not in the metadata, or its
        reference has no ``refChan`` or a ``refChan`` that is not one of the
        reference ntrode's channels.
    """
    ref_electrode_map = {}
    header_ntrode_ids = {group.attrib["id"] for group in spike_config}
    for group in spike_config:
        ntrode_id = group.attrib["id"]
        if ntrode_id in ref_electrode_map:
            raise ValueError(
                f"Header {header_path}: ntrode {ntrode_id} appears more than once "
                f"in SpikeConfiguration."
            )
        # spike-band referencing off: no reference, whatever refNTrodeID says
        if group.attrib.get("refOn") == "0":
            ref_electrode_map[ntrode_id] = (-1, -1)
            continue
        ref_group = group.attrib.get("refGroup")
        if (
            group.attrib.get("groupRefOn") == "1"
            and ref_group is not None
            and int(ref_group) > 0
        ):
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
        # find channel map for the reference ntrode
        ref_channel_map = None
        for test_meta in metadata["ntrode_electrode_group_channel_map"]:
            if str(test_meta["ntrode_id"]) == ref_ntrode_id:
                ref_channel_map = test_meta
                break
        if ref_channel_map is None and ref_ntrode_id in header_ntrode_ids:
            raise ValueError(
                f"Header {header_path}: ntrode {ntrode_id} references ntrode "
                f"{ref_ntrode_id} (refNTrodeID), which is in the recording but "
                f"has no entry in the metadata 'ntrode_electrode_group_channel_map'."
            )
        if ref_channel_map is None:
            logging.getLogger("convert").warning(
                f"Header {header_path}: ntrode {ntrode_id} references ntrode "
                f"{ref_ntrode_id} (refNTrodeID), which is not in this recording, "
                f"so its ref_elect_id is -1. Spyglass users should pass "
                f"`references` explicitly."
            )
            ref_electrode_map[ntrode_id] = (-1, -1)
            continue
        ref_chan = group.attrib.get("refChan")
        if ref_chan is None:
            raise ValueError(
                f"Header {header_path}: ntrode {ntrode_id} has refNTrodeID "
                f"{ref_ntrode_id} but no refChan."
            )
        # refChan is 1-based; map keys are 0-based ntrode-local channels
        ref_channel = str(int(ref_chan) - 1)
        if ref_channel not in ref_channel_map["map"]:
            raise ValueError(
                f"Header {header_path}: ntrode {ntrode_id} references refChan "
                f"{ref_chan} of ntrode {ref_ntrode_id}, which has channels 1 to "
                f"{len(ref_channel_map['map'])}."
            )
        ref_electrode_map[ntrode_id] = (
            str(ref_channel_map["electrode_group_id"]),
            ref_channel_map["map"][ref_channel],
        )
    return ref_electrode_map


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
