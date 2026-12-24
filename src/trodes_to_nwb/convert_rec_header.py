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
) -> tuple[dict[str, tuple], str]:
    """Map each ntrode to its reference electrode (nwb_group_id, electrode_id).

    The .rec file stores unreferenced data. This map records the reference
    configured in Trodes for display and spike detection, which becomes the
    electrodes table's ``ref_elect_id``.

    For each ntrode in ``spike_config``:

    - If ``refOn`` is ``"0"`` (spike-band referencing off), the reference is
      ``(-1, -1)``, whatever ``refNTrodeID`` and ``refChan`` say. A missing
      ``refOn`` counts as on, as in Trodes. If the LFP or raw band is
      referenced (``lfpRefOn`` or ``rawRefOn`` ``"1"``), the reference is
      listed in ``note``.
    - Otherwise the reference is channel ``refChan`` (1-based; 1 if missing, as
      in Trodes) of ntrode ``refNTrodeID``, resolved to a probe electrode
      through that ntrode's ``map`` in ``ntrode_electrode_group_channel_map``.
      A ``refNTrodeID`` that is absent or <= 0 gives ``(-1, -1)``.
    - A reference that cannot be stored as one electrode gives ``(-1, -1)`` and
      is listed in ``note``: a common-average reference group (``groupRefOn``
      ``"1"`` with ``refGroup`` > 0), a ``refNTrodeID`` > 0 that is not one of
      the header's ntrodes (e.g. a workspace subset that left out the reference
      ntrode), or a ``refChan`` outside the reference ntrode's channels (e.g.
      a workspace whose reference ntrode was later shrunk). Trodes itself does
      not check ``refChan``: it indexes the reference ntrode's ``hw_chan``
      list (a ``QList``) with it unchecked, which is undefined behaviour
      (``Trodes/src-threads/streamProcessorThread.cpp``,
      ``refOfIndex(nt)->hw_chan[...->refChan]``, at Release_2.4.0 499429f3 and
      Release_2.5.3 295ecadb, the builds of the lab headers with such a
      ``refChan``), so there is no Trodes behaviour to follow.

    Expects a header and metadata already checked by
    ``validate_yaml_header_electrode_map``, so every header ntrode has a
    metadata entry.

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
    note : str
        The header's references that ``ref_electrode_map`` leaves out, for
        ``add_electrode_groups`` to record in the NWB file; also logged as a
        warning. Empty if there are none.

    Raises
    ------
    ValueError
        If an ntrode id appears more than once in the header.
    """
    ref_electrode_map = {}
    left_out = {}  # ntrode id -> its reference and why it is not in the map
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
        ref_electrode_map[ntrode_id] = (-1, -1)
        reference = _header_reference(group)
        if reference is None:
            continue
        if not _spike_band_referenced(group):
            left_out[ntrode_id] = reference
            continue
        if _common_average_group(group) is not None:
            left_out[ntrode_id] = f"{reference}: not a single electrode"
            continue
        ref_ntrode_id = group.attrib["refNTrodeID"]
        # every header ntrode has a metadata entry, so a missing one is not
        # in the recording
        ref_channel_map = channel_maps.get(ref_ntrode_id)
        if ref_channel_map is None:
            left_out[ntrode_id] = (
                f"{reference}: ntrode {ref_ntrode_id} is not in this recording"
            )
            continue
        # refChan is 1-based; map keys are 0-based ntrode-local channels
        ref_channel = str(int(group.attrib.get("refChan", "1")) - 1)
        if ref_channel not in ref_channel_map["map"]:
            left_out[ntrode_id] = (
                f"{reference}: ntrode {ref_ntrode_id} has channels 1 to "
                f"{len(ref_channel_map['map'])}"
            )
            continue
        ref_electrode_map[ntrode_id] = (
            str(ref_channel_map["electrode_group_id"]),
            ref_channel_map["map"][ref_channel],
        )
    if not left_out:
        return ref_electrode_map, ""
    note = (
        "-1 for these ntrodes, although the rec/reconfig header has a reference "
        f"for them: {_list_by_ntrode(left_out)}"
    )
    logging.getLogger("convert").warning(
        f"Header {header_path}: ref_elect_id is {note}. Spyglass users should "
        "pass `references` explicitly."
    )
    return ref_electrode_map, note


def note_other_references(rec_filepaths: list[str | Path]) -> str:
    """Say which recordings of a session have other references than the first.

    An electrode has one ``ref_elect_id`` in the NWB file, taken from the first
    recording, but a reference can be changed between recordings.

    Parameters
    ----------
    rec_filepaths : list of str or Path
        The session's .rec files, in recording order.

    Returns
    -------
    str
        Ntrodes of later recordings whose reference is not that of the first,
        for ``add_electrode_groups`` to record in the NWB file; also logged as a
        warning. Empty if there are none.
    """
    first, *others = [
        {
            group.attrib["id"]: _header_reference(group) or "no reference"
            for group in read_header(path).find("SpikeConfiguration")
        }
        for path in rec_filepaths
    ]
    files_by_difference = {}
    for path, references in zip(rec_filepaths[1:], others):
        different = {
            ntrode_id: reference
            for ntrode_id, reference in references.items()
            if reference != first.get(ntrode_id, reference)
        }
        if different:
            files_by_difference.setdefault(_list_by_ntrode(different), []).append(
                Path(path).name
            )
    if not files_by_difference:
        return ""
    note = f"Taken from {Path(rec_filepaths[0]).name}. " + ". ".join(
        f"Different in {', '.join(names)}: {difference}"
        for difference, names in files_by_difference.items()
    )
    logging.getLogger("convert").warning(
        "The ntrodes' references change during the session, but the NWB file has "
        f"one ref_elect_id per electrode. {note}"
    )
    return note


def _common_average_group(group: ElementTree.Element) -> str | None:
    """Common-average reference group of one SpikeNTrode, or None if it uses none."""
    ref_group = group.attrib.get("refGroup", "0")
    if group.attrib.get("groupRefOn") == "1" and int(ref_group) > 0:
        return ref_group
    return None


def _spike_band_referenced(group: ElementTree.Element) -> bool:
    """Whether one SpikeNTrode's spike band is referenced (on if missing, as in Trodes)."""
    return group.attrib.get("refOn") != "0"


def _header_reference(group: ElementTree.Element) -> str | None:
    """Reference that Trodes applied to one SpikeNTrode as text, or None.

    Trodes subtracts the same reference from each band whose switch is on:
    ``refOn`` (spike), ``lfpRefOn`` and ``rawRefOn``.

    Parameters
    ----------
    group : xml.etree.ElementTree.Element
        The ntrode's ``SpikeNTrode`` element.

    Returns
    -------
    str or None
        ``"common-average reference group G"`` or ``"refNTrodeID N, refChan C"``,
        with e.g. ``", used for the LFP band only"`` if the spike band is not
        referenced.
    """
    only = ""
    if not _spike_band_referenced(group):
        bands = [
            band
            for band, switch in (("LFP", "lfpRefOn"), ("raw", "rawRefOn"))
            if group.attrib.get(switch) == "1"
        ]
        if not bands:
            return None
        plural = "s" if len(bands) > 1 else ""
        only = f", used for the {' and '.join(bands)} band{plural} only"
    ref_group = _common_average_group(group)
    if ref_group is not None:
        return f"common-average reference group {ref_group}{only}"
    ref_ntrode_id = group.attrib.get("refNTrodeID")
    # no reference, or reference defined on the null ntrode
    if ref_ntrode_id is None or int(ref_ntrode_id) <= 0:
        return None
    ref_chan = group.attrib.get("refChan", "1")
    return f"refNTrodeID {ref_ntrode_id}, refChan {ref_chan}{only}"


def _list_by_ntrode(text_by_ntrode: dict[str, str]) -> str:
    """List a text per ntrode on one line, ntrodes with the same text together.

    Parameters
    ----------
    text_by_ntrode : dict
        {ntrode_id (str) -> text}

    Returns
    -------
    str
        e.g. ``"ntrodes 1, 3 (refNTrodeID 9, refChan 1); ntrode 2 (none)"``
    """
    ntrodes_by_text = {}
    for ntrode_id, text in text_by_ntrode.items():
        ntrodes_by_text.setdefault(text, []).append(ntrode_id)
    return "; ".join(
        f"ntrode{'s' if len(ntrode_ids) > 1 else ''} {', '.join(ntrode_ids)} ({text})"
        for text, ntrode_ids in ntrodes_by_text.items()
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
