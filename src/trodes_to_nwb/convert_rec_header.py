"""Provides functions for reading, parsing, and interpreting the XML header
information embedded within Trodes .rec files. Extracts hardware configuration,
electrode mappings, and other essential metadata.
"""

from collections import Counter
import copy
from itertools import count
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


def group_ntrodes_uniformly(n_source: int, per_group: int) -> list[list[int]]:
    """Group consecutive 1-based source ntrode ids into equal-size merge groups.

    Convenience for equal-shank probes: a 128-channel, 4-shank probe recorded as
    32 tetrodes is ``group_ntrodes_uniformly(32, 8)``. It assumes each block of
    ``per_group`` consecutive source ntrodes belongs to one shank; otherwise pass
    explicit groups to :func:`generate_reconfig_header`.

    Parameters
    ----------
    n_source : int
        Number of source ntrodes; a positive multiple of ``per_group``.
    per_group : int
        Number of source ntrodes merged into each new ntrode.

    Returns
    -------
    list[list[int]]
        ``[[1, ..., per_group], [per_group + 1, ...], ...]``.

    Raises
    ------
    ValueError
        If either argument is not positive, or ``n_source`` is not a multiple of
        ``per_group``.
    """
    if n_source < 1 or per_group < 1:
        raise ValueError("n_source and per_group must be positive integers")
    if n_source % per_group != 0:
        raise ValueError(
            f"n_source ({n_source}) is not a multiple of per_group ({per_group}); "
            "the groups would not be uniform. Pass explicit ntrode_groups to "
            "generate_reconfig_header for non-uniform probes."
        )
    return [
        list(range(start, start + per_group))
        for start in range(1, n_source + 1, per_group)
    ]


def _active_reference(ntrode: ElementTree.Element) -> str:
    """Describe the reference of a ``SpikeNTrode``; "no reference" if it has none
    or its referencing is off."""
    ref_id = ntrode.attrib.get("refNTrodeID")
    if ref_id is None or int(ref_id) <= 0 or ntrode.attrib.get("refOn") == "0":
        return "no reference"
    return f"refNTrodeID {ref_id}, refChan {ntrode.attrib.get('refChan')}"


def _warn_about_different_references(
    source_by_id: dict[str, ElementTree.Element],
    groups: list[list[str]],
    header_path: Path | str | None,
) -> None:
    """Log one warning listing the source ntrodes whose reference is lost because
    it differs from that of the first ntrode of their group."""
    lost = []
    for group in groups:
        kept, *others = [
            (src_id, _active_reference(source_by_id[src_id])) for src_id in group
        ]
        different = [f"{src_id} ({ref})" for src_id, ref in others if ref != kept[1]]
        if different:
            lost.append(f"ntrode {kept[0]} ({kept[1]}), not {', '.join(different)}")
    if lost:
        logging.getLogger("convert").warning(
            f"Header {header_path}: the ntrodes merged into one have different "
            "references, but a merged ntrode holds only one, so the NWB file will "
            "name the wrong reference for the channels of the others. Kept the "
            "reference of " + "; ".join(lost)
        )


def generate_reconfig_header(
    rec_header: ElementTree.Element,
    ntrode_groups: list[list[int]],
    header_path: Path | str | None = None,
) -> ElementTree.Element:
    """Build a reconfigured header by merging SpikeNTrode groups.

    Trodes records one ``SpikeNTrode`` per acquisition group (e.g. one per
    tetrode). To represent a multi-contact probe as a single electrode group,
    those ntrodes must be merged into one ntrode per probe/shank -- the manual
    "delete groupings" step otherwise done by hand in the Trodes GUI. This
    function automates it by concatenating, in order, the channels of the source
    ntrodes in each group into a single new ntrode.

    Each merged ntrode inherits the reference of its first source ntrode; a
    warning lists the other source ntrodes whose reference differs. Because
    ntrodes are merged and renumbered, its ``refNTrodeID`` (the referenced
    ntrode's id) is repointed at the merged ntrode that now holds the referenced
    channel, and ``refChan`` (1-based within the referenced ntrode) is shifted by
    that channel's offset within the merged ntrode. ``refNTrodeID <= 0`` means
    "no reference" and is kept verbatim. The legacy ``refNTrode`` attribute (a
    position in the ntrode order, with no documented base) cannot be retargeted
    reliably, so an active reference that carries it raises.

    A reference to an ntrode that is not in the header, or a ``refChan``
    outside its reference ntrode's channels, cannot be retargeted either (the
    shifted ``refChan`` would land on a neighbouring ntrode). It is written
    unchanged when it names no channel of the merged header, so the converter
    gives that ntrode ``ref_elect_id`` -1 and records the reference in the NWB
    file. When, unchanged, it would name a channel of the merged header (whose
    ntrode ids are renumbered), it would resolve to a wrong electrode, so it
    is dropped (``refNTrodeID`` set to 0, which the converter also stores as
    -1). Unless the ntrode's referencing is off (``refOn="0"``), one warning
    lists these references.

    Parameters
    ----------
    rec_header : xml.etree.ElementTree.Element
        Parsed header (root ``<Configuration>``) returned by :func:`read_header`.
    ntrode_groups : list[list[int]]
        Each inner list gives the source ``SpikeNTrode`` ids to merge, in order,
        into one new ntrode. Inner lists may have different lengths to support
        probes with differing contact counts. Every referenced id must exist in
        the header, and ``ntrode_groups`` must be a partition of the source
        ntrodes -- each used exactly once. Output ntrodes appear in the order of
        ``ntrode_groups`` and are numbered as follows:

        - a single-ntrode group keeps its source id, so an identity grouping
          reproduces the header and pass-through ntrodes still match a metadata
          YAML keyed on the original ids;
        - a merged group (two or more source ntrodes) takes, in order, the
          lowest positive id that no single-ntrode group keeps. When every group
          is merged the ids are ``1..len(ntrode_groups)``; e.g. keeping ntrodes
          1-24 as they are and merging ntrodes 33-96 into eight groups gives the
          merged ntrodes ids 25-32.
    header_path : Path or str, optional
        Path of the source header, named in the warning.

    Returns
    -------
    xml.etree.ElementTree.Element
        A deep copy of ``rec_header`` whose ``SpikeConfiguration`` holds the
        merged ntrodes. The input element is not modified.

    Raises
    ------
    ValueError
        If any of the following holds:

        - the header has no ``SpikeConfiguration``;
        - ``ntrode_groups`` is empty or contains an empty group;
        - a source ntrode is assigned to more than one group (which would place
          one channel in two electrode groups);
        - a source ntrode is not assigned to any group;
        - a merged ntrode's active reference uses the legacy ``refNTrode``.
    KeyError
        If an id in ``ntrode_groups`` is not present in the header.
    """
    if not ntrode_groups:
        raise ValueError("ntrode_groups must contain at least one group")
    if any(not group for group in ntrode_groups):
        raise ValueError("each entry in ntrode_groups must be non-empty")

    new_header = copy.deepcopy(rec_header)
    spike_config = new_header.find("SpikeConfiguration")
    if spike_config is None:
        raise ValueError("rec_header has no SpikeConfiguration element")

    source_by_id = {ntrode.attrib["id"]: ntrode for ntrode in spike_config}
    groups = [[str(src_id) for src_id in group] for group in ntrode_groups]

    # ntrode_groups must partition the source ntrodes (see Raises).
    flat = [src_id for group in groups for src_id in group]
    missing = [src_id for src_id in dict.fromkeys(flat) if src_id not in source_by_id]
    if missing:
        raise KeyError(
            f"ntrode id(s) {missing} not present in the header SpikeConfiguration"
        )
    counts = Counter(flat)
    duplicated = sorted((src_id for src_id, n in counts.items() if n > 1), key=int)
    if duplicated:
        raise ValueError(
            f"ntrode id(s) {duplicated} appear in more than one reconfig group "
            "(or twice in one group); each source ntrode's channels can only be "
            "assigned to a single merged ntrode."
        )
    unassigned = sorted(
        (src_id for src_id in source_by_id if src_id not in counts), key=int
    )
    if unassigned:
        raise ValueError(
            f"source ntrode id(s) {unassigned} are not assigned to any reconfig "
            "group; their channels would be dropped from the reconfigured header. "
            "Assign each one to a group."
        )

    # Output ids follow the numbering rule in the ntrode_groups docstring.
    kept_ids = {group[0] for group in groups if len(group) == 1}
    free_ids = (str(i) for i in count(1) if str(i) not in kept_ids)
    source_to_merged = {}  # source id -> (merged id, channel offset in merged)
    merged_ntrodes = []
    for group in groups:
        new_id = group[0] if len(group) == 1 else next(free_ids)
        # The merged ntrode keeps the first source ntrode's attributes.
        first = source_by_id[group[0]]
        merged = ElementTree.Element(first.tag, dict(first.attrib, id=new_id))
        merged.text, merged.tail = first.text, first.tail
        for src_id in group:
            source_to_merged[src_id] = (new_id, len(merged))
            merged.extend(source_by_id[src_id])
        merged_ntrodes.append(merged)

    _warn_about_different_references(source_by_id, groups, header_path)

    # Retarget each inherited reference to the merged numbering (see docstring).
    n_merged_channels = {merged.attrib["id"]: len(merged) for merged in merged_ntrodes}
    unretargetable = {}  # source ntrode id -> header reference and reason
    for merged, group in zip(merged_ntrodes, groups, strict=True):
        attrib = merged.attrib
        src_ref_id = attrib.get("refNTrodeID")
        if src_ref_id is not None and int(src_ref_id) <= 0:
            continue  # "no reference": kept verbatim
        if "refNTrode" in attrib:
            raise ValueError(
                f"source ntrode {group[0]} stores its reference as the legacy "
                f"refNTrode={attrib['refNTrode']} (a position in the ntrode "
                "order), which cannot be retargeted after merging. Re-save the "
                "workspace in Trodes so it uses refNTrodeID, or remove refNTrode."
            )
        if src_ref_id is None:
            continue  # no reference defined
        ref_chan = attrib.get("refChan")
        target = source_to_merged.get(src_ref_id)
        if target is None:
            reason = f"ntrode {src_ref_id} is not in the header"
        elif ref_chan is not None and not (
            1 <= int(ref_chan) <= len(source_by_id[src_ref_id])
        ):
            # shifting it would move it onto a neighbouring ntrode's channel
            reason = (
                f"ntrode {src_ref_id} has channels 1 to "
                f"{len(source_by_id[src_ref_id])}"
            )
        else:
            new_ref_id, ref_offset = target
            if ref_chan is not None:
                attrib["refChan"] = str(int(ref_chan) + ref_offset)
            attrib["refNTrodeID"] = new_ref_id
            continue
        # Cannot be retargeted. Keep it unchanged only if it cannot name a
        # channel of the merged header either, so conversion gives -1 and
        # records it; otherwise it would name a different channel: drop it.
        ref_out_of_range = ref_chan is not None and not (
            1 <= int(ref_chan) <= n_merged_channels.get(src_ref_id, 0)
        )
        if not ref_out_of_range:
            attrib["refNTrodeID"] = "0"
        if attrib.get("refOn") != "0":  # referencing off: reference unused
            unretargetable[group[0]] = (
                f"refNTrodeID {src_ref_id}, refChan {ref_chan}: {reason}"
            )
    if unretargetable:
        logging.getLogger("convert").warning(
            f"Header {header_path}: the reference of "
            f"{len(unretargetable)} merged ntrode(s) cannot be retargeted, so "
            "it is written unchanged where it names no channel of the merged "
            "header and dropped (refNTrodeID 0) where it would name a different "
            "channel; conversion gives these ntrodes ref_elect_id -1: "
            + "; ".join(
                f"source ntrode {src_id} ({note})"
                for src_id, note in unretargetable.items()
            )
        )

    spike_config[:] = merged_ntrodes
    return new_header


def write_reconfig_trodesconf(
    rec_header_path: Path | str,
    output_path: Path | str,
    ntrode_groups: list[list[int]],
) -> Path:
    """Read a header, merge its ntrodes, and write a reconfigured ``.trodesconf``.

    Parameters
    ----------
    rec_header_path : Path or str
        Path to the source ``.rec`` or ``.trodesconf`` whose header is reconfigured.
    output_path : Path or str
        Where to write the generated ``.trodesconf`` file.
    ntrode_groups : list[list[int]]
        Merge-groups passed to :func:`generate_reconfig_header`.

    Returns
    -------
    Path
        The ``output_path`` that was written.

    Raises
    ------
    KeyError, ValueError
        As :func:`generate_reconfig_header`, or ``ValueError`` if the source
        header lacks ``</Configuration>``; messages start with ``rec_header_path``.
    """
    try:
        new_header = generate_reconfig_header(
            read_header(rec_header_path), ntrode_groups, header_path=rec_header_path
        )
    except (KeyError, ValueError) as err:
        raise type(err)(f"{rec_header_path}: {err.args[0]}") from err
    output_path = Path(output_path)
    # read_header re-parses this file by line-scanning for the line containing
    # </Configuration> and truncating there, so the writer must emit no XML
    # declaration and must keep </Configuration> on a single line (no
    # pretty-printing that would split it). encoding="unicode" + the default
    # serializer satisfy both and match the embedded .rec header format.
    ElementTree.ElementTree(new_header).write(output_path, encoding="unicode")
    return output_path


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
    metadata: dict, spike_config: ElementTree.Element
) -> dict[tuple]:
    """Generates a dictionary mapping an nwb electrode group to its reference electrode tuple(nwb_group_id,electrode_id).
    Values of -1 in the tuple indicate no reference electrode

    Parameters
    ----------
    metadata : dict
        metadata from the yaml generator
    spike_config : xml.etree.ElementTree.Element
        Information from the xml header on ntrode grouping of channels and hwChan info for each
    Returns
    -------
    ref_electrode_map: dict
        A dictionary mapping a nwb_group_id to its ref electrode e.g. {nwb_group_id->(nwb_group_id,nwb_electrode_id)}
    """
    ref_electrode_map = {}  # {nwb_group_id -> ref_id = (nwbb_group_id,electid)}
    # make dictionary for {ntrodeid:nwbid}
    ntrode_id_to_nwb = {}
    for test_meta in metadata["ntrode_electrode_group_channel_map"]:
        ntrode_id_to_nwb[str(test_meta["ntrode_id"])] = str(
            test_meta["electrode_group_id"]
        )

    for group in spike_config:
        # define the current ntrode group's nwb id
        ntrode_id = group.attrib["id"]
        nwb_group_id = ntrode_id_to_nwb[ntrode_id]
        if "refNTrodeID" in group.attrib:
            ntrode_ref_group_id = group.attrib["refNTrodeID"]
            # if reference defined on null ntrode value, set to -1
            if int(ntrode_ref_group_id) <= 0:
                ref_electrode_map[nwb_group_id] = (-1, -1)
                continue
            # find channel map for ref group
            ref_channel_map = None
            for test_meta in metadata["ntrode_electrode_group_channel_map"]:
                if str(test_meta["ntrode_id"]) == ntrode_ref_group_id:
                    ref_channel_map = test_meta
                    break
            # get the nwb group and electrode for the reference channel
            ref_group_nwb = ntrode_id_to_nwb[ntrode_ref_group_id]
            ref_electrode_nwb = ref_channel_map["map"][
                str(int(group.attrib["refChan"]) - 1)
            ]  # adjusted because trodes is 1-indexed
            # add it to the map (only need one per group)
            ref_electrode_map[nwb_group_id] = (ref_group_nwb, ref_electrode_nwb)
        else:  # pragma: no cover
            # no reference defined
            ref_electrode_map[nwb_group_id] = (-1, -1)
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
