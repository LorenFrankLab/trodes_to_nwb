"""Set the path to the bulk test data dir and copies the yaml/config files there"""

import os
from pathlib import Path
import shutil
from xml.etree import ElementTree

import numpy as np

yaml_path = Path(__file__).resolve().parent / "test_data"

data_path = os.environ.get("DOWNLOAD_DIR", None)
if data_path is not None:
    # running from the GitHub Action workflow
    data_path = Path(data_path)
    shutil.copytree(
        yaml_path,
        data_path,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(*os.listdir(data_path)),  # ignore existing
    )
else:
    # running locally -- bulk test data is the same directory as the test yaml files
    data_path = yaml_path

del yaml_path


def read_rec_clocks(rec_path: Path) -> dict:
    """Read the header clocks and each packet's clocks straight from a .rec file.

    Independent of `SpikeGadgetsRawIO`, so tests can check its times against
    the raw bytes. A packet is a 0x55 sync byte, then each hardware device's
    bytes in header order, then a uint32 Trodes timestamp, then one int16 per
    spike channel.

    Parameters
    ----------
    rec_path : Path
        The .rec file.

    Returns
    -------
    dict
        "system_time_at_creation_s" : float, the header's systemTimeAtCreation
        in seconds; "trodes_timestamp" : np.ndarray, shape (n_packets,),
        int64; "sys_clock_ns" : np.ndarray, shape (n_packets,), int64,
        SysClock in nanoseconds.
    """
    with open(rec_path, "rb") as f:
        header_end = b"</Configuration>\n"
        header = b""
        while header_end not in header:
            line = f.readline()
            if not line:
                raise ValueError(f"{rec_path}: no '</Configuration>' in header")
            header += line
    root = ElementTree.fromstring(header.decode())
    hconf = root.find("HardwareConfiguration")
    offset = 1  # sync byte
    device_offset = {}
    for device in hconf:
        device_offset[device.attrib["name"]] = offset
        offset += int(device.attrib["numBytes"])
    timestamp_offset = offset
    n_channels = len(root.findall("SpikeConfiguration/SpikeNTrode/SpikeChannel"))
    packet_size = timestamp_offset + 4 + 2 * n_channels

    data = np.memmap(rec_path, mode="r", offset=len(header), dtype=np.uint8)
    n_packets = data.size // packet_size
    packets = data[: n_packets * packet_size].reshape(n_packets, packet_size)
    if not np.all(packets[:, 0] == 0x55):
        raise ValueError(f"{rec_path}: packets do not start with the sync byte")

    sys_clock_offset = device_offset["SysClock"]
    return {
        "system_time_at_creation_s": int(
            root.find("GlobalConfiguration").attrib["systemTimeAtCreation"]
        )
        / 1e3,
        "trodes_timestamp": packets[:, timestamp_offset : timestamp_offset + 4]
        .copy()
        .view("<u4")
        .ravel()
        .astype(np.int64),
        "sys_clock_ns": packets[:, sys_clock_offset : sys_clock_offset + 8]
        .copy()
        .view("<i8")
        .ravel(),
    }


def regressed_sys_clock(clocks: dict) -> np.ndarray:
    """Least-squares line from Trodes timestamp to SysClock, evaluated per packet.

    Parameters
    ----------
    clocks : dict
        Output of `read_rec_clocks`.

    Returns
    -------
    np.ndarray, shape (n_packets,)
        The fitted SysClock time of each packet, in seconds.
    """
    # center both clocks so the fit does not lose precision at Unix-time scale
    x = clocks["trodes_timestamp"] - clocks["trodes_timestamp"][0]
    y = clocks["sys_clock_ns"] - clocks["sys_clock_ns"][0]
    slope, intercept = np.polyfit(x.astype(np.float64), y.astype(np.float64), deg=1)
    return (clocks["sys_clock_ns"][0] + intercept + slope * x) / 1e9
