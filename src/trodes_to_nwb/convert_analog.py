"""Module for handling the conversion of ECU analog and headstage sensor data streams from Trodes .rec files to NWB format."""

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from xml.etree import ElementTree

import h5py
import numpy as np
import pynwb
from pynwb import NWBFile

from trodes_to_nwb import convert_rec_header
from trodes_to_nwb.convert_ephys import (
    RecFileDataChunkIterator,
    chunked_data_io,
    compress_1d,
)
from trodes_to_nwb.spike_gadgets_raw_io import PacketClock

DEFAULT_CHUNK_TIME_DIM = 16384
DEFAULT_CHUNK_MAX_CHANNEL_DIM = 32


def _get_ecu_analog_channel_ids(rec_file_path: str) -> list[str]:
    """Returns the ordered list of ECU analog channel IDs from the rec file header.

    Raises
    ------
    ValueError
        If the header has no ECU device.
    """
    root = convert_rec_header.read_header(rec_file_path)
    hconf = root.find("HardwareConfiguration")
    ecu_conf = None
    for conf in hconf:
        if conf.attrib["name"] == "ECU":
            ecu_conf = conf
            break
    if ecu_conf is None:
        raise ValueError(
            f"{rec_file_path}: the rec header has no ECU device; analog conversion "
            "requires one."
        )
    return [
        channel.attrib["id"]
        for channel in ecu_conf
        if channel.attrib["dataType"] == "analog"
    ]


@dataclass(frozen=True)
class SensorConfig:
    """Scaling/unit/naming for one analog sensor type.

    ``conversion`` is the NWB ``TimeSeries.conversion`` factor
    (``stored_int16 * conversion = value in unit``), NOT a pre-multiplier applied
    to the array. ``pattern`` is an anchored regex matching this sensor's channel
    names, or ``None`` for the catch-all ("other") bucket that matches no pattern.
    """

    conversion: float
    unit: str
    description: str
    pattern: str | None = None

    def __post_init__(self):
        if not np.isfinite(self.conversion) or self.conversion == 0:
            raise ValueError(
                f"SensorConfig.conversion must be finite and nonzero, "
                f"got {self.conversion!r}"
            )
        if not self.unit:
            raise ValueError("SensorConfig.unit must be a non-empty string")


# IMU values are stored in SI units (the NWB convention): the TimeSeries
# ``conversion`` maps the raw int16 counts to the SI unit. The SpikeGadgets sensor
# sensitivities are 0.000061 g/LSB = 1/16384 (accelerometer, +/-2 g full scale) and
# 0.061 deg/s/LSB = 2000/32768 (gyroscope, +/-2000 deg/s full scale); these are
# converted to m/s^2 and rad/s with the constants below. The accelerometer scale
# (about 2/32767 g per count) is confirmed on lab data at headstage firmware 2.3
# and 4.5: at rest |a| is about 16,400 counts, about 1 g. Trodes' display uses
# 2/511 g per count for firmware < 3.0, which the firmware-2.3 data contradict.
# For the magnetometer and the ECU analog channels Trodes defines ranges in its
# display only (magnetometer +/-5276 uT X/Y and +/-9634 uT Z per 32767 counts at
# firmware >= 3.0, +/-4.7 G below 3.0; ECU Ain +/-10 V per 32767; ECU Aout
# 0-5 V per 65536). These are unconfirmed, so those channels are stored as raw
# counts.
STANDARD_GRAVITY_M_S2 = 9.80665  # standard gravity, m/s^2 (CODATA / ISO 80000)
DEG_TO_RAD = np.pi / 180.0
ACCEL_G_PER_LSB = 0.000061
GYRO_DPS_PER_LSB = 0.061

# Sensor type registry. Patterns are anchored with ``$`` so the axis / Ain-number
# group is the whole channel-name suffix (``Headstage_AccelXfoo`` does not match).
# The IMU patterns accept both the modern ``Headstage_AccelX`` channel ids and the
# bare ``AccelX`` ids that Trodes uses internally (the ``headstageSensor`` device).
# Likewise the ECU patterns accept both ``ECU_Ain1`` and the bare ``Ain1`` ids
# written by older Trodes versions.
SENSOR_TYPE_CONFIG: dict[str, SensorConfig] = {
    "accelerometer": SensorConfig(
        conversion=ACCEL_G_PER_LSB * STANDARD_GRAVITY_M_S2,
        unit="m/s^2",
        description="Headstage accelerometer, +/-2 g full scale (0.000061 g/LSB)",
        pattern=r"(?:Headstage_)?Accel[XYZ]$",
    ),
    "gyroscope": SensorConfig(
        conversion=GYRO_DPS_PER_LSB * DEG_TO_RAD,
        unit="rad/s",
        description="Headstage gyroscope, +/-2000 deg/s full scale (0.061 deg/s/LSB)",
        pattern=r"(?:Headstage_)?Gyro[XYZ]$",
    ),
    "magnetometer": SensorConfig(
        conversion=1.0,  # raw counts; Trodes' display range is unconfirmed
        unit="N/A",
        description="Headstage magnetometer",
        pattern=r"(?:Headstage_)?Mag[XYZ]$",
    ),
    "analog_input": SensorConfig(
        conversion=1.0,  # raw counts; Trodes' display range is unconfirmed
        unit="N/A",
        description="ECU analog input",
        pattern=r"(?:ECU_)?Ain\d+$",
    ),
    "analog_output": SensorConfig(
        conversion=1.0,  # raw counts; Trodes' display range is unconfirmed
        unit="N/A",
        description="ECU analog output",
        pattern=r"(?:ECU_)?Aout\d+$",
    ),
    # Controller analog inputs ride the multiplexed/aux stream (not the continuous
    # ECU stream), so they are categorized separately to keep acquisition names
    # unambiguous: "analog_input" is always the full-rate ECU stream.
    "controller_analog_input": SensorConfig(
        conversion=1.0,  # raw counts; no counts->volts factor is defined
        unit="N/A",
        description="Controller analog input",
        pattern=r"Controller_Ain\d+$",
    ),
}

# Used for channels matching no pattern (pattern=None marks the catch-all).
_OTHER_CONFIG = SensorConfig(
    conversion=1.0,
    unit="N/A",
    description="Uncategorized analog channel",
)


def _categorize_sensor_channels(channel_names: list[str]) -> dict[str, list[str]]:
    """Group channel names by sensor type using ``SENSOR_TYPE_CONFIG`` patterns.

    Parameters
    ----------
    channel_names : list[str]
        Analog channel names to classify.

    Returns
    -------
    dict[str, list[str]]
        Insertion-ordered mapping of sensor type to the matching channel names,
        in the order they appear in ``channel_names``. Channels matching no
        pattern are grouped under the key ``"other"``. Sensor types with no
        matching channels are omitted; an empty input returns ``{}``.
    """
    categorized: dict[str, list[str]] = {}
    for sensor_type, config in SENSOR_TYPE_CONFIG.items():
        pattern = config.pattern
        matching = [name for name in channel_names if re.match(pattern, name)]
        if matching:
            categorized[sensor_type] = matching

    assigned = {name for names in categorized.values() for name in names}
    uncategorized = [name for name in channel_names if name not in assigned]
    if uncategorized:
        categorized["other"] = uncategorized

    return categorized


def _sensor_series(
    sensor_type: str, channel_names: list[str], **kwargs
) -> pynwb.TimeSeries:
    """Makes the series of one kind of sensor, one column per channel.

    Parameters
    ----------
    sensor_type : str
        A name in ``SENSOR_TYPE_CONFIG``, or "other" for channels of unknown kind,
        which are also logged.
    channel_names : list[str]
        The channels, in column order.
    **kwargs
        ``data`` and ``timestamps`` of the ``TimeSeries``.
    """
    config = SENSOR_TYPE_CONFIG.get(sensor_type, _OTHER_CONFIG)
    if config is _OTHER_CONFIG:
        logging.getLogger("convert").warning(
            f"The analog channels {', '.join(channel_names)} are of no known kind; "
            f"they are stored as raw counts in acquisition['{sensor_type}']."
        )
    return pynwb.TimeSeries(
        name=sensor_type,
        description=f"{config.description}: {', '.join(channel_names)}",
        unit=config.unit,
        conversion=config.conversion,
        **kwargs,
    )


def add_analog_data(
    nwbfile: NWBFile,
    rec_file_path: list[str],
    timestamps: np.ndarray = None,
    behavior_only: bool = False,
    compress: bool = True,
    deferred_writes: list | None = None,
    n_read_threads: int | None = None,
    packet_clocks: list[PacketClock] | None = None,
    **kwargs,
) -> None:
    """Adds one acquisition series per kind of analog sensor to the nwb file.

    The values are stored as the raw int16 counts. ``TimeSeries.conversion`` gives
    the factor to the series' unit.

    - **ECU analog channels** (``analog_input``, ``analog_output``) have a value in
      every packet. They are read from the .rec files when the file is written.
    - **Headstage sensors** (``accelerometer``, ``gyroscope``, ``magnetometer``) and
      the controller's analog input are sent in some packets only: the headstage
      sends its sensors about 100 times per second. Only the values that were sent
      are stored, with the times of the packets that carry them. A sensor that
      sends nothing, because it is switched off, is left out with a warning. The
      sensor itself is slightly slower than its transmission (98.3 Hz in the test
      data), so about 1.7% of the samples repeat the one before.

    Channels of no known kind go to a series ``other``, with a warning.

    Parameters
    ----------
    nwbfile : NWBFile
        NWB file being assembled.
    rec_file_path : list[str]
        Ordered list of file paths to all recfiles with session's data.
    timestamps : np.ndarray, optional, shape (n_samples,)
        Array of timestamps for the analog data.
    behavior_only : bool, optional
        Whether to process only behavior data, by default False.
    compress : bool, optional
        Whether to compress the data and timestamps of the ECU channels with
        ``convert_ephys.COMPRESSION``, by default True.
    deferred_writes : list, optional
        If given and ``compress``, the data and the timestamps of the ECU channels
        are not written with the rest of the file; an ``(H5DataIO, source)`` pair
        for each is appended. See ``convert_ephys.chunked_data_io``. By default
        None.
    n_read_threads : int, optional
        Number of threads that read and scale the data, at least 1. By default
        the number of CPUs this process may run on, capped at 8.
    packet_clocks : list[PacketClock], optional
        `packet_clocks` of another iterator over the same files, so that their
        system clock is not read from the files again.
    **kwargs
        Additional keyword arguments.

    Raises
    ------
    ValueError
        If the header has no ECU, or the axes of a sensor are not sent in the same
        packets.
    """
    # the ids of the ECU analog channels, from the first rec file header
    ecu_channels = _categorize_sensor_channels(
        _get_ecu_analog_channel_ids(rec_file_path[0])
    )
    first_series = None
    for sensor_type, channel_names in ecu_channels.items():
        # TODO use the stream name instead of the stream index to be more robust
        rec_dci = RecFileDataChunkIterator(
            rec_file_path,
            nwb_hw_channel_order=channel_names,
            stream_id="ECU_analog",
            is_analog=True,
            timestamps=timestamps,
            behavior_only=behavior_only,
            n_read_threads=n_read_threads,
            packet_clocks=packet_clocks,
            include_multiplexed=False,
        )
        # the next iterator does not read them from the files again
        timestamps, packet_clocks = rec_dci.timestamps, rec_dci.packet_clocks
        series = _sensor_series(
            sensor_type,
            channel_names,
            # (16384, 32) chunks of dtype int16 (2 bytes) is 1 MB, which is
            # recommended by studies by the NWB team.
            data=chunked_data_io(
                rec_dci,
                chunks=(
                    min(DEFAULT_CHUNK_TIME_DIM, len(timestamps)),
                    min(len(channel_names), DEFAULT_CHUNK_MAX_CHANNEL_DIM),
                ),
                compress=compress,
                deferred_writes=deferred_writes,
            ),
            # the times of all packets are stored once: the other series link to them
            timestamps=(
                compress_1d(timestamps, compress, deferred_writes)
                if first_series is None
                else first_series
            ),
        )
        if first_series is None:
            first_series = series
        nwbfile.add_acquisition(series)
    _add_multiplexed_series(nwbfile, rec_dci)


def _add_multiplexed_series(nwbfile: NWBFile, rec_dci: RecFileDataChunkIterator):
    """Adds the channels that are sent in some packets only, one series per sensor.

    Parameters
    ----------
    nwbfile : NWBFile
        NWB file being assembled.
    rec_dci : RecFileDataChunkIterator
        Any iterator over the session's .rec files.
    """
    logger = logging.getLogger("convert")
    readers = rec_dci.neo_io
    # the first packet of each reader among those of the session
    first_packets = np.cumsum([0, *rec_dci.n_time[:-1]])
    channels = _categorize_sensor_channels(list(readers[0].multiplexed_channel_xml))
    # each reader goes through its packets once, for its first sensor
    with ThreadPoolExecutor(rec_dci.n_read_threads) as pool:
        for sensor_type, channel_names in channels.items():
            sent = list(
                pool.map(
                    lambda reader, names=channel_names: (
                        reader.get_sent_multiplexed_values(names)
                    ),
                    readers,
                )
            )
            packets = np.concatenate(
                [first + rows for first, (rows, _) in zip(first_packets, sent)]
            )
            if packets.size == 0:
                logger.warning(
                    f"The {sensor_type} channels {', '.join(channel_names)} sent no "
                    "values (switched off); they are left out."
                )
                continue
            times = rec_dci.timestamps[packets]
            n_not_increasing = np.count_nonzero(np.diff(times) <= 0)
            if n_not_increasing:
                logger.warning(
                    f"The times of the {sensor_type} do not increase at "
                    f"{n_not_increasing} of the {len(times)} samples, because the "
                    "times of the packets do not."
                )
            nwbfile.add_acquisition(
                _sensor_series(
                    sensor_type,
                    channel_names,
                    data=np.concatenate([values for _, values in sent]),
                    timestamps=times,
                )
            )


_NWB_ANALOG_DATA_PATH = "processing/analog/analog/analog/data"
_NWB_ANALOG_TIMESTAMPS_PATH = "processing/analog/analog/analog/timestamps"


def update_analog_data(
    nwb_file_path: str,
    rec_file_path: list[str],
    timestamps: np.ndarray = None,
    behavior_only: bool = False,
    n_read_threads: int | None = None,
) -> None:
    """Updates the analog signal data in an existing NWB file in-place.

    Use this function to fix NWB files created before the analog demuxing bug
    was corrected (where ``interleavedDataIDByte`` was not offset by the device
    start byte, causing multiplexed channels to be read incorrectly).

    Only for files of the old layout, with all analog channels in one array in
    ``processing/analog``. Files with a series per sensor in ``acquisition``, as
    ``add_analog_data`` writes them, do not have this error.

    Parameters
    ----------
    nwb_file_path : str
        Path to the existing NWB file to update in-place.
    rec_file_path : list[str]
        Ordered list of file paths to all rec files with the session's data.
        Must be the same files used during the original conversion.
    timestamps : np.ndarray, optional, shape (n_samples,)
        Array of timestamps for the analog data. If ``None``, timestamps are
        read from the existing NWB file.
    behavior_only : bool, optional
        Whether to process only behavior data, by default False.
    n_read_threads : int, optional
        Number of threads that read and scale the data, at least 1. By default
        the number of CPUs this process may run on, capped at 8.

    Raises
    ------
    ValueError
        If the NWB file does not have the old layout, or the shape of the
        correctly-read data does not match the shape of the data already stored in
        the NWB file.
    """
    # Reconstruct the same analog channel ID list used in the original conversion
    analog_channel_ids = _get_ecu_analog_channel_ids(rec_file_path[0])

    with h5py.File(nwb_file_path, "r") as f:
        if _NWB_ANALOG_DATA_PATH not in f:
            raise ValueError(
                f"{nwb_file_path}: there is no {_NWB_ANALOG_DATA_PATH} to update. "
                "Files with a series per sensor in acquisition do not need it."
            )
        # Read timestamps from the existing NWB file if not provided
        if timestamps is None:
            timestamps = f[_NWB_ANALOG_TIMESTAMPS_PATH][:]

    # Build the iterator with the corrected demuxing logic
    rec_dci = RecFileDataChunkIterator(
        rec_file_path,
        nwb_hw_channel_order=analog_channel_ids,
        stream_id="ECU_analog",
        is_analog=True,
        timestamps=timestamps,
        behavior_only=behavior_only,
        n_read_threads=n_read_threads,
    )

    n_samples, n_channels = rec_dci.maxshape
    with h5py.File(nwb_file_path, "r+") as f:
        dataset = f[_NWB_ANALOG_DATA_PATH]
        existing_shape = dataset.shape
        expected_shape = (n_samples, n_channels)
        if existing_shape != expected_shape:
            raise ValueError(
                f"Shape mismatch: existing data has shape {existing_shape} but "
                f"re-read data has shape {expected_shape}. "
                "Ensure the same rec files and settings are used."
            )
        # Write data chunk-by-chunk to avoid loading the full dataset into memory
        for chunk in rec_dci:
            dataset[chunk.selection] = chunk.data


def get_analog_channel_names(header: ElementTree) -> list[str]:
    """Returns a list of the names of the analog channels in the rec file.

    Parameters
    ----------
    header : ElementTree
        The root element of the rec file header

    Returns
    -------
    list[str]
        List of the names of the analog channels in the rec file
    """
    hconf = header.find("HardwareConfiguration")
    ecu_conf = None
    # find the ECU configuration
    for conf in hconf:
        if conf.attrib["name"] == "ECU":
            ecu_conf = conf
            break
    # get the names of the analog channels
    analog_channel_names = []
    for channel in ecu_conf:
        if channel.attrib["dataType"] == "analog":
            analog_channel_names.append(channel.attrib["id"])
    return analog_channel_names
