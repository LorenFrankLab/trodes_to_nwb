"""Module for handling the conversion of ECU analog and headstage sensor data streams from Trodes .rec files to NWB format."""

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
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
        If the header has no ECU device, or the ECU has no analog channels.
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
    channel_ids = [
        channel.attrib["id"]
        for channel in ecu_conf
        if channel.attrib["dataType"] == "analog"
    ]
    if not channel_ids:
        raise ValueError(
            f"{rec_file_path}: the ECU in the rec header has no analog channels; analog "
            "conversion requires them."
        )
    return channel_ids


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


STANDARD_GRAVITY_M_S2 = 9.80665  # standard gravity, m/s^2 (CODATA / ISO 80000)

# The two accelerometer scales of SpikeGadgets headstages, in g per count, both with a
# full scale of +/-2 g. The first is in the headstage manuals (16-bit values). The
# second is that of older 128-channel headstages (10-bit values). The header does not
# tell which one applies, and Trodes' display chooses by the headstage firmware, which
# is wrong for lab recordings with firmware 3.11 to 3.18. The size of gravity in the
# data does: see ``_accelerometer_scale``. The older headstages name no model.
ACCEL_G_PER_COUNT = 0.000061
OLDER_ACCEL_G_PER_COUNT = 1 / 256
# An accelerometer that measures between 1/1.5 and 1.5 g most of the time has the right
# scale; the two scales are a factor of 64 apart.
GRAVITY_TOLERANCE = 1.5
# The size of the acceleration is also steady: its median deviation from the median is
# a small part of the median. Lab recordings have up to 0.17, or more than 0.4 if their
# sensor data are only noise.
GRAVITY_MAX_VARIATION = 0.2
# Files with fewer values do not take part: one second at the slowest rate, 100 per s.
MIN_GRAVITY_SAMPLES = 100

# The first number of the header's ``headstageSerial`` is the model code of the
# headstage (Trodes lists the codes in ``HeadstageSettings::getProductType``). These
# stand for a headstage that was not read or that reported no code.
NO_MODEL_CODES = ("", "-1", "00000", "65535")

# The gyroscope scale, in deg/s per count, by the model code of the headstage: the
# standard scale of such sensors closest to the one measured on lab recordings, by
# comparing the rotation with the change of the direction of gravity. SpikeGadgets has
# not confirmed them, and the 0.061 of the Neuropixels manual differs, so they are only
# written in the description of the series, whose data are raw counts.
OLDER_GYRO_DPS_PER_COUNT = "0.070"
GYRO_DPS_PER_COUNT = {
    "01203": "0.070",  # HH256
    "01504": "0.0153",  # Modular Stacking Headstage
    "01505": "0.0153",  # Modular Stacking Headstage
    "01803": "0.070",  # Neuropixels 1.0
}

# For the magnetometer and the ECU analog channels Trodes defines ranges in its
# display only (magnetometer +/-5276 uT X/Y and +/-9634 uT Z per 32767 counts at
# firmware >= 3.0, +/-4.7 G below 3.0; ECU Ain +/-10 V per 32767; ECU Aout
# 0-5 V per 65536). These are unconfirmed, so those channels are stored as raw
# counts.

# Sensor type registry. Patterns are anchored with ``$`` so the axis / Ain-number
# group is the whole channel-name suffix (``Headstage_AccelXfoo`` does not match).
# The IMU patterns accept both the modern ``Headstage_AccelX`` channel ids and the
# bare ``AccelX`` ids that Trodes uses internally (the ``headstageSensor`` device).
# Likewise the ECU patterns accept both ``ECU_Ain1`` and the bare ``Ain1`` ids
# written by older Trodes versions.
HEADSTAGE_PREFIX = "Headstage_"
SENSOR_TYPE_CONFIG: dict[str, SensorConfig] = {
    "accelerometer": SensorConfig(
        conversion=1.0,  # raw counts, unless ``_accelerometer_scale`` finds the scale
        unit="N/A",
        description="Headstage accelerometer",
        pattern=r"(?:Headstage_)?Accel[XYZ]$",
    ),
    "gyroscope": SensorConfig(
        conversion=1.0,  # raw counts; see ``GYRO_DPS_PER_COUNT``
        unit="N/A",
        description="Headstage gyroscope",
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


def _headstage_model(rec_file_path: str) -> str | None:
    """The model code of the headstage in the header, None if it names none."""
    code = (
        convert_rec_header.read_header(rec_file_path)
        .find("GlobalConfiguration")
        .attrib.get("headstageSerial", "")
        .split(" ")[0]
    )
    return None if code in NO_MODEL_CODES else code


def _accelerometer_scale(sizes: np.ndarray, model: str | None) -> float | None:
    """Finds the accelerometer's scale from the size of gravity in one file.

    Parameters
    ----------
    sizes : np.ndarray, shape (n_samples,)
        The size of the acceleration, in counts.
    model : str or None
        The model code of the headstage, None if the header names none.

    Returns
    -------
    float or None
        The scale in g per count for which the median size is about 1 g. None if no
        scale does that, if the size varies as gravity does not, or if the scale is
        that of the older headstages but the header names a newer one.
    """
    median = np.median(sizes)
    if np.median(np.abs(sizes - median)) > GRAVITY_MAX_VARIATION * median:
        return None
    for scale in (ACCEL_G_PER_COUNT, OLDER_ACCEL_G_PER_COUNT):
        if 1 / GRAVITY_TOLERANCE < median * scale < GRAVITY_TOLERANCE:
            is_older = scale == OLDER_ACCEL_G_PER_COUNT
            return None if is_older and model is not None else scale
    return None


def _accelerometer_config(
    scales: dict[str, float | None],
) -> tuple[SensorConfig, str | None]:
    """The accelerometer's scale and unit, or raw counts if the scale is not clear.

    Parameters
    ----------
    scales : dict[str, float or None]
        The scale of each file with enough values, in g per count, by file path.
        None for a file without a known scale.

    Returns
    -------
    config : SensorConfig
    problem : str or None
        Why the values are raw counts, None if they have a unit.
    """
    config = SENSOR_TYPE_CONFIG["accelerometer"]
    if len(set(scales.values())) == 1 and None not in scales.values():
        (scale,) = set(scales.values())
        return (
            replace(
                config,
                conversion=scale * STANDARD_GRAVITY_M_S2,
                unit="m/s^2",
                description=f"{config.description}, +/-2 g full scale ({scale:.6f} g "
                "per count, the known scale for which gravity is about 1 g in the "
                "data)",
            ),
            None,
        )
    files = {}
    for file, scale in scales.items():
        files.setdefault(scale, []).append(Path(file).name)
    found = "; ".join(
        f"{f'{scale:.6f} g per count' if scale else 'no known scale'} in "
        + ", ".join(names)
        for scale, names in files.items()
    )
    problem = "The accelerometer is stored as raw counts without a unit, because " + (
        f"gravity does not give one known scale for the session ({found})."
        if files
        else f"every file has fewer than {MIN_GRAVITY_SAMPLES} values, too few to find "
        "its scale."
    )
    logging.getLogger("convert").warning(problem)
    description = f"{config.description}, raw counts without a known scale"
    return replace(config, description=description), problem


def _gyroscope_config(
    models: set[str | None], accelerometer_scales: set[float | None]
) -> SensorConfig:
    """The gyroscope as raw counts, with the likely scale in the description.

    Parameters
    ----------
    models : set[str or None]
        The model codes of the headstage in the session's files. Files that name none
        are taken to have the same headstage as the others.
    accelerometer_scales : set[float or None]
        The accelerometer's scales in the session's files. That of the older
        headstages identifies them, because their headers name no model.
    """
    scales = {GYRO_DPS_PER_COUNT.get(model) for model in models - {None}}
    older = OLDER_ACCEL_G_PER_COUNT in accelerometer_scales
    if older:
        scales.add(OLDER_GYRO_DPS_PER_COUNT)
    if older and ACCEL_G_PER_COUNT in accelerometer_scales:
        scales.add(None)  # two headstages, of which one may be unknown
    scale = scales.pop() if len(scales) == 1 else None
    if scale is None:
        text = (
            "It differs between headstage models (about 0.0153 deg/s per count for the "
            "Modular Stacking Headstage and 0.070 for the others that were measured), "
            "and the model of this one is unknown or was not measured"
        )
    else:
        text = (
            f"For this headstage it is probably {scale} deg/s per count, the standard "
            "scale closest to the one measured on lab recordings"
        )
        if older:
            text += ". Its X and Y axes point opposite to those of the accelerometer"
    config = SENSOR_TYPE_CONFIG["gyroscope"]
    return replace(
        config,
        description=f"{config.description}, raw counts. The scale is not confirmed by "
        f"SpikeGadgets, so it is not applied here. {text}. Channels",
    )


def _sensor_series(
    sensor_type: str,
    channel_names: list[str],
    config: SensorConfig | None = None,
    **kwargs,
) -> pynwb.TimeSeries:
    """Makes the series of one kind of sensor, one column per channel.

    Parameters
    ----------
    sensor_type : str
        A name in ``SENSOR_TYPE_CONFIG``, or another name for channels of unknown
        kind, which are also logged.
    channel_names : list[str]
        The channels, in column order.
    config : SensorConfig, optional
        The scale, unit and description, by default those in ``SENSOR_TYPE_CONFIG``.
    **kwargs
        ``data``, ``timestamps`` and other arguments of the ``TimeSeries``.
    """
    if config is None:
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
    the factor to the series' unit. Only the accelerometer has one (m/s^2): the scale
    for which it measures gravity as about 1 g, in every file. Without a clear scale
    it is stored without a unit, with a warning. The gyroscope's scale depends on the
    headstage and is not confirmed by SpikeGadgets, so its description names it.

    - **ECU analog channels** (``analog_input``, ``analog_output``) have a value in
      every packet. They are read from the .rec files when the file is written.
    - **Headstage sensors** (``accelerometer``, ``gyroscope``, ``magnetometer``) and
      the controller's analog input are sent in some packets only. Only the values
      that were sent are stored, with the times of the packets that carry them. A
      sensor that sends nothing, because it is switched off, is left out with a
      warning. If that is so in some files only, a warning and the ``comments`` of
      the series name them. The headstage sends its sensors about 100 to 2000 times
      per second, depending on the model, and may read a sensor more often than the
      sensor makes a new value. Then most samples repeat the one before.

    Channels of no known kind go to a series ``other`` (of the ECU) or
    ``other_multiplexed`` (sent in some packets only), with a warning.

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
        If the header has no ECU with analog channels, or the axes of a sensor are
        not sent in the same packets or not all in a file that has some of them.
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
    _add_multiplexed_series(nwbfile, rec_dci, rec_file_path)


def _add_multiplexed_series(
    nwbfile: NWBFile, rec_dci: RecFileDataChunkIterator, rec_file_path: list[str]
):
    """Adds the channels that are sent in some packets only, one series per sensor.

    Parameters
    ----------
    nwbfile : NWBFile
        NWB file being assembled.
    rec_dci : RecFileDataChunkIterator
        Any iterator over the session's .rec files.
    rec_file_path : list[str]
        The session's .rec files.
    """
    logger = logging.getLogger("convert")
    readers = rec_dci.neo_io
    # the file of each reader (a long file has several)
    reader_files = [str(reader.filename) for reader in readers]
    # the first packet of each reader among those of the session
    first_packets = np.cumsum([0, *rec_dci.n_time[:-1]])

    # Trodes versions name a headstage channel with or without the prefix
    def short(name: str) -> str:
        return name.removeprefix(HEADSTAGE_PREFIX)

    reader_names = [
        {short(name): name for name in reader.multiplexed_channel_xml}
        for reader in readers
    ]
    # the channels of all files, named as in the first file that has them
    session_names: dict[str, str] = {}
    for names in reader_names:
        for key, name in names.items():
            session_names.setdefault(key, name)

    def read(reader, names: dict[str, str], channel_names: list[str]):
        if not any(short(name) in names for name in channel_names):
            return np.empty(0, int), np.empty((0, len(channel_names)), np.int16)
        return reader.get_sent_multiplexed_values(
            [names.get(short(name), name) for name in channel_names]
        )

    models = {file: _headstage_model(file) for file in map(str, rec_file_path)}
    accelerometer_scales: dict[str, float | None] = {}
    channels = _categorize_sensor_channels(list(session_names.values()))
    if "other" in channels:
        channels["other_multiplexed"] = channels.pop("other")  # not that of the ECU
    # each reader goes through its packets once, for its first sensor
    with ThreadPoolExecutor(rec_dci.n_read_threads) as pool:
        for sensor_type, channel_names in channels.items():
            sent = list(
                pool.map(read, readers, reader_names, [channel_names] * len(readers))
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
            comments = []
            files_with_values = {
                file for file, (rows, _) in zip(reader_files, sent) if len(rows)
            }
            missing = ", ".join(
                Path(file).name for file in models if file not in files_with_values
            )
            if missing:
                logger.warning(f"The {sensor_type} has no values in {missing}.")
                comments.append(f"No values in {missing}.")
            values = [values for _, values in sent]
            config = None
            # the accelerometer comes first, as in SENSOR_TYPE_CONFIG
            if sensor_type == "accelerometer":
                sizes: dict[str, list[np.ndarray]] = {file: [] for file in models}
                for file, part in zip(reader_files, values):
                    sizes[file].append(np.linalg.norm(part.astype(np.float32), axis=1))
                accelerometer_scales = {
                    file: _accelerometer_scale(np.concatenate(parts), models[file])
                    for file, parts in sizes.items()
                    if sum(map(len, parts)) >= MIN_GRAVITY_SAMPLES
                }
                config, problem = _accelerometer_config(accelerometer_scales)
                if problem:
                    comments.append(problem)
            elif sensor_type == "gyroscope":
                config = _gyroscope_config(
                    set(models.values()), set(accelerometer_scales.values())
                )
            nwbfile.add_acquisition(
                _sensor_series(
                    sensor_type,
                    channel_names,
                    config,
                    data=np.concatenate(values),
                    timestamps=times,
                    comments=" ".join(comments) or "no comments",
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
