from xml.etree import ElementTree

import numpy as np
import pytest

from trodes_to_nwb.spike_gadgets_raw_io import InsertedMemmap, SpikeGadgetsRawIO
from trodes_to_nwb.tests.utils import data_path

# --- Fixture for SpikeGadgetsRawIO instance ---

# Define the expected path to the test file
# Adjust filename if necessary based on your test_data content
TEST_REC_FILE = data_path / "20230622_sample_01_a1.rec"


# The sample recording's headstage has 32-channel amplifier chips.
CHANNELS_PER_CHIP = 32
# Packets kept, and the packet removed, for the dropped-packet recording.
N_PACKETS_DROP_TEST = 2000
DROPPED_PACKET = 1000


def _read_rec_packets(path):
    """Split a .rec file into its header bytes and packets from the file format.

    Deliberately independent of ``SpikeGadgetsRawIO``, to check it: the header
    ends with the line holding ``</Configuration>``; each packet is a 0x55
    sync byte, the bytes of every available device, a uint32 timestamp, then
    an int16 sample for each ephys channel.

    Returns
    -------
    header : bytes
    packets : np.ndarray, shape (n_packets, packet_size), uint8
    timestamp_byte : int
    n_ephys_channels : int
    """
    with open(path, "rb") as f:
        head = f.read(1_000_000)
    end = head.index(b"</Configuration>")
    header_size = head.index(b"\n", end) + 1
    header = head[:header_size]
    hardware = ElementTree.fromstring(header).find("HardwareConfiguration")
    n_ephys_channels = int(hardware.attrib["numChannels"])
    device_bytes = sum(
        int(device.attrib["numBytes"])
        for device in hardware.iter("Device")
        if device.attrib.get("available", "1") == "1"
    )
    timestamp_byte = 1 + device_bytes
    packet_size = timestamp_byte + 4 + 2 * n_ephys_channels
    packets = np.memmap(path, dtype=np.uint8, mode="r", offset=header_size)
    packets = packets.reshape(-1, packet_size)
    return header, packets, timestamp_byte, n_ephys_channels


@pytest.fixture(scope="module")
def rec_packets():
    """Header and packets of TEST_REC_FILE, decoded without the code under test."""
    return _read_rec_packets(TEST_REC_FILE)


@pytest.fixture(scope="module")
def dropped_packet_rec(tmp_path_factory, rec_packets):
    """The first packets of TEST_REC_FILE with one packet removed (a single drop)."""
    header, packets, _, _ = rec_packets
    kept = np.delete(np.arange(N_PACKETS_DROP_TEST), DROPPED_PACKET)
    path = tmp_path_factory.mktemp("dropped") / TEST_REC_FILE.name
    with open(path, "wb") as f:
        f.write(header)
        f.write(np.ascontiguousarray(packets[kept]).tobytes())
    return path


@pytest.fixture(scope="module")
def raw_io():
    """Fixture to create and parse header for SpikeGadgetsRawIO instance."""
    io = SpikeGadgetsRawIO(filename=str(TEST_REC_FILE))
    io._parse_header()  # Parse header once for the fixture
    # Add cleanup if necessary, e.g., io.close() if implemented
    return io


@pytest.fixture(scope="module")
def raw_io_interpolated(dropped_packet_rec):
    """Interpolating reader of a recording with one dropped packet.

    TEST_REC_FILE itself has no dropped packets, so interpolation would be a
    no-op on it.
    """
    io = SpikeGadgetsRawIO(
        filename=str(dropped_packet_rec), interpolate_dropped_packets=True
    )
    io._parse_header()
    # Trigger interpolation index calculation and memmap wrapping
    # This is needed before tests that rely on the interpolated state
    _ = io.get_analogsignal_timestamps(0, 10)  # Read a small chunk to trigger it
    return io


# --- Test Functions ---


def test_io_initialization(raw_io):
    """Test if SpikeGadgetsRawIO initializes correctly."""
    assert raw_io is not None
    assert raw_io.filename == str(TEST_REC_FILE)


def test_parse_header_properties(raw_io):
    """Test properties derived from the header parsing."""
    # These expected values depend on the specific TEST_REC_FILE header
    # You may need to adjust them after inspecting your test file's header
    expected_sampling_rate = 30000.0
    expected_num_ephys_channels = 128  # 32 tetrodes x 4 channels (header numChannels)
    expected_stream_ids = [
        "ECU_digital",
        "ECU_analog",
        "Controller_DIO_digital",
        "trodes",
    ]  # Example from file

    assert raw_io._sampling_rate == expected_sampling_rate
    assert raw_io.header is not None
    assert "signal_streams" in raw_io.header
    assert "signal_channels" in raw_io.header

    # Check stream IDs
    actual_stream_ids = raw_io.header["signal_streams"]["id"].tolist()
    # Use set comparison to ignore order if necessary
    assert set(actual_stream_ids) == set(expected_stream_ids)

    # Check total ephys channels ('trodes' stream)
    trodes_channels = raw_io.header["signal_channels"][
        raw_io.header["signal_channels"]["stream_id"] == "trodes"
    ]
    assert len(trodes_channels) == expected_num_ephys_channels

    # Check if sysClock is present (depends on test file)
    # This test assumes the sample file *does* have SysClock based on other code parts
    assert raw_io.sysClock_byte is not False
    assert isinstance(raw_io.sysClock_byte, int)


def test_get_signal_size(raw_io):
    """Test retrieving the signal size for non-interpolated data."""
    # Assuming block 0, segment 0
    signal_size = raw_io._get_signal_size(
        0, 0, stream_index=0
    )  # Check size for first stream
    assert isinstance(signal_size, int)
    assert signal_size > 0  # Should have some data
    # Store original size for comparison with interpolated size later if needed
    # Note: This requires raw_io fixture to have higher scope or be session-scoped if used across tests
    # For simplicity, we'll recalculate in the interpolation test


def test_get_segment_times(raw_io):
    """Test segment start and stop times."""
    # Assuming block 0, segment 0
    t_start = raw_io._segment_t_start(0, 0)
    t_stop = raw_io._segment_t_stop(0, 0)
    # Get size directly from underlying memmap for comparison
    # Accessing internal _raw_memmap is okay in tests for verification
    original_signal_size = raw_io._raw_memmap.shape[0]

    assert t_start == 0.0
    assert t_stop == pytest.approx(original_signal_size / raw_io._sampling_rate)
    assert t_stop > t_start


# --- Timestamp Tests ---


def test_get_analogsignal_timestamps(raw_io):
    """Test reading a slice of Trodes timestamps without interpolation."""
    n_samples_to_read = 100
    timestamps = raw_io.get_analogsignal_timestamps(0, n_samples_to_read)

    assert isinstance(timestamps, np.ndarray)
    assert timestamps.dtype == np.uint32
    assert timestamps.shape == (n_samples_to_read,)
    # Check if timestamps are generally increasing (might have drops if not interpolated)
    # Allow for single drops (diff == 2) or stays same (diff == 0) or increases (diff == 1)
    diffs = np.diff(timestamps)
    assert np.all(diffs >= 0)  # Should not decrease


def test_get_sys_clock(raw_io):
    """Test reading a slice of SysClock timestamps (if available)."""
    if not raw_io.sysClock_byte:
        pytest.skip("SysClock not available in this test file.")

    n_samples_to_read = 100
    sys_clock = raw_io.get_sys_clock(0, n_samples_to_read)

    assert isinstance(sys_clock, np.ndarray)
    assert sys_clock.dtype == np.int64
    assert sys_clock.shape == (n_samples_to_read,)
    # Check if timestamps are generally increasing
    assert np.all(np.diff(sys_clock) >= 0)


def test_get_regressed_systime(raw_io):
    """Test calculating system time via regression (if sysClock available)."""

    n_samples_to_read = 100
    # Ensure calculation runs without error
    regressed_time_s = raw_io.get_regressed_systime(0, n_samples_to_read)

    assert isinstance(regressed_time_s, np.ndarray)
    assert regressed_time_s.dtype == np.float64
    assert regressed_time_s.shape == (n_samples_to_read,)
    # Check if times are plausible (e.g., positive and increasing)
    assert np.all(regressed_time_s >= 0)
    assert np.all(
        np.diff(regressed_time_s) >= -1e-9
    )  # Allow for small float inaccuracies


def test_get_systime_from_trodes_timestamps(raw_io):
    """Test calculating system time via sampling rate."""
    n_samples_to_read = 100
    systime_s = raw_io.get_systime_from_trodes_timestamps(0, n_samples_to_read)

    assert isinstance(systime_s, np.ndarray)
    assert systime_s.dtype == np.float64
    assert systime_s.shape == (n_samples_to_read,)
    # Check if times are plausible (e.g., positive and increasing)
    assert np.all(systime_s >= 0)
    assert np.all(np.diff(systime_s) >= -1e-9)  # Allow for small float inaccuracies

    # Check if start time roughly matches systemTimeAtCreation from header
    expected_start_s = float(raw_io.system_time_at_creation) / 1000.0
    assert systime_s[0] == pytest.approx(
        expected_start_s, abs=1.0
    )  # Allow some tolerance


# --- Data Chunk Tests ---


def test_get_ephys_chunk(raw_io):
    """Test reading a chunk of ephys ('trodes') data."""
    n_samples_to_read = 100
    stream_id = "trodes"
    stream_index = raw_io.get_stream_index_from_id(stream_id)
    num_channels = raw_io.header["signal_channels"][
        raw_io.header["signal_channels"]["stream_id"] == stream_id
    ].shape[0]

    # Read all channels for the stream
    data_chunk = raw_io._get_analogsignal_chunk(
        0, 0, 0, n_samples_to_read, stream_index, channel_indexes=None
    )

    assert isinstance(data_chunk, np.ndarray)
    assert data_chunk.dtype == np.int16
    assert data_chunk.shape == (n_samples_to_read, num_channels)

    # Read a subset of channels
    channel_subset = [0, 5, 10]  # Example subset
    data_chunk_subset = raw_io._get_analogsignal_chunk(
        0, 0, 0, n_samples_to_read, stream_index, channel_indexes=channel_subset
    )
    assert data_chunk_subset.shape == (n_samples_to_read, len(channel_subset))


def _expected_ephys(rec_packets, channel_ids, i_start, i_stop):
    """Ephys samples for the given hwChan ids, decoded from the raw packets.

    The ephys block interleaves the amplifier chips: channel 0 of each chip,
    then channel 1 of each chip, and so on, so hwChan ``h`` sits at position
    ``(h % CHANNELS_PER_CHIP) * n_chips + h // CHANNELS_PER_CHIP``.
    """
    _, packets, _, n_ephys = rec_packets
    n_chips = n_ephys // CHANNELS_PER_CHIP
    block = np.ascontiguousarray(packets[i_start:i_stop, -2 * n_ephys :])
    samples = block.view("<i2")
    positions = [
        (h % CHANNELS_PER_CHIP) * n_chips + h // CHANNELS_PER_CHIP for h in channel_ids
    ]
    return samples[:, positions]


def test_ephys_chunk_matches_raw_packets(raw_io, rec_packets):
    """Each ephys column holds its hwChan's samples, as decoded from the bytes."""
    stream_index = raw_io.get_stream_index_from_id("trodes")
    channels = raw_io.header["signal_channels"]
    channel_ids = [int(c) for c in channels[channels["stream_id"] == "trodes"]["id"]]
    i_start, i_stop = 1000, 1100

    data = raw_io._get_analogsignal_chunk(
        0, 0, i_start, i_stop, stream_index, channel_indexes=None
    )
    np.testing.assert_array_equal(
        data, _expected_ephys(rec_packets, channel_ids, i_start, i_stop)
    )

    subset = [0, 5, 127]
    data_subset = raw_io._get_analogsignal_chunk(
        0, 0, i_start, i_stop, stream_index, channel_indexes=subset
    )
    np.testing.assert_array_equal(
        data_subset,
        _expected_ephys(rec_packets, [channel_ids[i] for i in subset], i_start, i_stop),
    )


def test_timestamps_match_raw_packets(raw_io, rec_packets):
    """Trodes timestamps equal the uint32 decoded from each packet."""
    _, packets, timestamp_byte, _ = rec_packets
    expected = (
        np.ascontiguousarray(packets[:1000, timestamp_byte : timestamp_byte + 4])
        .view("<u4")
        .ravel()
    )
    np.testing.assert_array_equal(raw_io.get_analogsignal_timestamps(0, 1000), expected)


def test_get_analog_chunk(raw_io):
    """Test reading a chunk of 'ECU_analog' data (includes multiplexed)."""
    n_samples_to_read = 100
    stream_id = "ECU_analog"
    stream_index = raw_io.get_stream_index_from_id(stream_id)
    # Calculate expected number of channels (analog + multiplexed)
    analog_channels = raw_io.header["signal_channels"][
        raw_io.header["signal_channels"]["stream_id"] == stream_id
    ]
    num_analog = len(analog_channels)
    num_multiplexed = len(raw_io.multiplexed_channel_xml)
    expected_num_channels = num_analog + num_multiplexed

    # Read all channels for the stream
    data_chunk = raw_io._get_analogsignal_chunk(
        0, 0, 0, n_samples_to_read, stream_index, channel_indexes=None
    )

    assert isinstance(data_chunk, np.ndarray)
    assert data_chunk.dtype == np.int16
    assert data_chunk.shape == (n_samples_to_read, expected_num_channels)


# --- DIO Test ---


def test_get_digitalsignal(raw_io):
    """Test reading a digital IO channel."""
    # Find a digital stream and channel ID from the header
    digital_streams = raw_io.header["signal_streams"][
        np.char.endswith(raw_io.header["signal_streams"]["id"], "_digital")
    ]
    if len(digital_streams) == 0:
        pytest.skip("No digital streams found in test file header.")

    stream_id = digital_streams[0]["id"]  # Use the first digital stream found
    digital_channels = raw_io.header["signal_channels"][
        raw_io.header["signal_channels"]["stream_id"] == stream_id
    ]
    if len(digital_channels) == 0:
        pytest.skip(f"No channels found in digital stream '{stream_id}'.")

    channel_id = digital_channels[0]["id"]  # Use the first channel found

    timestamps, states = raw_io.get_digitalsignal(stream_id, channel_id)

    assert isinstance(timestamps, np.ndarray)
    assert isinstance(states, np.ndarray)
    assert timestamps.dtype == np.float64  # Should be seconds
    assert states.dtype == np.uint8
    assert timestamps.shape == states.shape  # One state per timestamp event
    assert len(timestamps) > 0  # Expect some events
    assert np.all(np.isin(states, [0, 1]))  # States should only be 0 or 1


# --- Interpolation Tests ---


def test_interpolation_init(raw_io_interpolated):
    """Test initialization with interpolation enabled."""
    assert raw_io_interpolated.interpolate_dropped_packets is True


def test_interpolation_memmap_wrapper(raw_io_interpolated):
    """Test if interpolation wraps the memmap after timestamp access."""
    # Fixture already triggered timestamp access
    assert isinstance(raw_io_interpolated._raw_memmap, InsertedMemmap)


def test_interpolation_restores_dropped_packet_count(
    raw_io_interpolated, dropped_packet_rec
):
    """One row is inserted at the dropped packet, restoring the original count."""
    uninterpolated = SpikeGadgetsRawIO(filename=str(dropped_packet_rec))
    uninterpolated._parse_header()
    assert uninterpolated._raw_memmap.shape[0] == N_PACKETS_DROP_TEST - 1

    assert list(raw_io_interpolated.interpolate_index) == [DROPPED_PACKET - 1]
    assert list(raw_io_interpolated._raw_memmap.inserted_locations) == [
        DROPPED_PACKET - 1
    ]
    assert (
        raw_io_interpolated._get_signal_size(0, 0, stream_index=0)
        == N_PACKETS_DROP_TEST
    )


def test_interpolation_read_timestamps(raw_io_interpolated, rec_packets):
    """The inserted row gets the dropped packet's timestamp (previous + 1), so
    the timestamps equal the original recording's."""
    _, packets, timestamp_byte, _ = rec_packets
    expected = (
        np.ascontiguousarray(
            packets[:N_PACKETS_DROP_TEST, timestamp_byte : timestamp_byte + 4]
        )
        .view("<u4")
        .ravel()
    )
    timestamps = raw_io_interpolated.get_analogsignal_timestamps(0, N_PACKETS_DROP_TEST)
    assert timestamps.dtype == np.uint32
    np.testing.assert_array_equal(timestamps, expected)


@pytest.mark.parametrize(
    "i_start, i_stop",
    [
        (DROPPED_PACKET - 5, DROPPED_PACKET + 5),
        (DROPPED_PACKET - 10, DROPPED_PACKET),
        (DROPPED_PACKET + 1, DROPPED_PACKET + 10),
    ],
    ids=["across", "before", "after"],
)
def test_interpolation_read_data_chunk(
    raw_io_interpolated, rec_packets, i_start, i_stop
):
    """The inserted row repeats the previous packet's samples; every other row
    equals the original recording's."""
    stream_index = raw_io_interpolated.get_stream_index_from_id("trodes")
    channels = raw_io_interpolated.header["signal_channels"]
    channel_ids = [int(c) for c in channels[channels["stream_id"] == "trodes"]["id"]]

    data = raw_io_interpolated._get_analogsignal_chunk(
        0, 0, i_start, i_stop, stream_index, channel_indexes=None
    )

    expected = _expected_ephys(rec_packets, channel_ids, i_start, i_stop)
    if i_start <= DROPPED_PACKET < i_stop:
        inserted = DROPPED_PACKET - i_start
        expected[inserted] = expected[inserted - 1]
    assert data.dtype == np.int16
    np.testing.assert_array_equal(data, expected)


def test_produce_ephys_channel_ids():
    """
    Test the static method _produce_ephys_channel_ids for various configurations.

    Verifies the correct interleaved channel ID order is generated for different
    total channel counts and channels per chip, including edge cases and
    error handling.
    """
    # Case 1: Standard 128 channels, 32 per chip (4 chips)
    n_total_1 = 128
    n_per_chip_1 = 32
    full_expected_1 = []
    for k in range(n_per_chip_1):
        full_expected_1.extend(
            [k + i * n_per_chip_1 for i in range(n_total_1 // n_per_chip_1)]
        )
    result_1 = SpikeGadgetsRawIO._produce_ephys_channel_ids(
        n_total_1, n_total_1, n_per_chip_1
    )
    assert result_1 == full_expected_1
    assert len(result_1) == n_total_1

    # Case 2: Smaller case - 64 channels, 32 per chip (2 chips)
    n_total_2 = 64
    n_per_chip_2 = 32
    full_expected_2 = []
    for k in range(n_per_chip_2):
        full_expected_2.extend(
            [k + i * n_per_chip_2 for i in range(n_total_2 // n_per_chip_2)]
        )
    result_2 = SpikeGadgetsRawIO._produce_ephys_channel_ids(
        n_total_2, n_total_2, n_per_chip_2
    )
    assert result_2 == full_expected_2
    assert len(result_2) == n_total_2

    # Case 3: Different chip size - 64 channels, 16 per chip (4 chips)
    n_total_3 = 64
    n_per_chip_3 = 16
    full_expected_3 = []
    for k in range(n_per_chip_3):
        full_expected_3.extend(
            [k + i * n_per_chip_3 for i in range(n_total_3 // n_per_chip_3)]
        )

    result_3 = SpikeGadgetsRawIO._produce_ephys_channel_ids(
        n_total_3, n_total_3, n_per_chip_3
    )
    assert result_3 == full_expected_3
    assert len(result_3) == n_total_3

    # Case 4: Single chip - 32 channels, 32 per chip (1 chip)
    n_total_4 = 32
    n_per_chip_4 = 32
    expected_4 = list(range(32))  # Should just be 0, 1, 2, ..., 31
    result_4 = SpikeGadgetsRawIO._produce_ephys_channel_ids(
        n_total_4, n_total_4, n_per_chip_4
    )
    assert result_4 == expected_4
    assert len(result_4) == n_total_4

    # case 5: Not all channels recorded
    n_total_5 = 128
    n_recorded_5 = 127
    n_per_chip_5 = 32
    missing_hw_channel = 2

    full_expected_5 = []
    for k in range(n_per_chip_5):
        full_expected_5.extend(
            [k + i * n_per_chip_5 for i in range(n_total_5 // n_per_chip_5)]
        )
    full_expected_5 = [x for x in full_expected_5 if x != missing_hw_channel]
    hw_channels_recorded_5 = [
        str(x) for x in np.arange(n_total_5) if x != missing_hw_channel
    ]
    result_5 = SpikeGadgetsRawIO._produce_ephys_channel_ids(
        n_total_5,
        n_recorded_5,
        n_per_chip_5,
        hw_channels_recorded=hw_channels_recorded_5,
    )
    assert result_5 == full_expected_5
    assert len(result_5) == n_recorded_5

    # --- Edge Cases ---
    result_6 = SpikeGadgetsRawIO._produce_ephys_channel_ids(0, 0, 32)
    assert result_6 == []
    result_7 = SpikeGadgetsRawIO._produce_ephys_channel_ids(128, 128, 0)
    assert result_7 == []
    result_8 = SpikeGadgetsRawIO._produce_ephys_channel_ids(0, 0, 0)
    assert result_8 == []

    # --- Error Cases ---
    with pytest.raises(ValueError) as excinfo:
        SpikeGadgetsRawIO._produce_ephys_channel_ids(127, 127, 32)
    assert "multiple of channels per chip" in str(excinfo.value)
    with pytest.raises(ValueError) as excinfo:
        SpikeGadgetsRawIO._produce_ephys_channel_ids(65, 65, 16)
    assert "multiple of channels per chip" in str(excinfo.value)
    with pytest.raises(ValueError) as excinfo:
        SpikeGadgetsRawIO._produce_ephys_channel_ids(
            64,
            63,
            16,
        )
    assert "hw_channels_recorded must be provided" in str(excinfo.value)
    with pytest.raises(ValueError) as excinfo:
        SpikeGadgetsRawIO._produce_ephys_channel_ids(64, 63, 16, ["1", "2", "3"])
    assert "hw_channels_recorded must be provided" in str(excinfo.value)
