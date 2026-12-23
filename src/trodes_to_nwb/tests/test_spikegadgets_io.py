from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy.stats import linregress

from trodes_to_nwb import spike_gadgets_raw_io
from trodes_to_nwb.spike_gadgets_raw_io import (
    InsertedMemmap,
    SpikeGadgetsRawIO,
)
from trodes_to_nwb.tests.utils import data_path

# --- Fixture for SpikeGadgetsRawIO instance ---

# Define the expected path to the test file
# Adjust filename if necessary based on your test_data content
TEST_REC_FILE = data_path / "20230622_sample_01_a.rec"


@pytest.fixture(scope="module")
def raw_io():
    """Fixture to create and parse header for SpikeGadgetsRawIO instance."""
    if not TEST_REC_FILE.exists():
        pytest.skip(
            f"Test data file not found: {TEST_REC_FILE}"
        )  # Skip if file missing

    io = SpikeGadgetsRawIO(filename=str(TEST_REC_FILE))
    io._parse_header()  # Parse header once for the fixture
    # Add cleanup if necessary, e.g., io.close() if implemented
    return io


@pytest.fixture(scope="module")
def raw_io_interpolated():
    """Fixture for SpikeGadgetsRawIO instance with interpolation enabled."""
    if not TEST_REC_FILE.exists():
        pytest.skip(f"Test data file not found: {TEST_REC_FILE}")

    io = SpikeGadgetsRawIO(
        filename=str(TEST_REC_FILE), interpolate_dropped_packets=True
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
    expected_num_ephys_channels = 32  # Example from file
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

    # systemTimeAtCreation is the time at timestampAtCreation, not at the first packet
    first_timestamp = int(raw_io.get_analogsignal_timestamps(0, 1)[0])
    expected_start_s = (
        float(raw_io.system_time_at_creation) / 1000.0
        + (first_timestamp - int(raw_io.timestamp_at_creation)) / raw_io._sampling_rate
    )
    assert systime_s[0] == pytest.approx(expected_start_s, abs=1e-6)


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


def test_interpolation_signal_size(raw_io, raw_io_interpolated):
    """Test that signal size increases correctly with interpolation."""
    # Get original size
    original_size = raw_io._raw_memmap.shape[0]

    # Get interpolated size (interpolation already triggered in fixture)
    interpolated_io = raw_io_interpolated
    interpolated_size = interpolated_io._get_signal_size(
        0, 0, stream_index=0
    )  # Use correct indices

    # Check the number of insertions made
    num_insertions = len(interpolated_io._raw_memmap.inserted_locations)

    # The new size should be the original size plus the number of insertions
    assert interpolated_size == original_size + num_insertions
    # Ensure size increased if drops were actually found (depends on test file)
    if (
        interpolated_io.interpolate_index is not None
        and len(interpolated_io.interpolate_index) > 0
    ):
        assert num_insertions > 0
        assert interpolated_size > original_size
    else:
        # If no drops were found, size should be the same
        assert num_insertions == 0
        assert interpolated_size == original_size


def test_inserted_memmap_slices_match_the_inserted_rows():
    raw = np.arange(10, dtype=np.uint8).reshape(10, 1) * np.ones((1, 3), np.uint8)
    # one gap filled before raw row 5, two before raw row 8
    inserted = InsertedMemmap(raw, np.array([5, 8, 8]))
    rows = np.insert(raw, [5, 8, 8], raw[[5, 8, 8]], axis=0)
    assert inserted.shape == rows.shape == (13, 3)
    # every slice, including those that stop or start on an inserted row, empty
    # and open-ended ones
    bounds = [None, *range(rows.shape[0] + 1)]
    for start in bounds:
        for stop in bounds:
            np.testing.assert_array_equal(
                inserted[start:stop], rows[start:stop], err_msg=f"{start}:{stop}"
            )
            np.testing.assert_array_equal(
                inserted[start:stop, 1:], rows[start:stop, 1:]
            )
    for index in [0, -1, [9, 0, 12], np.array([-13, 5, 6]), slice(None, None, 3)]:
        np.testing.assert_array_equal(inserted[index], rows[index])
    with pytest.raises(IndexError):
        inserted[np.ones(13, dtype=bool)]


def test_interpolation_read_timestamps(raw_io_interpolated):
    """Test reading timestamps with interpolation enabled."""
    n_samples_to_read = 100
    interpolated_size = raw_io_interpolated._get_signal_size(0, 0, stream_index=0)
    n_samples_to_read = min(
        n_samples_to_read, interpolated_size
    )  # Adjust if file is too short

    timestamps = raw_io_interpolated.get_analogsignal_timestamps(0, n_samples_to_read)

    assert isinstance(timestamps, np.ndarray)
    assert timestamps.dtype == np.uint32
    # Shape should match the number of samples requested from the *interpolated* size
    assert timestamps.shape == (n_samples_to_read,)

    # Check if timestamps are now strictly increasing (assuming interpolation fixes single drops)
    # Note: This assumes the interpolation logic correctly handles the drops.
    # If the test file has no drops, diffs >= 0 is still expected.
    diffs = np.diff(timestamps)
    if len(raw_io_interpolated._raw_memmap.inserted_locations) > 0:
        # If drops were interpolated, expect strictly increasing or same timestamp
        # (depending on how interpolation is done - adding 1 makes it increase)
        assert np.all(diffs >= 0)
        # We might expect diffs == 1 mostly, but could be 0 if original had duplicates
    else:
        # If no drops, same check as non-interpolated
        assert np.all(diffs >= 0)


def test_interpolation_read_data_chunk(raw_io_interpolated):
    """Test reading a data chunk with interpolation enabled."""
    n_samples_to_read = 100
    stream_id = "trodes"
    stream_index = raw_io_interpolated.get_stream_index_from_id(stream_id)
    num_channels = raw_io_interpolated.header["signal_channels"][
        raw_io_interpolated.header["signal_channels"]["stream_id"] == stream_id
    ].shape[0]

    interpolated_size = raw_io_interpolated._get_signal_size(
        0, 0, stream_index=stream_index
    )
    n_samples_to_read = min(
        n_samples_to_read, interpolated_size
    )  # Adjust if file is too short

    # Read data chunk
    data_chunk = raw_io_interpolated._get_analogsignal_chunk(
        0, 0, 0, n_samples_to_read, stream_index, channel_indexes=None
    )

    assert isinstance(data_chunk, np.ndarray)
    assert data_chunk.dtype == np.int16
    # Shape should match the number of samples requested from the *interpolated* size
    assert data_chunk.shape == (n_samples_to_read, num_channels)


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


# --- Reading the clock columns with several threads ---

N_PACKETS = 1003
BLOCK_PACKETS = 100
TIMESTAMP_BYTE = 13  # not a multiple of 4, as in lab files with an odd header
SYSCLOCK_BYTE = 5
DROPPED_AFTER = [99, 100, 640]  # the counter skips one value after these packets


@pytest.fixture
def clock_columns(tmp_path, monkeypatch):
    """A reader of packets on disk, with their counter and system clock values.

    The file is ten blocks and three packets long.
    """
    monkeypatch.setattr(spike_gadgets_raw_io, "COLUMN_BLOCK_PACKETS", BLOCK_PACKETS)
    rng = np.random.default_rng(0)
    steps = np.ones(N_PACKETS, dtype=np.int64)
    steps[np.array(DROPPED_AFTER) + 1] = 2
    counter = (5000 + np.cumsum(steps)).astype(np.uint32)
    sys_clock = 1_700_000_000_000_000_000 + counter.astype(np.int64) * 33_333
    sys_clock += rng.integers(0, 5000, N_PACKETS)
    packets = rng.integers(0, 256, (N_PACKETS, 31), dtype=np.uint8)
    packets[:, TIMESTAMP_BYTE : TIMESTAMP_BYTE + 4] = counter.view(np.uint8).reshape(
        -1, 4
    )
    packets[:, SYSCLOCK_BYTE : SYSCLOCK_BYTE + 8] = sys_clock.view(np.uint8).reshape(
        -1, 8
    )
    path = tmp_path / "packets.rec"
    packets.tofile(path)

    def make_reader(interpolate_dropped_packets=False, n_read_threads=4):
        io = SpikeGadgetsRawIO(
            filename=str(path),
            interpolate_dropped_packets=interpolate_dropped_packets,
            n_read_threads=n_read_threads,
        )
        io._raw_memmap = np.memmap(path, mode="r", dtype="<u1").reshape(N_PACKETS, 31)
        io._timestamp_byte = TIMESTAMP_BYTE
        io.sysClock_byte = SYSCLOCK_BYTE
        io._sampling_rate = 30_000.0
        io.interpolate_index = None
        io.regressed_systime_parameters = {}
        return io

    return make_reader, counter, sys_clock


@pytest.mark.parametrize("method", ["get_analogsignal_timestamps", "get_sys_clock"])
@pytest.mark.parametrize(
    "start, stop", [(0, None), (0, 1), (250, 251), (37, 899), (100, 300), (950, 1003)]
)
def test_clock_columns_match_packet_bytes(clock_columns, method, start, stop):
    make_reader, counter, sys_clock = clock_columns
    expected = counter if method == "get_analogsignal_timestamps" else sys_clock

    values = getattr(make_reader(), method)(start, stop)

    assert values.dtype == expected.dtype
    np.testing.assert_array_equal(values, expected[start:stop])


@pytest.mark.parametrize("method", ["get_analogsignal_timestamps", "get_sys_clock"])
def test_clock_columns_are_read_once(clock_columns, method):
    """A view of the file would read it again each time the values are used."""
    make_reader, _, _ = clock_columns
    io = make_reader()

    assert not np.shares_memory(getattr(io, method)(0, None), io._raw_memmap)


def test_interpolated_timestamps_are_read_once(clock_columns):
    """The same for a reader that fills drops, in a range without any."""
    make_reader, counter, _ = clock_columns
    io = make_reader(interpolate_dropped_packets=True)
    packets = io._raw_memmap
    io.get_analogsignal_timestamps(0, 1)  # finds the drops

    timestamps = io.get_analogsignal_timestamps(200, 600)

    np.testing.assert_array_equal(timestamps, counter[0] + np.arange(200, 600))
    assert not np.shares_memory(timestamps, packets)


@pytest.mark.parametrize(
    "n_packets, n_read_threads, n_started",
    [(100, 8, None), (250, 8, 3), (1003, 8, 8), (1003, 2, 2), (1003, 1, None)],
)
def test_clock_columns_threads(
    clock_columns, monkeypatch, n_packets, n_read_threads, n_started
):
    """One thread per block up to the number asked for, and no pool for one."""
    pool_sizes = []

    class RecordingPool(ThreadPoolExecutor):
        def __init__(self, max_workers):
            pool_sizes.append(max_workers)
            super().__init__(max_workers)

    monkeypatch.setattr(spike_gadgets_raw_io, "ThreadPoolExecutor", RecordingPool)
    make_reader, _, _ = clock_columns

    make_reader(n_read_threads=n_read_threads).get_sys_clock(0, n_packets)

    assert pool_sizes == ([] if n_started is None else [n_started])


def test_dropped_packets_found_across_blocks(clock_columns):
    """Drops at the edge of a block and inside one are found and filled."""
    make_reader, counter, _ = clock_columns
    io = make_reader(interpolate_dropped_packets=True)

    timestamps = io.get_analogsignal_timestamps(0, None)

    np.testing.assert_array_equal(io.interpolate_index, DROPPED_AFTER)
    np.testing.assert_array_equal(
        timestamps, np.arange(counter[0], counter[-1] + 1, dtype=np.uint32)
    )


# --- Keeping the clock columns in memory ---


def forbid_file_reads(monkeypatch):
    """Make any further read of the clock from a file fail."""

    def fail(*args, **kwargs):
        raise AssertionError("read the clock from the file again")

    monkeypatch.setattr(spike_gadgets_raw_io, "_for_each_block", fail)


@pytest.mark.parametrize("n_read_threads", [1, 4])
def test_packet_clock_matches_the_packets(clock_columns, n_read_threads):
    make_reader, counter, sys_clock = clock_columns

    clock = make_reader(n_read_threads=n_read_threads).load_packet_clock()

    np.testing.assert_array_equal(clock.counter[:], counter)
    np.testing.assert_array_equal(clock.counter.dropped_after, DROPPED_AFTER)
    after = np.array(DROPPED_AFTER)
    filled = (
        np.insert(counter, after + 1, counter[after] + 1),
        np.insert(sys_clock, after + 1, sys_clock[after]),
    )
    for fill_dropped, columns in [(False, (counter, sys_clock)), (True, filled)]:
        x, y = columns[0].astype(np.int64), columns[1]
        reference = linregress(x - x[0], y - y[0])
        fit = clock.fit(fill_dropped)
        assert fit["slope"] == pytest.approx(reference.slope, rel=1e-12)
        np.testing.assert_allclose(
            fit["slope"] * x + fit["intercept"],
            reference.slope * (x - x[0]) + reference.intercept + y[0],
            rtol=0,
            atol=600,  # ns: float64 holds these times to 256 ns
        )


def test_packet_clock_without_system_clock(clock_columns):
    make_reader, counter, _ = clock_columns
    io = make_reader()
    io.sysClock_byte = False

    clock = io.load_packet_clock()

    np.testing.assert_array_equal(clock.counter[:], counter)
    with pytest.raises(ValueError, match="sysClock not available"):
        clock.fit(fill_dropped=False)


@pytest.mark.parametrize("fill_dropped", [False, True])
def test_reader_with_packet_clock_gives_the_same_times(
    clock_columns, monkeypatch, fill_dropped
):
    """Times taken from the columns in memory equal the ones read from the file."""
    make_reader, counter, _ = clock_columns
    ranges = [(0, None), (0, 1), (37, 899), (99, 103), (101, 102), (642, 700)]
    from_file = make_reader(fill_dropped)
    expected_times = from_file.get_regressed_systime(0, None)
    expected = [from_file.get_analogsignal_timestamps(*r) for r in ranges]
    clock = make_reader().load_packet_clock()
    io = make_reader(fill_dropped)
    forbid_file_reads(monkeypatch)

    io.load_packet_clock(clock)
    times = io.get_regressed_systime(0, None)

    assert io.regressed_systime_parameters == from_file.regressed_systime_parameters
    np.testing.assert_array_equal(times, expected_times)
    for (start, stop), values in zip(ranges, expected, strict=True):
        np.testing.assert_array_equal(
            io.get_analogsignal_timestamps(start, stop), values
        )
    # filling the drops did not change the clock that other readers share
    np.testing.assert_array_equal(clock.counter[:], counter)


@pytest.mark.parametrize("fill_dropped", [False, True])
def test_reader_uses_the_fit_of_the_packets_it_has(clock_columns, fill_dropped):
    """The fit with the dropped packets filled in is another one than without."""
    make_reader, _, _ = clock_columns
    clock = make_reader().load_packet_clock()
    io = make_reader(fill_dropped)

    io.fit_regressed_systime()

    assert io.regressed_systime_parameters == clock.fit(fill_dropped)
    assert clock.fit(True) != clock.fit(False)


@pytest.mark.parametrize(
    "n_packets, message", [(0, "has no packets"), (1, "two different timestamps")]
)
def test_fit_that_is_not_possible_names_the_file(clock_columns, n_packets, message):
    make_reader, _, _ = clock_columns
    io = make_reader()
    io._raw_memmap = io._raw_memmap[:n_packets]
    with pytest.raises(ValueError, match=rf"packets\.rec: .*{message}"):
        io.fit_regressed_systime()


def test_packet_clock_of_another_file_raises(clock_columns):
    make_reader, _, _ = clock_columns
    clock = make_reader().load_packet_clock()

    with pytest.raises(ValueError, match="1003 packets.*1002"):
        make_reader().load_packet_clock(clock.part(1, 1003))


@pytest.mark.parametrize("n_read_threads", [1, 4])
def test_packet_headers_match_packet_bytes(clock_columns, n_read_threads):
    """The headers and clock read in one pass are the bytes in the file."""
    make_reader, counter, _ = clock_columns
    io = make_reader(n_read_threads=n_read_threads)
    expected = np.array(io._raw_memmap[:, : TIMESTAMP_BYTE + 4])

    clock = io.load_packet_clock(keep_headers=True)

    np.testing.assert_array_equal(clock.counter[:], counter)
    headers = clock.headers
    assert headers.shape == expected.shape
    for rows in [
        slice(None),
        slice(0, 1),
        slice(24, 26),
        slice(37, 899),
        slice(1000, 5000),
        slice(50, 50),
        0,
        -1,
        500,
    ]:
        np.testing.assert_array_equal(headers[rows], expected[rows])
        np.testing.assert_array_equal(headers[rows, 3:9], expected[rows, 3:9])
    part = headers.part(110, 777).part(13, 5000)
    assert part.shape == (654, expected.shape[1])
    np.testing.assert_array_equal(part[:], expected[123:777])
    np.testing.assert_array_equal(part[60:81, 2:], expected[183:204, 2:])
    with pytest.raises(IndexError):
        headers[len(expected)]


def test_packet_headers_of_another_file_raise(clock_columns):
    make_reader, _, _ = clock_columns
    headers = make_reader().load_packet_clock(keep_headers=True).headers

    with pytest.raises(ValueError, match="1003 packets.*1002"):
        make_reader().read_from_headers(headers.part(1, 1003))
