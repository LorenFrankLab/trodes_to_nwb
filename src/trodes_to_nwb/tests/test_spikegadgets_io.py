from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import linregress

from trodes_to_nwb.spike_gadgets_raw_io import (
    UINT32_WRAP,
    InsertedMemmap,
    SpikeGadgetsRawIO,
    _find_single_dropped_packet_indices,
    _fit_systime_regression_streaming,
    _unwrap_uint32,
)
from trodes_to_nwb.tests.utils import data_path


def _exact_ols(x, y):
    """Exact OLS in Python integers, then rounded once (the fit's contract).

    Independent of the streaming implementation: no shift, no limbs, no
    chunking. Returns the exact slope rounded to float64 and the exact
    ``mean(y) - slope * mean(x)`` for that rounded slope, rounded to float64.
    """
    x = np.asarray(x, dtype=np.int64).astype(object)
    y = np.asarray(y, dtype=np.int64).astype(object)
    n = len(x)
    sx, sy = int(x.sum()), int(y.sum())
    sxx, sxy = int((x * x).sum()), int((x * y).sum())
    slope = float(Fraction(n * sxy - sx * sy, n * sxx - sx * sx))
    intercept = float(Fraction(sy, n) - Fraction(slope) * Fraction(sx, n))
    return slope, intercept


def _linregress_timestamp_tolerance(n, sysclock):
    """Bound (s) on how far timestamps from ``linregress`` can sit from the exact fit.

    ``linregress`` computes ``mean(sysclock)`` by summing float64 casts of the
    ~1.7e18 ns values in 8192-element buffers whose partial sums are added
    sequentially, and its co-moments through BLAS ``np.dot``; the rounding error
    of that mean grows with ``n / 8192`` and shifts the intercept by the same
    amount. A few float64 ulps cover evaluating ``intercept + slope * x``.
    """
    eps = np.finfo(np.float64).eps
    scale_ns = float(np.max(np.abs(sysclock)))
    mean_error_ns = eps * scale_ns * (n / 8192 + np.log2(8192) + 2)
    return mean_error_ns / 1e9 + 4 * np.spacing(scale_ns / 1e9)


def _timestamps(slope, intercept, unwrapped):
    return (intercept + slope * unwrapped.astype(np.float64)) / 1e9


@pytest.mark.parametrize("chunk_size", [7919, 50_000, 2**20])
def test_streaming_fit_is_exact_on_real_data(chunk_size):
    # On a real recording, the streaming fit equals the exact OLS fit bit for
    # bit, for any chunking (#47) -- including chunk sizes that split the file
    # into many pieces.
    io = SpikeGadgetsRawIO(filename=str(data_path / "20230622_sample_01_a1.rec"))
    io.parse_header()
    n = io._raw_memmap.shape[0]
    counter = _unwrap_uint32(np.asarray(io.get_analogsignal_timestamps(0, None)))
    sysclock = io.get_sys_clock(0, None)

    fit = _fit_systime_regression_streaming(
        io.get_analogsignal_timestamps, io.get_sys_clock, n, chunk_size
    )

    assert fit == _exact_ols(counter, sysclock)


@pytest.mark.parametrize("offset_from_wrap", [-1, 0, 1, 1000])
def test_streaming_fit_handles_uint32_wrap_across_chunks(offset_from_wrap):
    # Build a counter that wraps partway through; the chunk boundary is placed at
    # / around the wrap to exercise the cross-chunk unwrap state. The fit must be
    # exact regardless of where chunks fall (a missed wrap would be 2**32 off).
    n = 30_000
    raw = np.arange(n, dtype=np.int64) * 4 + 2**32 - 60_000
    counter = (raw % UINT32_WRAP).astype(np.uint32)
    unwrapped = _unwrap_uint32(counter)
    sysclock = (123456789 + 33333.6 * unwrapped + np.sin(np.arange(n))).astype(np.int64)
    wraps = np.flatnonzero(np.diff(counter.astype(np.int64)) < -(UINT32_WRAP // 2))
    assert wraps.size >= 1  # the test data really does wrap
    chunk_size = max(1, int(wraps[0]) + 1 + offset_from_wrap)

    fit = _fit_systime_regression_streaming(
        lambda a, b: counter[a:b], lambda a, b: sysclock[a:b], n, chunk_size
    )

    assert fit == _exact_ols(unwrapped, sysclock)


@pytest.mark.parametrize("n", [50_000, 400_000])
def test_streaming_fit_matches_linregress_within_its_rounding(n):
    # linregress is not reproducible bit for bit (float64 means of ~1.7e18 ns
    # values, BLAS dot products), so the streaming fit can only match it within
    # linregress's own rounding error, which grows with n. Many small chunks
    # exercise the cross-chunk accumulation.
    rng = np.random.default_rng(0)
    counter = 1_234_567 + np.arange(n, dtype=np.int64)
    counter[n // 2 :] += 1  # a dropped packet
    relative = (counter - counter[0]).astype(np.float64)
    sysclock = (
        1_718_311_454_983_067_100
        + np.round(relative * (1e9 / 29_999.7) + rng.normal(0, 3e3, n))
    ).astype(np.int64)
    raw_counter = counter.astype(np.uint32)

    fit = _fit_systime_regression_streaming(
        lambda a, b: raw_counter[a:b], lambda a, b: sysclock[a:b], n, 4096
    )
    reference = linregress(counter.astype(np.float64), sysclock)

    difference = _timestamps(*fit, counter) - _timestamps(
        reference.slope, reference.intercept, counter
    )
    assert np.max(np.abs(difference)) <= _linregress_timestamp_tolerance(n, sysclock)
    assert fit == _exact_ols(counter, sysclock)


def test_streaming_fit_rejects_a_constant_counter():
    counter = np.full(10, 7, dtype=np.uint32)
    sysclock = np.arange(10, dtype=np.int64)
    with pytest.raises(ValueError, match="counter value is the same"):
        _fit_systime_regression_streaming(
            lambda a, b: counter[a:b], lambda a, b: sysclock[a:b], 10, 3
        )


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


def test_interpolated_reads_at_an_inserted_sample_match_full_read(tmp_path):
    # Chunked reads of an interpolated (InsertedMemmap) file whose boundary falls
    # at / just after the inserted sample must equal the full read (#217). The
    # lazy timestamps (#47) read in such chunks, so a crash or a short slice here
    # breaks conversion of any recording with a single dropped packet.
    source = data_path / "20230622_sample_01_a1.rec"
    io = SpikeGadgetsRawIO(filename=str(source))
    io.parse_header()
    packet_size = io._raw_memmap.shape[1]
    with open(source, "rb") as f:
        while b"</Configuration>" not in f.readline():
            pass
        header_size = f.tell()
        f.seek(0)
        content = f.read(header_size + 3000 * packet_size)
    drop = 1000  # remove one packet -> a single dropped packet (counter diff 2)
    rec = tmp_path / source.name
    rec.write_bytes(
        content[: header_size + drop * packet_size]
        + content[header_size + (drop + 1) * packet_size :]
    )

    io = SpikeGadgetsRawIO(filename=str(rec), interpolate_dropped_packets=True)
    io.parse_header()
    counter = np.array(io.get_analogsignal_timestamps(0, None))
    timestamps = np.array(io.get_regressed_systime(0, None))
    (inserted,) = io._raw_memmap.inserted_locations
    assert np.all(np.diff(counter.astype(np.int64)) == 1)  # the gap is filled

    for start, stop in [
        (inserted - 7, inserted),  # ends at the inserted sample
        (inserted, inserted + 8),  # starts at it
        (inserted + 1, inserted + 9),  # starts just after it
        (inserted - 3, inserted + 3),  # spans it
    ]:
        np.testing.assert_array_equal(
            io.get_analogsignal_timestamps(start, stop), counter[start:stop]
        )
        np.testing.assert_array_equal(
            io.get_regressed_systime(start, stop), timestamps[start:stop]
        )


@pytest.mark.parametrize("chunk_size", [1, 2, 7, 50, 10**6])
def test_dropped_packet_scan_is_chunk_independent(chunk_size):
    # The scan reads the counter in chunks (#47). Single drops (diff 2) and
    # multi-packet gaps must be found wherever chunk boundaries fall, including
    # a drop straddling a boundary, and a uint32 wrap (diff 1 mod 2**32) is
    # neither.
    steps = np.ones(100, dtype=np.int64)
    steps[[7, 8, 49, 50, 98]] = 2  # single drops, several adjacent to boundaries
    steps[30] = 5  # a 4-packet gap
    counter = (2**32 - 60 + np.cumsum(steps)) % UINT32_WRAP  # wraps once
    packets = np.zeros((100, 10), dtype=np.uint8)
    packets[:, 3:7] = counter.astype("<u4").view(np.uint8).reshape(-1, 4)
    expected = np.flatnonzero(np.diff(counter) == 2)

    with pytest.warns(UserWarning, match="1 multi-packet gap.*largest 4 samples"):
        found = _find_single_dropped_packet_indices(
            packets, 3, source="test.rec", chunk_size=chunk_size
        )
    np.testing.assert_array_equal(found, expected)
    np.testing.assert_array_equal(
        _find_single_dropped_packet_indices(
            packets, 3, start_index=8, stop_index=51, chunk_size=chunk_size
        ),
        expected[(expected >= 8) & (expected < 50)],
    )


@pytest.mark.parametrize("inserted", [(), (0,), (3,), (3, 4), (2, 5, 9)])
def test_inserted_memmap_maps_rows_like_np_insert(inserted):
    # InsertedMemmap maps interpolated rows on demand (#47); every access form
    # must match the materialised np.insert map it replaces.
    raw = np.arange(10)[:, None] * 10
    inserted = np.asarray(inserted, dtype=np.int64)
    memmap = InsertedMemmap(raw, inserted)
    reference = np.insert(np.arange(10), inserted, inserted)
    n = reference.size
    assert memmap.shape == (n, 1)

    for row in [0, 1, n - 1, -1, -n, np.int64(2)]:
        assert memmap.source_rows(row) == reference[row]
        assert memmap[row][0] == raw[reference[row], 0]
    for rows in [[0, 4, 3], np.arange(n), np.arange(n) % 2 == 0, [-1, 0]]:
        np.testing.assert_array_equal(memmap.source_rows(rows), reference[rows])
        np.testing.assert_array_equal(memmap[rows], raw[reference[rows]])
    for key in [slice(1, 8, 3), slice(None, None, -1), slice(8, 1, -2)]:
        np.testing.assert_array_equal(memmap[key], raw[reference[key]])
    with pytest.raises(IndexError):
        memmap.source_rows(n)
