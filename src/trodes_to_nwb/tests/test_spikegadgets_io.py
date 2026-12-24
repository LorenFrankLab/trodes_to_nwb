import re

import numpy as np
import pytest

from trodes_to_nwb.spike_gadgets_raw_io import InsertedMemmap, SpikeGadgetsRawIO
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


def _trodes_channel_order(n_total: int) -> list[int]:
    """hwChan IDs in packet order, inverting Trodes' convertHWchan.

    convertHWchan maps hwChan ``h`` to packet position
    ``(h % 32) * (n_total // 32) + h // 32``.
    """
    n_cards = n_total // 32
    order = [None] * n_total
    for hw_chan in range(n_total):
        order[(hw_chan % 32) * n_cards + hw_chan // 32] = hw_chan
    return order


def test_produce_ephys_channel_ids():
    """
    Test the static method _produce_ephys_channel_ids for various configurations.

    Verifies that Intan channels are de-interleaved by 32-channel cards as
    Trodes' convertHWchan does, and the edge and error cases.
    """
    # Intan: 128 channels (4 cards), 64 channels (2 cards), 32 channels (1 card)
    for n_total in (128, 64, 32):
        result = SpikeGadgetsRawIO._produce_ephys_channel_ids(n_total, n_total)
        assert result == _trodes_channel_order(n_total)
    assert SpikeGadgetsRawIO._produce_ephys_channel_ids(128, 128)[:8] == [
        0,
        32,
        64,
        96,
        1,
        33,
        65,
        97,
    ]
    assert SpikeGadgetsRawIO._produce_ephys_channel_ids(32, 32) == list(range(32))

    # Not all channels recorded
    n_total_5 = 128
    missing_hw_channel = 2
    full_expected_5 = [
        x for x in _trodes_channel_order(n_total_5) if x != missing_hw_channel
    ]
    hw_channels_recorded_5 = [
        str(x) for x in np.arange(n_total_5) if x != missing_hw_channel
    ]
    result_5 = SpikeGadgetsRawIO._produce_ephys_channel_ids(
        n_total_5,
        n_total_5 - 1,
        hw_channels_recorded=hw_channels_recorded_5,
    )
    assert result_5 == full_expected_5

    # --- Edge Cases ---
    assert SpikeGadgetsRawIO._produce_ephys_channel_ids(0, 0) == []

    # --- Error Cases ---
    for n_total in (127, 65):
        with pytest.raises(ValueError, match="must be a multiple of 32"):
            SpikeGadgetsRawIO._produce_ephys_channel_ids(n_total, n_total)
    with pytest.raises(ValueError, match="hw_channels_recorded must be provided"):
        SpikeGadgetsRawIO._produce_ephys_channel_ids(64, 63)
    with pytest.raises(ValueError, match="hw_channels_recorded must be provided"):
        SpikeGadgetsRawIO._produce_ephys_channel_ids(64, 63, ["1", "2", "3"])


# --- Channel order from the header (#280) ---

CHANNEL_ORDER_REC_FILE = data_path / "20230622_sample_01_a1.rec"
N_PACKETS_COPIED = 200


@pytest.fixture(scope="module")
def channel_order_source():
    """Header text, packet bytes and parsed reader of a real 128-channel file.

    The file is Trodes 2.4.0 with ``device="intan" chanPerChip="32"``.
    """
    if not CHANNEL_ORDER_REC_FILE.exists():
        pytest.skip(f"Test data file not found: {CHANNEL_ORDER_REC_FILE}")
    with open(CHANNEL_ORDER_REC_FILE, "rb") as f:
        head = f.read(2_000_000)
    end = head.index(b"</Configuration>") + len(b"</Configuration>")
    end = head.index(b"\n", end) + 1  # the header ends with its line
    header = head[:end].decode("utf8")
    assert '<SpikeConfiguration device="intan" chanPerChip="32"' in header
    io = SpikeGadgetsRawIO(filename=str(CHANNEL_ORDER_REC_FILE))
    io._parse_header()
    packet_size = io._raw_memmap.shape[1]
    with open(CHANNEL_ORDER_REC_FILE, "rb") as f:
        f.seek(end)
        packets = f.read(packet_size * N_PACKETS_COPIED)
    return header, packets, io


def _write_rec(path, header: str, packets: bytes) -> SpikeGadgetsRawIO:
    path.write_bytes(header.encode("utf8") + packets)
    io = SpikeGadgetsRawIO(filename=str(path))
    io._parse_header()
    return io


def _ephys(io: SpikeGadgetsRawIO) -> tuple[list[str], np.ndarray]:
    stream_index = io.get_stream_index_from_id("trodes")
    channels = io.header["signal_channels"]
    ids = channels[channels["stream_id"] == "trodes"]["id"].tolist()
    data = io._get_analogsignal_chunk(0, 0, 0, N_PACKETS_COPIED, stream_index, None)
    return ids, data


@pytest.mark.parametrize(
    "spike_conf",
    [
        '<SpikeConfiguration device="intan" chanPerChip="64"',
        '<SpikeConfiguration device="intan" chanPerChip="1541263592"',
        '<SpikeConfiguration chanPerChip="64"',  # missing device: Trodes default
    ],
)
def test_channel_order_ignores_chan_per_chip(
    channel_order_source, tmp_path, spike_conf
):
    """chanPerChip does not change the channel order; Trodes uses 32-channel cards."""
    header, packets, original = channel_order_source
    io = _write_rec(
        tmp_path / "chan_per_chip.rec",
        header.replace(
            '<SpikeConfiguration device="intan" chanPerChip="32"', spike_conf
        ),
        packets,
    )
    ids, data = _ephys(io)
    assert ids == [str(x) for x in _trodes_channel_order(128)]
    original_ids, original_data = _ephys(original)
    assert ids == original_ids
    np.testing.assert_array_equal(data, original_data)


def test_channel_order_non_intan_device(channel_order_source, tmp_path):
    """A non-Intan ephys device raises naming the file."""
    header, packets, _ = channel_order_source
    path = tmp_path / "neuropixels.rec"
    with pytest.raises(
        ValueError, match=re.escape(f'{path}: ephys device "neuropixels1"')
    ):
        _write_rec(
            path,
            header.replace(
                '<SpikeConfiguration device="intan"',
                '<SpikeConfiguration device="neuropixels1"',
            ),
            packets,
        )


def test_channel_order_rejects_non_multiple_of_32(channel_order_source, tmp_path):
    """Intan numChannels that is not a multiple of 32 raises naming the file."""
    header, packets, _ = channel_order_source
    assert 'numChannels="128"' in header
    path = tmp_path / "bad_num_channels.rec"
    path.write_bytes(
        header.replace('numChannels="128"', 'numChannels="144"').encode("utf8")
        + packets
    )
    io = SpikeGadgetsRawIO(filename=str(path))
    with pytest.raises(ValueError, match=r"bad_num_channels\.rec.*multiple of 32"):
        io._parse_header()


# --- Known value per hardware channel ---

N_SYNTHETIC_CHANNELS = 128
N_SYNTHETIC_PACKETS = 10


def _synthetic_values(hw_chans: list[int]) -> np.ndarray:
    """What each hwChan holds in a synthetic file, shape (n_packets, n_channels)."""
    return np.arange(N_SYNTHETIC_PACKETS)[:, None] + 100 * np.array(hw_chans)


def _write_synthetic_rec(
    path,
    hw_chans: list[int],
    written: list[int],
    save_displayed_chan_only: str | None = "1",
    device: str = '<Device name="Controller_DIO" numBytes="1"/>',
    spike_device: str = "intan",
) -> SpikeGadgetsRawIO:
    """Write a .rec with ``hw_chans`` configured and ``written`` in its packets.

    ``written`` lists the hwChans in packet order.
    """
    flag = (
        ""
        if save_displayed_chan_only is None
        else f'saveDisplayedChanOnly="{save_displayed_chan_only}"'
    )
    ntrodes = "".join(
        f'<SpikeNTrode id="{i}"><SpikeChannel hwChan="{hw}"/></SpikeNTrode>'
        for i, hw in enumerate(hw_chans, start=1)
    )
    header = (
        "<Configuration>"
        f'<GlobalConfiguration systemTimeAtCreation="0" timestampAtCreation="0" {flag}/>'
        f'<HardwareConfiguration samplingRate="30000" numChannels="{N_SYNTHETIC_CHANNELS}">'
        f"{device}</HardwareConfiguration>"
        f'<SpikeConfiguration device="{spike_device}">{ntrodes}</SpikeConfiguration>\n'
        "</Configuration>\n"
    )
    packets = np.zeros(
        N_SYNTHETIC_PACKETS,
        dtype=[
            ("sync", "u1"),
            ("dio", "u1"),
            ("timestamp", "<u4"),
            ("ephys", "<i2", (len(written),)),
        ],
    )
    packets["sync"] = 0x55
    packets["timestamp"] = np.arange(N_SYNTHETIC_PACKETS)
    packets["ephys"] = _synthetic_values(written)
    return _write_rec(path, header, packets.tobytes())


def _shuffled_hw_chans(n_channels: int) -> list[int]:
    rng = np.random.default_rng(0)
    return rng.permutation(N_SYNTHETIC_CHANNELS)[:n_channels].tolist()


@pytest.mark.parametrize(
    "n_configured, save_displayed_chan_only",
    [
        (128, "1"),
        (16, "1"),
        # Trodes then writes every hardware channel, configured or not
        (16, "0"),
        (16, None),  # the attribute's default in Trodes is "0"
    ],
)
def test_each_hw_channel_reads_its_own_samples(
    tmp_path, n_configured, save_displayed_chan_only
):
    """Every configured hwChan gets the samples that were written for it."""
    hw_chans = _shuffled_hw_chans(n_configured)
    written = [
        hw
        for hw in _trodes_channel_order(N_SYNTHETIC_CHANNELS)
        if hw in hw_chans or save_displayed_chan_only != "1"
    ]
    io = _write_synthetic_rec(
        tmp_path / "synthetic.rec", hw_chans, written, save_displayed_chan_only
    )

    stream_index = io.get_stream_index_from_id("trodes")
    channels = io.header["signal_channels"]
    ids = channels[channels["stream_id"] == "trodes"]["id"].tolist()
    assert ids == [str(hw) for hw in written]
    data = io.get_analogsignal_chunk(0, 0, 0, N_SYNTHETIC_PACKETS, stream_index)
    np.testing.assert_array_equal(data, _synthetic_values(written))

    # a few channels, in the order of the configuration rather than the packet
    data = io.get_analogsignal_chunk(
        0,
        0,
        0,
        N_SYNTHETIC_PACKETS,
        stream_index,
        channel_ids=[str(hw) for hw in hw_chans[3:10]],
    )
    np.testing.assert_array_equal(data, _synthetic_values(hw_chans[3:10]))


@pytest.mark.parametrize("n_configured", [16, 128])
@pytest.mark.parametrize("bad_hw_chan", ["duplicate", "out of range"])
def test_unusable_hw_channel_raises(tmp_path, bad_hw_chan, n_configured):
    """Trodes writes fewer channels than are configured, so the rest would shift."""
    hw_chans = _shuffled_hw_chans(n_configured)
    hw_chans[5] = (
        hw_chans[6] if bad_hw_chan == "duplicate" else N_SYNTHETIC_CHANNELS + 1
    )
    path = tmp_path / "bad_hw_chan.rec"
    with pytest.raises(
        ValueError, match=re.escape(f"{path}: ") + f".*hwChan {hw_chans[5]}"
    ):
        _write_synthetic_rec(path, hw_chans, hw_chans)


def test_neuropixels_nric_raises_as_unsupported(tmp_path):
    """Its ephys devices have no numBytes; the error names the device, not that."""
    hw_chans = _shuffled_hw_chans(128)
    path = tmp_path / "nric.rec"
    with pytest.raises(
        ValueError, match=re.escape(f'{path}: ephys device "neuropixelsNRIC"')
    ):
        _write_synthetic_rec(
            path,
            hw_chans,
            hw_chans,
            device='<Device name="NeuroPixelsNRIC"/>',
            spike_device="neuropixelsNRIC",
        )
