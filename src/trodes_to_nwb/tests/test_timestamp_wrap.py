"""uint32 Trodes-timestamp wrap handling in get_regressed_systime (#169).

The Trodes per-packet timestamp is a uint32 sample counter that rolls over after
2**32 samples (~39.77 h at 30 kHz). Casting it to float and regressing system
time on it used to produce silently corrupt (non-monotonic) timestamps once a
recording crossed the wrap. These tests cover the unwrap helper, the full-file
fit across a wrap, and -- the subtle part -- that a post-wrap *partial* iterator
(which inherits the full-file fit) lands on the same global time axis.
"""

import logging
import re
from datetime import datetime, timezone

import numpy as np
import pytest
from pynwb import NWBFile

from trodes_to_nwb import convert_ephys
from trodes_to_nwb.convert_intervals import add_sample_count
from trodes_to_nwb.spike_gadgets_raw_io import (
    UINT32_WRAP,
    SpikeGadgetsRawIO,
    _unwrap_uint32,
)
from trodes_to_nwb.tests.utils import data_path

FS = 30000.0  # Hz


# --------------------------------------------------------------------------- #
# _unwrap_uint32
# --------------------------------------------------------------------------- #
def test_unwrap_no_wrap_is_identity():
    v = np.array([10, 11, 12, 20], dtype=np.uint32)
    np.testing.assert_array_equal(_unwrap_uint32(v), [10, 11, 12, 20])


def test_unwrap_single_wrap():
    v = np.array([UINT32_WRAP - 2, UINT32_WRAP - 1, 0, 1], dtype=np.uint32)
    np.testing.assert_array_equal(
        _unwrap_uint32(v),
        [UINT32_WRAP - 2, UINT32_WRAP - 1, UINT32_WRAP, UINT32_WRAP + 1],
    )


def test_unwrap_multiple_wraps_is_monotonic():
    # a monotone counter with a large per-sample step so it wraps several times
    # within a small array (sample 5 crosses 2**32, sample 9 crosses 2*2**32)
    true = np.arange(12, dtype=np.int64) * 10**9
    wrapped = (true % UINT32_WRAP).astype(np.uint32)
    out = _unwrap_uint32(wrapped)
    assert np.all(np.diff(out) > 0)
    np.testing.assert_array_equal(out, true)


@pytest.mark.parametrize(
    "v", [np.array([], dtype=np.uint32), np.array([7], dtype=np.uint32)]
)
def test_unwrap_short_arrays(v):
    np.testing.assert_array_equal(_unwrap_uint32(v), v.astype(np.int64))


# --------------------------------------------------------------------------- #
# get_regressed_systime through a wrap
# --------------------------------------------------------------------------- #
def _make_io(raw, systime_ns, global_offset=0, params=None):
    """Build a bare SpikeGadgetsRawIO wired to fixed timestamp/sysclock arrays."""
    io = SpikeGadgetsRawIO.__new__(SpikeGadgetsRawIO)
    io.regressed_systime_parameters = {} if params is None else params
    io._global_sample_offset = global_offset

    def _ts(i_start, i_stop):
        stop = len(raw) if i_stop is None else i_stop
        return raw[i_start:stop]

    def _sys(i_start, i_stop):
        stop = len(systime_ns) if i_stop is None else i_stop
        return systime_ns[i_start:stop]

    io.get_analogsignal_timestamps = _ts
    io.get_sys_clock = _sys
    return io


def _wrapping_session(n=1000, wrap_at=500):
    """A recording whose uint32 counter wraps at sample `wrap_at`."""
    true = (UINT32_WRAP - wrap_at) + np.arange(n, dtype=np.int64)  # global monotone
    raw = (true % UINT32_WRAP).astype(np.uint32)
    systime_ns = true.astype(np.float64) * 1e9 / FS
    expected_seconds = true / FS
    return raw, systime_ns, expected_seconds


def test_full_file_regression_recovers_monotonic_time_across_wrap():
    raw, systime_ns, expected = _wrapping_session()
    io = _make_io(raw, systime_ns)

    out = io.get_regressed_systime(0, None)

    assert np.all(np.diff(out) > 0), "regressed time must be monotonic across the wrap"
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-6)


def test_partial_after_wrap_lands_on_same_axis_as_full():
    raw, systime_ns, expected = _wrapping_session()
    full = _make_io(raw, systime_ns)
    full.get_regressed_systime(0, None)  # fit

    # a partial iterator covering a post-wrap sub-range [600, 800) inherits the
    # fitted params and reads only its (small, post-wrap) raw counter values
    start, stop = 600, 800
    partial = _make_io(
        raw[start:stop],
        systime_ns[start:stop],  # unused (params already set) but keep aligned
        global_offset=start,
        params=full.regressed_systime_parameters,
    )

    out = partial.get_regressed_systime(0, None)

    np.testing.assert_allclose(out, expected[start:stop], rtol=0, atol=1e-6)


def test_non_wrapping_session_is_unchanged():
    # sanity: without a wrap, behaviour matches a plain float regression
    n = 500
    true = 1_000 + np.arange(n, dtype=np.int64)
    raw = true.astype(np.uint32)
    systime_ns = true.astype(np.float64) * 1e9 / FS
    io = _make_io(raw, systime_ns)

    out = io.get_regressed_systime(0, None)

    np.testing.assert_allclose(out, true / FS, rtol=0, atol=1e-9)


def _fit_then_partial(raw, systime_ns, start, stop):
    """Fit on the full recording, then read a [start, stop) partial that inherits
    the fit (mirrors how split iterators are created)."""
    full = _make_io(raw, systime_ns)
    full.get_regressed_systime(0, None)  # fit
    partial = _make_io(
        raw[start:stop],
        systime_ns[start:stop],  # unused once params are set, kept aligned
        global_offset=start,
        params=full.regressed_systime_parameters,
    )
    return partial.get_regressed_systime(0, None)


def test_partial_straddling_the_wrap():
    # a partial that *contains* the wrap: prior_wraps == 0, but the in-slice
    # _unwrap_uint32 must detect the jump.
    raw, systime_ns, expected = _wrapping_session()  # wrap at sample 500
    out = _fit_then_partial(raw, systime_ns, 450, 650)
    np.testing.assert_allclose(out, expected[450:650], rtol=0, atol=1e-6)


def test_partial_starting_exactly_on_the_wrap():
    # start == the first post-wrap sample (500): the boundary case for counting
    # the wraps before a partial (off by one wrap if counted as pre-wrap).
    raw, systime_ns, expected = _wrapping_session()
    out = _fit_then_partial(raw, systime_ns, 500, 700)
    np.testing.assert_allclose(out, expected[500:700], rtol=0, atol=1e-6)


def test_multi_wrap_full_file():
    # large per-sample step so the counter wraps several times within 300 samples
    true = np.arange(300, dtype=np.int64) * (UINT32_WRAP // 100)
    raw = (true % UINT32_WRAP).astype(np.uint32)
    assert np.count_nonzero(np.diff(raw.astype(np.int64)) < 0) >= 2
    io = _make_io(raw, true.astype(np.float64) * 1e9 / FS)

    out = io.get_regressed_systime(0, None)

    assert np.all(np.diff(out) > 0)
    np.testing.assert_allclose(out, true / FS, rtol=0, atol=1e-6)


def test_partial_after_multiple_wraps():
    # A recording past two wraps (> 2**33 samples) is too large to build, but a
    # partial only reads its own rows and inherits the fit. Fit on the first
    # 1000 samples (time is exactly linear in the counter, so the fit is that of
    # the whole recording), then read a partial starting 2 wraps + 1000 samples in.
    first_counter = UINT32_WRAP - 500
    fit_counter = first_counter + np.arange(1000, dtype=np.int64)
    full = _make_io(
        (fit_counter % UINT32_WRAP).astype(np.uint32),
        fit_counter.astype(np.float64) * 1e9 / FS,
    )
    full.get_regressed_systime(0, None)  # fit

    start = 2 * UINT32_WRAP + 1000
    partial_counter = first_counter + start + np.arange(200, dtype=np.int64)
    partial = _make_io(
        (partial_counter % UINT32_WRAP).astype(np.uint32),
        partial_counter.astype(np.float64) * 1e9 / FS,
        global_offset=start,
        params=full.regressed_systime_parameters,
    )

    out = partial.get_regressed_systime(0, None)

    np.testing.assert_allclose(out, partial_counter / FS, rtol=0, atol=1e-6)


def test_partial_after_wrap_with_large_counter_gap():
    # A 2**30-tick (~9.9 h) gap in the counter before the wrap: the counter at a
    # partial's first row is 2**30 ahead of anchor + row. Prior wraps are still
    # counted correctly because the gap is < 2**31 ticks.
    n, gap_at, wrap_at = 1000, 100, 500
    rows = np.arange(n, dtype=np.int64)
    true = rows + np.where(rows >= gap_at, 2**30, 0)
    true += UINT32_WRAP - true[wrap_at]
    raw = (true % UINT32_WRAP).astype(np.uint32)
    systime_ns = true.astype(np.float64) * 1e9 / FS

    out = _fit_then_partial(raw, systime_ns, 600, 800)

    np.testing.assert_allclose(out, true[600:800] / FS, rtol=0, atol=1e-6)


# --------------------------------------------------------------------------- #
# End to end: synthetic wrapping .rec through RecFileDataChunkIterator
# --------------------------------------------------------------------------- #
SAMPLE_REC = data_path / "20230622_sample_01_a1.rec"
SYS_CLOCK_START_NS = 1_687_474_800_000_000_000  # an arbitrary 2023 epoch time
N_PACKETS = 1_500
SPLIT_SIZE = 500  # partial iterators start at raw rows 0, 500, 1000
DROPPED_ROWS = [100, 200, 300]  # single dropped packet just before these rows
WRAP_ROW = 998  # first raw row after the uint32 counter wraps


def _write_synthetic_rec(path, true_counter):
    """Copy the sample .rec's header and first ``len(true_counter)`` packets to
    ``path``, overwriting each packet's uint32 Trodes timestamp with
    ``true_counter % 2**32`` and its int64 sysClock (ns) with a clock exactly
    linear in ``true_counter``."""
    io = SpikeGadgetsRawIO(filename=str(SAMPLE_REC))
    io.parse_header()
    packet_size = io._raw_memmap.shape[1]
    n_packets = true_counter.size
    with open(SAMPLE_REC, "rb") as f:
        while b"</Configuration>" not in f.readline():
            pass
        header_size = f.tell()
        f.seek(0)
        content = bytearray(f.read(header_size + n_packets * packet_size))
    packets = np.frombuffer(content, dtype=np.uint8, offset=header_size).reshape(
        n_packets, packet_size
    )
    ts_byte, sys_byte = io._timestamp_byte, io.sysClock_byte
    packets[:, ts_byte : ts_byte + 4] = (
        (true_counter % UINT32_WRAP).astype("<u4").view(np.uint8).reshape(-1, 4)
    )
    packets[:, sys_byte : sys_byte + 8] = (
        _sys_clock_ns(true_counter).astype("<i8").view(np.uint8).reshape(-1, 8)
    )
    path.write_bytes(content)


def _sys_clock_ns(counter):
    return SYS_CLOCK_START_NS + (counter * 1_000_000_000) // int(FS)


@pytest.mark.skipif(not SAMPLE_REC.exists(), reason="sample .rec not available")
@pytest.mark.parametrize("interpolate_dropped_packets", [True, False])
def test_split_iterator_with_dropped_packets_before_wrap(
    tmp_path, monkeypatch, interpolate_dropped_packets
):
    # k single dropped packets before the wrap make the full file's interpolated
    # row index of the wrap (WRAP_ROW + k) differ from its raw row (WRAP_ROW).
    # A split boundary at raw row 1000 lies in [WRAP_ROW, WRAP_ROW + k): the
    # partial starting there is entirely post-wrap and must be unwrapped as such.
    k = len(DROPPED_ROWS)
    assert WRAP_ROW <= 2 * SPLIT_SIZE < WRAP_ROW + k
    steps = np.ones(N_PACKETS, dtype=np.int64)
    steps[0] = 0
    steps[DROPPED_ROWS] = 2
    true_counter = np.cumsum(steps)
    true_counter += UINT32_WRAP - true_counter[WRAP_ROW]
    rec = tmp_path / "wrap.rec"
    _write_synthetic_rec(rec, true_counter)

    if interpolate_dropped_packets:
        # each single dropped packet is filled with an interpolated sample
        drop_index = np.asarray(DROPPED_ROWS)
        true_counter = np.insert(true_counter, drop_index, true_counter[drop_index] - 1)
    expected = _sys_clock_ns(true_counter) / 1e9

    def timestamps(max_iterator_size):
        monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)
        iterator = convert_ephys.RecFileDataChunkIterator(
            [str(rec)],
            interpolate_dropped_packets=interpolate_dropped_packets,
            stream_id="trodes",
        )
        return len(iterator.neo_io), iterator.timestamps

    n_unsplit, unsplit = timestamps(N_PACKETS)
    n_split, split = timestamps(SPLIT_SIZE)

    assert (n_unsplit, n_split) == (1, 3)
    np.testing.assert_allclose(unsplit, expected, rtol=0, atol=1e-5)
    assert np.all(np.diff(split) > 0)
    np.testing.assert_array_equal(split, unsplit)


@pytest.mark.skipif(not SAMPLE_REC.exists(), reason="sample .rec not available")
@pytest.mark.parametrize("split_size", [N_PACKETS, SPLIT_SIZE])
@pytest.mark.parametrize("wrap_row", [SPLIT_SIZE * 2, 700, None])
def test_add_sample_count_records_unwrapped_wraps(
    tmp_path, monkeypatch, caplog, split_size, wrap_row
):
    # The sample_count description names the file, the packet after each wrap
    # and that packet's time, whether or not the file is split into partial
    # iterators (row 1000 is a partial boundary when split).
    true_counter = np.arange(N_PACKETS, dtype=np.int64) + 1_000
    if wrap_row is not None:
        true_counter += UINT32_WRAP - true_counter[wrap_row]
    rec = tmp_path / "wrap.rec"
    _write_synthetic_rec(rec, true_counter)
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", split_size)
    iterator = convert_ephys.RecFileDataChunkIterator(
        [str(rec)], interpolate_dropped_packets=False, stream_id="trodes"
    )
    nwbfile = NWBFile(
        session_description="wrap",
        identifier="wrap",
        session_start_time=datetime(2023, 6, 22, tzinfo=timezone.utc),
    )
    with caplog.at_level(logging.WARNING, logger="convert"):
        add_sample_count(nwbfile, iterator)

    description = nwbfile.processing["sample_count"]["sample_count"].description
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    if wrap_row is None:
        assert description == "acquisition system sample count"
        assert not warnings
        return
    match = re.search(
        r"wrap\.rec: the uint32 Trodes timestamp counter wrapped 1 time\(s\) and "
        r"was unwrapped \(2\*\*32 added\) before the SysClock fit, at packet\(s\) "
        rf"\[{wrap_row}\] \(time\(s\) \[([0-9.]+)\] s\)",
        description,
    )
    assert match is not None, description
    # the time of the first packet after the wrap, as the synthetic SysClock says
    wrap_time = _sys_clock_ns(true_counter[wrap_row]) / 1e9
    assert abs(float(match.group(1)) - wrap_time) < 1e-5
    assert len(warnings) == 1 and match.group(0) in warnings[0]
