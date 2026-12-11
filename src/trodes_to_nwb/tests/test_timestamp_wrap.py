"""uint32 Trodes-timestamp wrap handling in get_regressed_systime (#169).

The Trodes per-packet timestamp is a uint32 sample counter that rolls over after
2**32 samples (~39.77 h at 30 kHz). Casting it to float and regressing system
time on it used to produce silently corrupt (non-monotonic) timestamps once a
recording crossed the wrap. These tests cover the unwrap helper, the full-file
fit across a wrap, and -- the subtle part -- that a post-wrap *partial* iterator
(which inherits the full-file fit) lands on the same global time axis.
"""

import numpy as np
import pytest

from trodes_to_nwb import convert_ephys
from trodes_to_nwb.spike_gadgets_raw_io import (
    InsertedMemmap,
    UINT32_WRAP,
    SpikeGadgetsRawIO,
    SpikeGadgetsRawIOPartial,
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


@pytest.mark.parametrize("inserted", [(), (0,), (3,), (9,)])
def test_inserted_memmap_open_ended_and_exact_boundary_slices(inserted):
    raw = np.arange(10)[:, None]
    inserted = np.asarray(inserted, dtype=int)
    memmap = InsertedMemmap(raw, inserted)
    expected = np.insert(np.arange(10), inserted, np.arange(10)[inserted])

    for index in [
        slice(None, 2),
        slice(5, None),
        slice(None, None),
        slice(1, 3),
        slice(3, 5),
        slice(3, None),
        slice(None, 3),
        slice(2, 3),
        slice(3, 3),
        slice(None, None, 2),
    ]:
        np.testing.assert_array_equal(memmap[index].reshape(-1), expected[index])


# --------------------------------------------------------------------------- #
# get_regressed_systime through a wrap
# --------------------------------------------------------------------------- #
def _make_io(raw, systime_ns, global_offset=0, params=None):
    """Build a bare SpikeGadgetsRawIO wired to fixed timestamp/sysclock arrays."""
    io = SpikeGadgetsRawIO.__new__(SpikeGadgetsRawIO)
    io.regressed_systime_parameters = {} if params is None else params
    io._global_sample_offset = global_offset
    # get_regressed_systime drives its streaming fit from _raw_memmap.shape[0]
    # (#47); for a real IO that equals the counter length, so mirror it here.
    io._raw_memmap = np.empty((len(raw), 0), dtype=np.uint8)
    io.interpolate_dropped_packets = False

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


def _io_from_unwrapped_counter(unwrapped_global):
    """Build a real SpikeGadgetsRawIO whose memmap encodes a given monotonic int64
    counter (wrapped to uint32) plus a matching linear int64 sysclock. Built off a
    real .rec so SpikeGadgetsRawIOPartial's constructor (which reads the file
    header and copies parsed attributes) works unchanged.

    Gaps in ``unwrapped_global`` become gaps in the uint32 counter (dropped
    packets); a value that crosses a multiple of 2**32 becomes a wrap.
    """
    unwrapped_global = np.asarray(unwrapped_global, dtype=np.int64)
    n = unwrapped_global.size
    io = SpikeGadgetsRawIO(filename=str(data_path / "20230622_sample_01_a1.rec"))
    io.parse_header()
    ts_byte, sys_byte, pkt = (
        io._timestamp_byte,
        io.sysClock_byte,
        io._raw_memmap.shape[1],
    )
    raw_counter = (unwrapped_global % UINT32_WRAP).astype("<u4")
    sysclock = (1.7e18 + (1e9 / FS) * unwrapped_global).astype("<i8")

    raw = np.zeros((n, pkt), dtype=np.uint8)
    raw[:, ts_byte : ts_byte + 4] = raw_counter.view(np.uint8).reshape(n, 4)
    raw[:, sys_byte : sys_byte + 8] = sysclock.view(np.uint8).reshape(n, 8)

    io._raw_memmap = raw
    io.interpolate_dropped_packets = True
    io.interpolate_index = None
    io.regressed_systime_parameters = {}
    io._global_sample_offset = 0
    return io


def _synthetic_drop_before_wrap_io(n=500, drops=(50, 60, 70, 80, 90), wrap_at=300):
    """A uint32 counter with single dropped packets (diff==2) *before* a wrap."""
    extra = np.zeros(n, dtype=np.int64)
    for d in np.asarray(drops):
        extra[d + 1 :] += 1  # a single dropped packet -> a +1 gap (counter diff 2)
    unwrapped = np.arange(n, dtype=np.int64) + extra
    return _io_from_unwrapped_counter(
        (UINT32_WRAP - int(unwrapped[wrap_at])) + unwrapped
    )


def test_multi_packet_drop_warns_and_is_not_interpolated():
    # A 2-packet drop is a counter diff of 3 -- not a single drop. It is left as a
    # gap (the regression maps the actual counter to time, so timestamps stay
    # correct, but the ephys data is discontinuous) and warns once. Confirmed
    # against Trodes: dropped = diff - 1, and multi-packet drops are real.
    n = 400
    unwrapped = np.arange(n, dtype=np.int64)
    unwrapped[150:] += 2  # drop 2 packets after index 149 -> counter diff 3 there
    io = _io_from_unwrapped_counter(unwrapped)  # small counter -> no wrap

    with pytest.warns(UserWarning, match="multi-packet gap"):
        ts = io.get_regressed_systime(0, None)  # triggers the interpolation resolve

    assert list(io.interpolate_index) == []  # no single drops -> nothing inserted
    assert len(ts) == n  # the gap is NOT padded
    assert np.all(np.diff(ts) > 0)  # still strictly increasing
    # timestamps track the actual (gappy) counter, so the gap shows as a jump
    expected = (1.7e18 + (1e9 / FS) * unwrapped) / 1e9
    np.testing.assert_allclose(ts, expected, rtol=0, atol=1e-6)
    assert (ts[150] - ts[149]) > 2 * (ts[1] - ts[0])  # multi-sample time jump


def test_wrap_with_surrounding_gap_unwraps_to_monotonic_time():
    # The record thread can drop packets right at a wrap (it resets its write
    # buffer at the backward jump, recordThread.cpp). Such a wrap-with-gap must
    # still unwrap to monotonic time and record exactly one wrap.
    n = 400
    unwrapped = np.arange(n, dtype=np.int64)
    unwrapped[200:] += 5000  # a 5000-sample gap coinciding with the wrap
    unwrapped_global = (UINT32_WRAP - int(unwrapped[200])) + unwrapped
    io = _io_from_unwrapped_counter(unwrapped_global)

    with pytest.warns(UserWarning, match="multi-packet gap"):  # the 5000 gap
        ts = io.get_regressed_systime(0, None)

    assert np.all(np.diff(ts) > 0)  # monotonic across the wrap-with-gap
    expected = (1.7e18 + (1e9 / FS) * unwrapped_global) / 1e9
    np.testing.assert_allclose(ts, expected, rtol=0, atol=1e-6)


def test_post_wrap_partial_after_drops_matches_full_file():
    # Dropped-packet insertions BEFORE a uint32 wrap put the full file's rows on
    # the post-interpolation axis, while a partial's start_index is a raw
    # (pre-interpolation) row. A post-wrap partial must still count the prior
    # wrap and match the full file exactly, not land ~39.77 h off.
    io = _synthetic_drop_before_wrap_io()
    full_ts = io.get_regressed_systime(0, None)
    assert np.all(np.diff(full_ts) > 0)  # monotonic across the drops and the wrap

    start, stop = 302, 400  # a post-wrap partial; no drops in [start, stop)
    partial = SpikeGadgetsRawIOPartial(io, start_index=start, stop_index=stop)
    partial_ts = partial.get_regressed_systime(0, None)

    # those pre-interp samples sit at these post-interp positions in the full file
    # (one row further per packet inserted before them)
    post_offset = start + int(np.count_nonzero(io.interpolate_index < start))
    np.testing.assert_array_equal(
        partial_ts, full_ts[post_offset : post_offset + (stop - start)]
    )


def test_partial_interpolates_drop_at_split_boundary():
    # If a single dropped packet is represented by raw[stop - 1] -> raw[stop]
    # with diff==2, a partial-local np.diff over raw[start:stop] cannot see it.
    # The virtual packet belongs to the previous partial because full-file
    # interpolation inserts it beside raw[stop - 1].
    io = _synthetic_drop_before_wrap_io(n=400, drops=(179,), wrap_at=300)
    full_ts = io.get_regressed_systime(0, None)

    first = SpikeGadgetsRawIOPartial(io, start_index=0, stop_index=180)
    second = SpikeGadgetsRawIOPartial(io, start_index=180, stop_index=360)

    assert list(first.interpolate_index) == [179]
    assert list(second.interpolate_index) == []
    assert first._raw_memmap.shape[0] == 181
    assert second._raw_memmap.shape[0] == 180

    partial_ts = np.concatenate(
        [
            first.get_regressed_systime(0, None),
            second.get_regressed_systime(0, None),
        ]
    )
    expected_stop = 360 + int(np.count_nonzero(io.interpolate_index < 360))
    np.testing.assert_allclose(partial_ts, full_ts[:expected_stop], rtol=0, atol=1e-6)


def test_partial_detects_boundary_drop_without_full_interpolation_map():
    # Non-sysclock split construction may create partials before the full file
    # has resolved interpolation. The partial still needs one packet of lookahead
    # to see a dropped packet at its final raw sample.
    io = _synthetic_drop_before_wrap_io(n=400, drops=(179,), wrap_at=300)

    first = SpikeGadgetsRawIOPartial(io, start_index=0, stop_index=180)
    second = SpikeGadgetsRawIOPartial(io, start_index=180, stop_index=360)

    assert list(first.interpolate_index) == [179]
    assert list(second.interpolate_index) == []
    assert first._raw_memmap.shape[0] == 181
    assert second._raw_memmap.shape[0] == 180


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
    # The sysclock is int64 ns (as on disk) with an integer ns-per-tick, so it is
    # exactly linear and the 2-wrap extrapolation stays exact.
    ns_per_tick = 33_333
    first_counter = UINT32_WRAP - 500
    fit_counter = first_counter + np.arange(1000, dtype=np.int64)
    full = _make_io(
        (fit_counter % UINT32_WRAP).astype(np.uint32),
        fit_counter * ns_per_tick,
    )
    full.get_regressed_systime(0, None)  # fit

    start = 2 * UINT32_WRAP + 1000
    partial_counter = first_counter + start + np.arange(200, dtype=np.int64)
    partial = _make_io(
        (partial_counter % UINT32_WRAP).astype(np.uint32),
        partial_counter * ns_per_tick,
        global_offset=start,
        params=full.regressed_systime_parameters,
    )

    out = partial.get_regressed_systime(0, None)

    np.testing.assert_allclose(
        out, partial_counter * ns_per_tick / 1e9, rtol=0, atol=1e-6
    )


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
