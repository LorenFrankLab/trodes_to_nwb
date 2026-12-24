"""A .rec whose system clock and Trodes counter disagree must not be converted (#260).

The times come from one straight line through the two clocks. The tests write
clocks into the packets of a sample .rec and read it.
"""

import logging
import re

import numpy as np
from pynwb.testing.mock.file import mock_NWBFile
import pytest

from trodes_to_nwb import convert_ephys, packet_times
from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator
from trodes_to_nwb.convert_intervals import add_sample_count
from trodes_to_nwb.packet_times import (
    CLOCK_CHECK_PACKETS,
    MAX_CLOCK_FIT_ERROR_S,
    WARN_CLOCK_FIT_ERROR_S,
)
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO
from trodes_to_nwb.tests.utils import data_path, open_rec, write_rec_with_clocks

SAMPLE_REC = data_path / "behavior_only.rec"
SECOND = 10**9  # ns
# systemTimeAtCreation in the header of the sample .rec, where its clock starts
CREATED = 1751195934811 * 10**6  # ns
SAMPLING_RATE = 30_000
N_PACKETS = 20 * CLOCK_CHECK_PACKETS
MIDDLE = N_PACKETS // 2


@pytest.fixture
def fit(tmp_path):
    """Writes clocks into a .rec, reads it and returns its times."""

    def write_and_fit(counter, sys_clock) -> np.ndarray:
        path = tmp_path / "clocks.rec"
        write_rec_with_clocks(path, SAMPLE_REC, counter, sys_clock)
        return open_rec(path).get_regressed_systime(0, None)

    return write_and_fit


def make_clocks(
    counter_jumps_s=0.0,
    sys_clock_jumps_s=0.0,
    at=MIDDLE,
    sys_clock_at=None,
    n_packets=N_PACKETS,
) -> tuple[np.ndarray, np.ndarray]:
    """Clocks that agree, but for a jump of each before packet `at`."""
    packet = np.arange(n_packets, dtype=np.int64)
    counter = 1000 + packet + (packet >= at) * int(counter_jumps_s * SAMPLING_RATE)
    sys_clock = CREATED + packet * SECOND // SAMPLING_RATE
    is_after = packet >= (at if sys_clock_at is None else sys_clock_at)
    return counter, sys_clock + is_after * int(sys_clock_jumps_s * SECOND)


def stretch(clock: np.ndarray, start: int, n_packets: int) -> np.ndarray:
    """The clock with some packets 1.2 ms apart instead of 33 us, as in lab files."""
    steps = np.diff(clock, prepend=clock[0])
    steps[start : start + n_packets] *= 36
    return clock[0] + np.cumsum(steps)


def test_sample_file_passes():
    assert len(open_rec(SAMPLE_REC).get_regressed_systime(0, None)) > 0


def test_error_says_where_and_how_far(fit):
    io = open_rec(SAMPLE_REC)
    counter = io.get_analogsignal_timestamps(0, None).astype(np.int64)
    sys_clock = io.get_sys_clock(0, None)
    middle = len(counter) // 2
    sys_clock = sys_clock + (np.arange(len(counter)) >= middle) * 60 * SECOND

    with pytest.raises(ValueError, match="#260") as error:
        fit(counter, sys_clock)

    message = str(error.value)
    assert "clocks.rec" in message
    # the line splits the 60 s step, so it is about 30 s off next to the step
    match = re.search(r"([0-9.]+) s off .* from packet (\d+), (\d+)% into", message)
    assert float(match[1]) == pytest.approx(30, abs=1)
    assert abs(int(match[2]) - middle) <= CLOCK_CHECK_PACKETS
    assert int(match[3]) in (49, 50)
    match = re.search(r"system clock jumps \+([0-9.]+) s after packet (\d+)", message)
    assert float(match[1]) == pytest.approx(60, abs=0.1)
    assert int(match[2]) == middle - 1


@pytest.mark.parametrize(
    "jumps, expected",
    [
        (
            {"sys_clock_jumps_s": 60},
            r"system clock jumps \+60\.0 s after packet 40959 while the Trodes "
            "counter goes on",
        ),
        (
            {"counter_jumps_s": 60},
            r"Trodes counter jumps \+60\.0 s after packet 40959 while the system "
            "clock goes on",
        ),
        (
            {"counter_jumps_s": 60, "sys_clock_jumps_s": 20},
            r"Both clocks jump after packet 40959, .* counter by \+60\.0 s and the "
            r"system clock by \+20\.0 s, 40\.0 s less\.",
        ),
        # as in 20260727_Marcus_10_s10.rec: one packet after the other
        (
            {
                "counter_jumps_s": 43.4,
                "sys_clock_jumps_s": 1.9,
                "sys_clock_at": MIDDLE - 1,
            },
            r"Both clocks jump after packet 40959, .* counter by \+43\.4 s and the "
            r"system clock by \+1\.9 s, 41\.5 s less\.",
        ),
    ],
)
def test_error_names_the_clock_that_jumps(fit, monkeypatch, jumps, expected):
    # in a recording of 3 s the line mostly follows a jump of the counter
    monkeypatch.setattr(packet_times, "MAX_CLOCK_FIT_ERROR_S", 0.1)
    counter, sys_clock = make_clocks(**jumps)
    # a packet far off on its own, as before some pauses, is not the jump
    sys_clock[N_PACKETS // 4] += 30 * SECOND

    with pytest.raises(ValueError) as error:
        fit(counter, sys_clock)

    assert re.search(expected, str(error.value)), error.value


@pytest.mark.parametrize("start", [N_PACKETS // 3, N_PACKETS - 3 * CLOCK_CHECK_PACKETS])
def test_different_rates_raise(fit, start):
    """In the middle of the file, and up to its end."""
    counter, sys_clock = make_clocks()
    with pytest.raises(ValueError, match="ran at different rates over a stretch"):
        fit(counter, stretch(sys_clock, start, 3 * CLOCK_CHECK_PACKETS))


@pytest.mark.parametrize("factor, raises", [(1.8, False), (2.2, True)])
def test_the_limit(fit, factor, raises):
    """The line is off by about half of a step."""
    clocks = make_clocks(sys_clock_jumps_s=factor * MAX_CLOCK_FIT_ERROR_S)
    if raises:
        with pytest.raises(ValueError, match="#260"):
            fit(*clocks)
    else:
        assert len(fit(*clocks)) == N_PACKETS


@pytest.mark.parametrize("n_packets", [N_PACKETS, N_PACKETS + 2, N_PACKETS + 1000])
def test_a_few_packets_far_off_pass(fit, n_packets):
    """At some pauses the packet before has the system clock from after it."""
    counter, sys_clock = make_clocks(n_packets=n_packets)
    # also the one in the middle of a stretch
    for packet in (2048, n_packets // 4, MIDDLE, MIDDLE + 1, -2, -1):
        sys_clock[packet] += 60 * SECOND
    assert len(fit(counter, sys_clock)) == n_packets


@pytest.mark.parametrize("rate", [0, -1, 0.4, 2.5])
def test_a_clock_that_does_not_run_with_the_other_raises(fit, rate):
    """It may stand still or run backward, and still be on a straight line."""
    counter, sys_clock = make_clocks()
    sys_clock = CREATED + (rate * (sys_clock - CREATED)).astype(np.int64)
    with pytest.raises(ValueError, match=rf"clock advances {rate * 2.73:.1f} s while"):
        fit(counter, sys_clock)


def test_a_sampling_rate_1_5_times_too_high_passes(fit, monkeypatch):
    """As in the header of some lab files (#237). The system clock is read once."""
    read_again = []
    read = SpikeGadgetsRawIO._sys_clock_column

    def read_and_note(io, start, stop):
        read_again.append((start, stop))
        return read(io, start, stop)

    monkeypatch.setattr(SpikeGadgetsRawIO, "_sys_clock_column", read_and_note)
    counter, sys_clock = make_clocks()
    sys_clock = CREATED + (sys_clock - CREATED) * 3 // 2
    times = fit(counter, sys_clock)
    np.testing.assert_allclose(times, sys_clock / SECOND, rtol=0, atol=1e-5)
    assert read_again == []


@pytest.mark.parametrize("n_packets", [1000, CLOCK_CHECK_PACKETS])
def test_a_step_in_a_very_short_file_raises(fit, n_packets):
    clocks = make_clocks(sys_clock_jumps_s=60, at=n_packets // 2, n_packets=n_packets)
    with pytest.raises(ValueError, match="#260"):
        fit(*clocks)


def test_a_step_in_the_only_stretch_raises(fit):
    n_packets = CLOCK_CHECK_PACKETS
    clocks = make_clocks(sys_clock_jumps_s=60, at=n_packets // 4, n_packets=n_packets)
    with pytest.raises(ValueError, match="s off the straight line .* Causes can be"):
        fit(*clocks)


def test_a_clock_that_stands_still_in_a_very_short_file_passes(fit):
    """The times are off by less than the limit."""
    counter, sys_clock = make_clocks(n_packets=1000)
    assert len(fit(counter, np.full_like(sys_clock, CREATED))) == 1000


def test_a_step_after_the_counter_wrapped_raises(fit):
    """Packets are found by their counter, which goes on past 2**32."""
    counter, sys_clock = make_clocks(sys_clock_jumps_s=60)
    counter += 2**32 - 1000 - N_PACKETS // 4
    with pytest.raises(ValueError, match=r"\+60\.0 s after packet 40959 while"):
        fit(counter, sys_clock)


@pytest.mark.parametrize("max_iterator_size", [30_000, 10**9])
@pytest.mark.parametrize("factor, warns", [(1.8, False), (2.2, True)])
def test_smaller_disagreement_is_logged_and_recorded(
    monkeypatch, tmp_path, caplog, max_iterator_size, factor, warns
):
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)
    path = tmp_path / "clocks.rec"
    jump_s = factor * WARN_CLOCK_FIT_ERROR_S
    write_rec_with_clocks(path, SAMPLE_REC, *make_clocks(sys_clock_jumps_s=jump_s))
    rec_dci = RecFileDataChunkIterator(
        [str(path)], stream_id="ECU_analog", is_analog=True, behavior_only=True
    )
    nwbfile = mock_NWBFile()

    with caplog.at_level(logging.WARNING, logger="convert"):
        add_sample_count(nwbfile, rec_dci)

    description = nwbfile.processing["sample_count"]["sample_count"].description
    assert description.startswith("acquisition system sample count")
    for text in (caplog.text, description):
        assert text.count("clocks.rec: The system clock is 10 ms off") == warns
        assert text.count(f"jumps +{jump_s * 1e3:.0f} ms after packet 40959") == warns
        if warns:
            # a bit less than the jump, as the line leans toward it
            interval_ms = int(re.search(r"intervals by (\d+) ms or more", text)[1])
            assert 0.85 * jump_s < interval_ms / 1e3 <= jump_s


def fit_warning(path, counter, sys_clock):
    """The warning about the clocks of a .rec file with these clocks."""
    write_rec_with_clocks(path, SAMPLE_REC, counter, sys_clock)
    io = SpikeGadgetsRawIO(filename=str(path))
    io.parse_header()
    io.fit_regressed_systime()
    return io.clock_warning


def test_a_small_jump_of_the_counter_is_told_from_one_of_the_system_clock(tmp_path):
    """As on SC127 20250923 04_r2, where the counter jumped by 22 ms while the
    camera and the system clock went on."""
    clocks = make_clocks(counter_jumps_s=0.03)
    warning = fit_warning(tmp_path / "clocks.rec", *clocks)
    assert "The Trodes counter jumps +30 ms after packet 40959 while" in warning


def test_a_small_disagreement_at_a_pause_is_given(tmp_path):
    """The pauses of the two clocks are the same but for some ms."""
    warning = fit_warning(tmp_path / "clocks.rec", *make_clocks(1, 1.04))
    assert "by +1.0 s and the system clock by +1.0 s, 40 ms more." in warning


def test_a_slow_drift_with_late_packets_is_not_called_a_jump(tmp_path):
    """The system clock of a packet is some ms late when the computer was busy,
    which is no jump. Here the clocks drift apart by 30 ms, and back."""
    counter, sys_clock = make_clocks()
    drift_s = 0.03 * np.abs(np.linspace(-1, 1, N_PACKETS))
    late_s = np.random.default_rng(0).choice([0, 0.003], N_PACKETS // 64).repeat(64)
    sys_clock += ((drift_s + np.resize(late_s, N_PACKETS)) * SECOND).astype(np.int64)
    warning = fit_warning(tmp_path / "clocks.rec", counter, sys_clock)
    assert "little by little" in warning
    assert "jumps" not in warning


def test_a_step_in_the_last_packets_raises(fit):
    n_packets = N_PACKETS + 3000  # not a whole number of checked stretches
    clocks = make_clocks(sys_clock_jumps_s=60, at=N_PACKETS + 100, n_packets=n_packets)
    with pytest.raises(ValueError) as error:
        fit(*clocks)
    assert f"from packet {N_PACKETS}," in str(error.value)
    assert f"+60.0 s after packet {N_PACKETS + 99} " in str(error.value)


@pytest.mark.parametrize("hours", [1, 25])
def test_a_pause_of_both_clocks_passes(fit, hours):
    counter, sys_clock = make_clocks(hours * 3600, hours * 3600)
    assert np.all(np.diff(fit(counter, sys_clock)) > 0)


@pytest.mark.parametrize("share_after, raises", [(0.1, False), (0.9, True)])
def test_a_long_pause_within_a_stretch(fit, share_after, raises):
    """Most packets of the stretch decide, on whichever side of the pause they are.

    The system clock gains 3 s in a first pause of 1 h, and the line follows it. In a
    second one, in the last stretch, it gains nothing, so the packets after it are
    some seconds off the line. By the sampling rate both sides look the same.
    """
    hour = 3600
    last_pause = N_PACKETS - int(share_after * CLOCK_CHECK_PACKETS)
    counter, sys_clock = make_clocks(hour, hour + 3)
    packet = np.arange(N_PACKETS)
    is_after = packet >= last_pause
    counter += is_after * hour * SAMPLING_RATE
    sys_clock += is_after * hour * SECOND
    # The clock drifts by 40 us on the larger side, from below to above the other
    # one, so the middle packet is on the other one.
    larger_side = packet[last_pause:] if raises else packet[-4096:last_pause]
    drift_ns = 10 * (larger_side - larger_side[len(larger_side) // 2])
    sys_clock[larger_side] += drift_ns

    if raises:
        with pytest.raises(ValueError, match=f"from packet {N_PACKETS - 4096},"):
            fit(counter, sys_clock)
    else:
        assert len(fit(counter, sys_clock)) == N_PACKETS


@pytest.mark.parametrize("max_iterator_size", [30_000, 10**9])
@pytest.mark.parametrize("options", [{}, {"keep_packet_headers": True}])
@pytest.mark.parametrize("fill_dropped", [False, True])
def test_every_iterator_raises(
    monkeypatch, tmp_path, max_iterator_size, options, fill_dropped
):
    """Also with files read in parts, with drops filled in, or with headers kept."""
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)
    counter, sys_clock = make_clocks(sys_clock_jumps_s=60)
    counter[100:] += 1  # a dropped packet
    path = tmp_path / "clocks.rec"
    write_rec_with_clocks(path, SAMPLE_REC, counter, sys_clock)
    # packets are numbered as in the file, without the one filled in
    with pytest.raises(ValueError, match=r"\+60\.0 s after packet 40959 while"):
        RecFileDataChunkIterator(
            [str(path)],
            stream_id="ECU_analog",
            is_analog=True,
            behavior_only=True,
            interpolate_dropped_packets=fill_dropped,
            **options,
        )


def test_file_is_not_read_again_when_the_clocks_agree(fit, monkeypatch):
    """The check needs one packet of each stretch, found while reading the clock."""

    def no_read(*args):
        raise AssertionError("the system clock was read again")

    monkeypatch.setattr(SpikeGadgetsRawIO, "_sys_clock_column", no_read)
    assert len(fit(*make_clocks())) == N_PACKETS
