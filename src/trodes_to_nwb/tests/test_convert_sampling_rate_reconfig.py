"""A header reconfig file's samplingRate replaces a wrong .rec header rate (#237).

These tests convert the sample session after rewriting its .rec header to say
``samplingRate="20000"``; the data really run at 30 kHz. They check that the
conversion stops without a reconfig file, and that a reconfig file with the
correct rate puts every reader and every time in the NWB file on 30 kHz.
Without SysClock a reconfig rate that differs from the .rec header cannot be
verified, so it raises.
"""

from collections.abc import Callable
from pathlib import Path
import re

import numpy as np
from pynwb import NWBHDF5IO
import pytest

from trodes_to_nwb import convert_ephys
from trodes_to_nwb.convert import create_nwbs
from trodes_to_nwb.spike_gadgets_raw_io import (
    SpikeGadgetsRawIO,
    SpikeGadgetsRawIOPartial,
)
from trodes_to_nwb.tests.utils import data_path

TRUE_RATE = 30000.0
WRONG_RATE = 20000
EPOCH_PREFIXES = ["20230622_sample_01_a1", "20230622_sample_02_a1"]


def _split_rec(rec_path: Path) -> tuple[str, np.ndarray, int]:
    """Return the .rec header text, its packets and the SysClock byte offset."""
    io = SpikeGadgetsRawIO(str(rec_path))
    io.parse_header()
    header_lines = []
    with open(rec_path, "rb") as f:
        while not header_lines or b"</Configuration>" not in header_lines[-1]:
            header_lines.append(f.readline())
    header = b"".join(header_lines).decode()
    return header, np.asarray(io._raw_memmap), io.sysClock_byte


def _set_sampling_rate(header: str, rate: int | None) -> str:
    """Set (or, with None, remove) HardwareConfiguration samplingRate."""
    new = "" if rate is None else f' samplingRate="{rate}"'
    header, n = re.subn(r' samplingRate="\d+"', new, header, count=1)
    assert n == 1
    return header


def _make_session(
    tmp_path: Path, sys_clock: bool
) -> tuple[Path, Path, Callable[[int | None], Path]]:
    """Copy the sample session, with 20000 Hz written in its .rec headers.

    Without `sys_clock`, the SysClock device and bytes are removed from the
    .rec files.

    Returns
    -------
    session_dir : Path
        Folder to pass to `create_nwbs`.
    output_dir : Path
        Folder for the NWB file.
    write_reconfig : Callable[[int | None], Path]
        Writes a reconfig file (the sample header with the given samplingRate,
        or none) and returns its path.
    """
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (session_dir / "20230622_sample_metadata.yml").symlink_to(
        data_path / "20230622_sample_metadata.yml"
    )
    for prefix in EPOCH_PREFIXES:
        for file in data_path.glob(f"{prefix}*"):
            if file.suffix != ".rec":
                (session_dir / file.name).symlink_to(file)

        header, packets, sys_clock_byte = _split_rec(data_path / f"{prefix}.rec")
        if not sys_clock:
            header, n = re.subn(r"\s*<Device [^>]*name=\"SysClock\"/>", "", header)
            assert n == 1
            sys_clock_columns = np.arange(sys_clock_byte, sys_clock_byte + 8)
            packets = np.delete(packets, sys_clock_columns, axis=1)
        with open(session_dir / f"{prefix}.rec", "wb") as f:
            f.write(_set_sampling_rate(header, WRONG_RATE).encode())
            f.write(np.ascontiguousarray(packets).tobytes())

    def write_reconfig(rate: int | None) -> Path:
        path = tmp_path / f"reconfig_{rate}.trodesconf"
        path.write_text(_set_sampling_rate(header, rate))
        return path

    return session_dir, output_dir, write_reconfig


def _convert(session_dir: Path, output_dir: Path, reconfig: Path | None) -> Path:
    create_nwbs(
        path=session_dir,
        header_reconfig_path=reconfig,
        output_dir=str(output_dir),
        n_workers=1,
        fs_gui_dir=str(data_path),
    )
    return output_dir / "sample20230622.nwb"


def _assert_times_on_rate(nwb_path: Path, rate: float) -> None:
    """Every rec-derived time in the NWB file advances at `rate` counts per s."""
    with NWBHDF5IO(nwb_path, "r") as io:
        nwbfile = io.read()
        sample_count = nwbfile.processing["sample_count"]["sample_count"]
        counts = sample_count.data[:].astype(np.float64)
        times = sample_count.timestamps[:]
        # one segment per .rec file: the counter steps by 1 inside a file
        file_starts = np.flatnonzero(np.diff(counts) != 1) + 1
        assert len(file_starts) == len(EPOCH_PREFIXES) - 1
        segments = np.split(np.arange(len(counts)), file_starts)
        for segment, epoch_stop in zip(
            segments, nwbfile.epochs.stop_time[:], strict=True
        ):
            c, t = counts[segment], times[segment]
            slope = np.polyfit(c - c[0], t - t[0], 1)[0]
            assert 1 / slope == pytest.approx(rate, rel=1e-3)
            assert t[-1] - t[0] == pytest.approx((c[-1] - c[0]) / rate, rel=1e-3)
            assert epoch_stop == pytest.approx(t[-1], abs=0.01)

        ephys_times = nwbfile.acquisition["e-series"].timestamps[:]
        np.testing.assert_allclose(ephys_times, times, rtol=0, atol=1e-6)
        analog_times = nwbfile.processing["analog"]["analog"]["analog"].timestamps[:]
        np.testing.assert_allclose(analog_times, times, rtol=0, atol=1e-6)
        dio = nwbfile.processing["behavior"]["behavioral_events"].time_series
        assert len(dio) > 0
        for series in dio.values():
            dio_times = series.timestamps[:]
            # each DIO change time is one of the sample times
            index = np.clip(np.searchsorted(times, dio_times), 0, len(times) - 1)
            np.testing.assert_allclose(times[index], dio_times, rtol=0, atol=1e-6)


def test_wrong_header_rate_raises_without_reconfig(tmp_path):
    session_dir, output_dir, _ = _make_session(tmp_path, sys_clock=True)

    with pytest.raises(ValueError, match="header_reconfig_path") as err:
        _convert(session_dir, output_dir, reconfig=None)
    assert "sampling rate in use is 20000 Hz (from the .rec header)" in str(err.value)
    assert not (output_dir / "sample20230622.nwb").exists()


@pytest.mark.parametrize("reconfig_rate", [WRONG_RATE, 25000, None])
def test_reconfig_without_correct_rate_raises(tmp_path, reconfig_rate):
    """A still-wrong reconfig rate raises; no samplingRate keeps the .rec's 20000."""
    session_dir, output_dir, write_reconfig = _make_session(tmp_path, sys_clock=True)

    with pytest.raises(ValueError, match="header_reconfig_path") as err:
        _convert(session_dir, output_dir, write_reconfig(reconfig_rate))
    used = WRONG_RATE if reconfig_rate is None else reconfig_rate
    assert f"sampling rate in use is {used} Hz" in str(err.value)


def test_reconfig_rate_converts_on_correct_rate(tmp_path, monkeypatch):
    """Every reader built during conversion uses the reconfig rate.

    Small iterator splits make the chunk iterators build partial readers too.
    """
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", 100_000)
    readers = []
    for reader_class in (SpikeGadgetsRawIO, SpikeGadgetsRawIOPartial):
        init = reader_class.__init__

        def recording_init(self, *args, _init=init, **kwargs):
            _init(self, *args, **kwargs)
            readers.append(self)

        monkeypatch.setattr(reader_class, "__init__", recording_init)
    session_dir, output_dir, write_reconfig = _make_session(tmp_path, sys_clock=True)
    readers.clear()  # drop the readers used to build the session

    nwb_path = _convert(session_dir, output_dir, write_reconfig(int(TRUE_RATE)))

    # check_file_timing, the main iterator, add_raw_ephys, add_dios and
    # add_analog_data each read both files; the iterators also split them
    full_readers = [r for r in readers if type(r) is SpikeGadgetsRawIO]
    partial_readers = [r for r in readers if type(r) is SpikeGadgetsRawIOPartial]
    assert len(full_readers) == 5 * len(EPOCH_PREFIXES)
    assert len(partial_readers) > 0
    for reader in readers:
        assert reader._sampling_rate == TRUE_RATE
        assert reader._header_sampling_rate == WRONG_RATE
    _assert_times_on_rate(nwb_path, TRUE_RATE)
    with NWBHDF5IO(nwb_path, "r") as io:
        description = io.read().processing["sample_count"]["sample_count"].description
    assert "30000 Hz" in description and "20000 Hz" in description
    assert "reconfig" in description


def test_no_sys_clock_reconfig_rate_must_match_header(tmp_path):
    """Without SysClock a different reconfig rate cannot be verified, so it raises."""
    session_dir, output_dir, write_reconfig = _make_session(tmp_path, sys_clock=False)

    with pytest.raises(ValueError, match="without SysClock") as err:
        _convert(session_dir, output_dir, write_reconfig(int(TRUE_RATE)))
    message = str(err.value)
    assert f"{EPOCH_PREFIXES[0]}.rec" in message
    assert "30000 Hz" in message and "20000 Hz" in message
    assert not (output_dir / "sample20230622.nwb").exists()


@pytest.mark.parametrize("reconfig_rate", ["no_reconfig", WRONG_RATE, None])
def test_no_sys_clock_converts_on_header_rate(tmp_path, reconfig_rate):
    """Without SysClock, no reconfig, an equal rate or no samplingRate converts.

    Nothing can catch a wrong header here, so times use the header's rate.
    """
    session_dir, output_dir, write_reconfig = _make_session(tmp_path, sys_clock=False)
    reconfig = None if reconfig_rate == "no_reconfig" else write_reconfig(reconfig_rate)

    nwb_path = _convert(session_dir, output_dir, reconfig)

    _assert_times_on_rate(nwb_path, float(WRONG_RATE))
    with NWBHDF5IO(nwb_path, "r") as io:
        description = io.read().processing["sample_count"]["sample_count"].description
    assert description == "acquisition system sample count"
