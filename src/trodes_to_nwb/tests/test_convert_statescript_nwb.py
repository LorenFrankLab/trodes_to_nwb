"""Tests for adding parsed StateScript events to an NWB file."""

import logging
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from hdmf.common.table import DynamicTable
from nwbinspector import Importance, inspect_nwbfile
from pynwb import NWBHDF5IO

from trodes_to_nwb import convert_dios, convert_ephys, convert_yaml
from trodes_to_nwb.convert_statescript import StateScriptLogProcessor, add_statescript
from trodes_to_nwb.spike_gadgets_raw_io import (
    SpikeGadgetsRawIO,
    SpikeGadgetsRawIOPartial,
)
from trodes_to_nwb.tests.test_convert_rec_header import default_test_xml_tree
from trodes_to_nwb.tests.utils import data_path

SAMPLE_LOG = data_path / "20230622_sample_01_a1.stateScriptLog"
SAMPLE_REC = data_path / "20230622_sample_01_a1.rec"
SAMPLE_LOG_2 = data_path / "20230622_sample_02_a1.stateScriptLog"
SAMPLE_REC_2 = data_path / "20230622_sample_02_a1.rec"
SAMPLE_METADATA = data_path / "20230622_sample_metadata.yml"
PIN_COLUMNS = ["active_DIO_inputs", "active_DIO_outputs"]
SAMPLES_PER_MS = 30  # Trodes timestamp ticks per log ms, at any sampling rate


def _session_df(*epoch_files):
    """Session file-info table; each argument is (epoch, path)."""
    return pd.DataFrame(
        [
            {"epoch": epoch, "file_extension": path.suffix, "full_path": str(path)}
            for epoch, path in epoch_files
        ]
    )


def _rec_io(session_df):
    """Parsed readers of the session's .rec files, one per file (as
    RecFileDataChunkIterator.neo_io holds them for files that are not split)."""
    rec_paths = session_df.loc[session_df["file_extension"] == ".rec", "full_path"]
    neo_io = [SpikeGadgetsRawIO(filename=path) for path in rec_paths]
    for io in neo_io:
        io.parse_header()
    return neo_io


def _add_statescript(nwbfile, session_df):
    add_statescript(nwbfile, session_df, _rec_io(session_df))


def _empty_nwb():
    metadata, _ = convert_yaml.load_metadata(SAMPLE_METADATA, [])
    return convert_yaml.initialize_nwb(metadata, default_test_xml_tree())


def _nwb_with_dios():
    metadata, _ = convert_yaml.load_metadata(SAMPLE_METADATA, [])
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())
    convert_dios.add_dios(nwbfile, [str(SAMPLE_REC)], metadata)
    return nwbfile


def _sample_times(rec_path):
    """Trodes timestamps and NWB times of every sample of a .rec file, as used for
    its ephys timestamps (SysClock regression)."""
    io = SpikeGadgetsRawIO(filename=str(rec_path))
    io.parse_header()
    trodes_ts = io.get_analogsignal_timestamps(0, None).astype(np.int64)
    return trodes_ts, io.get_regressed_systime(0, None)


def _statescript_df(nwbfile):
    return nwbfile.processing["behavior"]["statescript_events"].to_dataframe()


# --- time mapping ------------------------------------------------------------


def test_add_statescript_maps_known_trodes_timestamps_exactly(tmp_path):
    """A log time of t ms is Trodes sample t * 30; it must get exactly the NWB
    time of that sample."""
    trodes_ts, sample_nwb_times = _sample_times(SAMPLE_REC)
    on_ms = np.flatnonzero(trodes_ts % SAMPLES_PER_MS == 0)
    picked = on_ms[[0, len(on_ms) // 3, len(on_ms) // 2, -1]]
    log_ms = trodes_ts[picked] // SAMPLES_PER_MS
    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_text("".join(f"{ms} UP 1\n" for ms in log_ms))

    nwbfile = _empty_nwb()
    _add_statescript(nwbfile, _session_df((1, log), (1, SAMPLE_REC)))

    table_df = _statescript_df(nwbfile)
    np.testing.assert_array_equal(table_df["trodes_timestamp"], log_ms)
    np.testing.assert_array_equal(table_df["timestamp_sync"], sample_nwb_times[picked])


def test_add_statescript_tick_factor_does_not_depend_on_sampling_rate(
    tmp_path, monkeypatch
):
    """Log ms map to Trodes timestamps x 30 even when the .rec header says
    20 kHz (real 20 kHz recordings fit x 30, not x 20). With a SysClock the
    mapping itself does not use the sampling rate, so the expected NWB times
    are those of the same samples as at 30 kHz."""
    trodes_ts, sample_nwb_times = _sample_times(SAMPLE_REC)
    picked = np.flatnonzero(trodes_ts % SAMPLES_PER_MS == 0)[[10, -10]]
    log_ms = trodes_ts[picked] // SAMPLES_PER_MS
    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_text("".join(f"{ms} UP 1\n" for ms in log_ms))

    parse_header = SpikeGadgetsRawIO.parse_header

    def parse_header_20khz(self):
        parse_header(self)
        self._sampling_rate = 20000.0

    monkeypatch.setattr(SpikeGadgetsRawIO, "parse_header", parse_header_20khz)
    nwbfile = _empty_nwb()
    _add_statescript(nwbfile, _session_df((1, log), (1, SAMPLE_REC)))

    np.testing.assert_array_equal(
        _statescript_df(nwbfile)["timestamp_sync"], sample_nwb_times[picked]
    )


def test_add_statescript_times_match_recorded_dio_events():
    """On the real sample, the StateScript UP/DOWN events of port 2 coincide with
    the Din2 changes recorded in the .rec (the ECU logs them ~1 ms before the
    change reaches the recording)."""
    nwbfile = _nwb_with_dios()
    _add_statescript(nwbfile, _session_df((1, SAMPLE_LOG), (1, SAMPLE_REC)))

    table_df = _statescript_df(nwbfile)
    port_events = table_df[
        (table_df["type"] == "ts_str_int") & table_df["text"].isin(["UP", "DOWN"])
    ]
    assert len(port_events) == 33
    din2 = nwbfile.processing["behavior"]["behavioral_events"]["Light_2"]  # Din2
    din2_times = np.asarray(din2.timestamps[1:])  # first entry is the initial state
    times = port_events["timestamp_sync"].to_numpy()
    nearest = din2_times[
        np.argmin(np.abs(times[:, None] - din2_times[None, :]), axis=1)
    ]
    residual = times - nearest
    assert np.max(np.abs(residual)) < 0.0025
    assert np.median(np.abs(residual)) < 0.0015


def test_add_statescript_split_epoch_uses_each_files_mapping(tmp_path):
    """An epoch split across two .rec files: a log time is mapped by the file that
    recorded it; times before, between and after the files are mapped by the
    nearest file."""
    ts_a, nwb_a = _sample_times(SAMPLE_REC)
    ts_b, nwb_b = _sample_times(SAMPLE_REC_2)
    i_a = np.flatnonzero(ts_a % SAMPLES_PER_MS == 0)[100]
    i_b = np.flatnonzero(ts_b % SAMPLES_PER_MS == 0)[100]
    first_a_ms, last_a_ms = ts_a[0] // 30, ts_a[-1] // 30
    first_b_ms, last_b_ms = ts_b[0] // 30, ts_b[-1] // 30
    log_ms = np.array(
        [
            first_a_ms - 500,  # before file A
            ts_a[i_a] // SAMPLES_PER_MS,  # recorded in file A
            last_a_ms + 10,  # gap, nearer A
            first_b_ms - 10,  # gap, nearer B
            ts_b[i_b] // SAMPLES_PER_MS,  # recorded in file B
            last_b_ms + 20,  # after file B
        ]
    )
    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_text("".join(f"{ms} 1 0\n" for ms in log_ms))

    nwbfile = _empty_nwb()
    _add_statescript(nwbfile, _session_df((1, log), (1, SAMPLE_REC), (1, SAMPLE_REC_2)))
    times = _statescript_df(nwbfile)["timestamp_sync"].to_numpy()

    io_a = SpikeGadgetsRawIO(filename=str(SAMPLE_REC))
    io_a.parse_header()
    io_b = SpikeGadgetsRawIO(filename=str(SAMPLE_REC_2))
    io_b.parse_header()
    expected = np.concatenate(
        [
            io_a.trodes_timestamps_to_systime(log_ms[:3] * SAMPLES_PER_MS),
            io_b.trodes_timestamps_to_systime(log_ms[3:] * SAMPLES_PER_MS),
        ]
    )
    np.testing.assert_array_equal(times, expected)
    assert times[1] == nwb_a[i_a]
    assert times[4] == nwb_b[i_b]
    assert np.all(np.diff(times) > 0)


def test_add_statescript_events_after_recording_end_are_extrapolated():
    """The real epoch-2 log ends 15 ms after its .rec does; those events still
    get finite times past the last recorded sample."""
    nwbfile = _empty_nwb()
    _add_statescript(nwbfile, _session_df((2, SAMPLE_LOG_2), (2, SAMPLE_REC_2)))
    table_df = _statescript_df(nwbfile)
    _, sample_nwb_times = _sample_times(SAMPLE_REC_2)
    assert np.isfinite(table_df["timestamp_sync"]).all()
    assert table_df["timestamp_sync"].iloc[-1] > sample_nwb_times[-1]


def test_add_statescript_extrapolates_far_outside_the_recording(tmp_path):
    """Events far before (and after) the recorded range, as in a log written in
    standalone mode, use the file's linear mapping, as long as some event lies
    inside the range."""
    trodes_ts, sample_nwb_times = _sample_times(SAMPLE_REC)
    inside = np.flatnonzero(trodes_ts % SAMPLES_PER_MS == 0)[100]
    inside_ms = trodes_ts[inside] // SAMPLES_PER_MS
    first_ms = int(trodes_ts[0]) // SAMPLES_PER_MS
    last_ms = int(trodes_ts[-1]) // SAMPLES_PER_MS
    log_ms = np.array([first_ms - 600_000, inside_ms, last_ms + 120_000])
    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_text("".join(f"{ms} UP 1\n" for ms in log_ms))

    nwbfile = _empty_nwb()
    _add_statescript(nwbfile, _session_df((1, log), (1, SAMPLE_REC)))
    times = _statescript_df(nwbfile)["timestamp_sync"].to_numpy()

    io = SpikeGadgetsRawIO(filename=str(SAMPLE_REC))
    io.parse_header()
    np.testing.assert_array_equal(
        times, io.trodes_timestamps_to_systime(log_ms * SAMPLES_PER_MS)
    )
    assert times[1] == sample_nwb_times[inside]
    assert times[0] < sample_nwb_times[0] - 599
    assert times[2] > sample_nwb_times[-1] + 119


@pytest.mark.parametrize("side", ["before", "after"])
def test_add_statescript_no_event_inside_recording_raises(tmp_path, side):
    """A log with no event inside its epoch's recorded range is paired with the
    wrong recording (or another clock origin) and raises, naming the log."""
    trodes_ts, _ = _sample_times(SAMPLE_REC)
    first_ms = int(trodes_ts[0]) // SAMPLES_PER_MS
    last_ms = int(trodes_ts[-1]) // SAMPLES_PER_MS
    base = first_ms - 100_000 if side == "before" else last_ms + 100_000
    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_text(f"{base} UP 1\n{base + 10} 1 0\n")
    with pytest.raises(ValueError, match=log.name):
        _add_statescript(_empty_nwb(), _session_df((1, log), (1, SAMPLE_REC)))


def test_add_statescript_leaves_out_log_of_epoch_without_rec(caplog):
    """Without a .rec file in its epoch, a log's times cannot be mapped to NWB
    time. It is left out with a warning that names it; other epochs' logs are
    still added."""
    nwbfile = _empty_nwb()
    with caplog.at_level(logging.WARNING, logger="convert"):
        _add_statescript(
            nwbfile,
            _session_df((1, SAMPLE_LOG), (2, SAMPLE_LOG_2), (2, SAMPLE_REC_2)),
        )
    table = nwbfile.processing["behavior"]["statescript_events"]
    assert set(table["epoch"].data) == {2}
    (warning,) = [r.getMessage() for r in caplog.records]
    assert str(SAMPLE_LOG) in warning
    assert "no .rec file" in warning


# --- writer ------------------------------------------------------------------


def test_add_statescript_builds_table():
    nwbfile = _empty_nwb()
    _add_statescript(nwbfile, _session_df((1, SAMPLE_LOG), (1, SAMPLE_REC)))

    assert "behavior" in nwbfile.processing
    table = nwbfile.processing["behavior"]["statescript_events"]
    assert isinstance(table, DynamicTable)

    n_expected = len(
        StateScriptLogProcessor.from_file(SAMPLE_LOG).get_events_dataframe()
    )
    assert len(table) == n_expected

    for column in (
        "epoch",
        "trodes_timestamp",
        "trodes_timestamp_sec",
        "timestamp_sync",
        "type",
        "active_DIO_inputs",
        "active_DIO_outputs",
    ):
        assert column in table.colnames

    table_df = table.to_dataframe()
    assert set(table_df["epoch"]) == {1}
    assert np.isfinite(table_df["timestamp_sync"]).all()


def test_add_statescript_persists_to_nwb(tmp_path):
    """The table (with ragged DIO columns) survives a write/read round-trip."""
    nwbfile = _nwb_with_dios()
    _add_statescript(nwbfile, _session_df((1, SAMPLE_LOG), (1, SAMPLE_REC)))

    nwb_path = tmp_path / "statescript_roundtrip.nwb"
    with NWBHDF5IO(nwb_path, mode="w") as io:
        io.write(nwbfile)
    with NWBHDF5IO(nwb_path, mode="r") as io:
        read_nwb = io.read()
        table = read_nwb.processing["behavior"]["statescript_events"]
        table_df = table.to_dataframe()
        assert len(table_df) > 0
        # ragged column round-trips as per-row lists/arrays
        a_row = table_df.iloc[0]
        assert hasattr(a_row["active_DIO_inputs"], "__len__")


def test_add_statescript_no_log_is_noop():
    nwbfile = _empty_nwb()
    _add_statescript(nwbfile, _session_df((1, SAMPLE_REC)))
    assert "behavior" not in nwbfile.processing


def test_add_statescript_multi_epoch():
    """Two epochs are concatenated into one table with a correct epoch column."""
    nwbfile = _empty_nwb()
    _add_statescript(
        nwbfile,
        _session_df(
            (1, SAMPLE_LOG), (1, SAMPLE_REC), (2, SAMPLE_LOG_2), (2, SAMPLE_REC_2)
        ),
    )

    table_df = _statescript_df(nwbfile)
    assert set(table_df["epoch"]) == {1, 2}
    n1 = len(StateScriptLogProcessor.from_file(SAMPLE_LOG).get_events_dataframe())
    n2 = len(StateScriptLogProcessor.from_file(SAMPLE_LOG_2).get_events_dataframe())
    assert len(table_df) == n1 + n2
    # epoch-1 rows precede epoch-2 rows (concatenation order preserved)
    assert np.all(np.diff(table_df["epoch"].to_numpy()) >= 0)
    assert np.isfinite(table_df["timestamp_sync"]).all()


def test_add_statescript_comment_only_log_adds_no_rows(tmp_path):
    """A log with only comments and blank lines is valid (a script was loaded but
    no event happened): its epoch adds no rows and the conversion goes on."""
    empty_log = tmp_path / "20230622_sample_09_a1.stateScriptLog"
    empty_log.write_text("# only a comment\n\n# another comment\n")

    nwbfile = _nwb_with_dios()
    _add_statescript(
        nwbfile, _session_df((1, SAMPLE_LOG), (1, SAMPLE_REC), (9, empty_log))
    )

    table_df = _statescript_df(nwbfile)
    assert set(table_df["epoch"]) == {1}


def test_add_statescript_unreadable_file_raises():
    """A log that cannot be read stops the conversion, naming the file."""
    missing = "/nonexistent/20230622_sample_09_a1.stateScriptLog"
    session_df = pd.DataFrame(
        [
            {
                "epoch": 1,
                "file_extension": ".stateScriptLog",
                "full_path": str(SAMPLE_LOG),
            },
            {"epoch": 1, "file_extension": ".rec", "full_path": str(SAMPLE_REC)},
            {"epoch": 9, "file_extension": ".stateScriptLog", "full_path": missing},
        ]
    )
    with pytest.raises(FileNotFoundError, match=missing):
        _add_statescript(_nwb_with_dios(), session_df)


@pytest.mark.parametrize(
    "state_line, pin_columns",
    [
        ("", []),
        ("{ms} 0 0\n", []),
        ("{ms} 2 0\n", ["active_DIO_inputs"]),
        ("{ms} 0 2\n", ["active_DIO_outputs"]),
    ],
)
def test_add_statescript_leaves_out_pin_columns_without_pins(
    tmp_path, state_line, pin_columns
):
    """A column of pin numbers without any pin would be an empty dataset, on
    which three NWB Inspector checks stop with an IndexError."""
    ms = _sample_times(SAMPLE_REC)[0][0] // SAMPLES_PER_MS + 1
    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_text(f"{ms} UP 1\n" + state_line.format(ms=ms + 1) + f"{ms + 2} DOWN 1\n")
    nwbfile = _empty_nwb()
    _add_statescript(nwbfile, _session_df((1, log), (1, SAMPLE_REC)))

    nwb_path = tmp_path / "statescript.nwb"
    with NWBHDF5IO(nwb_path, "w") as io:
        io.write(nwbfile)
    with NWBHDF5IO(nwb_path, "r") as io:
        table = io.read().processing["behavior"]["statescript_events"]
        table_df = table.to_dataframe()
    assert [c for c in table_df if c in PIN_COLUMNS] == pin_columns
    for column in pin_columns:
        assert [list(pins) for pins in table_df[column]] == [[], [2], []]
    errors = [
        message.check_function_name
        for message in inspect_nwbfile(nwbfile_path=nwb_path)
        if message.importance is Importance.ERROR
    ]
    assert errors == []


def test_add_statescript_drops_isolated_garbage_line(tmp_path):
    """An isolated out-of-sequence line is dropped; the other events convert."""
    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_text(
        "1722349 DOWN 2\n1722349 0 4\n3288466688 0 128\n1722379 UP 2\n1722379 2 4\n"
    )
    nwbfile = _empty_nwb()
    _add_statescript(nwbfile, _session_df((1, log), (1, SAMPLE_REC)))
    table_df = _statescript_df(nwbfile)
    assert table_df["line_num"].tolist() == [1, 2, 4, 5]
    assert np.isfinite(table_df["timestamp_sync"]).all()


def _parse_header_without_sysclock(self, parse_header=SpikeGadgetsRawIO.parse_header):
    parse_header(self)
    self.sysClock_byte = False


@pytest.mark.parametrize("sysclock", [True, False])
def test_add_statescript_file_split_into_partial_readers(
    tmp_path, monkeypatch, caplog, sysclock
):
    """A .rec file larger than MAXIMUM_ITERATOR_SIZE reaches add_statescript as
    several SpikeGadgetsRawIOPartial readers. Its events get the same times as
    with one reader: the header formula stays anchored at the file's first
    packet, and the recorded range spans all the partial readers."""
    trodes_ts, _ = _sample_times(SAMPLE_REC)
    if not sysclock:
        monkeypatch.setattr(
            SpikeGadgetsRawIO, "parse_header", _parse_header_without_sysclock
        )
    on_ms = np.flatnonzero(trodes_ts % SAMPLES_PER_MS == 0)
    first_ms, last_ms = trodes_ts[0] // 30, trodes_ts[-1] // 30
    log_ms = [
        first_ms - 1000,  # before the file
        trodes_ts[on_ms[10]] // SAMPLES_PER_MS,  # in the first partial reader
        trodes_ts[on_ms[len(on_ms) // 2]] // SAMPLES_PER_MS,  # in a middle one
        last_ms + 1000,  # after the file
    ]
    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_text("".join(f"{ms} UP 1\n" for ms in log_ms))
    session_df = _session_df((1, log), (1, SAMPLE_REC))

    with patch.object(convert_ephys, "MAXIMUM_ITERATOR_SIZE", 100_000):
        neo_io = convert_ephys.RecFileDataChunkIterator(
            [str(SAMPLE_REC)], interpolate_dropped_packets=False, stream_id="trodes"
        ).neo_io
    assert len(neo_io) == 4
    assert all(isinstance(io, SpikeGadgetsRawIOPartial) for io in neo_io)

    split_nwb = _empty_nwb()
    with caplog.at_level(logging.INFO, logger="convert"):
        add_statescript(split_nwb, session_df, neo_io)
    assert "2 of 4 events lie outside" in caplog.text
    whole_nwb = _empty_nwb()
    _add_statescript(whole_nwb, session_df)

    np.testing.assert_array_equal(
        _statescript_df(split_nwb)["timestamp_sync"],
        _statescript_df(whole_nwb)["timestamp_sync"],
    )


def test_add_statescript_keeps_literal_nan_text(tmp_path):
    """Event text that is literally 'nan' is stored as is, not as missing."""
    trodes_ts, _ = _sample_times(SAMPLE_REC)
    ms = int(trodes_ts[1000]) // SAMPLES_PER_MS
    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_text(f"{ms} nan 3\n{ms + 1} nan\n{ms + 2} 1 0\n")
    nwbfile = _empty_nwb()
    _add_statescript(nwbfile, _session_df((1, log), (1, SAMPLE_REC)))
    assert _statescript_df(nwbfile)["text"].tolist() == ["nan", "nan", ""]
