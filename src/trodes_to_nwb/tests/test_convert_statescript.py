import os
import pathlib
import tempfile

import numpy as np
import pandas as pd
import pytest

from trodes_to_nwb.convert_statescript import (
    StateScriptLogProcessor,
    _active_dio_pins,
    _parse_int,
    parse_statescript_line,
)

# --- Fixtures ---


@pytest.fixture(scope="module")
def sample_log_content():
    """Provides sample log content for general testing."""
    return """# Test log started
76504 0 0
76566 center_poke
76566 65536 0
100078 counter_handlePoke = 1
100078 4 0
100559 LEFT_PORT 1
Executing trigger function 22
115030 center_poke
115030 65536 0
115040 0 0
# Test log ended
"""


@pytest.fixture(scope="module")
def empty_log_content():
    """Provides empty log content."""
    return ""


@pytest.fixture(scope="module")
def comment_only_log_content():
    """Provides log content with only comments and whitespace."""
    return """# Start
# Middle line

# End
"""


@pytest.fixture
def processor(sample_log_content):
    """Provides a processor instance initialized with standard sample content."""
    return StateScriptLogProcessor(sample_log_content, source_info="from string")


@pytest.fixture
def empty_processor(empty_log_content):
    """Provides a processor instance initialized with empty content."""
    return StateScriptLogProcessor(empty_log_content, source_info="empty string")


@pytest.fixture
def comment_only_processor(comment_only_log_content):
    """Provides a processor instance initialized with only comments."""
    return StateScriptLogProcessor(
        comment_only_log_content, source_info="comments only string"
    )


@pytest.fixture
def temp_log_file(sample_log_content):
    """Creates a temporary log file with standard content and yields its path."""
    with tempfile.NamedTemporaryFile(
        mode="w", delete=False, suffix=".stateScriptLog", encoding="utf-8"
    ) as tmp_file:
        tmp_file.write(sample_log_content)
        tmp_file_path = tmp_file.name
    yield pathlib.Path(tmp_file_path)
    os.remove(tmp_file_path)


# --- Tests for Level 0 Helpers ---


def test_parse_int():
    """Test the _parse_int helper function."""
    assert _parse_int("123") == 123
    assert _parse_int("-45") == -45
    assert _parse_int("0") == 0
    assert _parse_int("abc") is None
    assert _parse_int("12.3") is None
    assert _parse_int("") is None


@pytest.mark.parametrize(
    "mask, max_DIOs, expected",
    [
        (9, 8, [1, 4]),  # Binary 1001
        (0, 32, []),
        (None, 32, []),
        (pd.NA, 32, []),
        (1, 32, [1]),
        (65536, 32, [17]),  # 2^16
        (65535, 16, list(range(1, 17))),  # All 16 bits set
        (65535, 32, list(range(1, 17))),  # Check max_DIOs limit
        (2**40 + 2, 32, [2]),  # bits past max_DIOs are ignored
        (-1, 32, list(range(1, 33))),  # two's complement: every bit set
    ],
)
def test_active_dio_pins_single_mask(mask, max_DIOs, expected):
    pins, index = _active_dio_pins(pd.Series([mask], dtype="Int64"), max_DIOs)
    assert pins.tolist() == expected
    assert index.tolist() == [len(expected)]
    assert pins.dtype == index.dtype == np.int64


def test_active_dio_pins_ragged_rows():
    """Pins of several rows are concatenated, with each row's end offset."""
    masks = pd.Series([9, pd.NA, 0, 65536, 3], dtype="Int64")
    pins, index = _active_dio_pins(masks)
    assert pins.tolist() == [1, 4, 17, 1, 2]
    assert index.tolist() == [2, 2, 2, 3, 5]


# --- Tests for parse_statescript_line ---


@pytest.mark.parametrize(
    "line, expected",
    [
        ("8386500 0 0", {"type": "ts_int_int", "value1": 0, "value2": 0}),
        ("8386500 128 512", {"type": "ts_int_int", "value1": 128, "value2": 512}),
        ("123 456 789", {"type": "ts_int_int", "value1": 456, "value2": 789}),
        ("123 0", {"type": "unknown"}),  # integer alone after the timestamp
        ("123 abc 0", {"type": "ts_str_int", "text": "abc", "value": 0}),
        ("123 4.5 0", {"type": "ts_str_int", "text": "4.5", "value": 0}),
        ("8386500 DOWN 3", {"type": "ts_str_int", "text": "DOWN", "value": 3}),
        ("123 UP", {"type": "ts_str", "text": "UP"}),
        ("123 UP abc", {"type": "ts_str", "text": "UP abc"}),
        (
            "100078 counter_handlePoke = 1",
            {"type": "ts_str_equals_int", "text": "counter_handlePoke", "value": 1},
        ),
        # only a single word before '='
        (
            "3610855 total rewards = 70",
            {"type": "ts_str", "text": "total rewards = 70"},
        ),
        ("123 = 1", {"type": "ts_str_int", "text": "=", "value": 1}),
        ("123 text 1", {"type": "ts_str_int", "text": "text", "value": 1}),
        ("123 text 1 =", {"type": "ts_str", "text": "text 1 ="}),
        ("123 text = abc", {"type": "ts_str", "text": "text = abc"}),
        ("123 5 = 3", {"type": "ts_str_equals_int", "text": "5", "value": 3}),
        ("76566 center_poke", {"type": "ts_str", "text": "center_poke"}),
        (
            "1271815 some multi word event",
            {"type": "ts_str", "text": "some multi word event"},
        ),
        ("123", {"type": "unknown"}),  # timestamp alone
        ("123 456", {"type": "unknown"}),
        ("123 456 abc", {"type": "unknown"}),
        ("200 1 2 3", {"type": "unknown"}),  # integers, but not exactly two
    ],
)
def test_parse_statescript_line_event_formats(line, expected):
    """Each timestamped line maps to one format, with exactly these fields."""
    timestamp = int(line.split()[0]) if expected["type"] != "unknown" else None
    assert parse_statescript_line(line, line_num=7) == {
        "timestamp": timestamp,
        **expected,
        "raw_line": line,
        "line_num": 7,
    }


def test_parse_statescript_line_dispatching():
    """Test parse_statescript_line dispatching for various line types."""
    lines_expected = [
        ("8386500 0 0", "ts_int_int", 8386500),
        ("100559 LEFT_PORT 1", "ts_str_int", 100559),
        ("100078 counter_handlePoke = 1", "ts_str_equals_int", 100078),
        ("76566 center_poke", "ts_str", 76566),
        ("Executing trigger function 22", "controller_message", None),
        ("~~~", "controller_message", None),
        ("Error: statement not understood.", "controller_message", None),
        ("Error: no memory slots available", "controller_message", None),
        ("Variable not found", "controller_message", None),
        ("Syntax error: unexpected token", "controller_message", None),
        (
            "terminate called after throwing an instance of 'std::bad_alloc'",
            "controller_message",
            None,
        ),
        ("Variable not found here", "unknown", None),  # only the exact message
        ("Error:", "unknown", None),  # prefix needs its separator
        ("Error: bad\x00byte", "unknown", None),  # non-printable text
        ("garbage here", "unknown", None),
        ("12.5 UP 2", "unknown", None),  # timestamp not an integer
        ("-5 UP 2", "unknown", None),  # negative timestamp
        ("123", "unknown", None),  # timestamp alone
        ("200 1 2 3", "unknown", None),  # integers, but not exactly two
        ("# comment", "comment_or_empty", None),
        ("", "comment_or_empty", None),
        ("   ", "comment_or_empty", None),
        ("123 456 abc", "unknown", None),  # Doesn't fit ts_int_int/ts_str_int/ts_str
        ("123 abc def", "ts_str", 123),  # Fits ts_str
        # Precedence: ts_str_equals_int matches first
        ("456 text = 5", "ts_str_equals_int", 456),
        # Precedence: ts_int_int matches first
        ("8386500 128 512", "ts_int_int", 8386500),
        # Precedence: ts_str_int matches (str 'UP' is not int)
        ("90000 UP 10", "ts_str_int", 90000),
        # Precedence: ts_str matches (str 'some text' is not int)
        ("95000 some text here", "ts_str", 95000),
    ]

    for i, (line, expected_type, expected_ts) in enumerate(lines_expected):
        parsed = parse_statescript_line(line, line_num=i)
        assert parsed["type"] == expected_type, f"Line: {line}"
        assert parsed["raw_line"] == line.strip(), f"Line: {line}"
        assert parsed["line_num"] == i, f"Line: {line}"
        # Check timestamp presence/value based on type
        if expected_type not in ["unknown", "comment_or_empty", "controller_message"]:
            assert "timestamp" in parsed, f"Line: {line}"
            assert parsed["timestamp"] == expected_ts, f"Line: {line}"
        else:
            # Should explicitly contain timestamp: None for these types
            assert parsed.get("timestamp") is None, f"Line: {line}"


# --- Tests for StateScriptLogProcessor ---


def test_init_from_string(processor, sample_log_content):
    """Test initialization from string."""
    assert processor.log_content == sample_log_content
    assert processor.source_description == "from string"
    assert processor.raw_events == []


def test_init_from_file(temp_log_file, sample_log_content):
    """Test initialization from a file."""
    processor_file = StateScriptLogProcessor.from_file(temp_log_file)
    assert processor_file.log_content == sample_log_content
    assert processor_file.source_description.startswith("from file:")
    assert temp_log_file.name in processor_file.source_description


def test_init_from_file_not_found():
    """Test initialization from a non-existent file raises error."""
    with pytest.raises(FileNotFoundError):
        StateScriptLogProcessor.from_file("non_existent_file_qwerty.log")


def test_parse_raw_events(processor, sample_log_content):
    """Test parsing the raw log content into events."""
    events = processor.parse_raw_events()
    assert processor.raw_events is events  # Should store result internally
    assert isinstance(events, list)
    # Count lines in the fixture (includes comments, blanks if any)
    num_lines = len(sample_log_content.strip().splitlines())
    assert len(events) == num_lines

    # Check specific lines based on fixture content
    # Line 1: # Test log started
    assert events[0]["type"] == "comment_or_empty"
    assert events[0]["line_num"] == 1
    assert events[0]["timestamp"] is None
    # Line 2: 76504 0 0
    assert events[1]["type"] == "ts_int_int"
    assert events[1]["timestamp"] == 76504
    assert events[1]["value1"] == 0
    assert events[1]["line_num"] == 2
    assert events[1]["raw_line"] == "76504 0 0"
    # Line 8: controller message
    assert events[7]["type"] == "controller_message"
    assert events[7]["raw_line"] == "Executing trigger function 22"
    assert events[7]["line_num"] == 8
    assert events[7]["timestamp"] is None
    # Line 12: # Test log ended
    assert events[11]["type"] == "comment_or_empty"
    assert events[11]["line_num"] == 12
    assert events[11]["timestamp"] is None


def test_get_events_dataframe_defaults(processor):
    """Test default behavior: exclude non-event lines."""
    df = processor.get_events_dataframe()
    assert isinstance(df, pd.DataFrame)
    # Expected: 12 lines total - 2 comments - 1 controller message = 9 events
    assert len(df) == 9
    assert df.index.name == "line_num"  # Index should be line_num

    # --- Check Columns ---
    assert "raw_line" in df.columns
    assert "type" in df.columns
    assert "trodes_timestamp" in df.columns
    assert "trodes_timestamp_sec" in df.columns
    assert "text" in df.columns
    assert "value" in df.columns
    assert "active_DIO_inputs_bitmask" in df.columns
    assert "active_DIO_outputs_bitmask" in df.columns
    assert "active_DIO_inputs" in df.columns  # List column
    assert "active_DIO_outputs" in df.columns  # List column

    # --- Check Content and Types (spot check first few rows) ---
    # Row index corresponds to line_num
    # Line 2: 76504 0 0 (type: ts_int_int) -> line_num 2
    assert df.loc[2, "type"] == "ts_int_int"
    assert df.loc[2, "raw_line"] == "76504 0 0"
    assert df.loc[2, "trodes_timestamp"] == 76504
    assert df.loc[2, "trodes_timestamp_sec"] == pytest.approx(76.504)
    assert pd.isna(df.loc[2, "text"])
    assert pd.isna(df.loc[2, "value"])
    assert df.loc[2, "active_DIO_inputs_bitmask"] == 0
    assert df.loc[2, "active_DIO_outputs_bitmask"] == 0
    assert df.loc[2, "active_DIO_inputs"] == []
    assert df.loc[2, "active_DIO_outputs"] == []

    # Line 3: 76566 center_poke (type: ts_str) -> line_num 3
    assert df.loc[3, "type"] == "ts_str"
    assert df.loc[3, "trodes_timestamp"] == 76566
    assert df.loc[3, "text"] == "center_poke"
    assert pd.isna(df.loc[3, "value"])
    assert pd.isna(df.loc[3, "active_DIO_inputs_bitmask"])
    assert pd.isna(df.loc[3, "active_DIO_outputs_bitmask"])
    assert df.loc[3, "active_DIO_inputs"] == []  # Should be empty list from NA mask
    assert df.loc[3, "active_DIO_outputs"] == []  # Should be empty list from NA mask

    # Line 4: 76566 65536 0 (type: ts_int_int) -> line_num 4
    assert df.loc[4, "type"] == "ts_int_int"
    assert df.loc[4, "trodes_timestamp"] == 76566
    assert df.loc[4, "active_DIO_inputs_bitmask"] == 65536  # DIO 17
    assert df.loc[4, "active_DIO_outputs_bitmask"] == 0
    assert df.loc[4, "active_DIO_inputs"] == [17]  # Check interpretation
    assert df.loc[4, "active_DIO_outputs"] == []

    # Line 5: 100078 counter_handlePoke = 1 (type: ts_str_equals_int) -> line_num 5
    assert df.loc[5, "type"] == "ts_str_equals_int"
    assert df.loc[5, "trodes_timestamp"] == 100078
    assert df.loc[5, "text"] == "counter_handlePoke"
    assert df.loc[5, "value"] == 1
    assert pd.isna(df.loc[5, "active_DIO_inputs_bitmask"])

    # Line 7: 100559 LEFT_PORT 1 (type: ts_str_int) -> line_num 7
    assert df.loc[7, "type"] == "ts_str_int"
    assert df.loc[7, "trodes_timestamp"] == 100559
    assert df.loc[7, "text"] == "LEFT_PORT"
    assert df.loc[7, "value"] == 1
    assert pd.isna(df.loc[7, "active_DIO_inputs_bitmask"])

    # --- Check Dtypes ---
    assert df["trodes_timestamp"].dtype == pd.Int64Dtype()  # Nullable int
    assert df["trodes_timestamp_sec"].dtype == "float64"
    assert df["text"].dtype == "object"  # String/mixed
    assert df["value"].dtype == pd.Int64Dtype()
    assert df["active_DIO_inputs_bitmask"].dtype == pd.Int64Dtype()
    assert df["active_DIO_outputs_bitmask"].dtype == pd.Int64Dtype()
    assert df["active_DIO_inputs"].dtype == "object"  # List type
    assert df["active_DIO_outputs"].dtype == "object"  # List type


def test_get_events_dataframe_include_all(processor, sample_log_content):
    """Test including non-event lines."""
    df = processor.get_events_dataframe(exclude_non_events=False)
    assert isinstance(df, pd.DataFrame)
    num_lines = len(sample_log_content.strip().splitlines())
    assert len(df) == num_lines  # All lines included (12)
    assert df.index.name == "line_num"

    # Check specific lines
    # Line 1: Comment
    assert df.loc[1, "type"] == "comment_or_empty"
    assert df.loc[1, "raw_line"] == "# Test log started"
    assert pd.isna(df.loc[1, "trodes_timestamp"])  # Should be NA (Int64Dtype)
    assert np.isnan(df.loc[1, "trodes_timestamp_sec"])  # Should be NaN (float)
    assert pd.isna(df.loc[1, "text"])  # Should be NA
    assert df.loc[1, "active_DIO_inputs"] == []  # Should be empty list for comment

    # Line 8: controller message
    assert df.loc[8, "type"] == "controller_message"
    assert df.loc[8, "raw_line"] == "Executing trigger function 22"
    assert pd.isna(df.loc[8, "trodes_timestamp"])
    assert np.isnan(df.loc[8, "trodes_timestamp_sec"])
    assert pd.isna(df.loc[8, "text"])
    assert df.loc[8, "active_DIO_inputs"] == []

    # Line 12: Comment
    assert df.loc[12, "type"] == "comment_or_empty"
    assert df.loc[12, "raw_line"] == "# Test log ended"
    assert pd.isna(df.loc[12, "trodes_timestamp"])

    # Check a valid line still looks right
    assert df.loc[2, "type"] == "ts_int_int"
    assert df.loc[2, "trodes_timestamp"] == 76504


def test_empty_log(empty_processor):
    """Test processing an empty log file."""
    events = empty_processor.parse_raw_events()
    assert events == []
    df = empty_processor.get_events_dataframe()
    assert isinstance(df, pd.DataFrame)
    assert df.empty
    # An empty dataframe doesn't have an index name set
    assert df.index.name is None


def test_comment_only_log(comment_only_processor):
    """Test processing a log file with only comments/whitespace."""
    events = comment_only_processor.parse_raw_events()
    assert len(events) == 4  # 4 lines in the fixture
    assert all(e["type"] == "comment_or_empty" for e in events)
    assert all(e["timestamp"] is None for e in events)

    # Default: exclude comments -> empty DataFrame
    df_excluded = comment_only_processor.get_events_dataframe()
    assert isinstance(df_excluded, pd.DataFrame)
    assert df_excluded.empty
    assert df_excluded.index.name is None

    # Include comments -> DataFrame with only comment entries
    df_included = comment_only_processor.get_events_dataframe(exclude_non_events=False)
    assert isinstance(df_included, pd.DataFrame)
    assert len(df_included) == 4
    assert df_included.index.name == "line_num"
    assert all(df_included["type"] == "comment_or_empty")
    assert df_included["trodes_timestamp"].isna().all()
    assert df_included["trodes_timestamp_sec"].isna().all()


def test_from_file_drops_non_utf8_line_with_warning(tmp_path, caplog):
    """A line that is not UTF-8 is dropped with a warning naming the file and
    line; its bytes never reach the table, and the other events are kept."""
    import logging

    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_bytes(b"# ok\n100 UP 1\n150 caf\xe9 2\n200 DOWN 1\n")
    with caplog.at_level(logging.WARNING, logger="convert"):
        df = StateScriptLogProcessor.from_file(log).get_events_dataframe()
    assert df.index.tolist() == [2, 4]
    assert str(log) in caplog.text
    assert "[3]" in caplog.text


def test_from_file_drops_embedded_file_and_nul_lines(tmp_path, caplog):
    """Bytes of a file Trodes embedded after a ``#<name>`` comment (not UTF-8,
    with control characters and bare line breaks), and a final line of NUL
    bytes, are dropped with one warning; the events are kept."""
    import logging

    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_bytes(
        b"#<Beep.wav>\n#RIFF\xce\xe8\x00\x00WAVE\n#\x00\x0b\x00\x07\r\x0c\x01"
        b"\x00\n#% script\n100 UP 1\r\n101 0 8\r\n102 0 0\r\n103 UP 2\r\n\x00\n"
    )
    with caplog.at_level(logging.WARNING, logger="convert"):
        df = StateScriptLogProcessor.from_file(log).get_events_dataframe()
    assert df["trodes_timestamp"].tolist() == [100, 101, 102, 103]
    assert caplog.text.count("dropping") == 1
    assert "3 line(s)" in caplog.text


def test_from_file_mostly_invalid_raises(tmp_path):
    """A log whose lines are mostly not UTF-8 is unreadable: it raises naming
    the file instead of keeping the few lines that parse by chance."""
    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_bytes(b"\xd5\xe2\n\xb5|:\n100 1 0\n\x93\t\xe5\n")
    with pytest.raises(ValueError, match="unreadable: 3 of its 4 lines") as excinfo:
        StateScriptLogProcessor.from_file(log).get_events_dataframe()
    assert str(log) in str(excinfo.value)


def test_text_nan_is_kept_as_text():
    """An event whose text is literally 'nan' keeps it; only absent text is NA."""
    df = StateScriptLogProcessor("100 nan 3\n101 nan\n102 1 0\n").get_events_dataframe()
    assert df["text"].tolist()[:2] == ["nan", "nan"]
    assert df.loc[3, "text"] is pd.NA


def test_from_file_keeps_utf8_text(tmp_path):
    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_bytes("100 café 2\n".encode())
    df = StateScriptLogProcessor.from_file(log).get_events_dataframe()
    assert df["text"].tolist() == ["café"]


@pytest.mark.parametrize(
    "bad_line", ["garbage line here", "12.5 UP 2", "200 1 2 3", "-5 UP 2", "123"]
)
def test_malformed_line_raises_naming_file_and_line(tmp_path, bad_line):
    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_text(f"# script\n100 UP 1\n{bad_line}\n300 DOWN 1\n")
    with pytest.raises(ValueError) as excinfo:
        StateScriptLogProcessor.from_file(log).get_events_dataframe()
    message = str(excinfo.value)
    assert str(log) in message
    assert "line 3" in message
    assert repr(bad_line) in message


def test_controller_messages_and_comments_are_accepted():
    """Lines Trodes writes that are not events (script echo, controller
    messages, blank lines) are accepted and produce no rows."""
    processor = StateScriptLogProcessor(
        "#<wTrack0.sc>\n#% comment\n\n1753533 UP 2\r\n~~~\r\n"
        "Executing trigger function 22\n1753558 animal = 0\n"
    )
    df = processor.get_events_dataframe()
    assert df.index.tolist() == [4, 7]
    assert df["type"].tolist() == ["ts_str_int", "ts_str_equals_int"]


@pytest.mark.parametrize("cut_line", ["7625", "3922512 0", "6339764"])
def test_from_file_drops_incomplete_final_line(tmp_path, caplog, cut_line):
    """A file that does not end with a line terminator was cut mid-record: its
    final line is dropped with a warning (``7625`` would otherwise parse as a
    valid but wrong time)."""
    import logging

    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_bytes(b"# script\r\n7625000 UP 1\r\n7625010 1 0\r\n" + cut_line.encode())
    with caplog.at_level(logging.WARNING, logger="convert"):
        df = StateScriptLogProcessor.from_file(log).get_events_dataframe()
    assert df["trodes_timestamp"].tolist() == [7625000, 7625010]
    assert str(log) in caplog.text
    assert repr(cut_line) in caplog.text


@pytest.mark.parametrize("fragment", [" 0 8", "0", " 8"])
def test_cut_off_first_record_is_dropped(tmp_path, caplog, fragment):
    """The first record after the script echo, cut off when logging began (no
    timestamp), is dropped with a warning naming the file, line and text."""
    import logging

    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_bytes(
        b"#callback portin[8] down\r\n#end;\r\n#\r\n"
        + fragment.encode()
        + b"\r\n2639217 0 0\r\n2639220 0 8\r\n"
    )
    with caplog.at_level(logging.WARNING, logger="convert"):
        df = StateScriptLogProcessor.from_file(log).get_events_dataframe()
    assert df["trodes_timestamp"].tolist() == [2639217, 2639220]
    assert str(log) in caplog.text
    assert "line 4" in caplog.text
    assert repr(fragment.strip()) in caplog.text


@pytest.mark.parametrize("bad_line", ["garbage line here", "12.5 UP 2"])
def test_malformed_first_record_raises(tmp_path, bad_line):
    """Only a first record of bare integers is taken as cut off; any other
    malformed first line raises."""
    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_text(f"# script\n{bad_line}\n100 1 0\n")
    with pytest.raises(ValueError, match="line 2"):
        StateScriptLogProcessor.from_file(log).get_events_dataframe()


def test_line_without_timestamp_after_first_record_raises(tmp_path):
    """A complete line without a timestamp after the first record is neither a
    truncation nor a cut-off start: it raises."""
    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_bytes(b"# script\n100 1 0\n 0 8\n200 1 0\n")
    with pytest.raises(ValueError, match="line 3"):
        StateScriptLogProcessor.from_file(log).get_events_dataframe()


@pytest.mark.parametrize(
    "message",
    [
        "Line text: totalPokes = 2 ",
        "Line text: disp('CUED ARM VISITS 3')",
        "Line text: ] down",
        "Variable not found: 3'",
        "  what():  std::bad_alloc",
        "Available slots left in memory",
        "  Blocks: 27",
        "  Integer operater commands: 254",
    ],
)
def test_controller_message_continuations_are_accepted(message):
    """Lines that continue a controller message (from real logs) are not events
    and produce no rows."""
    processor = StateScriptLogProcessor(
        f"100 UP 1\r\nVariable not found\r\n{message}\r\n~~~\r\n200 DOWN 1\r\n"
    )
    df = processor.get_events_dataframe()
    assert df.index.tolist() == [1, 5]
    assert processor.raw_events[2]["type"] == "controller_message"


@pytest.mark.parametrize("position", ["middle", "second_to_last"])
def test_isolated_out_of_sequence_line_is_dropped(caplog, position):
    """A garbage time between two in-sequence neighbours is dropped with a
    warning; the other events (including small back-steps) are kept."""
    import logging

    lines = ["267400 UP 1", "267405 1 0", "267402 counter = 3", "267458 0 0"]
    garbage = "3288466688 0 128"
    at = 2 if position == "middle" else len(lines) - 1
    lines.insert(at, garbage)
    processor = StateScriptLogProcessor("\n".join(lines) + "\n", "from string")
    with caplog.at_level(logging.WARNING, logger="convert"):
        df = processor.get_events_dataframe()
    assert df["trodes_timestamp"].tolist() == [267400, 267405, 267402, 267458]
    assert garbage not in df["raw_line"].tolist()
    assert f"line {at + 1}" in caplog.text
    assert repr(garbage) in caplog.text


@pytest.mark.parametrize(
    "lines",
    [
        # first record (lab logs: line 364 after the script echo)
        ["3288466688 0 128", "267458 0 0", "280595 0 1024"],
        # across a pause longer than 1 s
        ["836517 0 0", "2348942592 1 32", "838407 0 32", "838601 0 0"],
    ],
)
def test_impossible_time_is_dropped(caplog, lines):
    """A time past 2**32 / 30 ms cannot be written by the controller: the line
    is dropped with a warning wherever it is."""
    import logging

    with caplog.at_level(logging.WARNING, logger="convert"):
        df = StateScriptLogProcessor("\r\n".join(lines) + "\r\n").get_events_dataframe()
    kept = [
        int(line.split()[0]) for line in lines if int(line.split()[0]) < 2**32 // 30
    ]
    assert df["trodes_timestamp"].tolist() == kept
    assert "past the largest possible log time" in caplog.text


def test_time_drop_that_stays_low_raises():
    """A drop of ~2**32/30 ms that stays low (a counter wrap) is not an isolated
    outlier and raises, naming both lines and times."""
    log = "143165540 UP 1\n143165547 1 0\n19 DOWN 1\n25 0 0\n"
    with pytest.raises(ValueError) as excinfo:
        StateScriptLogProcessor(log, "from string").get_events_dataframe()
    message = str(excinfo.value)
    assert "143165547 ms (line 2)" in message
    assert "19 ms (line 3)" in message
    assert "#169" in message


def test_forward_jumps_and_small_back_steps_are_kept():
    log = "1000 UP 1\n1003 1 0\n998 DOWN 1\n500000 UP 1\n500010 1 0\n"
    df = StateScriptLogProcessor(log, "from string").get_events_dataframe()
    assert df["trodes_timestamp"].tolist() == [1000, 1003, 998, 500000, 500010]
