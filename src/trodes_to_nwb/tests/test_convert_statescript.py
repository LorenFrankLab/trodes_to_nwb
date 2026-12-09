import os
import pathlib
import tempfile

import numpy as np
import pandas as pd
import pytest

from trodes_to_nwb.convert_statescript import (
    StateScriptLogProcessor,
    _interpret_DIO_mask,
    _parse_int,
    parse_statescript_line,
    parse_ts_int_int,
    parse_ts_str,
    parse_ts_str_equals_int,
    parse_ts_str_int,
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


def test_interpret_dio_mask():
    """Test the _interpret_DIO_mask function."""
    assert _interpret_DIO_mask(9, max_DIOs=8) == [1, 4]  # Binary 1001
    assert _interpret_DIO_mask(0) == []
    assert _interpret_DIO_mask(None) == []
    assert _interpret_DIO_mask(pd.NA) == []
    assert _interpret_DIO_mask(1) == [1]
    assert _interpret_DIO_mask(65536, max_DIOs=32) == [17]  # 2^16
    assert _interpret_DIO_mask(65535, max_DIOs=16) == list(
        range(1, 17)
    )  # All 16 bits set
    assert _interpret_DIO_mask(65535, max_DIOs=32) == list(
        range(1, 17)
    )  # Check max_DIOs limit
    assert _interpret_DIO_mask("abc") == []  # Invalid input type


# --- Tests for Level 1 Parsers ---


def test_parse_ts_int_int():
    """Test parse_ts_int_int directly."""
    parts = ["8386500", "0", "0"]
    expected = {
        "type": "ts_int_int",
        "timestamp": 8386500,
        "value1": 0,
        "value2": 0,
    }
    assert parse_ts_int_int(parts) == expected

    parts_wrong_len = ["123", "0"]
    assert parse_ts_int_int(parts_wrong_len) is None

    parts_not_int = ["123", "abc", "0"]
    assert parse_ts_int_int(parts_not_int) is None

    parts_float = ["123", "4.5", "0"]
    assert parse_ts_int_int(parts_float) is None


def test_parse_ts_str_int():
    """Test parse_ts_str_int directly."""
    parts = ["8386500", "DOWN", "3"]
    expected = {
        "type": "ts_str_int",
        "timestamp": 8386500,
        "text": "DOWN",
        "value": 3,
    }
    assert parse_ts_str_int(parts) == expected

    parts_wrong_len = ["123", "UP"]
    assert parse_ts_str_int(parts_wrong_len) is None

    # This should be parsed by parse_ts_int_int due to precedence,
    # so parse_ts_str_int should return None here because str part is int.
    parts_str_is_int = ["123", "456", "789"]
    assert parse_ts_str_int(parts_str_is_int) is None

    parts_val_not_int = ["123", "UP", "abc"]
    assert parse_ts_str_int(parts_val_not_int) is None


def test_parse_ts_str_equals_int():
    """Test parse_ts_str_equals_int directly.
    NOTE: The code only handles a single word before '='.
    """
    parts = ["100078", "counter_handlePoke", "=", "1"]
    expected = {
        "type": "ts_str_equals_int",
        "timestamp": 100078,  # Raw timestamp key
        "text": "counter_handlePoke",  # Correctly uses parts[1]
        "value": 1,
    }
    assert parse_ts_str_equals_int(parts) == expected

    # This case is NOT handled by the current implementation (len(parts) != 4)
    parts_multi_word = ["3610855", "total", "rewards", "=", "70"]
    assert parse_ts_str_equals_int(parts_multi_word) is None

    parts_wrong_len = ["123", "=", "1"]
    assert parse_ts_str_equals_int(parts_wrong_len) is None

    parts_no_equals = ["123", "text", "1"]  # len=3 != 4
    assert parse_ts_str_equals_int(parts_no_equals) is None

    parts_wrong_equals_pos = ["123", "text", "1", "="]  # '=' is parts[3], not parts[2]
    assert parse_ts_str_equals_int(parts_wrong_equals_pos) is None

    parts_val_not_int = ["123", "text", "=", "abc"]
    assert parse_ts_str_equals_int(parts_val_not_int) is None


def test_parse_ts_str():
    """Test parse_ts_str directly."""
    parts = ["76566", "center_poke"]
    expected = {
        "type": "ts_str",
        "timestamp": 76566,
        "text": "center_poke",
    }
    assert parse_ts_str(parts) == expected

    parts_multi_word = ["1271815", "some", "multi", "word", "event"]
    expected_multi = {
        "type": "ts_str",
        "timestamp": 1271815,
        "text": "some multi word event",
    }
    assert parse_ts_str(parts_multi_word) == expected_multi

    parts_wrong_len = ["123"]
    assert parse_ts_str(parts_wrong_len) is None

    # Second part is int, should fail this parser (handled by ts_int_int or ts_str_int)
    parts_second_is_int = ["123", "456"]
    assert parse_ts_str(parts_second_is_int) is None


# --- Tests for parse_statescript_line (Covers integration and dispatching) ---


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
    assert processor.processed_events_df is None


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
    assert processor.processed_events_df is df  # Check internal storage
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


def test_repr(processor):
    """Test the __repr__ method reflects state."""
    # Initial state
    initial_repr = repr(processor)
    assert isinstance(initial_repr, str)
    assert "<StateScriptLogProcessor" in initial_repr
    assert "status=not parsed" in initial_repr
    assert "DataFrame not generated" in initial_repr
    assert "source='from string'" in initial_repr

    # After parsing
    processor.parse_raw_events()
    num_raw = len(processor.raw_events)
    parsed_repr = repr(processor)
    assert "status=parsed" in parsed_repr
    assert f"raw_events={num_raw}" in parsed_repr
    assert "DataFrame not generated" in parsed_repr

    # After DataFrame generation
    processor.get_events_dataframe()
    df_repr = repr(processor)
    assert "DataFrame generated" in df_repr


def test_from_file_non_utf8_raises_naming_file_and_byte(tmp_path):
    """Bytes that are not UTF-8 raise a ValueError naming the file, line and byte
    offset rather than being carried into the NWB file."""
    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_bytes(b"# ok\n100 caf\xe9 2\n200 UP 1\n")
    with pytest.raises(ValueError) as excinfo:
        StateScriptLogProcessor.from_file(log)
    message = str(excinfo.value)
    assert str(log) in message
    assert "byte offset 12" in message
    assert "line 2" in message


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


def test_from_file_complete_line_without_timestamp_raises(tmp_path):
    """A complete (terminated) line without a timestamp is not a truncation."""
    log = tmp_path / "20230622_sample_01_a1.stateScriptLog"
    log.write_bytes(b"# script\n 0 8\n100 1 0\n")
    with pytest.raises(ValueError, match="line 2"):
        StateScriptLogProcessor.from_file(log).get_events_dataframe()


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
