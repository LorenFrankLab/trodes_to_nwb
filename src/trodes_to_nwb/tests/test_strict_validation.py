"""Tests for gating NWB writing on NWB Inspector results with ``strict`` (#173).

These write small in-memory NWB files through the real write + inspect path, so
they exercise the actual NWB Inspector checks without a full conversion.
"""

import logging
from datetime import datetime, timezone

import nwbinspector
import pytest
from pynwb import NWBHDF5IO, NWBFile
from pynwb.file import Subject
from pynwb.image import ImageSeries

from trodes_to_nwb import convert
from trodes_to_nwb.convert import create_nwbs
from trodes_to_nwb.tests.utils import assert_no_partial_files, session_file_info

_LOGGER = logging.getLogger("convert")
_NAME = "rat20230101.nwb"
_REPORT = "rat20230101_nwbinspector_report.txt"


def _nwbfile(subject=True, external_video=None):
    """A minimal NWB file that passes the DANDI-blocking checks unless changed.

    ``subject=False`` triggers the CRITICAL ``check_subject_exists``;
    ``external_video`` adds an ImageSeries referencing that external file.
    """
    nwbfile = NWBFile(
        session_description="test session",
        identifier="test",
        session_start_time=datetime(2023, 1, 1, tzinfo=timezone.utc),
        experimenter=["Last, First"],
        lab="lab",
        institution="institution",
        experiment_description="description",
        session_id="1",
    )
    if subject:
        nwbfile.subject = Subject(
            subject_id="rat",
            species="Rattus norvegicus",
            sex="M",
            age="P90D",
            description="rat",
        )
    if external_video is not None:
        nwbfile.add_acquisition(
            ImageSeries(
                name="video",
                external_file=[external_video],
                format="external",
                starting_frame=[0],
                rate=30.0,
                description="video",
            )
        )
    return nwbfile


def _write(nwbfile, tmp_path, *, strict, overwrite=False):
    """Write ``nwbfile`` as ``tmp_path / _NAME`` through the real write path."""
    output_path = tmp_path / _NAME
    convert._write_nwb(
        nwbfile, output_path, overwrite=overwrite, logger=_LOGGER, strict=strict
    )
    return output_path


def test_video_not_next_to_nwb_does_not_block_strict(tmp_path, capsys):
    # Videos are stored by bare file name and live in video_directory, not next to
    # the NWB file, so check_image_series_external_file_valid (CRITICAL) fires on
    # every normal conversion. It must be reported but must not fail strict.
    output_path = _write(_nwbfile(external_video="video.h264"), tmp_path, strict=True)

    assert output_path.exists()
    assert not output_path.with_name(f"{_NAME}.invalid").exists()
    report = (tmp_path / _REPORT).read_text()
    assert "check_image_series_external_file_valid" in report
    console = capsys.readouterr().out
    assert "found 0 issue(s) that block DANDI upload" in console
    assert "check_image_series_external_file_valid" in console
    assert_no_partial_files(tmp_path)


def test_strict_failure_keeps_invalid_file_and_lists_problems(tmp_path):
    output_path = tmp_path / _NAME
    invalid_path = tmp_path / f"{_NAME}.invalid"

    with pytest.raises(ValueError) as excinfo:
        _write(_nwbfile(subject=False), tmp_path, strict=True)

    # No final .nwb is created; the inspected file is kept under a non-.nwb name.
    assert not output_path.exists()
    assert invalid_path.exists()
    with NWBHDF5IO(invalid_path, "r") as io:
        assert io.read().subject is None
    assert_no_partial_files(tmp_path)

    message = str(excinfo.value)
    assert _NAME in message
    assert "CRITICAL check_subject_exists at /" in message
    assert "Subject is missing." in message
    assert str(invalid_path) in message
    assert f"rename {invalid_path} to {output_path} (no reconversion" in message
    assert "strict=False" in message
    assert "write the file anyway" not in message  # the old, misleading advice

    # The report names the file where it actually is, not the temporary file,
    # and does not flag the temporary file's missing ".nwb" extension.
    report = (tmp_path / _REPORT).read_text()
    assert "check_subject_exists" in report
    assert str(invalid_path) in report
    assert ".partial" not in report
    assert "check_file_extension" not in report


def test_strict_failure_with_overwrite_keeps_the_existing_file(tmp_path):
    output_path = _write(_nwbfile(), tmp_path, strict=True)
    existing = output_path.read_bytes()

    with pytest.raises(ValueError) as excinfo:
        _write(_nwbfile(subject=False), tmp_path, strict=True, overwrite=True)

    assert output_path.read_bytes() == existing
    message = str(excinfo.value)
    assert f"The existing {_NAME} was kept" in message
    assert "strict=False and overwrite=True" in message
    assert "was not created" not in message
    assert "not needed)" not in message


def test_strict_false_writes_file_with_blocking_problem(tmp_path):
    output_path = _write(_nwbfile(subject=False), tmp_path, strict=False)

    assert output_path.exists()
    assert not output_path.with_name(f"{_NAME}.invalid").exists()
    report = (tmp_path / _REPORT).read_text()
    assert "check_subject_exists" in report
    assert str(output_path) in report


def test_strict_false_rerun_replaces_stale_invalid_file(tmp_path):
    # After a strict failure, rerunning with strict=False needs no overwrite=True
    # (no .nwb was written), and the successful write removes the stale .invalid.
    invalid_path = tmp_path / f"{_NAME}.invalid"
    with pytest.raises(ValueError):
        _write(_nwbfile(subject=False), tmp_path, strict=True)
    assert invalid_path.exists()

    output_path = _write(_nwbfile(subject=False), tmp_path, strict=False)

    assert output_path.exists()
    assert not invalid_path.exists()
    assert_no_partial_files(tmp_path)


@pytest.mark.parametrize("fails_in", ["inspect_nwbfile", "save_report"])
def test_strict_keeps_the_file_if_the_inspector_itself_fails(
    tmp_path, mocker, fails_in
):
    # The file is complete; an unchecked file must not get the final name.
    error = TypeError("'MissingDataType' object is not iterable")  # as in #93
    mocker.patch.object(nwbinspector, fails_in, side_effect=error)
    with pytest.raises(RuntimeError, match="NWB Inspector") as excinfo:
        _write(_nwbfile(), tmp_path, strict=True)
    assert excinfo.value.__cause__ is error
    invalid = tmp_path / f"{_NAME}.invalid"
    assert str(invalid) in str(excinfo.value)
    assert not (tmp_path / _NAME).exists()
    with NWBHDF5IO(invalid, "r") as io:
        assert io.read().subject is not None
    assert_no_partial_files(tmp_path)


def test_strict_false_writes_the_file_if_the_inspector_itself_fails(
    tmp_path, mocker, caplog
):
    mocker.patch.object(nwbinspector, "inspect_nwbfile", side_effect=TypeError("bad"))
    with caplog.at_level(logging.ERROR, logger="convert"):
        output_path = _write(_nwbfile(), tmp_path, strict=False)
    with NWBHDF5IO(output_path, "r") as io:
        assert io.read().subject is not None
    assert "NWB Inspector" in caplog.text
    assert not (tmp_path / f"{_NAME}.invalid").exists()
    assert_no_partial_files(tmp_path)


def test_file_is_kept_if_the_inspection_is_interrupted(tmp_path, mocker):
    mocker.patch.object(nwbinspector, "inspect_nwbfile", side_effect=KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        _write(_nwbfile(), tmp_path, strict=False)
    assert (tmp_path / f"{_NAME}.invalid").exists()
    assert not (tmp_path / _NAME).exists()
    assert_no_partial_files(tmp_path)


def test_console_summary_matches_failure_decision(tmp_path, capsys):
    # An absolute external_file path is a BEST_PRACTICE_VIOLATION only. It must
    # neither fail strict nor be counted as a blocking problem on the console.
    output_path = _write(
        _nwbfile(external_video=str(tmp_path / "absolute.h264")), tmp_path, strict=True
    )

    assert output_path.exists()
    console = capsys.readouterr().out
    assert "found 0 issue(s) that block DANDI upload" in console
    assert "found 1 best practice violations" in console
    assert "critical errors" not in console


def _message(importance, check):
    return nwbinspector.InspectorMessage(
        message="problem",
        importance=importance,
        check_function_name=check,
        location="/",
    )


@pytest.mark.parametrize(
    "importance, check, blocking",
    [
        (nwbinspector.Importance.CRITICAL, "check_something", True),
        # A check that crashed, or a file pynwb could not read.
        (nwbinspector.Importance.ERROR, "check_something", True),
        (nwbinspector.Importance.BEST_PRACTICE_VIOLATION, "check_something", False),
        (nwbinspector.Importance.BEST_PRACTICE_SUGGESTION, "check_something", False),
        # Reported but never blocking, even at a blocking importance.
        (
            nwbinspector.Importance.CRITICAL,
            "check_image_series_external_file_valid",
            False,
        ),
    ],
)
def test_blocking_classification(importance, check, blocking):
    assert convert._is_blocking(_message(importance, check)) is blocking


def test_strict_failure_message_caps_listed_problems(tmp_path):
    output_path = tmp_path / _NAME
    problems = [
        _message(nwbinspector.Importance.CRITICAL, f"check_{i}") for i in range(25)
    ]

    message = convert._strict_failure_message(
        problems,
        output_path,
        tmp_path / f"{_NAME}.invalid",
        tmp_path / "report.txt",
    )

    assert "found 25 issue(s)" in message
    assert "check_19 " in message
    assert "check_20 " not in message
    assert "and 5 more" in message


def test_strict_failure_does_not_stop_other_sessions(tmp_path, mocker):
    # Serial mode aggregates: a strict failure in the first session is reported
    # in the summary RuntimeError, and the second session is still written.
    mocker.patch.object(
        convert, "get_file_info", return_value=session_file_info([20230101, 20230102])
    )

    def fake_create_nwb(session, session_df, output_dir, overwrite, strict, **_):
        date, _animal = session
        convert._write_nwb(
            _nwbfile(subject=date != 20230101),
            convert._output_path(output_dir, session),
            overwrite,
            logger=_LOGGER,
            strict=strict,
        )

    mocker.patch.object(convert, "_create_nwb", fake_create_nwb)

    with pytest.raises(RuntimeError, match="1 of 2 session") as excinfo:
        create_nwbs(tmp_path, output_dir=str(tmp_path), device_metadata_paths=[])

    cause = excinfo.value.__cause__
    assert isinstance(cause, ValueError)
    assert "check_subject_exists" in str(cause)
    assert "check_subject_exists" in str(excinfo.value)
    assert not (tmp_path / "rat20230101.nwb").exists()
    assert (tmp_path / "rat20230101.nwb.invalid").exists()
    assert (tmp_path / "rat20230102.nwb").exists()
