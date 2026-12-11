import copy
import datetime
from unittest.mock import patch

import pytest

from trodes_to_nwb.metadata_validation import (
    _get_nwb_json_schema_path,
    validate,
    validate_metadata_references,
)
from trodes_to_nwb.tests.test_data import test_metadata_dict_samples
from trodes_to_nwb.tests.utils import load_test_metadata


def _reference_metadata() -> dict:
    """Minimal, internally-consistent metadata for the reference checks."""
    return {
        "electrode_groups": [{"id": 0}, {"id": 1}],
        "ntrode_electrode_group_channel_map": [
            {"ntrode_id": 1, "electrode_group_id": 0},
            {"ntrode_id": 2, "electrode_group_id": 1},
        ],
        "cameras": [{"id": 0}, {"id": 1}],
        "tasks": [{"task_name": "run", "camera_id": [0, 1]}],
        "associated_video_files": [{"name": "v.h264", "camera_id": 0}],
        "fs_gui_yamls": [{"name": "opto.yaml", "camera_id": 1}],
    }


@pytest.mark.parametrize(
    "overrides, behavior_only, expected",
    [
        pytest.param({}, False, [], id="consistent"),
        pytest.param(
            {
                "ntrode_electrode_group_channel_map": [
                    {"ntrode_id": 1, "electrode_group_id": 0},
                    {"ntrode_id": 2, "electrode_group_id": 99},
                ]
            },
            False,
            # a dangling reference that also leaves electrode group 1 unmapped
            [
                "electrode_group_id(s) [99] not defined in electrode_groups",
                "electrode_groups id(s) [1] have no entry in",
            ],
            id="dangling_and_unmapped_group",
        ),
        pytest.param(
            {
                "tasks": [{"task_name": "run", "camera_id": [7]}],
                "associated_video_files": [{"name": "v.h264", "camera_id": 8}],
            },
            False,
            ["task 'run' references camera_id 7", "'v.h264' references camera_id 8"],
            id="bad_task_and_video_camera_id",
        ),
        pytest.param(
            # resolved as a camera device in add_optogenetic_epochs, late in
            # conversion; the schema requires it but cannot check the reference
            {"fs_gui_yamls": [{"name": "opto.yaml", "camera_id": 9}]},
            False,
            ["fs_gui_yamls entry 'opto.yaml' references camera_id 9"],
            id="bad_fs_gui_camera_id",
        ),
        pytest.param(
            {
                "electrode_groups": [{"id": 0}, {"id": 1}, {"id": 0}],
                "cameras": [{"id": 0}, {"id": 1}, {"id": 1}],
                "ntrode_electrode_group_channel_map": [
                    {"ntrode_id": 1, "electrode_group_id": 0},
                    {"ntrode_id": 2, "electrode_group_id": 1},
                    {"ntrode_id": 1, "electrode_group_id": 0},
                ],
            },
            False,
            [
                "Duplicate electrode_groups id(s): [0]",
                "Duplicate camera id(s): [1]",
                "Duplicate ntrode_id(s) in ntrode_electrode_group_channel_map: [1]",
            ],
            id="duplicate_ids",
        ),
        # a scalar camera_id (the schema expects a list) is still checked, not
        # silently skipped by a falsy `0 or []`
        pytest.param(
            {"tasks": [{"task_name": "run", "camera_id": 0}]},
            False,
            [],
            id="scalar_camera_id_defined",
        ),
        pytest.param(
            {"tasks": [{"task_name": "run", "camera_id": 7}]},
            False,
            ["camera_id 7"],
            id="scalar_camera_id_undefined",
        ),
        pytest.param(
            {
                "electrode_groups": [{"id": 0}, {"id": 1}, {"id": 10}, {"id": 2}],
                "ntrode_electrode_group_channel_map": [
                    {"ntrode_id": 1, "electrode_group_id": 0},
                    {"ntrode_id": 2, "electrode_group_id": 1},
                    {"ntrode_id": 3, "electrode_group_id": 100},
                    {"ntrode_id": 4, "electrode_group_id": 20},
                ],
            },
            False,
            [
                "electrode_group_id(s) [20, 100] not defined",
                "electrode_groups id(s) [2, 10] have no entry",
            ],
            id="sorts_ids_numerically",
        ),
        pytest.param(
            # schema-invalid mixed types still produce a message, not a TypeError
            {
                "electrode_groups": [
                    {"id": 0},
                    {"id": 1},
                    {"id": "b"},
                    {"id": 10},
                    {"id": 2},
                    {},
                ]
            },
            False,
            ["[2, 10, 'b', None] have no entry"],
            id="sorts_mixed_id_types",
        ),
        pytest.param(
            {
                "ntrode_electrode_group_channel_map": [],
                "electrode_groups": [{"id": 0}, {"id": 1}, {"id": 0}],
                "tasks": [{"task_name": "run", "camera_id": [7]}],
            },
            True,
            ["Duplicate electrode_groups id", "camera_id 7"],
            id="behavior_only_keeps_other_checks",
        ),
    ],
)
def test_validate_metadata_references(overrides, behavior_only, expected):
    metadata = _reference_metadata() | overrides
    errors = validate_metadata_references(metadata, behavior_only=behavior_only)
    assert len(errors) == len(expected), errors
    for substring in expected:
        assert any(substring in error for error in errors), (substring, errors)


def test_validate_metadata_references_tolerates_partial_sections():
    # Absent/partial sections (a None section, a non-dict list element, a
    # string-where-list, a scalar camera_id) must degrade to "nothing to
    # cross-check" rather than crashing -- the checker reports broken references
    # as messages, it does not re-validate field *types* (the schema does that).
    # So malformed sections contribute nothing, and only real broken references
    # are reported (#147).
    assert validate_metadata_references({}) == []
    assert (
        validate_metadata_references(
            {
                "electrode_groups": None,
                "ntrode_electrode_group_channel_map": None,
                "cameras": None,
                "tasks": None,
                "associated_video_files": None,
                "fs_gui_yamls": None,
            }
        )
        == []
    )
    partial = {
        "electrode_groups": ["not-a-dict"],
        "ntrode_electrode_group_channel_map": "oops",
        "cameras": [5],
        "tasks": [{"task_name": "t", "camera_id": 0}],
        "associated_video_files": None,
    }
    # cameras has no dict entry, so the task's camera 0 is genuinely undefined
    assert validate_metadata_references(partial) == [
        "task 't' references camera_id 0 not defined in cameras."
    ]


def test_validate_metadata_references_tolerates_unhashable_values():
    # schema-invalid list/dict ids are skipped rather than raising TypeError; a
    # list camera_id is checked element by element, as for tasks
    metadata = {
        "electrode_groups": [{"id": [0]}, {"id": 1}],
        "ntrode_electrode_group_channel_map": [
            {"ntrode_id": [1], "electrode_group_id": {"id": 0}},
            {"ntrode_id": 2, "electrode_group_id": 1},
        ],
        "cameras": [{"id": {"a": 1}}, {"id": 0}],
        "tasks": [{"task_name": "t", "camera_id": [[0], 0]}],
        "associated_video_files": [{"name": "v", "camera_id": [3]}],
        "fs_gui_yamls": [{"name": "f", "camera_id": [0]}],
    }
    assert validate_metadata_references(metadata) == [
        "associated_video_files entry 'v' references camera_id 3 not defined "
        "in cameras."
    ]


def test_validate_metadata_references_behavior_only_allows_unmapped_groups():
    # A behavior-only .rec header has 0 ntrodes, so its ntrode map must be empty,
    # and electrode groups are never added to the file in that mode.
    metadata = load_test_metadata()
    metadata["ntrode_electrode_group_channel_map"] = []
    assert any(
        "have no entry in ntrode_electrode_group_channel_map" in e
        for e in validate_metadata_references(metadata)
    )
    assert validate_metadata_references(metadata, behavior_only=True) == []


def test_validate_metadata_references_on_valid_optional_arrays_fixture():
    # the schema-validation fixture should also be internally consistent
    assert (
        validate_metadata_references(
            test_metadata_dict_samples.basic_data_with_optional_arrays
        )
        == []
    )


@pytest.mark.parametrize(
    "filename",
    ["20230622_sample_metadata.yml", "20230622_sample_metadataProbeReconfig.yml"],
)
def test_validate_metadata_references_no_false_positives_on_real_metadata(filename):
    # The highest-risk property: a single over-eager check would break every real
    # conversion. The reconfig file legitimately has multiple ntrode entries per
    # electrode group.
    assert validate_metadata_references(load_test_metadata(filename)) == []


def test_path_to_json_schema_is_correct():
    path = _get_nwb_json_schema_path()
    json_schema_file = "nwb_schema.json"

    assert json_schema_file in path


@patch("trodes_to_nwb.metadata_validation._get_json_schema")
@patch("jsonschema.Draft202012Validator")
def test_verify_validation_called(jsonValidator, getSchema):
    basic_test_data = copy.deepcopy(test_metadata_dict_samples.basic_data)
    basic_test_data["subject"]["date_of_birth"] = datetime.datetime.now().isoformat()
    validate(basic_test_data)
    assert getSchema.call_count == 1
    assert jsonValidator.call_count == 1
