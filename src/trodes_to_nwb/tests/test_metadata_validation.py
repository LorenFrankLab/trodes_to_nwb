import copy
import datetime
from unittest.mock import patch

import jsonschema

from trodes_to_nwb.metadata_validation import _get_nwb_json_schema_path, validate
from trodes_to_nwb.tests.test_data import test_metadata_dict_samples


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


def test_validate_does_not_raise_when_subject_missing():
    # Metadata with no ``subject`` key must be reported through the normal
    # (is_valid, errors) channel, not crash validate() with a KeyError from the
    # date_of_birth pre-processing. With strict=True conversion now raising on
    # invalid metadata, a KeyError here would bypass the schema report entirely.
    data = copy.deepcopy(test_metadata_dict_samples.basic_data)
    del data["subject"]
    is_valid, errors = validate(data)
    # subject is not in the schema's required list, so the rest being valid
    # leaves the metadata valid -- the point is that validate() does not raise.
    assert is_valid is True
    assert errors == []


def test_validate_does_not_raise_when_date_of_birth_missing():
    # A subject dict without date_of_birth must not crash the date_of_birth
    # pre-processing; date_of_birth is required by the subject sub-schema, so it
    # is reported as a normal validation error instead.
    data = copy.deepcopy(test_metadata_dict_samples.basic_data)
    data["subject"].pop("date_of_birth")
    is_valid, errors = validate(data)
    assert is_valid is False
    assert any("date_of_birth" in error for error in errors)


def test_validate_checks_subject_date_of_birth_not_current_time(mocker):
    # Regression: `date_of_birth.utcnow()` is a classmethod call that ignores the
    # instance, so the schema used to validate today's date instead of the
    # subject's date of birth.
    data = copy.deepcopy(test_metadata_dict_samples.basic_data)
    data["subject"]["date_of_birth"] = datetime.datetime(2023, 7, 24)
    spy = mocker.spy(jsonschema.Draft202012Validator, "iter_errors")

    is_valid, errors = validate(data)

    assert (is_valid, errors) == (True, [])
    validated = spy.call_args.args[1]
    assert validated["subject"]["date_of_birth"] == "2023-07-24T00:00:00"


def test_validate_errors_name_their_location():
    # Every schema error is reported, each with the JSON path of the offending
    # object, so "'date_of_birth' is a required property" says where.
    data = copy.deepcopy(test_metadata_dict_samples.basic_data)
    data["subject"].pop("date_of_birth")
    data.pop("lab")

    is_valid, errors = validate(data)

    assert is_valid is False
    assert "$.subject: 'date_of_birth' is a required property" in errors
    assert "$: 'lab' is a required property" in errors


def _with_electrode_group(device_type):
    data = copy.deepcopy(test_metadata_dict_samples.basic_data)
    data["electrode_groups"] = [
        {
            "id": 0,
            "location": "CA1",
            "device_type": device_type,
            "description": "custom probe",
            "targeted_location": "CA1",
            "targeted_x": 1.0,
            "targeted_y": 2.0,
            "targeted_z": 3.0,
            "units": "mm",
        }
    ]
    return data


def test_validate_skips_only_the_device_type_enum():
    # A device_type not shipped with the package is not a schema error (it is
    # checked against the loaded probe metadata in load_metadata), but other
    # enums, such as subject.sex, are still enforced.
    data = _with_electrode_group("my_custom_probe")
    data["subject"]["sex"] = "X"

    is_valid, errors = validate(data)

    assert is_valid is False
    assert errors == ["$.subject.sex: 'X' is not one of ['M', 'F', 'U', 'O']"]


def test_validate_reports_device_type_that_is_not_a_string():
    is_valid, errors = validate(_with_electrode_group(5))

    assert is_valid is False
    assert errors == ["$.electrode_groups[0].device_type: 5 is not of type 'string'"]
