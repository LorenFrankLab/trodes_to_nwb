"""Provides functions for validating user-provided metadata dictionaries against
a predefined JSON schema to ensure completeness and correctness before NWB conversion.
"""

import copy
import datetime
import numbers
from collections.abc import Hashable
from pathlib import Path

import jsonschema
import yaml


def _get_nwb_json_schema_path() -> str:
    """Get the NWB JSON Schema file path.

    Returns
    -------
    str
        NWB Schema file path.
    """
    return str((Path(__file__).parent / "nwb_schema.json").resolve())


def _get_json_schema() -> str:
    """Get JSON Schema

    Returns
    -------
    str
        JSON Schema content
    """
    json_schema = None
    json_schema_path = _get_nwb_json_schema_path()
    with open(json_schema_path) as stream:
        json_schema = yaml.safe_load(stream)
    return json_schema


def validate(metadata: dict) -> tuple:
    """Validates metadata

    Parameters
    ----------
    metadata : dict
        metadata documenting the particulars of a session

    Returns
    -------
    tuple
        information of the validity of the metadata data and any errors
    """
    assert metadata is not None  # metadata cannot be null
    assert isinstance(metadata, dict)  # cannot proceed if metadata is not a dictionary

    # date_of_birth is set to a datetime by the YAML-to-dict converter.
    # This code converts date_of_birth  to string
    metadata_content = copy.deepcopy(metadata) or {}
    if (
        metadata_content["subject"]
        and metadata_content["subject"]["date_of_birth"]
        and type(metadata_content["subject"]["date_of_birth"]) is datetime.datetime
    ):
        metadata_content["subject"]["date_of_birth"] = (
            metadata_content["subject"]["date_of_birth"].utcnow().isoformat()
        )

    schema = _get_json_schema()
    validator = jsonschema.Draft202012Validator(schema)
    metadata_validation_errors = validator.iter_errors(metadata_content)
    errors = []

    for metadata_validation_error in metadata_validation_errors:
        errors.append(metadata_validation_error.message)

    is_valid = len(errors) == 0

    return is_valid, errors


def _duplicates(values: list) -> list:
    """Return the values that appear more than once, in the order each first repeats."""
    seen: set = set()
    duplicated: list = []
    for value in values:
        if value in seen and value not in duplicated:
            duplicated.append(value)
        seen.add(value)
    return duplicated


def _dict_items(value) -> list[dict]:
    """Return only the ``dict`` elements of a value expected to be a list of dicts.

    Tolerates ``None``, a non-list, or a list with non-dict entries so the
    reference checks degrade to a clean message rather than crashing on
    malformed metadata.
    """
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _as_list(value) -> list:
    """Coerce ``None``/a scalar to a list so a mistakenly-scalar field is iterated."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _hashable(values: list) -> list:
    """Drop unhashable values (e.g. a list where an id belongs) that would crash
    the set lookups; the schema validation reports their type."""
    return [value for value in values if isinstance(value, Hashable)]


def _ids(metadata: dict, section: str, key: str) -> list:
    """Hashable ``key`` values of the dict entries in ``metadata[section]``."""
    return _hashable([item.get(key) for item in _dict_items(metadata.get(section))])


def _sort_key(value) -> tuple:
    """Sort key for reference ids in error messages.

    Numbers sort numerically and come first; any other values (e.g. strings in
    schema-invalid metadata) sort as text after them, and ``None`` sorts last.
    """
    is_number = isinstance(value, numbers.Real)
    return (value is None, not is_number, value if is_number else 0, str(value))


# (section, key naming the entry, label) of each list whose camera_id must be a
# defined camera
_CAMERA_REFERENCES = (
    ("tasks", "task_name", "task"),
    ("associated_video_files", "name", "associated_video_files entry"),
    ("fs_gui_yamls", "name", "fs_gui_yamls entry"),
)


def validate_metadata_references(
    metadata: dict, behavior_only: bool = False
) -> list[str]:
    """Check cross-references within the metadata that the JSON schema cannot express.

    Checks:

    - electrode group ids, ``ntrode_id`` values and camera ids are unique;
    - unless ``behavior_only``, every electrode group has an
      ``ntrode_electrode_group_channel_map`` entry and every entry's
      ``electrode_group_id`` is a defined electrode group;
    - every ``camera_id`` in ``tasks``, ``associated_video_files`` and
      ``fs_gui_yamls`` is a defined camera id.

    Runs on schema-invalid metadata too: malformed sections (missing, ``None``,
    non-dict items, unhashable ids) are skipped rather than crashing, and a
    scalar ``camera_id`` is checked as a one-element list.

    Parameters
    ----------
    metadata : dict
        Parsed session metadata.
    behavior_only : bool, optional
        If True, skip the electrode group <-> ntrode map cross-check (a
        behavior-only session has no ntrodes). By default False.

    Returns
    -------
    list[str]
        Error messages; empty if every reference is consistent.
    """
    errors: list[str] = []

    def unique_ids(section: str, key: str, label: str) -> list:
        ids = _ids(metadata, section, key)
        duplicates = _duplicates(ids)
        if duplicates:
            errors.append(f"Duplicate {label}: {duplicates}.")
        return ids

    electrode_group_ids = set(
        unique_ids("electrode_groups", "id", "electrode_groups id(s)")
    )
    if not behavior_only:
        mapped_group_ids = _ids(
            metadata, "ntrode_electrode_group_channel_map", "electrode_group_id"
        )
        dangling = sorted(
            {gid for gid in mapped_group_ids if gid not in electrode_group_ids},
            key=_sort_key,
        )
        if dangling:
            errors.append(
                "ntrode_electrode_group_channel_map references electrode_group_id(s) "
                f"{dangling} not defined in electrode_groups."
            )
        unmapped = sorted(electrode_group_ids - set(mapped_group_ids), key=_sort_key)
        if unmapped:
            errors.append(
                f"electrode_groups id(s) {unmapped} have no entry in "
                "ntrode_electrode_group_channel_map (each electrode group needs one)."
            )
    unique_ids(
        "ntrode_electrode_group_channel_map",
        "ntrode_id",
        "ntrode_id(s) in ntrode_electrode_group_channel_map",
    )

    camera_ids = set(unique_ids("cameras", "id", "camera id(s)"))
    for section, name_key, label in _CAMERA_REFERENCES:
        for item in _dict_items(metadata.get(section)):
            for camera_id in _hashable(_as_list(item.get("camera_id"))):
                if camera_id not in camera_ids:
                    errors.append(
                        f"{label} '{item.get(name_key)}' references camera_id "
                        f"{camera_id} not defined in cameras."
                    )

    return errors
