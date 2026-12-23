# Which code wrote this NWB file

Every NWB file this package writes records the code that wrote it in
`general/source_script`. Functions that later change the file in place add to
that record. Use it to tell whether a file was written before or after a
particular fix.

```python
import pynwb

with pynwb.NWBHDF5IO("sample20230622.nwb", "r") as io:
    print(io.read().source_script)
```

```text
trodes_to_nwb provenance record
version: 0.1.10
commit: 49c7155b4d1f0c6a8e3b2a7c5d9e0f1a2b3c4d5e
commit_date: 2026-12-08T10:15:42-08:00
working_tree: clean
provenance_format: 1
```

## The conversion record

The first line names the record. Each line after it is a `key: value` pair.

| Key | Value | Meaning |
| --- | --- | --- |
| `version` | version string | The version the package was installed with. |
| `commit` | full git sha | The commit of the checkout that ran. |
| `commit_date` | ISO 8601 time | When that commit was made. The time the conversion ran is the file's `file_create_date`. |
| `working_tree` | `clean` or `modified` | `modified` means a tracked file differed from `commit` when the package was imported, so the commit alone does not identify the code. Untracked files are not counted. |
| `provenance_format` | integer | The format of this record. Currently `1`. It goes up if a key changes meaning. |

`commit`, `commit_date` and `working_tree` are written only when the package
runs from a git checkout, which is the case for an editable install
(`pip install -e .`). They are read once, when the package is imported, so they
name the code that ran even if the checkout is updated while a notebook stays
open. A package installed from PyPI writes `version` and `provenance_format` only, and there
the version identifies the code.

For an editable install, trust `commit` over `version`. The version is fixed
when the install is set up and does not change when the checkout is updated,
so one version string can cover years of different code.

## Updates to an existing file

`update_analog_data` and `update_electrodes_from_config` change an existing
file in place. Each call appends one block after everything already in the
record:

```text
update: update_analog_data
update_date: 2026-12-18T15:40:02-08:00
update_version: 0.1.10
update_commit: 49c7155b4d1f0c6a8e3b2a7c5d9e0f1a2b3c4d5e
update_commit_date: 2026-12-08T10:15:42-08:00
update_working_tree: clean
update_inputs: 20230622_sample_01_a1.rec, 20230622_sample_02_a1.rec
```

`update` is the function, `update_date` is when it ran, and `update_inputs`
lists the names of the files the change was computed from. Directories are not
recorded. The `update_version`, `update_commit`, `update_commit_date` and
`update_working_tree` keys describe the code that made the change, with the
same meanings as in the table above. `update_analog_data` writes its block before
the data, so the block does not prove that the update finished. A file updated twice has two blocks, in
the order the updates ran.

## Reading the record in code

Split the text on newlines and keep the lines that match `^([a-z_]+): (.*)$`.
A key that is absent means the value is not known.

Files written before this record existed hold the single line
`trodes_to_nwb <version>` instead. If such a file is updated, the update block
is appended after that line.
