# trodes_to_nwb

[![Tests](https://github.com/LorenFrankLab/trodes_to_nwb/actions/workflows/test_package_build.yml/badge.svg)](https://github.com/LorenFrankLab/trodes_to_nwb/actions/workflows/test_package_build.yml)
[![codecov](https://codecov.io/gh/LorenFrankLab/trodes_to_nwb/branch/main/graph/badge.svg?token=ZY6X3HSRHE)](https://codecov.io/gh/LorenFrankLab/trodes_to_nwb)
[![PyPI version](https://badge.fury.io/py/trodes-to-nwb.svg)](https://badge.fury.io/py/trodes-to-nwb)

Converts data from SpikeGadgets .rec files to the NWB 2.0+ Data Format.

It then validates the NWB file using the [NWB Inspector](https://github.com/NeurodataWithoutBorders/nwbinspector) for compatilibity for upload to the [DANDI archive](https://dandiarchive.org/).

This replaces [rec_to_nwb](https://github.com/LorenFrankLab/rec_to_nwb).

## Installation

You can install `trodes_to_nwb` in two ways.

For most users, we recommend installing `trodes_to_nwb` in a virtual or conda environment via pip.

Developers should install from source.

1. Install from PyPI

    ```bash
    pip install trodes_to_nwb
    ```

2. Install from source

    _Note: We currently reccomend using mamba as a package manager.  If using conda, please replace mamba with conda in the command below._

    ```bash
    git clone https://github.com/LorenFrankLab/trodes_to_nwb.git

    cd trodes_to_nwb

    mamba env create -f environment.yml

    mamba activate trodes_to_nwb

    pip install -e .
    ```

## Usage

1. Place your files in a folder. Subfolders are okay. The files with the following extensions should be in your directory:
    + `.rec`: binary file containing the ephys recording, accelerometer, gyroscope, magnetometer, DIO data, header
    + `.videoPositionTracking`:  trodes tracked position (optional)
    + `.h264`: video file
    + `.cameraHWSync`: position timestamps
    + `.stateScriptLog`: state script controls the experimenter parameters

    These files need to be named in the following format `{date}_{animal}_{epoch}_{tag}.{extension}` where date is in the `YYYYMMDD` format, epoch is an integer with zero padding (e.g. `02` and not `2`), and tag can be any handy short descriptor. For example, `20230622_randy_02_r1.rec` is the recording file for animal randy, second epoch, run 1 (r1) for June 22, 2023.

    (_Note: By default, Trodes saves video-related files (`.h264`, `videoPositionTracking`, `cameraHWSync`) slightly different from this format as `{date}_{animal}_{epoch}_{tag}.{camera number}.{extension}`. This is accepted by this conversion package, and used to match camera to position tracking in epochs with mulitple cameras_)

2. Create a metadata yaml file for each recording session. We **HIGHLY** recommend using the [NWB YAML Creator](https://lorenfranklab.github.io/rec_to_nwb_yaml_creator/) to create the metadata yaml file to ensure compatability and correct format. You can also see this [example metadata yaml file](src/trodes_to_nwb/tests/test_data/20230622_sample_metadata.yml).

    The metadata yaml file should be named `{date}_{animal}_metadata.yml` where date is in the `YYYYMMDD` format and placed in the same directory as the `.rec` files.

    Here is an example valid directory structure:

    ```bash
   `-- beans
       |   |
       |   `-- raw
       |       |
       |       `-- 20190718
       |           |-- 20190718_beans_01_s1.1.h264
       |           |-- 20190718_beans_01_s1.1.trackgeometry
       |           |-- 20190718_beans_01_s1.1.videoPositionTracking
       |           |-- 20190718_beans_01_s1.1.videoTimeStamps
       |           |-- 20190718_beans_01_s1.1.videoTimeStamps.cameraHWSync
       |           |-- 20190718_beans_01_s1.rec
       |           |-- 20190718_beans_01_s1.stateScriptLog
       |           `-- 20190718_beans_metadata.yml
       |
       `-- README.md
    ```

3. Run the code in python. This will create a NWB file for each `.rec` file in the output directory.

    ```python
    from trodes_to_nwb.convert import create_nwbs

    path = "/path/to/your/data" # from step 1
    output_dir = "/path/to/your/output/directory"

    create_nwbs(
        path=path,
        output_dir=output_dir,
        header_reconfig_path=None,
        device_metadata_paths=None,
        convert_video=False,
        n_workers=1,
        query_expression=None,
    )
    ```

    For the example directory structure above, the path would look like this:

    ```python
    path = "/path/to/your/data/beans/raw"
    ```

    Note the following optional arguments:
    + `header_reconfig_path`: If you want to change the header information, you can provide a path to a yaml file with the new header information. See this [example header reconfig yaml file](src/trodes_to_nwb/tests/test_data/reconfig_probeDevice.trodesconf). For example, this can be important for data recorded from non-tetrode devices.
    + `device_metadata_paths`: By default, several common probe device types configurations are included in the package. If you are using a probe that is not included, you can provide a path to a yaml file with the probe metadata. See this [example probe metadata yaml file](src/trodes_to_nwb/device_metadata/probe_metadata/128c-4s6mm6cm-15um-26um-sl.yml) for an example.
    + `convert_video`: Converts the .h264 video file to .mp4. This requires `ffmpeg` to be installed on your system.
    + `n_workers`: Number of workers to use for parallel processing. Defaults to 1.
    + `query_expression`: A query expression to select which files to convert. For example, if you have several animals in your folder, you could write `"animal == 'sample'"` to select only the sample animal. Defaults to `None` which converts all files in the directory.

    For complete example code of the conversion, see the [tutorial notebook](notebooks/conversion_tutorial.ipynb)

## StateScript events

Each epoch's `.stateScriptLog` is parsed into one table, `nwbfile.processing["behavior"]["statescript_events"]` (a `DynamicTable`, one row per logged event, all epochs together). An epoch with a `.stateScriptLog` must also have a `.rec` file.

| Column | Contents |
| --- | --- |
| `epoch` | epoch number of the log |
| `line_num` | 1-based line number in the log |
| `trodes_timestamp` | time written in the log: the Trodes hardware counter / 30, whatever the sampling rate (true milliseconds only at 30 kHz) |
| `trodes_timestamp_sec` | `trodes_timestamp / 1000` (true seconds only at 30 kHz; at 20 kHz they run 1.5x slow). Use `timestamp_sync` for event times |
| `timestamp_sync` | event time in the NWB timebase (seconds, same as the ephys and DIO timestamps) |
| `type` | line format: `ts_int_int` (`<ms> <int> <int>`, DIO input/output state bitmasks), `ts_str_int` (`<ms> <word> <int>`, e.g. `UP 2`), `ts_str_equals_int` (`<ms> <name> = <int>`), `ts_str` (`<ms> <text...>`) |
| `text`, `value` | label and integer value of `ts_str_int` / `ts_str_equals_int` lines (`text` only for `ts_str`) |
| `active_DIO_inputs_bitmask`, `active_DIO_outputs_bitmask` | the two integers of a `ts_int_int` line (NaN otherwise) |
| `active_DIO_inputs`, `active_DIO_outputs` | 1-based numbers of the DIO pins set in those bitmasks. Left out if no event of the session has an active input (or output) pin |
| `raw_line` | the log line as written |

Time base: StateScript logs milliseconds on the same clock that stamps the `.rec` samples, so `timestamp_sync` is the log time converted to a Trodes timestamp (`ms * 30`; the factor is 30 at every sampling rate, including 20 kHz recordings) and mapped to NWB time exactly as the epoch's `.rec` samples are (SysClock regression, or the header start time without a SysClock). For an epoch split across several `.rec` files, each time is mapped with the file that recorded it; events outside the recording use the nearest file's linear mapping at any distance. In Trodes-linked mode StateScript logs only while Trodes records, so such events come from a log written in standalone mode or a log paired with another `.rec`. A log with no event inside its epoch's recorded range stops the conversion, since it does not belong to that recording.

Lines starting with `#` (Trodes writes the StateScript program there), blank lines and the untimestamped controller messages (`~~~`, `Executing trigger function <n>`, `Error: ...`, `Variable not found`, `Syntax error: ...`, `terminate called after throwing an instance of '...'`, and the lines that continue them: `Line text: ...`, `Variable not found: ...`, `what(): ...`, and the `Available slots left in memory` report) are not events and are skipped. Lines that are not UTF-8, and lines with control characters that match no format (a final line of NUL bytes, or the bytes of a file Trodes embedded after a `#<file name>` comment), are dropped with one warning per log naming the lines; a log with more than half of its lines dropped this way is unreadable and stops the conversion. If the first line after the script echo is only integers (e.g. ` 0 8`), it is a record whose timestamp was cut off when logging began, and it is dropped with a warning. A Pause and resume can also cut or join a line mid-file; such a line is not dropped and stops the conversion, as below. Any other line that does not start with an integer millisecond timestamp stops the conversion with an error naming the file and line. A file that does not end with a line terminator was cut off mid-write; its incomplete final line is dropped with a warning naming the file and the dropped text. Times may step back by a few ms between lines; a single line whose time is more than 1 s away from both neighbours while the neighbours agree with each other (e.g. `3288466688 0 128` between `267400 ...` and `267458 0 0`) is garbage and is dropped with a warning. Any other drop of more than 1 s (such as the Trodes counter wrapping, #169) stops the conversion.
