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
    + `disable_ptp`: Align position and video to the camera DIO ticks instead of the camera clock's PTP time, even if the `.rec` header says PTP was enabled. Defaults to `False`. See [Video and position timing](#video-and-position-timing).
    + `ptp_offset_window`: With PTP, the `(min, max)` difference in seconds between a frame's camera clock time and the `.rec` clock time of its arrival for the camera clock to count as on PTP time. Defaults to `(-0.25, 0.10)`. See [Video and position timing](#video-and-position-timing).
    + `on_ptp_mismatch`: `"fallback"` (default) times camera frames that are not on PTP time from the `.rec` clock; `"raise"` stops with one error listing every affected camera file of the session. See [Video and position timing](#video-and-position-timing).

    For complete example code of the conversion, see the [tutorial notebook](notebooks/conversion_tutorial.ipynb)

## Video and position timing

With PTP (Precision Time Protocol), the cameras and the recording computer share one clock, and Trodes stores each camera frame's exposure time on the camera clock (`HWTimestamp` in the `.cameraHWSync` file). The `.rec` header says whether PTP was enabled. When it was, the converter uses the camera clock for the position and video timestamps; otherwise it aligns the camera frames to the camera DIO ticks, and maps each video's camera clock onto the recording's system time with a linear fit to those aligned frames (the camera clock itself is never used as the time).

The header flag does not mean that the camera clock was on PTP time: a camera can record with its clock counting from power-on (1970), lock to PTP time partway through a recording, or run seconds to hours off. So with PTP, the converter checks every frame against the frame's arrival time at the recording computer: the `.rec` file's raw SysClock at the frame's packet. PTP camera time and SysClock are both on the recording computer's clock, so they are compared directly.

Arrival times are noisy: packets arrive in USB/ethernet blocks (a few ms of jitter), and the computer sometimes stalls and then delivers several frames at once, a quarter of a second late. The camera clock is precise, and locking to or unlocking from PTP time steps it. So the check works per camera clock segment: each camera file is split where its camera clock is discontinuous (it steps by more than half a frame period beyond what the frame count says, the frame counter restarts, as at the acquisition timing pause, or the clock crosses into or out of 1970), and where the frames' arrival time minus camera clock steps by more than 30 ms and stays there for more than 5 s (the median over the next 10 s of frames against the median over the previous 10 s): a camera clock step that coincides with an acquisition stall of the same size looks like one normal frame on the camera clock, and the `.rec` time base can step too, while a delivery stall makes only a few frames late and a slewed camera clock drifts by only a few ms in 10 s. In each segment, a straight line is fitted to the frames' arrival times against their camera clock, ignoring frames that arrived late. A frame's camera clock is on PTP time if it is after 1970 and its camera clock time minus its segment's line is within `ptp_offset_window`, by default -0.25 to +0.10 s: on lab data, frames arrive 0-200 ms after exposure (typically 40-60 ms). So a frame delivered late does not count as off PTP time. Frames whose arrival time is not known, because they arrived while the `.rec` clock was paused or stopped (every frame of a run sharing one `PosTimestamp`, the first one included, since the counter may already have been frozen when it arrived), or their packet falls in a gap of the `.rec` file (a pause; the packets around it are more than 10 ms apart), are not used for the fit and are checked on their segment's line. The line's slope can differ from 1 (a free-running camera clock drifts), so a segment can be partly on PTP time.

Frames whose camera clock is not on PTP time are timed from the `.rec` clock instead, in both position and video: on their segment's line, so the camera clock gives their spacing and the arrival times its offset.

- If the camera file has enough frames on PTP time (at least 30), the line is shifted by that file's camera latency (the median difference over its frames on PTP time). These times are accurate to the fit, typically under 1 ms, plus any error in the latency, which varies by a median of 3 ms within a camera file on lab data.
- Otherwise every frame of the camera file is timed on the line alone, at its typical arrival time, which is late by the camera's frame latency, typically 40-100 ms. The session's other cameras keep their PTP times.

Each affected camera file is logged as one warning, the session's conversion ends with a camera timing summary, and the descriptions of the camera's position and video series say how much of it was timed from the `.rec` clock. The frames are listed in the NWB file's `camera_timing_fallback` intervals table, one row per run of consecutive frames within one camera clock segment, split where the camera made no frames for more than 1.5 frame intervals (from the first frame's time to one frame interval after the last frame's, or to the next frame's time if that is earlier, so rows don't overlap; sorted by start time), with columns `start_time`, `stop_time`, `camera_file`, `reason` (`clock_1970`: camera clock counting from power-on; `clock_offset`: camera clock outside the window), `method` (`rec_time_plus_latency` or `rec_time_at_arrival`) and `latency` (seconds added to the fitted arrival time; NaN for `rec_time_at_arrival`). `rec_time_at_arrival` rows cover the whole camera file, so it can include a few frames whose camera clock was within the window. The table is only there if some frames were timed from the `.rec` clock:

```python
from pynwb import NWBHDF5IO

with NWBHDF5IO("/path/to/output/file.nwb", "r") as io:
    fallback = io.read().intervals["camera_timing_fallback"].to_dataframe()
```

To exclude these times from an analysis, drop the samples between each row's `start_time` and `stop_time` (for example, only the `rec_time_at_arrival` rows if a few ms of error is acceptable). Spyglass imports only the `epochs` intervals table, so it does not import this one (Spyglass support: follow-up, LorenFrankLab/spyglass#1739).

To stop instead of falling back, call `create_nwbs(..., on_ptp_mismatch="raise")`: it checks all camera files of a session and then raises one error listing every affected file, before copying any video or writing the NWB file. To ignore PTP for a recording and align all its cameras to the camera DIO ticks, use `disable_ptp=True`. This needs a `camera ticks` DIO channel in the metadata.

The conversion raises, naming the camera file and frames, if timing frames from the `.rec` clock would make a camera's frame times go backwards (where they meet frames on PTP time; for example, a camera clock that drifts out through the window's upper edge), if a camera clock segment has no frame whose arrival time is known and the clock steps at both of its ends (a segment that only follows a frame counter restart, with the clock advancing by one frame, is checked with the segment before or after it; a segment before the acquisition timing pause, which position drops, keeps its camera clock times unchecked and is logged at INFO, as on earlier versions), or if there is no timing pause. These are unexpected; please report them as an issue. As a last resort only, `disable_ptp=True` converts the session without PTP.

Known limitations:

- If the `.rec` counter restarts within an epoch (an epoch split across `.rec` files whose counter starts over), frames cannot be matched to packets: the check does not run for that epoch's cameras, their camera clock times are used as before, and a warning names the file.
- An epoch's camera files can only be checked if the epoch has a `.rec` file; with PTP, a camera file in an epoch without one raises an error.

### Checking recordings and converted NWB files

`check_camera_timing` runs the same check on the `.rec` and `.cameraHWSync` files without converting them, including the search for the timing pause, and returns one row per camera file: `epoch`, `camera_file`, `n_frames`, `n_bad` (frames not on PTP time), `bad_seconds` and `n_stretches` (what conversion times from the `.rec` clock), `latency`, `latency_vs_session_median` (`latency` minus the median over the session's camera files; NaN with fewer than two: the window is wide, and a camera off its rig's usual latency stands out here), `reason`, `action` (`none`, `partial_fallback`, `whole_file_fallback`, `not_checked` when the `.rec` counter restarts within the epoch, or `error`), `max_abs_offset` (seconds; the largest de-jittered offset, camera clock minus its segment's line, as used for the window, not the raw per-frame difference) and `error` (the error conversion would raise for that camera file, such as no timing pause, or for the session's `.rec` files, such as files out of order or only some with SysClock, in which case the frames are not timed; or empty). Sessions whose `.rec` header does not enable PTP are skipped. `.rec` files with and without ephys (behavior-only) are both handled.

The check reads only the `.rec` files of epochs that have a `.cameraHWSync` file, but it reads each of those in full (every packet's Trodes timestamp), which takes about as long as copying them once. For large sessions, or data on slow network storage, select epochs with `query_expression`:

```python
from trodes_to_nwb import check_camera_timing

check_camera_timing("/path/to/your/data", query_expression="animal == 'beans'")
# only epochs 2 and 4 of one day
check_camera_timing(
    "/path/to/your/data",
    query_expression="animal == 'beans' and date == 20230622 and epoch in [2, 4]",
)
```

To check an NWB file converted before this check existed, also pass `nwb_path="/path/to/file.nwb"` (with a `query_expression` that selects that one session). Only its video timestamps are read, with h5py, so files written with newer versions of NWB extensions than those installed also work. The result then has two more columns, per camera file: `nwb_max_abs_difference`, the largest difference in seconds between the NWB file's video timestamps and the times a conversion would write now, over the frames that position uses (those after the timing pause); and `nwb_max_abs_difference_video`, the same over every frame of the video. A large `nwb_max_abs_difference` means that camera's position timestamps in the NWB file are off by that much; a large `nwb_max_abs_difference_video` alone means only video frames before the pause are. Reconvert the session to fix either. An NWB file converted with this version gives 0 for both.
