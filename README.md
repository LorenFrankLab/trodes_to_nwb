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

With PTP (Precision Time Protocol), the cameras and the recording computer share one clock, and Trodes stores the camera's own timestamp for each frame, on the camera clock (`HWTimestamp` in the `.cameraHWSync` file). The `.rec` header says whether PTP was enabled. When it was, the converter uses the camera clock for the position and video timestamps; otherwise it aligns the camera frames to the camera DIO ticks, and maps each video's camera clock onto the recording's system time with a linear fit to those aligned frames (the camera clock itself is never used as the time).

The header flag does not mean that the camera clock was on PTP time: a camera can record with its clock counting from power-on (1970), lock to PTP time partway through a recording, or run seconds to hours off. So with PTP, the converter checks every frame against the frame's arrival time at the recording computer: the `.rec` file's raw SysClock at the frame's packet. PTP camera time and SysClock are both on the recording computer's clock, so they are compared directly.

Arrival times are noisy: packets arrive in USB/ethernet blocks (a few ms of jitter), and the computer sometimes stalls and then delivers several frames at once, a quarter of a second late. The camera clock is precise, and locking to or unlocking from PTP time steps it. So the check works per camera clock segment: each camera file is split where its camera clock is discontinuous (it steps by more than half a frame period beyond what the frame count says, the frame counter restarts, as at the acquisition timing pause, or the clock crosses into or out of 1970), and where the frames' arrival time minus camera clock steps by more than 30 ms and stays there for more than 5 s (the median over the next 10 s of frames against the median over the previous 10 s): a camera clock step that coincides with an acquisition stall of the same size looks like one normal frame on the camera clock, and the `.rec` time base can step too, while a delivery stall makes only a few frames late and a slewed camera clock drifts by only a few ms in 10 s. Frames that arrive late for up to 60 s and then on time again, as while the computer catches up after a long stall, do not split it either. In each segment, a straight line is fitted to the frames' arrival times against their camera clock, ignoring frames that arrived late. A frame's camera clock is on PTP time if it is after 1970 and its camera clock time minus its segment's line is within `ptp_offset_window`, by default -0.25 to +0.10 s: on lab data, frames arrive 0-200 ms after their camera timestamp (typically 40-60 ms). So a frame delivered late does not count as off PTP time. Frames whose arrival time is not known, because the stream had stopped or stalled when they arrived (every frame of a run sharing one `PosTimestamp`, the first one included, since the counter may already have been frozen when it arrived), or their packet falls in a gap of the `.rec` file (a stall; the packets around it are more than 10 ms apart), are not used for the fit and are checked on their segment's line. The line's slope can differ from 1 (a free-running camera clock drifts), so a segment can be partly on PTP time.

Frames whose camera clock is not on PTP time are timed from the `.rec` clock instead, in both position and video: on their segment's line, so the camera clock gives their spacing and the arrival times its offset.

- If the camera file has enough frames on PTP time (at least 30), the line is shifted by the camera's latency (the median difference over the frames on PTP time of the nearest camera clock segment that has at least 30, since the latency can change when the camera restarts). These times are typically within 1 ms; up to about 5 ms where the camera's latency drifts within the file (measured on 20 lab cameras that stayed on PTP time, by timing 1-300 s of their frames this way: 99% of frames within 0.1-0.8 ms on most cameras, about 5 ms on two).
- Otherwise the camera file is untimed: on the line alone its frames would be late by the camera's frame latency, typically 40-100 ms, and another camera's latency is not used, so they get no times, and the camera's position is not written to the NWB file; its video file is copied (or converted) to the video directory as usual but not added to the NWB file, which would need a time for every frame. The session's other cameras, and the rest of the session, convert as usual.

Each affected camera file is logged as one warning, the session's conversion ends with a camera timing summary, and the descriptions of the camera's position and video series say how much of it was timed from the `.rec` clock. The frames are listed in the NWB file's `camera_timing_fallback` intervals table, one row per run of consecutive frames within one camera clock segment, split where the camera made no frames for more than 1.5 frame intervals (from the first frame's time to one frame interval after the last frame's, or to the next frame's time if that is earlier, so rows don't overlap; sorted by start time), with columns `start_time`, `stop_time`, `camera_file`, `reason` (`clock_1970`: camera clock counting from power-on; `clock_offset`: camera clock outside the window), `method` (`rec_time_plus_latency`, or `untimed` for a camera file without times) and `latency` (seconds added to the fitted arrival time; NaN for `untimed`). An `untimed` camera file has one row, spanning its epoch's `.rec` packets (first to last), with the reason of most of its frames that were not on PTP time. The table is only there if it has a row:

```python
from pynwb import NWBHDF5IO

with NWBHDF5IO("/path/to/output/file.nwb", "r") as io:
    fallback = io.read().intervals["camera_timing_fallback"].to_dataframe()
```

To exclude these times from an analysis, drop the samples between each row's `start_time` and `stop_time` of the `rec_time_plus_latency` rows. Spyglass imports only the `epochs` intervals table, so it does not import this one (Spyglass support: follow-up, LorenFrankLab/spyglass#1739).

To stop instead of falling back, call `create_nwbs(..., on_ptp_mismatch="raise")`: it checks all camera files of a session and then raises one error listing every affected file, before copying any video or writing the NWB file. To ignore PTP for a recording and align all its cameras to the camera DIO ticks, use `disable_ptp=True`. This needs a `camera ticks` DIO channel in the metadata.

Cameras often run before, after or without the `.rec` recording. Frames that arrived while the `.rec` was not recording have no arrival time to check: a camera clock segment none of whose frames has one (for example, a camera restarted after the `.rec` stopped; a segment that only follows a frame counter restart, with the clock advancing by one frame, is checked with the segment before or after it), and every frame of a camera file whose epoch has no `.rec` file. These frames keep their camera clock times unchecked, as on earlier versions, and are listed with reason `outside_rec` and method `ptp_unchecked`; if the `.rec` counter restarts within a `.rec` file, so that no frame can be matched to a packet, the camera file's frames are listed the same way with reason `counter_restart`. Unchecked frames whose camera clock is in 1970 are not on PTP time and cannot be timed: they get no times (method `untimed`, reason `clock_1970`; the row spans from the timed frame before them to the one after them, or to the epoch's first or last `.rec` packet, NaN without a `.rec` file), the camera's video file is copied but not added to the NWB file, and its position leaves them out. Each such camera file is logged as one warning, and its position and video series descriptions say how many frames are unchecked or left out.

Frames can also arrive late for a short time: when the recording computer falls behind, or for the first half second after a camera starts. If they are on time again within 60 s, they are only late and nothing changes. If instead the camera stops or restarts before they are on time again (or they are late from the camera's start), their arrival times look the same as those of a camera clock that is behind. Such frames, for up to 60 s, keep their camera clock times unchecked and are listed with reason `late_arrival` and method `ptp_unchecked`, unless the camera clock itself steps after them, or they are 10 s late or more, which shows that it was wrong.

The window has to allow for any camera's delay, so a camera's or the recording computer's clock can be off by less than that without being noticed. The log, and the descriptions of the camera's position and video series, warn if the camera clock minus the arrival time:

- shifts by more than 30 ms within the file: either the camera's or the recording computer's clock was off for part of the file, or the frames took longer to arrive, as when the camera restarts at another frame rate; the difference does not tell which.
- is above zero: frames cannot arrive before they are taken, so one of the two clocks is off by at least that much.

The frame times are not changed.

The conversion raises, naming the camera file and frames, if timing frames from the `.rec` clock would make a camera's frame times go backwards (where they meet frames on PTP time; for example, a camera clock that drifts out through the window's upper edge), or if there is no timing pause. These are unexpected; please report them as an issue. As a last resort only, `disable_ptp=True` converts the session without PTP.

Known limitations:

- An epoch can be split across `.rec` files whose counter starts over in each. A camera's `PosTimestamp` then drops where the counter restarted, so its frames are split at those drops and each part is matched to one file's packets: in order if there are as many parts as files, otherwise starting from the `.rec` file named like the camera file. If neither applies, the conversion raises, naming the camera file: name it after the `.rec` file it was recorded with, or give the `.rec` files separate epochs. If the counter restarts within a `.rec` file, frames cannot be matched to packets: the check does not run for that file's epoch's cameras, their camera clock times are used as before, and they are listed with reason `counter_restart`.

### Checking recordings and converted NWB files

`check_camera_timing` runs the same check on the `.rec` and `.cameraHWSync` files without converting them, including the search for the timing pause, and returns one row per camera file: `epoch`, `camera_file`, `n_frames`, `n_bad` (frames not on PTP time), `bad_seconds` and `n_stretches` (what conversion times from the `.rec` clock), `latency`, `latency_vs_session_median` (`latency` minus the median over the session's camera files; NaN with fewer than two: the window is wide, and a camera off its rig's usual latency stands out here), `reason`, `action` (`none`, `partial_fallback`, `untimed` when no frame gets a time, `not_checked` when no frame has a `.rec` arrival time, e.g. the epoch has no `.rec` file, or `error`), `max_abs_offset` (seconds; the largest de-jittered offset, camera clock minus its segment's line, as used for the window, not the raw per-frame difference) and `error` (the error conversion would raise for that camera file, such as no timing pause, or for the session's `.rec` files, such as files out of order or only some with SysClock, in which case the frames are not timed; or empty). Sessions whose `.rec` header does not enable PTP are skipped. `.rec` files with and without ephys (behavior-only) are both handled.

The check reads only the `.rec` files of epochs that have a `.cameraHWSync` file, but it reads each of those in full (every packet's Trodes timestamp and SysClock), which takes about as long as copying them once, or twice that for a file larger than the computer's free memory (the two are read in separate passes; on a 32 GB file, the first took 290–305 s and the second 0.3–1.3 s from memory). For large sessions, or data on slow network storage, select epochs with `query_expression`:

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
