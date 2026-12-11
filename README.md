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
    + `disable_ptp`: Align position and video to the camera DIO ticks instead of the camera clock's PTP time, even if the `.rec` header says PTP was enabled (without a camera DIO channel, time them by their arrival at the recording computer). Defaults to `False`. See [Video and position timing](#video-and-position-timing).
    + `ptp_offset_window`: With PTP, the `(min, max)` difference in seconds between a frame's camera clock time and the `.rec` clock time of its arrival for the camera clock to count as on PTP time. Defaults to `(-0.25, 0.10)`. See [Video and position timing](#video-and-position-timing).
    + `on_ptp_mismatch`: `"fallback"` (default) times camera frames that are not on PTP time from the `.rec` clock; `"raise"` stops with one error listing every affected camera file of the session. See [Video and position timing](#video-and-position-timing).

    For complete example code of the conversion, see the [tutorial notebook](notebooks/conversion_tutorial.ipynb)

## Video and position timing

With PTP (Precision Time Protocol), the cameras and the recording computer share one clock, and Trodes stores each camera frame's exposure time on the camera clock (`HWTimestamp` in the `.cameraHWSync` file). The `.rec` header says whether PTP was enabled. When it was, the converter uses the camera clock for the position and video timestamps; otherwise it gives each camera frame the time of the camera DIO pulse that triggered it, on the ephys time base (see [Without PTP, with camera DIO](#without-ptp-with-camera-dio); the camera clock itself is never used as the time). A session without PTP and without a camera DIO channel is timed by the frames' arrival times instead; see [Without PTP or camera DIO](#without-ptp-or-camera-dio).

The header flag does not mean that the camera clock was on PTP time: a camera can record with its clock counting from power-on (1970), lock to PTP time partway through a recording, or run seconds to hours off. So with PTP, the converter checks every frame against the frame's arrival time at the recording computer: the `.rec` file's raw SysClock at the frame's packet. PTP camera time and SysClock are both on the recording computer's clock, so they are compared directly.

Arrival times are noisy: packets arrive in USB/ethernet blocks (a few ms of jitter), and the computer sometimes stalls and then delivers several frames at once, a quarter of a second late. The camera clock is precise, and locking to or unlocking from PTP time steps it. So the check works per camera clock segment: each camera file is split where its camera clock is discontinuous (it steps by more than half a frame period beyond what the frame count says, the frame counter restarts, as at the acquisition timing pause, or the clock crosses into or out of 1970), and where the frames' arrival time minus camera clock steps by more than 30 ms and stays there for more than 5 s (the median over the next 10 s of frames against the median over the previous 10 s): a camera clock step that coincides with an acquisition stall of the same size looks like one normal frame on the camera clock, and the `.rec` time base can step too, while a delivery stall makes only a few frames late and a slewed camera clock drifts by only a few ms in 10 s. In each segment, a straight line is fitted to the frames' arrival times against their camera clock, ignoring frames that arrived late. A frame's camera clock is on PTP time if it is after 1970 and its camera clock time minus its segment's line is within `ptp_offset_window`, by default -0.25 to +0.10 s: on lab data, frames arrive 0-200 ms after exposure (typically 40-60 ms). So a frame delivered late does not count as off PTP time. Frames whose arrival time is not known, because they arrived while the `.rec` clock was paused or stopped (every frame of a run sharing one `PosTimestamp`, the first one included, since the counter may already have been frozen when it arrived), or their packet falls in a gap of the `.rec` file (a pause; the packets around it are more than 10 ms apart), are not used for the fit and are checked on their segment's line. The line's slope can differ from 1 (a free-running camera clock drifts), so a segment can be partly on PTP time.

Frames whose camera clock is not on PTP time are timed from the `.rec` clock instead, in both position and video: on their segment's line, so the camera clock gives their spacing and the arrival times its offset.

- If the camera file has enough frames on PTP time (at least 30), the line is shifted by that file's camera latency (the median difference over its frames on PTP time). These times are accurate to the fit, typically under 1 ms, plus any error in the latency, which varies by a median of 3 ms within a camera file on lab data.
- Otherwise every frame of the camera file is timed on the line alone, at its typical arrival time, which is late by the camera's frame latency, typically 40-100 ms. The session's other cameras keep their PTP times.

Each affected camera file is logged as one warning, the session's conversion ends with a camera timing summary, and the descriptions of the camera's position and video series say how much of it was timed from the `.rec` clock. The frames are listed in the NWB file's `camera_timing_fallback` intervals table, one row per run of consecutive frames within one camera clock segment, split where the camera made no frames for more than 1.5 frame intervals (from the first frame's time to one frame interval after the last frame's, or to the next frame's time if that is earlier, so rows don't overlap; sorted by start time), with columns `start_time`, `stop_time`, `camera_file`, `reason` (`clock_1970`: camera clock counting from power-on; `clock_offset`: camera clock outside the window; `no_camera_dio`: no PTP and no camera DIO channel; `no_dio_pulse`: no PTP, and the frame has no camera DIO pulse; `dio_pulse_off_line`: no PTP, and in a short stretch beside a `.rec` pause the frames' pulses disagree with the camera clock; see below), `method` (`rec_time_plus_latency`, `rec_time_at_arrival` or `dio_pulse_line`) and `latency` (seconds added to the fitted arrival time; NaN for `rec_time_at_arrival` and `dio_pulse_line`). `rec_time_at_arrival` rows cover the whole camera file, so for a PTP camera they can include a few frames whose camera clock was within the window. The table is only there if some frames were timed from the `.rec` clock:

```python
from pynwb import NWBHDF5IO

with NWBHDF5IO("/path/to/output/file.nwb", "r") as io:
    fallback = io.read().intervals["camera_timing_fallback"].to_dataframe()
```

To exclude these times from an analysis, drop the samples between each row's `start_time` and `stop_time` (for example, only the `rec_time_at_arrival` rows if a few ms of error is acceptable). Spyglass imports only the `epochs` intervals table, so it does not import this one (Spyglass support: follow-up, LorenFrankLab/spyglass#1739).

To stop instead of falling back, call `create_nwbs(..., on_ptp_mismatch="raise")`: it checks all camera files of a session and then raises one error listing every affected file, before copying any video or writing the NWB file. To ignore PTP for a recording and align all its cameras to the camera DIO ticks, use `disable_ptp=True`. This needs a `camera ticks` DIO channel in the metadata; without one, the cameras are timed by their arrival times (see [Without PTP or camera DIO](#without-ptp-or-camera-dio)).

The conversion raises, naming the camera file and frames, if timing frames from the `.rec` clock would make a camera's frame times go backwards (where they meet frames on PTP time; for example, a camera clock that drifts out through the window's upper edge), if a camera clock segment has no frame whose arrival time is known and the clock steps at both of its ends (a segment that only follows a frame counter restart, with the clock advancing by one frame, is checked with the segment before or after it; a segment before the acquisition timing pause, which position drops, keeps its camera clock times unchecked and is logged at INFO, as on earlier versions), or if there is no timing pause. These are unexpected; please report them as an issue. As a last resort only, `disable_ptp=True` converts the session without PTP.

Known limitations:

- If the `.rec` counter restarts within an epoch (an epoch split across `.rec` files whose counter starts over), frames cannot be matched to packets: the check does not run for that epoch's cameras, their camera clock times are used as before, and a warning names the file. Without PTP or camera DIO, the camera cannot be timed and this raises an error naming the file.
- An epoch's camera files can only be checked if the epoch has a `.rec` file; with PTP, or without PTP or camera DIO, a camera file in an epoch without one raises an error.

### Without PTP, with camera DIO

Without PTP, each camera exposure sends a pulse on the camera DIO channel (a `behavioral_events` entry in the metadata whose name contains `camera ticks` and that has more than 100 entries in the epoch; if several have, the one whose pulses the camera's frames match as below, and the conversion raises if they match none or more than one), recorded on the `.rec` clock. Each frame after the acquisition timing pause gets the time of the rising edge of its own pulse, so position and video are on the ephys time base to within the DIO sampling, with no camera latency. Frames are matched to pulses in three steps:

1. **Acquisition runs.** The camera file is split where the camera restarts acquisition: its frame counter (`HWframeCount`) restarts at 1, at the acquisition timing pause and sometimes mid-file (issue #261). The 16-bit counter also wraps from 65535 to 1; a wrap advances the camera clock by one frame period, a restart by the pause in acquisition, so they are told apart. The frame period is fitted to the camera clock against the frame count (over steps of up to 10 frames), not taken as the median step: the camera clock is quantized, and a median off by 7 us adds up to more than half a frame period over a delivery gap of thousands of frames (SC127 20250923). Within a run, the camera clock steps where it advances by more than half a frame period more or less than the frame count says (SC157 20261015: 1.50 s for one frame); the run is split there into camera clock segments. A camera file whose frame counter never restarts has no timing pause (the camera started after it, as in 8 SC38 files): its one run is matched like a run after the pause, and position keeps all its frames.
2. **Anchor.** When the camera restarts acquisition it stops triggering, so the pulse train has a gap (0.5-0.6 s at the timing pause on lab data, at least 0.54 s at mid-file restarts). Each run is anchored once: frame count `c` goes with the `c`-th pulse after the last gap of at least 0.4 s before the run's first frame with a known arrival time (for a camera file whose counter never restarts, the start of the pulse train counts as such a gap if the `.rec` file recorded for at least 0.4 s before it). This is checked: no pulse is missing between the gap and that frame, and the frame arrived 0-1 s after its pulse. After a camera clock step, the next segment is anchored by count from the last matched frame before the step (frame count still says which pulse is whose), if no pulse is missing between them. A run whose pulses cannot be counted from a gap (no gap before it, a pulse missing, the anchor frame arriving outside 0-1 s after its pulse, or the same gap as the run before it: e.g. a restart whose pulse train pauses less than 0.4 s, or whose pulses resume only seconds after the restart, as in SC104 20250628 01_s1) is anchored on the camera clock line of the last 60 s of matched frames before it, carried across the restart (the camera clock does not step there) for at most 60 s: the frames in the first second from the first frame with a pulse within half a frame period of the line get the nearest pulse, which must be within a quarter of a frame period of it, and their pulse index must step as their frame count does over regular stretches of the pulse train; the carry is logged at INFO. A line is never carried from the frames before the timing pause, which are not matched: the last frames exposed before the pause can be missing from the camera file (two on each camera of the ginny sample data), so their pulses cannot be counted back from the pause. Arrival times are not used to pair frames with pulses: the camera latency (50-119 ms on lab data) is more than a frame period and differs between cameras.
3. **Camera clock line.** Pulses are not counted after the anchor, because a `.rec` pause drops the pulses during it while the camera keeps exposing. The run's later frames are matched 10 s of camera clock at a time: a line through the pulse times of the last 60 s of matched frames against their camera clock predicts each frame's pulse time, and the nearest pulse within half a frame period is its pulse. The line carries straight across a `.rec` pause (but not across a camera clock step), and the frames exposed during it have no pulse. A sliding line, not one line per file, because a free-running camera clock's rate against the `.rec` clock wanders (about 2 ms against one line over 15 min on lab data); over a minute that is microseconds.

A matched pulse more than a quarter of a frame period off the line means the camera clock and the pulses disagree. One cause is a sub-second step of the `.rec` time base (issue #279): the converter's timestamps are linear in the Trodes counter, and where the counter jumps but SysClock does not (below #277's 1 s check), the pulses after the jump shift against the camera clock, which runs on (SC127 20250922 07_s4: +28.1 ms, 90.4 ms frames; 20250923 04_r2: +21.9 ms, 32.9 ms frames). If the `.rec` file has SysClock, and from the pulse of the last frame on the line to the off pulse the counter advances more than SysClock, the off pulse's frame is the later frame whose camera clock advance from the frame on the line matches SysClock's (to within a quarter of a frame period). SysClock does not depend on the counter and spans `.rec` pauses, so this count holds where pulses are missing in between (as on both SC127 files) or the step is at a `.rec` pause, and the arrival times check it afterwards. The step (the time between those pulses minus that camera clock advance) starts where the time base steps against SysClock; it is taken out of the later pulse times for matching only, and the frames are matched again. Each frame keeps its own pulse time, on the ephys time base, which steps with the pulses, so video and position stay aligned with the ephys. The camera file gets one warning naming each step (size, packet and `.rec` file). Frames exposed during a `.rec` pause at the step have no pulse and get the line, on one side of the step or the other (the time base is not defined during the pause), so they can be off by up to the step's size; they are listed as `no_dio_pulse`, and the warning and the table description say so. Without SysClock, the conversion raises as below. Otherwise, if a pulse is off the line in a short stretch of the pulse train (at most 10 matched frames and 1 s of camera clock between gaps, so beside a `.rec` pause, and not the anchored frames), none of the stretch's frames get a pulse: the pulse train can be irregular where the `.rec` file resumes (SC100 20250529: an extra edge 22 ms after the first pulse, then 7 frames before the camera restarted, the last 6 of them in the stretch; the only such stretch found on lab data). In a longer stretch, or anywhere else, the conversion raises.

Frames without a pulse (exposed during a `.rec` pause, or before or after the recording, or in such a short stretch) are timed on the line through the pulse times of the matched frames in the 60 s of camera clock before and after them, within their camera clock segment. They are logged as one warning per camera file, noted in the position and video series descriptions, and listed in `camera_timing_fallback` with reason `no_dio_pulse` (`dio_pulse_off_line` for the frames of such a short stretch), method `dio_pulse_line` and latency NaN. Frames before the acquisition timing pause, which position drops, get the line of the first minute after it, extrapolated on their camera clock, and are not listed. Position and video use the same per-frame times. Each camera file's match is logged at INFO: frames matched, runs, the largest pulse minus line difference, and the median arrival latency.

The conversion raises, naming the camera file and saying what failed, if a run cannot be anchored by counting pulses from a gap (no gap of at least 0.4 s in the pulse train before it, a pulse missing between the gap and the anchor frame, or the anchor frame arriving outside 0-1 s after its pulse) nor on the carried camera clock line (no matched frame before it, as for the run after the timing pause in SC104 20250628 01_s1, no pulse near the line within 60 s, or a check fails), the camera clock steps where pulses are missing (a `.rec` pause between the last matched frame and the step), the camera clock steps before the timing pause, a matched pulse is more than a quarter of a frame period off the line other than in a short stretch as above and not across a time base step it can be counted across (if the `.rec` file has SysClock and, between that pulse and the last one on the line, the Trodes counter advances more than SysClock by over a quarter of a frame period, the error gives the step and the packet near which the time base steps against SysClock (a running median, so that a `.rec` pause that shows in SysClock one packet before the counter is not taken for it), and says that the pulses cannot be counted across it), the frames of a stretch of the pulse train of at least 50 frames after a gap arrive more than half a frame period later or earlier after their matched pulses than at the start of their run (the line was carried across the gap onto the wrong pulses, e.g. because the `.rec` time base stepped there by whole frame periods, issue #260; shorter stretches are not compared, their median latency varies by several ms), the epoch's Trodes counter starts over (an epoch split across `.rec` files whose counter restarts, so a frame's `PosTimestamp` could be either file's packet), or the frame times do not increase. These are unexpected; please report them as an issue. Not supported: non-PTP cameras whose camera clock is already on the system clock, several camera DIO channels for one epoch (the first with enough entries is used), and single out-of-sequence frame counts.

### Without PTP or camera DIO

Without PTP, camera frames are aligned to the camera DIO channel: a `behavioral_events` entry in the metadata whose name contains `camera ticks`. If there is none (for example `behavioral_events: []`), each camera's frames are timed like a PTP camera file with too few frames on PTP time: split into camera clock segments, and timed on each segment's line through the frames' arrival times against their camera clock, with no latency term. The times are therefore late by the camera's frame latency, typically 40-100 ms, but they follow the camera clock's spacing and are on the ephys time base, wherever the camera clock is set. The arrival times here are the NWB timestamps of the frames' packets (the converter's timestamps, the time base of the ephys), not the raw SysClock, which can differ from them by seconds across a `.rec` pause. Position and video use the same times. Each such camera file is logged as one warning (there is no camera timing summary without PTP), noted in its position and video series descriptions, and listed in `camera_timing_fallback` with reason `no_camera_dio`, method `rec_time_at_arrival` and latency NaN. Another camera's latency is never borrowed: cameras in a session differ by 20-250 ms. Frames before the acquisition timing pause whose arrival time is not known (a PTP camera keeps their camera clock times unchecked; see above) get the line of the next camera clock segment, extrapolated on their camera clock, since a free-running camera clock does not step when acquisition restarts; they are in the `camera_timing_fallback` rows too, and position drops them as usual.

Because the frames are timed on the line itself, their arrival times must follow it. A persistent step between the `.rec` clock and the camera clock splits the camera clock segment, as with PTP, so each side gets its own line (for example a 0.1 s step of the `.rec` time base where the Trodes counter advanced without SysClock, as in 20250923_SC127 epoch 4); if that makes frame times go backwards (for example the Trodes counter stopped during a `.rec` pause while the camera ran on, so the frames exposed during the pause would run past those after it), the conversion raises an error naming the camera file and frames. If the median arrival time over any 10 s of camera clock is more than 0.1 s off its segment's line (the clocks disagree in a way that is not a step: the `.rec` file's timestamps are wrong, as when its SysClock and Trodes counter disagree, issue #260, or the camera clock's rate changes), the conversion also raises rather than put frames that far off the ephys. A camera DIO channel that is listed but has too few ticks in an epoch also raises an error, as does an epoch without a `.rec` file or whose `.rec` counter restarts (see the limitations above).
