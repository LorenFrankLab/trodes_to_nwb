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
    + `disable_ptp`: Align position and video to the camera DIO ticks instead of the camera clock's PTP time, even if the `.rec` header says PTP was enabled (without a camera DIO channel, the cameras get no times). Defaults to `False`. See [Video and position timing](#video-and-position-timing).
    + `ptp_offset_window`: With PTP, the `(min, max)` difference in seconds between a frame's camera clock time and the `.rec` clock time of its arrival for the camera clock to count as on PTP time. Defaults to `(-0.25, 0.10)`. See [Video and position timing](#video-and-position-timing).
    + `on_ptp_mismatch`: `"fallback"` (default) times camera frames that are not on PTP time from the `.rec` clock; `"raise"` stops with one error listing every affected camera file of the session. See [Video and position timing](#video-and-position-timing).

    For complete example code of the conversion, see the [tutorial notebook](notebooks/conversion_tutorial.ipynb)

## Video and position timing

With PTP (Precision Time Protocol), the cameras and the recording computer share one clock, and Trodes stores the camera's own timestamp for each frame, on the camera clock (`HWTimestamp` in the `.cameraHWSync` file). The `.rec` header says whether PTP was enabled. When it was, the converter uses the camera clock for the position and video timestamps; otherwise it gives each camera frame the time of its own camera DIO pulse, on the ephys time base (see [Without PTP, with camera DIO](#without-ptp-with-camera-dio); the camera clock itself is never used as the time). Without PTP and without a camera DIO channel, the cameras get no times; see [Without PTP or camera DIO](#without-ptp-or-camera-dio).

The header flag does not mean that the camera clock was on PTP time: a camera can record with its clock counting from power-on (1970), lock to PTP time partway through a recording, or run seconds to hours off. So with PTP, the converter checks every frame against the frame's arrival time at the recording computer: the `.rec` file's raw SysClock at the frame's packet. PTP camera time and SysClock are both on the recording computer's clock, so they are compared directly.

Arrival times are noisy: packets arrive in USB/ethernet blocks (a few ms of jitter), and the computer sometimes stalls and then delivers several frames at once, a quarter of a second late. The camera clock is precise, and locking to or unlocking from PTP time steps it. So the check works per camera clock segment: each camera file is split where its camera clock is discontinuous (it steps by more than half a frame period beyond what the frame count says, the frame counter restarts, as at the acquisition timing pause, or the clock crosses into or out of 1970), and where the frames' arrival time minus camera clock steps by more than 30 ms and stays there for more than 5 s (the median over the next 10 s of frames against the median over the previous 10 s): a camera clock step that coincides with an acquisition stall of the same size looks like one normal frame on the camera clock, and the `.rec` time base can step too, while a delivery stall makes only a few frames late and a slewed camera clock drifts by only a few ms in 10 s. Frames that arrive late for up to 60 s and then on time again, as while the computer catches up after a long stall, do not split it either. In each segment, a straight line is fitted to the frames' arrival times against their camera clock, ignoring frames that arrived late. A frame's camera clock is on PTP time if it is after 1970 and its camera clock time minus its segment's line is within `ptp_offset_window`, by default -0.25 to +0.10 s: on lab data, frames arrive 0-200 ms after their camera timestamp (typically 40-60 ms). So a frame delivered late does not count as off PTP time. Frames whose arrival time is not known, because the stream had stopped or stalled when they arrived (every frame of a run sharing one `PosTimestamp`, the first one included, since the counter may already have been frozen when it arrived), or their packet falls in a gap of the `.rec` file (a stall; the packets around it are more than 10 ms apart), are not used for the fit and are checked on their segment's line. The line's slope can differ from 1 (a free-running camera clock drifts), so a segment can be partly on PTP time.

Frames whose camera clock is not on PTP time are timed from the `.rec` clock instead, in both position and video: on their segment's line, so the camera clock gives their spacing and the arrival times its offset.

- If the camera file has enough frames on PTP time (at least 30), the line is shifted by the camera's latency (the median difference over the frames on PTP time of the nearest camera clock segment that has at least 30, since the latency can change when the camera restarts). These times are typically within 1 ms; up to about 5 ms where the camera's latency drifts within the file (measured on 20 lab cameras that stayed on PTP time, by timing 1-300 s of their frames this way: 99% of frames within 0.1-0.8 ms on most cameras, about 5 ms on two).
- Otherwise the camera file is untimed: on the line alone its frames would be late by the camera's frame latency, typically 40-100 ms, and another camera's latency is not used, so they get no times, and the camera's position is not written to the NWB file; its video file is copied (or converted) to the video directory as usual but not added to the NWB file, which would need a time for every frame. The session's other cameras, and the rest of the session, convert as usual.

Each affected camera file is logged as one warning, the session's conversion ends with a camera timing summary, and the descriptions of the camera's position and video series say how much of it was timed from the `.rec` clock. The frames are listed in the NWB file's `camera_timing_fallback` intervals table, one row per run of consecutive frames within one camera clock segment, split where the camera made no frames for more than 1.5 frame intervals (from the first frame's time to one frame interval after the last frame's, or to the next frame's time if that is earlier, so rows don't overlap; sorted by start time), with columns `start_time`, `stop_time`, `camera_file`, `reason` (`clock_1970`: camera clock counting from power-on; `clock_offset`: camera clock outside the window; `no_camera_dio`: no PTP and no camera DIO channel; `no_dio_match`: no PTP, and the camera's frames cannot be matched to its camera DIO pulses; `no_dio_pulse`: no PTP, and the frame has no camera DIO pulse; `dio_pulse_off_line`: no PTP, and in a short stretch beside a `.rec` pause the frames' pulses disagree with the camera clock; see below), `method` (`rec_time_plus_latency`, `untimed` for a camera file without times, or `dio_pulse_line`) and `latency` (seconds added to the fitted arrival time; NaN for `untimed` and `dio_pulse_line`). An `untimed` camera file has one row, spanning its epoch's `.rec` packets (first to last), with the reason of most of its frames that were not on PTP time. The table is only there if it has a row:

```python
from pynwb import NWBHDF5IO

with NWBHDF5IO("/path/to/output/file.nwb", "r") as io:
    fallback = io.read().intervals["camera_timing_fallback"].to_dataframe()
```

To exclude these times from an analysis, drop the samples between each row's `start_time` and `stop_time` of the `rec_time_plus_latency` rows. Spyglass imports only the `epochs` intervals table, so it does not import this one (Spyglass support: follow-up, LorenFrankLab/spyglass#1739).

To stop instead of falling back, call `create_nwbs(..., on_ptp_mismatch="raise")`: it checks all camera files of a session and then raises one error listing every affected file, before copying any video or writing the NWB file. To ignore PTP for a recording and align all its cameras to the camera DIO ticks, use `disable_ptp=True`. This needs a `camera ticks` DIO channel in the metadata; without one, the cameras get no times (see [Without PTP or camera DIO](#without-ptp-or-camera-dio)).

Cameras often run before, after or without the `.rec` recording. Frames that arrived while the `.rec` was not recording have no arrival time to check: a camera clock segment none of whose frames has one (for example, a camera restarted after the `.rec` stopped; a segment that only follows a frame counter restart, with the clock advancing by one frame, is checked with the segment before or after it), and every frame of a camera file whose epoch has no `.rec` file. These frames keep their camera clock times unchecked, as on earlier versions, and are listed with reason `outside_rec` and method `ptp_unchecked`; if the `.rec` counter restarts within a `.rec` file, so that no frame can be matched to a packet, the camera file's frames are listed the same way with reason `counter_restart`. Unchecked frames whose camera clock is in 1970 are not on PTP time and cannot be timed: they get no times (method `untimed`, reason `clock_1970`; the row spans from the timed frame before them to the one after them, or to the epoch's first or last `.rec` packet, NaN without a `.rec` file), the camera's video file is copied but not added to the NWB file, and its position leaves them out. Each such camera file is logged as one warning, and its position and video series descriptions say how many frames are unchecked or left out.

Frames can also arrive late for a short time: when the recording computer falls behind, or for the first half second after a camera starts. If they are on time again within 60 s, they are only late and nothing changes. If instead the camera stops or restarts before they are on time again (or they are late from the camera's start), their arrival times look the same as those of a camera clock that is behind. Such frames, for up to 60 s, keep their camera clock times unchecked and are listed with reason `late_arrival` and method `ptp_unchecked`, unless the camera clock itself steps after them, or they are 10 s late or more, which shows that it was wrong.

The window has to allow for any camera's delay, so a camera's or the recording computer's clock can be off by less than that without being noticed. The log, and the descriptions of the camera's position and video series, warn if the camera clock minus the arrival time:

- shifts by more than 30 ms within the file: either the camera's or the recording computer's clock was off for part of the file, or the frames took longer to arrive, as when the camera restarts at another frame rate; the difference does not tell which.
- is above zero: frames cannot arrive before they are taken, so one of the two clocks is off by at least that much.

The frame times are not changed.

The conversion raises, naming the camera file and frames, if timing frames from the `.rec` clock would make a camera's frame times go backwards (where they meet frames on PTP time; for example, a camera clock that drifts out through the window's upper edge), or if there is no timing pause. These are unexpected; please report them as an issue. As a last resort only, `disable_ptp=True` converts the session without PTP.

Known limitations:

- An epoch can be split across `.rec` files whose counter starts over in each. A camera's `PosTimestamp` then drops where the counter restarted, so its frames are split at those drops and each part is matched to one file's packets: in order if there are as many parts as files, otherwise starting from the `.rec` file named like the camera file. If neither applies, the conversion raises, naming the camera file: name it after the `.rec` file it was recorded with, or give the `.rec` files separate epochs. If the counter restarts within a `.rec` file, frames cannot be matched to packets: the check does not run for that file's epoch's cameras, their camera clock times are used as before, and they are listed with reason `counter_restart`.

### Without PTP, with camera DIO

Without PTP, each camera exposure sends a pulse on the camera DIO channel (a `behavioral_events` entry in the metadata whose name contains `camera ticks` and that has more than 100 entries in the epoch; if several have, the one whose pulses the camera's frames match as below, best across the timing pause; the conversion raises if they match more than one equally well, or if every channel is another camera's), recorded on the `.rec` clock. Each frame after the acquisition timing pause gets the time of the rising edge of its own pulse, so position and video are on the ephys time base to within the DIO sampling, with no camera latency. Frames are matched to pulses in three steps:

1. **Acquisition runs.** The camera file is split where the camera restarts acquisition: its frame counter (`HWframeCount`) restarts at 1, at the acquisition timing pause and sometimes mid-file (issue #261). The counter also wraps from 65535 to 1 (a 16-bit counter on PvAPI cameras); a wrap advances the camera clock by one frame period, a restart by the pause in acquisition, so they are told apart. The frame period is fitted to the camera clock against the frame count (over steps of up to 10 frames), not taken as the median step: the camera clock is quantized, and a median off by 7 us adds up to more than half a frame period over a delivery gap of thousands of frames (SC127 20250923). Within a run, the camera clock steps where it advances by more than half a frame period more or less than the frame count says (SC157 20261015: 1.50 s for one frame); the run is split there into camera clock segments. A camera file whose frame counter never restarts has no timing pause (the camera started after it, as in 8 SC38 files): its one run is matched like a run after the pause, and position keeps all its frames.
2. **Anchor.** When the camera restarts acquisition it stops sending pulses, so the pulse train has a gap (0.5-0.6 s at the timing pause on lab data, at least 0.54 s at the mid-file restarts seen on lab data; the timing blink after a Trodes Pause leaves such a gap, but a camera restart by Trodes' frame-stall watchdog or after a queue error has no minimum gap). Each run is anchored once: frame count `c` goes with the `c`-th pulse after the last gap of at least 0.4 s before the run's first frame with a known arrival time that agrees with the run's, within 0.1 s of the median arrival time minus camera clock of the run's first 60 s (arrival time minus camera clock stays within about 10 ms of its running median on lab data; a stale arrival time at a restart, such as RS64 20260627 drinking frame 7, 0.63 s early, would otherwise pick the wrong gap) (for a camera file whose counter never restarts, the start of the pulse train counts as such a gap if the `.rec` file recorded for at least 0.4 s before it). This is checked: no pulse is missing between the gap and that frame, and the frame arrived 0-1 s after its pulse (or, if it arrived later because the computer fell behind, the run's first frame did, after the same gap: SC127 20250919 07_h2). After a camera clock step, the next segment is anchored by count from the last matched frame before the step (frame count still says which pulse is whose), if no pulse is missing between them. A run whose pulses cannot be counted from a gap (no gap before it, a pulse missing, the anchor frame arriving outside 0-1 s after its pulse, or the same gap as the run before it: e.g. a restart whose pulse train pauses less than 0.4 s, or whose pulses resume only seconds after the restart, as in SC104 20250628 01_s1) is anchored on the camera clock line of the last 60 s of matched frames before it, carried across the restart (the camera clock does not step there) for at most 60 s: the frames in the first second from the first frame with a pulse within half a frame period of the line get the nearest pulse, which must be within a quarter of a frame period of it, and their pulse index must step as their frame count does over regular stretches of the pulse train; the carry is logged at INFO. A line is never carried from the frames before the timing pause, which are not matched: the last frames exposed before the pause can be missing from the camera file (two on each camera of the ginny sample data), so their pulses cannot be counted back from the pause. If the first pulse after a restart is missing (lost in a `.rec` gap) or extra, counting from the gap would put the whole run a whole number of frame periods off, with nothing left over to show it; where the carried camera clock line and the frames' arrival times both show such a shift, the run is anchored on the line instead. The run after the timing pause has no such line: if the `.rec` file has no packets where a pulse before its first one would be, its times may be whole frames late, which is logged as a warning and noted in the position and video descriptions (2 of 1,763 non-PTP lab recordings have a `.rec` gap there). Otherwise, arrival times are not used to pair frames with pulses: the camera latency (50-119 ms on most lab data, 22 ms on one behavior-only file, RS64 20260627 drinking) is often more than a frame period and differs between cameras and recordings.
3. **Camera clock line.** Pulses are not counted after the anchor, because a stall drops the pulses of the frames the camera exposes while the `.rec` file has no packets (SC64 20240914 13_h2: 4.17 s). A Trodes Pause leaves no frames in the camera file. The run's later frames are matched 10 s of camera clock at a time: a line through the pulse times of the last 60 s of matched frames against their camera clock predicts each frame's pulse time, and the nearest pulse within half a frame period is its pulse. The line carries straight across any gap in the `.rec` file (but not across a camera clock step), and frames exposed while the `.rec` file has no packets have no pulse. A sliding line, not one line per file, because a free-running camera clock's rate against the `.rec` clock wanders (about 2 ms against one line over 15 min on lab data); over a minute that is microseconds.

The pulses must be the camera's own. Another camera's pulses lie on a line against this camera's clock too, and would put its frames up to half a frame period or more off, so they are checked in two ways: they must be as far apart as the frames (within 1%), and, because the camera clock runs on through the timing pause, the pulses before the pause must be within 1 ms (plus 0.5 ms per second of pause, for the clocks' drift) of the camera clock line of the first second of frames after it (at most 0.51 ms on 1,164 lab recordings with one channel; another camera pauses for another time, and its channel is more than 1 ms off in 180 of 188 lab recordings with two channels at the camera's rate). If they are not, the conversion raises: check which channels are named `camera ticks` in the metadata. If another channel named `camera ticks` has at most 100 ticks in the epoch, that one may be the camera's own, so the camera is left out as below instead. If the camera has another channel whose pulses cannot be matched for the reasons below, the camera is left out instead. If several channels pass, the closest is used if the next is at least 0.1 ms further off. A file with no frames or pulses before the pause, or a pause over 60 s, cannot be checked across it.

A matched pulse more than a quarter of a frame period off the line means the camera clock and the pulses disagree. One cause is that the `.rec` time base jumps (issue #279): the converter's timestamps are linear in the Trodes counter, and on some recordings the counter jumps while SysClock and the camera clock run on, once by tens of ms (SC127 20250923 04_r2: +21.9 ms, 32.9 ms frames) or a few ms at a time (SC127 20250922 07_s4: 62 ms in 4 s, 144 ms in 8 min). The pulses then shift against the camera clock. So if the frames cannot be matched to the pulses, and the `.rec` file has SysClock, they are matched once more with the time base's movement against SysClock taken out of the pulse and arrival times: at each pulse, the median of the time base minus SysClock over the 10 ms on either side (SysClock has a few ms of jitter). SysClock does not depend on the counter and spans `.rec` gaps, so this also holds where pulses are missing at a jump. It is only for matching: each frame keeps its own pulse time, on the ephys time base, which moves with the pulses, so video and position stay aligned with the ephys. The camera file gets a warning saying how far the time base moves, and where most at once, in the log and in the descriptions of its position and video series: intervals across the movement are off by as much, in the ephys too. Frames exposed while the `.rec` file has no packets have no pulse; if the time base moves across that gap they can be off by up to as much. SysClock can also be late for a moment itself, when the recording computer stalls, and taking that out would put frames on other frames' pulses. So the second match must agree with the frame count: where the pulses are a frame period apart, none is missing, and each frame must get the pulse that counting from its neighbour gives. If one does not, the camera is left out as below. Files whose frames match without this are not changed by it. Without SysClock, the camera is left out as below. Otherwise, if a pulse is off the line in a short stretch of the pulse train (at most 10 matched frames and 1 s of camera clock between gaps, so beside a `.rec` pause, and not the anchored frames), none of the stretch's frames get a pulse: the pulse train can be irregular where the `.rec` file resumes (SC100 20250529: an extra edge 22 ms after the first pulse, then 7 frames before the camera restarted, the last 6 of them in the stretch; the only such stretch found on lab data). In a longer stretch, or anywhere else, the camera is left out.

Frames without a pulse (exposed while the `.rec` file has no packets, as in a stall, or before or after the recording, or in such a short stretch) are timed on the line through the pulse times of the matched frames in the 60 s of camera clock before and after them, within their camera clock segment. So are the frames of a camera that restarts after the `.rec` file has ended (SC127 20250924 04_r2). They are logged as one warning per camera file, noted in the position and video series descriptions, and listed in `camera_timing_fallback` with reason `no_dio_pulse` (`dio_pulse_off_line` for the frames of such a short stretch), method `dio_pulse_line` and latency NaN. Frames before the acquisition timing pause, which position drops, get the line of the first minute after it, extrapolated on their camera clock, and are not listed. Position and video use the same per-frame times. Each camera file's match is logged at INFO: frames matched, runs, the largest pulse minus line difference, and the median arrival latency.

A camera whose frames cannot be matched to its pulses is left out, and the rest of the session converts: its position is not written to the NWB file, and its video file is copied (or converted) but not added. It is logged as one warning that names the camera file and says what failed, and listed in `camera_timing_fallback` as one row with reason `no_dio_match` and method `untimed`. This happens if a run cannot be anchored by counting pulses from a gap (no gap of at least 0.4 s in the pulse train before it, a pulse missing between the gap and the anchor frame, or the anchor frame arriving outside 0-1 s after its pulse) nor on the carried camera clock line (no matched frame before it, as for the run after the timing pause in SC104 20250628 01_s1, no pulse near the line within 60 s, or a check fails), the camera clock steps where pulses are missing (a `.rec` gap between the last matched frame and the step), the camera clock steps before the timing pause, a matched pulse is more than a quarter of a frame period off the line other than in a short stretch as above (also with the time base's movement against SysClock taken out, if the `.rec` file has SysClock), the frames of a stretch of the pulse train of at least 50 frames after a gap arrive more than half a frame period later or earlier after their matched pulses than at the start of their run (the line was carried across the gap onto the wrong pulses, e.g. because the `.rec` time base stepped there by whole frame periods, issue #260; shorter stretches are not compared, their median latency varies by several ms), the epoch's Trodes counter starts over (an epoch split across `.rec` files whose counter restarts, so a frame's `PosTimestamp` could be either file's packet), or the frame times do not increase. These are unexpected; please report them as an issue. Not supported: non-PTP cameras whose camera clock is already on the system clock, and single out-of-sequence frame counts.

### Without PTP or camera DIO

Without PTP, camera frames are aligned to the camera DIO channel: a `behavioral_events` entry in the metadata whose name contains `camera ticks`. If there is none (for example `behavioral_events: []`), no camera's frames can be timed to within 1 ms: by their arrival times at the recording computer they would be late by the camera's frame latency, typically 40-100 ms, which cannot be measured because a non-PTP header does not say where the camera clock is, and another camera's latency is never borrowed (cameras in a session differ by 20-250 ms). So these cameras get no times: their position is not written to the NWB file, their video files are copied (or converted) to the video directory but not added to the NWB file, and the rest of the session converts as usual. Each such camera file is logged as one warning and listed in `camera_timing_fallback` as one row with reason `no_camera_dio`, method `untimed` and latency NaN, spanning its epoch's `.rec` packets (first to last; NaN if the epoch has no `.rec` file). To time them, add the camera DIO channel to the metadata if the recording has one. If a camera DIO channel is listed but none has more than 100 ticks in an epoch (a camera without a DIO signal, or a recording stopped after 1-2 s), that epoch's cameras are left out in the same way, with reason `no_dio_match` and a warning that gives the number of ticks, and the other epochs' cameras are timed. If no epoch has enough ticks, the conversion raises an error: the metadata may name the wrong channel.
