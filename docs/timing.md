# Timing: which clock each timestamp is on

This page is for someone reading an NWB file that `trodes_to_nwb` wrote. For each time in the file it says where the time is stored, which clock it is on, how it was computed, and what is known to go wrong.

## The reference clock

Times in the file are in seconds of Unix time: seconds since 1970-01-01 00:00:00 UTC, stored as float64. This holds for every `timestamps` array and every interval, with the one exception named at the end of this section. `timestamps_reference_time` is set to that instant, so values near 1.7e9 are expected for recordings made in the 2020s. The timestamps are **not** seconds since `session_start_time`.

```python
from datetime import datetime, timezone
datetime.fromtimestamp(nwbfile.acquisition["e-series"].timestamps[0], tz=timezone.utc)
```

The reference clock is the system clock as Trodes stored it in the `.rec` file: in every packet when the file has `SysClock`, and otherwise once, in the header. Other clocks are brought onto it like this:

- **Trodes sample counter.** A straight-line fit against the system clock, one fit per `.rec` file. See [The recording clock](#the-recording-clock).
- **DIO and analog samples.** They take the time of the `.rec` packet they were read from.
- **Camera on PTP (Precision Time Protocol).** The camera's hardware timestamps are used as they are. The converter assumes they are already Unix time.
- **Camera not on PTP.** Each frame is placed through the Trodes sample counter that was stored with it. A DIO line that carries the camera's pulses supplies one offset per epoch.

One object is an exception. The timestamps of the video files are always the camera's hardware timestamps, so without PTP they are not on the reference clock. See [Video files](#video-files).

## Terms

| Term | Meaning on this page |
| :--- | :--- |
| Epoch | One numbered block of a session. Input files are named `{date}_{animal}_{epoch}_{tag}`. |
| Packet | One sample of the `.rec` file: one value per channel plus the fields below. |
| Trodes timestamp | A uint32 in every packet that goes up by one per packet. Also called the sample counter. It is a count, not a time. |
| `SysClock` | An int64 in every packet, present only when the `.rec` hardware configuration lists a `SysClock` device. The converter reads it as nanoseconds of Unix time. |
| `systemTimeAtCreation` | A value in the `.rec` header: Unix time in milliseconds when the file was created. |
| `samplingRate` | A value in the `.rec` header, in samples per second. |
| `.cameraHWSync` | A file with one row per video frame. The converter uses three of its fields: `PosTimestamp`, `HWframeCount` and `HWTimestamp`. |
| `PosTimestamp` | The Trodes timestamp stored with a video frame. |
| `HWframeCount` | The camera's frame counter. |
| `HWTimestamp` | The camera's hardware timestamp for a frame, in nanoseconds. |

## Where each time is stored

|Object|NWBfile Location|Clock|How it is computed|
| :--- | :--- | :--- | :--- |
| __Session__ |
| Session start | file.session_start_time | Unix time | `systemTimeAtCreation` of the session's first `.rec` file. It is written with the UTC offset of the computer that ran the conversion. |
| Reference time | file.timestamps_reference_time | Unix time | Fixed at 1970-01-01 00:00:00 UTC. |
| Header values | file.devices['header_device'].system_time_at_creation, .timestamp_at_creation | Text, not converted | Copied from the header of the first `.rec` file: `systemTimeAtCreation` in milliseconds, and the Trodes timestamp at file creation. |
| __Recording__ |
| Raw ephys | file.acquisition['e-series'].timestamps | Reference | One time per packet from [the recording clock](#the-recording-clock), after single dropped packets are filled. |
| Sample count | file.processing['sample_count']['sample_count'] | Reference | `data` is the Trodes timestamp of each packet. `timestamps` is that packet's time. Packets as stored, nothing filled. |
| Analog | file.processing['analog']['analog']['analog'].timestamps | Reference | The same times as the sample count series, row for row. |
| DIO events | file.processing['behavior']['behavioral_events'][Name].timestamps | Reference | The time of the first packet that shows the new state. See [DIO events](#dio-events). |
| __Intervals__ |
| Epochs | file.epochs (start_time, stop_time, tags) | Reference | Start is the file creation time. Stop is the last packet. See [Epochs](#epochs). |
| Optogenetic epochs | file.intervals['optogenetic_epochs'] (start_time, stop_time) | Reference | Copied from the epochs table. |
| __Camera__ |
| Position | file.processing['behavior']['position']['led_{n}_series_{epoch}'].timestamps | Reference. On PTP, the camera clock, taken to be the reference. | One time per video frame. The rule depends on [the camera case](#camera-which-case-applies). |
| Frame index | file.processing['position_frame_index']['series_{epoch}'] | As position | Same timestamps as position. `data` is the row number of the frame in the `.cameraHWSync` file, counted from 0. |
| Chunk labels | file.processing['non_repeat_timestamp_labels']['series_{epoch}'] | As position | Same timestamps as position. `data` is the chunk each frame belongs to. |
| Video files | file.processing['video_files']['video'][Name].timestamps | Camera hardware clock | `HWTimestamp / 1e9` for every row of the `.cameraHWSync` file. |
| __Text__ |
| Associated files | file.processing['associated_files'][Name].content | None | The file's text, stored unchanged. Nothing in it is converted to the reference clock. This includes StateScript logs. |

## The recording clock

Every packet of a `.rec` file gets one time. The rule depends on whether the file has `SysClock`. All `.rec` files of a session must either have it or lack it. A mix stops the conversion.

### With SysClock

For each `.rec` file the converter fits one straight line, by least squares over every packet in the file, of `SysClock` (nanoseconds) against the Trodes timestamp. A packet's time is the value of that line at its Trodes timestamp, divided by 1e9.

The stored times are therefore the fitted line, not the raw `SysClock` values. The quality of the fit is not checked.

### Without SysClock

```
time = systemTimeAtCreation / 1000 + (trodes_timestamp - first_trodes_timestamp) / samplingRate
```

`first_trodes_timestamp` is the Trodes timestamp of the file's first packet. Files of more than 54,000,000 packets are an exception, listed under [Known limits](#known-limits). The log gets one warning per file that has no `SysClock`.

### Dropped packets

Where the Trodes timestamp steps by exactly 2, one packet was dropped. For the e-series only, the converter inserts one row there. Its data repeat the packet before the gap, and its time comes from the missing counter value.

- Larger gaps are left alone. No rows are inserted and the timestamps jump with the counter.
- The sample count, analog and DIO series are read from the packets as stored.
- The e-series can therefore have more rows than the sample count and analog series. A row number in one is not a row number in the other. Go between them by timestamp.
- The e-series line is fitted after the rows are inserted. The sample count, analog and DIO times come from fits on the packets as stored.

### Several .rec files

- The `.rec` files of a session are ordered by date, animal, epoch and tag index, and their packets are written one after another.
- An epoch may be split across several `.rec` files that share its epoch number.
- Each file has its own fit, or its own header anchor.
- A file with more than 54,000,000 packets (30 minutes at 30 kHz) is read in pieces. With `SysClock`, all pieces use the one fit made over the whole file.

## DIO events

Only the channels listed under `behavioral_events` in the metadata YAML are written. Each becomes one series with one row per change of state.

- `data` is the new state: 1 for high, 0 for low.
- `timestamps` is the time of the first packet in which the line shows the new state.
- The first row from each `.rec` file is not an event. It is the line's state in the file's first packet, at that packet's time. A session with several `.rec` files has one such row per file.

## Epochs

The epochs table has one row per epoch number that has at least one `.rec` file. The tag is `{epoch:02d}_{tag}`, for example `01_s1`.

- `start_time` is the earliest `systemTimeAtCreation / 1000` among the epoch's `.rec` files. This is when the file was created, not when the first sample was taken.
- `stop_time` with `SysClock` is the raw `SysClock` value of the last packet, divided by 1e9, taking the latest among the epoch's `.rec` files. It is not a value on the fitted line.
- `stop_time` without `SysClock` is the time of the last packet from the formula under [Without SysClock](#without-sysclock).

Rows of `optogenetic_epochs` copy `start_time` and `stop_time` from the epochs table. The converter computes no time for individual stimulation pulses. Each row links through `stimulus_signal` to the DIO series named by `dio_output_name`.

## Camera: which case applies

The converter decides once per session, from the header of the first `.rec` file.

| Case | How the converter recognises it | Position times | Video file times |
| :--- | :--- | :--- | :--- |
| Camera on PTP | The header's camera module has a `-ptpEnabled` argument, and `disable_ptp` is not set. | `HWTimestamp / 1e9` | `HWTimestamp / 1e9` |
| Camera not on PTP, camera pulses on a DIO line | No `-ptpEnabled` argument, or `create_nwbs(..., disable_ptp=True)`. | Recording clock, through `PosTimestamp` | `HWTimestamp / 1e9`, the camera's own clock |
| Camera not on PTP, no camera DIO line | As above, and no DIO series name contains `camera ticks`. | Conversion stops with an error. | |

Position is written only for an epoch that has a `.videoPositionTracking` file and a matching `.cameraHWSync` file. Other epochs get a warning and no position, frame index or chunk label series.

### Steps shared by both cases

1. The `.cameraHWSync` file is read. `HWframeCount` is unwrapped with a period of 65535.
2. Each row is given its row number. This becomes the frame index series.
3. A row is flagged when its `PosTimestamp` does not increase from the row before, or when the frame count jumps by more than 15. Runs of three or more flagged rows in a row are dropped. Shorter runs are kept. The rows between dropped runs form numbered chunks, which become the chunk label series.
4. Rows of the tracking file whose time does not increase are dropped. The rest are joined to frames with the same Trodes timestamp. A frame with no tracking row has NaN position at this step.

### Camera on PTP

1. A frame's time is `HWTimestamp / 1e9`, taken as Unix seconds. The `.rec` file is not used.
2. Among the first 100 rows, the converter finds the first gap between rows that is longer than 0.4 s and shorter than 2.0 s. Rows before the gap are dropped. If there is no such gap, the conversion stops with an `IndexError`.

Nothing compares the camera times with the recording clock. Frames outside the `.rec` recording are kept.

### Camera not on PTP, camera pulses on a DIO line

The camera DIO series is the first series whose name contains `camera ticks` (lower case) and that has more than 100 rows inside the epoch.

1. **Frame to packet.** A frame is kept only if its `PosTimestamp` equals the Trodes timestamp of a packet inside the epoch. Its provisional time is that packet's time. One wrap of the 32-bit counter inside the epoch is handled.
2. **Start gap.** Among the first 100 rows of the camera DIO series in the epoch, the converter finds the first gap longer than 0.4 s and shorter than 2.0 s. DIO rows and frames at or before the middle of the gap are dropped. If there is no such gap, nothing is dropped and no message is given.
3. **Lag.** One number per epoch, in seconds: the provisional time of the first remaining frame minus the time of the first remaining DIO row.
4. **Line fit.** For each chunk, a straight line is fitted of (provisional time minus lag) against `HWframeCount`. A frame's final time is the value of the line at its frame count.
5. Rows with the same final time are merged, keeping the first. Rows are sorted by time.

Three things follow from these steps:

- DIO pulses are not matched to frames one by one. The DIO line gives the start gap and the single lag.
- The camera DIO series holds both edges of every pulse, and the initial-state row described under [DIO events](#dio-events).
- `HWTimestamp` is not used for position in this case.

### Video files

Each entry of `associated_video_files` in the metadata YAML becomes one `ImageSeries` that points at the video file. Its timestamps are `HWTimestamp / 1e9` for every row of the matching `.cameraHWSync` file, in both camera cases. No rows are dropped and nothing is compared with the recording clock.

- On PTP these are Unix seconds.
- Without PTP they are on the camera's own clock.
- When position and video use the same `.cameraHWSync` file, the frame index series gives, for each position row, the matching row of these timestamps.

### Setups the converter does not handle

- **No PTP and no camera DIO line.** The conversion stops.
- **Cameras that differ within a session.** One PTP decision is made for the whole session.
- **Several cameras in one epoch.** Position uses the first tracking file found for the epoch and the first camera listed for the task.
- **StateScript logs.** They are stored as text only.

## What the converter checks

### It stops with an error when

| Condition | Error |
| :--- | :--- |
| Some `.rec` files have `SysClock` and some do not | `ValueError` |
| A `.rec` file does not start after the one before it | `ValueError`, "Files are out of order" |
| A `.rec` file starts before the one before it ends (files with `SysClock` only) | `ValueError`, "File times overlap" |
| A `.rec` file's last packet is earlier than its first (files with `SysClock` only) | `ValueError`, "inconsistent timing" |
| The hardware configuration has a `sysTimeIncluded` attribute | `AssertionError` |
| Not on PTP: no DIO series name contains `camera ticks` | `ValueError` |
| Not on PTP: no such series has more than 100 rows in the epoch | `ValueError` |
| Not on PTP: the recording times are not in increasing order | `ValueError` from NumPy, "bins must be monotonically increasing or decreasing" |
| On PTP: no gap of 0.4 to 2.0 s in the first 100 frames | `IndexError`, file not named |
| A video listed in the metadata has no file, or its epoch has no `.cameraHWSync` file | `FileNotFoundError`, `ValueError` |

### It warns when

| Condition | Where |
| :--- | :--- |
| A `.rec` file has no `SysClock` | Log |
| Two neighbouring recording times are equal | Python warning, "Timestamps are not sequential" |
| On PTP: the first camera timestamp is before the year 2000 | Log |
| On PTP: fewer than 2 frames remain after the gap | Log |
| An epoch has no position tracking file | Root logger, not the session log file |

### It accepts without a message

- Gaps of more than one dropped packet.
- Recording times that step backward. The warning above tests only for equal neighbours.
- `SysClock` values that do not follow a straight line against the counter.
- Not on PTP: no start gap in the camera DIO series.
- Not on PTP: frames whose `PosTimestamp` matches no packet in the epoch. They are dropped.
- Dropped runs of flagged frames. Their row numbers go to the log at INFO level.
- On PTP: camera times that are far from the recording clock or out of order.
- Video timestamps of any value, and any number of them.

## Known limits

Each item links to the open issue that tracks it.

### Limits of the recording clock

- **Times without SysClock, and every epoch start, are early.** `systemTimeAtCreation` is the time the file was created, but it is used as the time of the first sample. [#215](https://github.com/LorenFrankLab/trodes_to_nwb/issues/215)
- **Without SysClock, a file of more than 54,000,000 packets restarts its times at every piece.** Each 30-minute piece starts again at `systemTimeAtCreation`. [#199](https://github.com/LorenFrankLab/trodes_to_nwb/issues/199)
- **The header `samplingRate` is trusted.** It is used for times without `SysClock`, and it is wrong in some files. [#237](https://github.com/LorenFrankLab/trodes_to_nwb/issues/237)
- **A wrap of the 32-bit counter inside a file with SysClock breaks the fit.** [#169](https://github.com/LorenFrankLab/trodes_to_nwb/issues/169)
- **One line per file is wrong when SysClock and the counter disagree for a stretch.** The whole file is then off, and nothing detects it. [#260](https://github.com/LorenFrankLab/trodes_to_nwb/issues/260), [#278](https://github.com/LorenFrankLab/trodes_to_nwb/issues/278), [#279](https://github.com/LorenFrankLab/trodes_to_nwb/issues/279)
- **Corrupt packets are converted as data and enter the fit.** At the end of a file: [#235](https://github.com/LorenFrankLab/trodes_to_nwb/issues/235). Inside a file: [#272](https://github.com/LorenFrankLab/trodes_to_nwb/issues/272)
- **Backward steps in the recording times give no warning.** [#172](https://github.com/LorenFrankLab/trodes_to_nwb/issues/172)
- **Reading can fail at a filled packet.** A read that starts or ends exactly at an inserted row raises an error. [#217](https://github.com/LorenFrankLab/trodes_to_nwb/issues/217)

### Limits of epochs

- **Epoch N is assumed to be row N-1 of the epochs table.** Non-PTP position and optogenetic epochs then take another epoch's interval when epoch numbers are not exactly 1 to N. [#222](https://github.com/LorenFrankLab/trodes_to_nwb/issues/222)
- **An epoch with no `.rec` file gets no interval,** and only an INFO line in the log. [#229](https://github.com/LorenFrankLab/trodes_to_nwb/issues/229)

### Limits with a camera on PTP

- **The `-ptpEnabled` flag is trusted.** If the camera clock was not on PTP time, position and video times are wrong and nothing detects it. [#263](https://github.com/LorenFrankLab/trodes_to_nwb/issues/263)
- **A recording with no start gap cannot be converted,** and camera times are not checked for order. [#172](https://github.com/LorenFrankLab/trodes_to_nwb/issues/172)

### Limits with a camera not on PTP

- **Video file timestamps are on the camera's own clock.** They can be dated 1970, or be seconds away from the recording. [#221](https://github.com/LorenFrankLab/trodes_to_nwb/issues/221), [#270](https://github.com/LorenFrankLab/trodes_to_nwb/issues/270)
- **The lag comes from a single frame and a single DIO row.** [#224](https://github.com/LorenFrankLab/trodes_to_nwb/issues/224)
- **A restart of the camera's frame count inside a chunk gives wrong times to the whole chunk.** [#261](https://github.com/LorenFrankLab/trodes_to_nwb/issues/261)

### Limits for camera files in both cases

- **The number of timestamp rows is not compared with the number of frames in the video.** [#283](https://github.com/LorenFrankLab/trodes_to_nwb/issues/283)
- **A tracking file that cannot be read gives a file with no position,** and no error. [#226](https://github.com/LorenFrankLab/trodes_to_nwb/issues/226)
- **File lookups can pick another camera's or another recording's file.** [#206](https://github.com/LorenFrankLab/trodes_to_nwb/issues/206)
