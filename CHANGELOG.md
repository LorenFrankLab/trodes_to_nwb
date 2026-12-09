# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135

### Video

- **Non-PTP video timestamps change** #221: without PTP, video `ImageSeries` timestamps are no longer the camera's `HWTimestamp`, which is either the camera's own free-running clock (times near 1970) or a wall clock that is seconds off the system clock and drifts against it (e.g. about 14 s on SC127, September 2025). They are now put on the system clock: the frames aligned like the non-PTP position timestamps fix a linear map from the camera clock to system time, so those frames match the position timestamps and frames outside the recording or before the acquisition pause get times on the camera clock (no NaN). A video with fewer than 3 aligned frames, or whose camera clock does not fit that line to within a frame, raises a `ValueError` naming the `.cameraHWSync` file. PTP sessions keep their current timestamps. Video files are now added after epochs and position in `create_nwbs`.
- A video without its matching `.cameraHWSync` file raises a `ValueError` naming the video #221
- **PTP camera clock check and fallback** #263: the `.rec` header's PTP flag does not mean the camera clock was on PTP time, and some PTP-flagged camera files are in 1970 or seconds to hours off the ephys, for the whole file or part of it. With PTP, every camera frame is now checked against its arrival time at the recording computer (the `.rec` file's raw SysClock at the frame's packet, read only at those packets; not the straight-line fit used for the ephys timestamps, which is off by more than 1 s in some files with pauses or a counter wrap); it is on PTP time if the difference is within `create_nwbs(..., ptp_offset_window=(-0.25, 0.10))` seconds. Frames that are not get their arrival time plus the camera file's median latency, or, for a camera file with fewer than 30 frames on PTP time, their arrival time alone; the session's other cameras keep PTP. Position and video use the same times. Affected camera files are logged as one warning each and in a camera timing summary at the end of the session, listed in the new `nwbfile.intervals["camera_timing_fallback"]` table (`start_time`, `stop_time`, `camera_file`, `reason`, `method`, `latency`), and noted in the descriptions of their position and video series. `on_ptp_mismatch="raise"` raises one error listing every affected camera file instead, before any video is copied. If timing from the `.rec` clock would make frame times go backwards, the conversion raises naming the file; if the `.rec` counter restarts within an epoch, that epoch's cameras are not checked and keep their camera clock times, with a warning. The timing pause is now found on the `.rec` clock, so a camera that locks to PTP time at the pause no longer fails with an `IndexError`. See the README's "Video and position timing". The default window was chosen from 2,733 lab camera files with a steady offset: 2,615 form one band from 0 to -200 ms (frame-arrival lag, peak -40 to -60 ms), none fall between -200 and -300 ms, and the rest are 0.5 s to hours off or more than +20 ms ahead; the upper bound leaves room for jitter above zero. API changes for direct callers: with PTP, `add_position` and `add_associated_video_files` now require a `rec_clock` (`RecClock(rec_dci.neo_io, sample_count, rec_dci.timestamps)`) and return each camera file's timing; `add_associated_video_files` also takes `ptp_offset_window`, `camera_timing` and `on_ptp_mismatch`; and the fallback table is added by `add_camera_timing_fallback_intervals`.
- **`check_camera_timing`** #263: check the PTP camera timing of recordings without converting them, one row per camera file, and with `nwb_path`, how far an already converted NWB file's video timestamps are from what conversion writes now (read with h5py, so NWB files with newer extension versions work). It reads only the `.rec` files of epochs with a camera file, each in full, and handles `.rec` files with and without ephys. Exported from the package; see the README's "Video and position timing".
