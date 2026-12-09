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
