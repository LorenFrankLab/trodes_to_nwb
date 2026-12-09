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

- **Non-PTP video timestamps change** #221: when a non-PTP camera's `HWTimestamp` is its own free-running clock (times near 1970), video `ImageSeries` timestamps are now put on the system clock: the frames aligned like the non-PTP position timestamps fix a linear map from the camera clock to system time, so those frames match the position timestamps and frames outside the recording or before the acquisition pause get times on the camera clock (no NaN). A camera clock that does not fit that line to within a frame raises a `ValueError` naming the `.cameraHWSync` file. Non-PTP cameras whose `HWTimestamp` is already Unix time, and all PTP sessions, keep their current timestamps. Video files are now added after epochs and position in `create_nwbs`.
- A video without its matching `.cameraHWSync` file raises a `ValueError` naming the video #221
