# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135

### Video

- **Non-PTP video timestamps change** #221: when a non-PTP camera's `HWTimestamp` is its own free-running clock (times near 1970), video `ImageSeries` timestamps are now mapped onto the system clock exactly like the non-PTP position timestamps, so they equal the position timestamps of the same frames; frames that cannot be mapped (outside the recording, before the acquisition pause) are NaN. Non-PTP cameras whose `HWTimestamp` is already Unix time, and all PTP sessions, keep their current timestamps. Video files are now added after epochs and position in `create_nwbs`.
- A video without its matching `.cameraHWSync` file raises a `ValueError` naming the video #221
