# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Match associated video files by exact file name instead of a substring of the path, and raise when a video, position tracking or cameraHWSync lookup matches more than one file. A `.cameraHWSync` is matched to the video or position tracking file with the same epoch, tag and camera, and a missing one raises instead of skipping the epoch's position #206
- Convert position for every part of an epoch recorded across several `.rec` files (tags such as `r1a`/`r1b`), each part timed by its own `.cameraHWSync` and joined in time order (PTP only; without PTP such an epoch raises). Tracking files with several tags in one epoch raise as stray copies unless each tag has a `.rec` in that epoch #206
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
