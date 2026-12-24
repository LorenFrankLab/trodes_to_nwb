# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Match associated video files by exact file name instead of a substring of the path, and raise when a video, position tracking or cameraHWSync lookup matches more than one file. A `.cameraHWSync` is matched to the video or position tracking file with the same epoch, tag and camera, so another recording's or camera's is never used in its place #206
- Convert position for every part of an epoch recorded across several `.rec` files (tags such as `r1a`/`r1b`), each part timed by its own `.cameraHWSync` and joined in time order (PTP only; without PTP the position of such an epoch is left out and listed in `processing/skipped_inputs/skipped_files`). The parts are in the order of their tags, not in the order in which the disk lists them. A warning and the position series' `comments` name the joined files and any part without position. Tracking files with several tags in one epoch raise as stray copies unless each tag has a `.rec` in that epoch #206
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Raise instead of writing an incomplete NWB when an input is missing: a nonexistent `path` or a `query_expression` matching nothing, an epoch with position or video files but no `.rec` when a `.rec` with that epoch and tag sits beside them under a different date or animal (a misdated `.rec`), a session with no `.rec`, a missing listed video, or a missing associated file. Each session's inputs are checked when it is converted, before its `.rec` files are read. Relative associated-file paths now resolve against the metadata file's folder, not the working directory. An epoch with camera files but no `.rec` (a camera run without the recording) is not converted, nor is a tracking file or listed video with no matching `.cameraHWSync`, or the tracking of an epoch's other cameras: the rest of the session is, and these files are listed in `processing/skipped_inputs/skipped_files` with a warning. Epochs that the metadata's tasks list but that have no `.rec` give a warning #229

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
