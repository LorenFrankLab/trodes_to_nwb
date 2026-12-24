# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- A `.videoPositionTracking` or `.cameraHWSync` file that cannot be read (a truncated or malformed settings header, or one without the expected fields) or has no data no longer stops the session or silently drops its position: it is not converted, and neither are the video and position that an unreadable `.cameraHWSync` file times. Another camera's position does not take their place. The rest of the session is converted, and these files are listed in `processing/skipped_inputs/skipped_files` with a warning. A file that cannot be opened (e.g. its permissions) raises. Settings with an empty value or a colon in the value are read #226
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Raise instead of writing an incomplete NWB when an input is missing: a nonexistent `path` or a `query_expression` matching nothing, an epoch with position or video files but no `.rec` when a `.rec` with that epoch and tag sits beside them under a different date or animal (a misdated `.rec`), a session with no `.rec`, a missing listed video, or a missing associated file. Each session's inputs are checked when it is converted, before its `.rec` files are read. Relative associated-file paths now resolve against the metadata file's folder, not the working directory. An epoch with camera files but no `.rec` (a camera run without the recording) is not converted, nor is a tracking file or listed video with no matching `.cameraHWSync`, or an epoch's second tracking file: the rest of the session is, and these files are listed in `processing/skipped_inputs/skipped_files` with a warning. Epochs that the metadata's tasks list but that have no `.rec` give a warning #229

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
