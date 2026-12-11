# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- A `.videoPositionTracking` or `.cameraHWSync` file whose settings header is unsupported, malformed or truncated is no longer silently dropped: it is not converted, and neither are the video and position tracking files that an unreadable `.cameraHWSync` times; the rest of the session is converted, and these files are listed with the reason in `processing/skipped_inputs/skipped_files` and in a warning. A camera file that cannot be opened (missing, permissions) raises, naming the file. Settings lines are split on their first colon, so an empty value (`Camera_name: ` from a camera with no name) or a value containing ": " is accepted #226
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Raise instead of writing an incomplete NWB when an input is missing: a nonexistent `path` or a `query_expression` matching nothing, an epoch with position or video files but no `.rec` when a `.rec` with that epoch and tag sits beside them under a different date or animal (a misdated `.rec`), a session with no `.rec`, a `.videoPositionTracking` file with no matching `.cameraHWSync`, or a missing associated file. Each session's inputs are checked when it is converted, before its `.rec` files are read. Relative associated-file paths now resolve against the metadata file's folder, not the working directory. An epoch with camera files but no `.rec` (a camera run without the recording) is not converted: the other epochs are, and its camera files are listed in `processing/skipped_inputs/skipped_files` with a warning #229

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
