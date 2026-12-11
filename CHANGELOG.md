# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Raise instead of writing an incomplete NWB when an input is missing: a nonexistent `path` or a `query_expression` matching nothing, an epoch with position or video files but no `.rec` (e.g. a misdated `.rec`), a `.videoPositionTracking` file with no matching `.cameraHWSync`, or a missing associated file. Each session's inputs are checked when it is converted, before its `.rec` files are read. Relative associated-file paths now resolve against the metadata file's folder, not the working directory #229

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
