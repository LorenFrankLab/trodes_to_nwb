# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Read a Trodes data file (`.videoPositionTracking`, `.cameraHWSync`) with one data row instead of raising a pandas `ValueError` #285
- Warn and leave out the positions when no row of a `.videoPositionTracking` file is at the time of a camera frame that is used (the file has no rows, is from another recording, or is the single zero record of Trodes 2.2.3 online tracking), instead of writing all-NaN position series #285

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
