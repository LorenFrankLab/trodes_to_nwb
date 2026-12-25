# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Camera devices take their model, and serial number where Trodes records it, from the `Camera_name` setting in the `.videoTimeStamps`/`.cameraHWSync` files; the full string is kept in the device description. The Vimba model name's order code (e.g. `(E0022756)`) is dropped, so a camera gets the same model under Vimba and PvAPI. A `.videoTimeStamps` file that cannot be read is ignored with a warning. Conversion raises if one `camera_id` maps to videos from different cameras #267

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
