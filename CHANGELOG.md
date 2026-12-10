# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- `create_nwbs` accepts a single `str` or `Path` for `device_metadata_paths`, as well as a list (a `str` used to be iterated character by character) #231
- **Behaviour change:** `device_metadata_paths` files are now added to the device metadata included in the package instead of replacing it, so a custom probe no longer hides the included viruses, fibers and sources. A file that defines the same device as an included file (same `probe_type`, `virus_name`, `hardware_name` or `model_name`) overrides it, and the override is logged; two user files that define the same device raise `ValueError` naming both #231
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
