# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Store `AssociatedFiles.task_epochs` as a comma-separated string with no spaces or trailing comma: an associated file with `task_epochs: 1` is now stored as `"1"` instead of `"1, "`. Spyglass reads it with `task_epochs.split(",")`, so it matches the same epoch as before #10
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
