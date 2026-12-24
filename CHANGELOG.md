# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Raise an error when the same session file name exists in more than one subfolder, instead of silently using one of them #204
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Add `describe_sessions` to list the files a conversion would use per session epoch, without converting, and warn during conversion when an epoch has several `.rec` files. The epochs table gets a `rec_files` column listing each epoch's `.rec` file names in recording order (Spyglass's `IntervalList` reads only `tags`, `start_time` and `stop_time`)

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
