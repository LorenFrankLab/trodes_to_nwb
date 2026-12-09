# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Raise before conversion when a .rec file's header `samplingRate` disagrees by more than 1% with the Trodes timestamp rate measured against SysClock; pass a header reconfig file with the correct rate to convert them. Files without SysClock are not checked #237
- A header reconfig file's `samplingRate` (`header_reconfig_path`) now replaces the .rec headers' sampling rate in every reader; the NWB `sample_count` description records both rates. For .rec files without SysClock the override cannot be verified, so a reconfig rate that differs from the header raises #237

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
