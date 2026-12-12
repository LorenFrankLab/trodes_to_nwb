# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- `raw_data_to_volts` is no longer required in the metadata YAML: it is only needed for older `.rec` files whose header has no `rawScalingToUv`. Conversion now raises naming the file when neither is present, and warns when a YAML value disagrees with the header. It also raises when the ntrodes' `rawScalingToUv` values differ (one scaling is written for all channels), and warns when a header has none and the YAML value is not 1.95e-7 V, about the scaling Trodes itself uses then (its parser defaults to 0.195 µV from 2.2.3; 1.8.2 and 1.9.1 hardcode 12780/65536 = 0.19501 µV) #266

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
