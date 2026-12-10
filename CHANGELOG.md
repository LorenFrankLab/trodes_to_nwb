# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Drop garbage packets at the end of `.rec` files before conversion, so they no longer corrupt the data or the SysClock time fit; log a warning naming the file and record the truncation in the `sample_count` series description. Raise if more than 25% of a file would be dropped, or if the packets after the cut are well-formed data on a restarted Trodes counter (acquisition restarted while recording, or files joined) #235

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
