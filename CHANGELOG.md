# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Order ephys channels by 32-channel cards as Trodes does, ignoring the header's `chanPerChip`; files with `chanPerChip` other than 32 were read with scrambled channels or failed to open. Non-Intan ephys devices now raise as unsupported. Files with `saveDisplayedChanOnly` off, in which Trodes writes every hardware channel, are read with the right packet size, and a hardware channel that is configured twice raises #280

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
