# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Read all DIO channels in one pass over each `.rec` instead of one pass per channel, with identical output #247
- Take the DIO times from the packet times the conversion has already computed when every `.rec` has a system clock column, instead of fitting each `.rec` to the system clock again, and read the `.rec` files at the same time (up to 8 threads), with identical output #305

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
