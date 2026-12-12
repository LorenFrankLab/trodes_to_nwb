# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Read ECU DIO channels from their hardware bit when the header maps two channels to one bit (e.g. `Dout25` on `Dout17`'s bit, `Dout32` on `Dout31`'s), with a warning and a note in the DIO series description; such `dout25` series previously held Dout17's events #282

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
