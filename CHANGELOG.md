# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Unwrap the uint32 Trodes timestamp counter so sysClock-regressed timestamps stay correct past its ~39.77 h wrap, including in split iterators #169
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Raise when SysClock is more than 1 s off its straight-line fit on the Trodes counter over any block of 4,096 packets (block median) in a .rec file: the two clocks disagree in part of the file, so every fitted time would be wrong. The error says which clock jumps where (SysClock, as when the computer clock is changed or the computer stalls; the Trodes counter; or both, unequally), or that they ran at different rates over a stretch #260

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
