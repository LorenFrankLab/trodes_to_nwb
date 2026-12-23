# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Optogenetic epochs and non-PTP position now find an epoch's row of the
  epochs table by the epoch number in its tag, not by its position. Sessions
  whose epochs are not numbered 1..N (epoch 0, an epoch removed from the
  folder, or an epoch with no `.rec` file) previously got another epoch's
  times, or failed with an `IndexError`. An epoch with no row now raises a
  `ValueError` naming the epoch and the file it came from. #222
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
