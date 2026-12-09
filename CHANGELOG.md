# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Raise `ValueError` naming the file, instead of using `assert`, for a misspelled DIO channel, an unexpected number of signal streams, or an unsupported `sysTimeIncluded` header (and `TypeError` for a non-list `selected_streams`); these checks no longer vanish under `python -O` #227
- Replace `np.in1d`, removed in NumPy 2.4, with `np.isin` so `SpikeGadgetsRawIO(selected_streams=...)` works #227
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
