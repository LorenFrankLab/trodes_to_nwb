# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Compress the raw ephys, analog and sample count data and their timestamps with Blosc2 (zstd level 6, bit shuffle) by default. Readers must `import hdf5plugin` before reading these datasets; `create_nwbs(..., compress=False)` writes the uncompressed layout. Adds the `hdf5plugin` dependency #21

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
