# Change Log

## [0.1.10] (Unreleased)

### Release Notes

- The raw ephys, analog and sample count data and their timestamps are now compressed with Blosc2 by default. Reading these datasets needs the Blosc2 filter: Python readers such as Spyglass must `import hdf5plugin`, and command line tools such as `nwbinspector`, `dandi validate` and `dandi upload` need `HDF5_PLUGIN_PATH` set (see the README). Pass `create_nwbs(..., compress=False)` for files that any HDF5 reader can open.

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Compress the raw ephys, analog and sample count data and their timestamps with Blosc2 (zstd level 6, bit shuffle) by default. Readers need `import hdf5plugin` or `HDF5_PLUGIN_PATH` to read these datasets; `create_nwbs(..., compress=False)` writes the uncompressed layout. Adds the `hdf5plugin` dependency (#21) #296

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
