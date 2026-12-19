# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Read e-series and analog samples from the `.rec` several times faster, with identical output: one copy per buffer, scaling in blocks, and write buffers aligned with the HDF5 chunks #245
- Raise an error naming the file and channel when a `.rec` header places an analog channel's bytes outside the packet, instead of reading the wrong bytes #245
- Read and scale the e-series samples with several threads (8 at most; `RecFileDataChunkIterator(n_read_threads=...)`), with identical output #301

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
