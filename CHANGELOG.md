# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Read e-series samples from the `.rec` about five times faster (a full conversion about 2.5 times faster; analog slightly faster), with identical output: one copy from the `.rec` per read, scaling in place, and write buffers aligned with the HDF5 chunks #245
- Raise an error naming the file and channel when a `.rec` header places an analog channel's bytes outside its device, or gives two analog channels the same byte, instead of reading samples from the wrong bytes or failing with an unrelated NumPy error #245
- Read and scale the e-series samples with several threads (by default up to 8; set with `create_nwbs(n_read_threads=...)`), with identical output #301
- Read the analog data with several threads too (`n_read_threads` now sets both, and `update_analog_data` takes it as well) and without one extra copy of each buffer, with identical output #306

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
