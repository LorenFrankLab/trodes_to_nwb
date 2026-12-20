# Change Log

## [0.1.10] (Unreleased)

### Release Notes

- The raw ephys, analog and sample count data and their timestamps are now compressed with Blosc2 by default. Reading these datasets needs the Blosc2 filter: Python readers such as Spyglass must `import hdf5plugin`, and command line tools such as `nwbinspector`, `dandi validate` and `dandi upload` need `HDF5_PLUGIN_PATH` set (see the README). Pass `create_nwbs(..., compress=False)` for files that any HDF5 reader can open.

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
- Compress the raw ephys, analog and sample count data and their timestamps with Blosc2 (zstd level 6, bit shuffle) by default (see Release Notes); adds the `hdf5plugin` dependency (#21) #296
- Read e-series samples from the `.rec` about five times faster (a full conversion about 2.5 times faster; analog slightly faster), with identical output: one copy from the `.rec` per read, scaling in place, and write buffers aligned with the HDF5 chunks #245
- Raise an error naming the file and channel when a `.rec` header places an analog channel's bytes outside its device, or gives two analog channels the same byte, instead of reading samples from the wrong bytes or failing with an unrelated NumPy error #245
- Read and scale the e-series samples with several threads (by default up to 8; set with `create_nwbs(n_read_threads=...)`), with identical output #301

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
