# Change Log

## [0.1.10] (Unreleased)

### Release Notes

- The raw ephys, analog and sample count data and their timestamps are now compressed with Blosc2 by default. Reading these datasets needs the Blosc2 filter: Python readers such as Spyglass must `import hdf5plugin`, and command line tools such as `nwbinspector`, `dandi validate` and `dandi upload` need `HDF5_PLUGIN_PATH` set (see the README). Pass `create_nwbs(..., compress=False)` for files that any HDF5 reader can open.
- **Breaking for code that calls `add_raw_ephys`, `add_analog_data`, `add_sample_count`, `compress_1d` or `chunked_data_io` directly** (`create_nwbs` is unchanged): with `compress=True`, the default, they now need a `deferred_writes` list, and the caller fills the datasets with `parallel_compression.fill_deferred_writes(deferred_writes)` after `io.write`, while the file is still open. Without the list they raise a `ValueError` that says so. Pass `compress=False` to write uncompressed without the list.

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Compress the raw ephys, analog and sample count data and their timestamps with Blosc2 (zstd level 6, bit shuffle) by default (see Release Notes); adds the `hdf5plugin` dependency (#21) #296
- Compress the raw ephys, analog and sample count data and their timestamps with several threads (8 at most) while the next part of the recording is read, so that a compressed conversion takes about as long as an uncompressed one; the data reads back identical to data written through the filter. A write that fails now removes the incomplete output file. `RecFileDataChunkIterator` stores timestamps it is given as float64, so compressed timestamps keep the NWB type. Adds the `blosc2` dependency #303
- Remove the single-threaded way of compressing the large datasets: compressed data is always written in chunks compressed by threads after the file, and the `add_*` functions raise if asked to compress without a `deferred_writes` list (see Release Notes) #304

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
