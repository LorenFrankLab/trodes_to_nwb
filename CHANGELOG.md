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
- Decode the multiplexed analog channels (headstage sensors, `Controller_Ain1`) several times faster and with less memory, with identical conversion output: each `.rec` is scanned once for the packets that carry a new value. `get_analogsignal_multiplexed` takes `i_start` and `i_stop`, and accepts a list of channel names #244
- Fix a piece of a split `.rec` asked for some of its multiplexed channels starting each channel from another channel's previous state; the conversion asks for all channels and is not affected #244
- Fix reads with `interpolate_dropped_packets=True` that came back one packet short when the read ended on a filled-in packet, and open-ended reads that raised `TypeError` #217
- Read all DIO channels in one pass over each `.rec` instead of one pass per channel, with identical output #247
- Compress the raw ephys, analog and sample count data and their timestamps with several threads (8 at most) while the next part of the recording is read, so that a compressed conversion takes about as long as an uncompressed one; the data reads back identical to data written through the filter. The `.nwb` is written under a hidden name (`.<name>.nwb.<id>.partial`) and gets its own name when it is complete: a conversion that fails or is killed leaves no incomplete `.nwb`, and an earlier one as it was. `RecFileDataChunkIterator` stores timestamps it is given as float64, so compressed timestamps keep the NWB type. Adds the `blosc2` dependency #303
- Read the DIO channels of the `.rec` files at the same time (up to 8 threads), without fitting each `.rec` to the system clock again, with identical output #305
- Read the analog data with several threads too (`n_read_threads` now sets both, and `update_analog_data` takes it as well) and without one extra copy of each buffer, with identical output #306
- Read the packet timestamps and system clock of the `.rec` files with the same threads (`create_nwbs(n_read_threads=...)`), with identical output #307
- No longer hold the time, sample count and system clock of every packet in memory. The packet counter goes up by one per packet almost everywhere, so only the packets where it does not are kept, and times and sample counts are computed for the packets that are read or written. The fit to the system clock is now exact, which moves timestamps by less than a microsecond. With `compress=False` the timestamps and sample counts are stored in chunks instead of one block. `RecFileDataChunkIterator.timestamps` and the result of `add_sample_count` are indexed like arrays, but computed when read #47
- Count the times of a `.rec` without a system clock from the start of the file. In files of more than 30 min they started again every 30 min #308
- Unwrap the uint32 Trodes timestamp counter, so that timestamps stay correct past its wrap after 39.8 h, also for a `.rec` read in parts and for one without a system clock. Each wrap is recorded in the description of the `sample_count` series, with the file, packet and time, and in a warning. Corrupt counter values are not taken for wraps. After a pause of more than half the time in which the counter wraps (19.9 h at 30 kHz), the system clock tells how often it wrapped; without one, pauses that add up to less than 39.6 h are measured right #169

### Analog / headstage sensors

- **Breaking:** the analog data are stored as one series per kind of sensor in `nwbfile.acquisition` (`accelerometer`, `gyroscope`, `magnetometer`, `analog_input`, `analog_output`, `controller_analog_input`, and `other` or `other_multiplexed` for unknown channels, with a warning), not as one array in `processing["analog"]["analog"]["analog"]`. Code that read the old array must read these series. Spyglass (0.6.0 and earlier) reads `SensorData` only from the old place, so it ingests no sensor data from the new files until it supports them #19
- The accelerometer has the unit `m/s^2`. The data are still the raw int16 counts: multiply by the series' `conversion`. Headstages have one of two scales (16384 or 256 counts per g), and the one for which gravity is about 1 g in the data of every file is used. If neither fits, or the files differ, the series has raw counts and the unit `N/A`, with a warning and the reason in its `comments` #19
- The gyroscope is stored as raw counts with the unit `N/A`, because its scale depends on the headstage model and is not confirmed by SpikeGadgets. The description of the series names the standard scale closest to the one measured on lab recordings. The other series have no known scale either #19
- The headstage sensors and the controller input hold only the values that were sent (about 100 to 2000 per second for the headstage, depending on its model), with their own timestamps, not each value repeated for every packet. A headstage may read a sensor more often than the sensor makes a new value, and then most samples repeat the one before. A sensor that sends nothing (switched off) is left out with a warning. If only some files of a session have no values, a warning and the `comments` of the series name them. Files that name a channel with and without `Headstage_` are read as one sensor #19
- Channel names from older Trodes files, without `Headstage_` or `ECU_`, are recognized #19
- Raise an error naming the file for a `.rec` without an ECU or without analog channels in it, and for a sensor whose axes are not sent in the same packets #19
- `update_analog_data` still updates files with the old array, and raises an error on files with the new series #19

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
