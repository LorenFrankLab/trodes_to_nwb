# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212

### Analog / headstage sensors

- **Breaking:** analog data is now written as separate `TimeSeries` carrying
  physical units in `nwbfile.acquisition` (one per sensor type:
  `accelerometer`, `gyroscope`, `magnetometer`, `analog_input`, `analog_output`,
  and `other` for unrecognized channels), replacing the single combined
  `processing["analog"]["analog"]["analog"]` stream. Spyglass (0.6.0 and
  earlier) reads `SensorData` only from that old stream, so it ingests no sensor
  data from files with this layout until Spyglass supports it.
  Headstage accelerometer
  and gyroscope data now carry physical units in SI (`m/s^2`, `rad/s`, the NWB
  convention) via each `TimeSeries.conversion` factor; the native sensor scale
  (±2 g, ±2000 deg/s) is noted in each stream's description. Stored values are
  raw int16 and `ts.data[:]` returns raw counts — multiply by `ts.conversion`
  to get the SI value. Magnetometer, ECU `analog_input`/`analog_output`,
  `controller_analog_input` and `other` streams have no calibrated conversion
  and use `unit="N/A"` (raw counts, conversion 1.0), as the DIO streams do. #19
- Headstage IMU channel names are matched with or without the `Headstage_`
  prefix, so both modern (`Headstage_AccelX`) and bare Trodes (`AccelX`,
  `GyroX`, `MagX`) channel ids categorize correctly. ECU analog channels are
  matched with or without the `ECU_` prefix (`ECU_Ain1` and the bare `Ain1`
  of older Trodes files). ECU analog *output* channels (`ECU_Aout*`/`Aout*`)
  are recognized as `analog_output` instead of being warned as `other`.
- **Headstage IMU stored at its transmission rate.** The headstage transmits
  the multiplexed IMU sensors at ~100 Hz, and the `.rec` stream expands them to
  the acquisition rate by sample-and-hold. They are now decimated to the
  transmitting packets using the per-packet update flags and stored with
  explicit `timestamps`. The flags mark transmissions, not fresh sensor
  readings: the IMU samples slightly slower (~98.3 Hz on the test data), so
  about 1.7% of stored samples (one every 57-58) exactly repeat the previous
  one on all axes. These repeats are kept. All axes of a sensor must share one
  update schedule (`interleavedDataIDByte`/`Bit`), and so one timestamps
  vector; if they do not, conversion raises a `ValueError` naming the file, as
  it does if a sensor's timestamps are not strictly increasing. A sensor that
  never updates (disabled) is omitted with a warning. ECU analog inputs, which
  are genuinely continuous, remain at the full acquisition rate and lazy/chunked.
- Reading the continuous ECU analog streams no longer materializes the
  whole-file sample-and-held multiplexed array (a memory regression): the ECU
  acquisition path reads only the physical ECU columns, gated by a new
  `include_multiplexed` flag on `RecFileDataChunkIterator` (the legacy combined
  layout used by `update_analog_data` keeps `include_multiplexed=True`).
- Recordings with no ECU device are not supported; `add_analog_data` raises a
  `ValueError` naming the file.

  Migration: code that read `nwbfile.processing["analog"]["analog"]["analog"]`
  must instead read the relevant `nwbfile.acquisition[...]` stream. Note IMU
  streams are now ~100 Hz with their own `timestamps`, not the acquisition rate.
  Existing files in the old layout can still be repaired with `update_analog_data`.

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
