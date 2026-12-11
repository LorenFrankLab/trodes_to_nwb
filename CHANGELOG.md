# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Unwrap the uint32 Trodes timestamp counter so sysClock-regressed timestamps stay correct past its ~39.77 h wrap, including in split iterators #169
- Reduce `sample_count` memory: reuse the ephys timestamps instead of copying them and stream the Trodes sample counts during the write instead of concatenating them #47, #195
- Compute timestamps on demand and stream them to the NWB file instead of holding the full float64 array (8 bytes per sample) for the whole conversion; interpolated recordings no longer hold a full-length row index either, and iterator construction no longer allocates whole-recording temporaries #47, #196
- **Timestamp values change slightly:** the sysClock regression is now fitted in one streaming pass with exact integer sums instead of `scipy.stats.linregress` on the full arrays. Timestamps move by `linregress`'s own floating-point rounding error (a few microseconds at most in measured recordings, far below one 33 us sample) and no longer depend on the platform's BLAS #47, #196
- Fix reads of interpolated (dropped-packet) recordings whose chunk boundary falls at or just after an inserted sample, which returned one sample too few or raised "assignment destination is read-only" #217
- Fix `RecFileDataChunkIterator` reads of a single sample, a slice that crosses a file boundary, and an empty slice. These mostly raised during conversion, but in one rare alignment (a 2-sample final buffer whose second sample is the only sample in the last file or partial-iterator piece) one row was returned, broadcast into both rows on write, and the last sample silently replaced by a copy of the previous one #171, #197
- Fix default `ECU_analog` iterator construction (it raised `ValueError: '0' is not in list`) and support arbitrary channel slices for analog streams #197
- **Behaviour change:** when `nwb_hw_channel_order` is not given, `RecFileDataChunkIterator` now orders columns by the stream's channel IDs as listed in the rec header instead of `0..n_channel-1`. For the `trodes` stream this is the header's interleaved order (e.g. 0, 32, 64, 96, 1, ...) rather than ascending `hwChan`. Conversion output is unchanged (`add_raw_ephys` passes an explicit order); code that builds the iterator without an order gets a different column order #197
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
