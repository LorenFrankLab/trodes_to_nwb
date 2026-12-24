# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- `get_file_info` raises, listing each file, when a Trodes file (`.rec`, `.h264`, position, sync, statescript, `.videoTimeStamps`) does not follow `{date}_{animal}_{epoch}_{tag}.{ext}` instead of skipping it or crashing; non-conforming `.yml`, `.trackgeometry` and `.mp4` files are skipped and logged #170
- Read Trodes split recordings (`<base>.rec`, `<base>.part2.rec`, ...) as one epoch in part order, and raise naming the missing part when one is absent. Only the `.rec` files can be read in parts: for video, position, sync and StateScript files of later parts, the error says to move them out of the folder #170
- Multiplexed analog channels (headstage accelerometer, gyroscope, magnetometer) hold their last value into a `.rec` file that directly continues the previous one (first Trodes timestamp = previous last + 1), instead of reading 0 until their first update there #170
- A `.rec` file that directly continues the previous one no longer adds a DIO entry at its first sample repeating the previous state; a change exactly at the join is kept #170
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
