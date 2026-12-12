# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Raise instead of warn when the ephys timestamps step backward. The error names the .rec file(s) at the first backward step and suggests a likely cause (stray or duplicate .rec file, epochs out of order, Trodes counter wrap, garbage packets at the end of a file, or a Trodes counter restart, when the counter steps back and the packets after the step are well-formed). If a file has corrupt packets inside it, not only at its end, the error names them instead (#272). Repeated timestamps still only warn. `check_file_timing` raises first if .rec files start at the same Trodes timestamp and system time, naming them as probable copies #172

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
