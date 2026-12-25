# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pad optogenetic `spatial_filter_region_node_coordinates_in_pixels` with -1, as the ndx-franklab-novela spec documents, instead of NaN, which the integer column stored as a real-looking pixel 0 #225
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- `create_nwbs` copies videos to `output_dir` by default (was the current directory), so the NWB's video file names resolve and NWB Inspector no longer reports missing external files; `fs_gui_dir` defaults to the folder of the session's metadata yaml (was the current directory), and a missing fs-gui yaml error names the folder searched. The README documents every `create_nwbs` argument #228
- Look for an optogenetics track geometry file next to its fs-gui yaml, by the path given in the yaml or by its name (also in the folder above, and ignoring upper and lower case, with a warning); raise if it is not there, instead of reading the package's sample file of the same name #228, #176

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
- Record stimulation that is triggered by the animal being in a zone as the spatial filter; before, the epoch was written without any trigger or filter. A stimulation script without a `lockout_time` raises, naming the script
- Convert sessions in which only some of the stimulated epochs use a speed or spatial filter; before, the conversion stopped with a `ValueError`
- Write NaN, not -1, as the theta phase of epochs without a theta filter, as the NWB format asks
- Write the lockout periods of the stimulation in samples, as the NWB format asks: fs-gui gives them in ms, so 200 ms was written as 200 samples (7 ms at 30 kHz). `add_optogenetic_epochs` and `compile_opto_entries` need the new argument `sampling_rate`
- Record a speed filter that is the trigger of the stimulation, and warn when the trigger or a condition cannot be recorded
