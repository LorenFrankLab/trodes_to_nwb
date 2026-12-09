# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- `create_nwbs` copies videos to `output_dir` by default (was the current directory), so the NWB's video file names resolve and NWB Inspector no longer reports missing external files; `fs_gui_dir` defaults to the folder of the session's metadata yaml (was the current directory), and a missing fs-gui yaml error names the folder searched. The README documents every `create_nwbs` argument #228

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
