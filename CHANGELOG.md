# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Check cross-references in the metadata yaml when it is loaded, before any rec file is read: unique electrode group, ntrode and camera ids; every electrode group has an ntrode map entry and vice versa (skipped when `behavior_only`); every `camera_id` in `tasks`, `associated_video_files` and `fs_gui_yamls` is a defined camera. Any broken reference raises one `ValueError` naming the yaml file and listing every problem. This is stricter for `fs_gui_yamls`: an undefined `camera_id` used to be ignored unless a speed or spatial filter was on #147, #192
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
