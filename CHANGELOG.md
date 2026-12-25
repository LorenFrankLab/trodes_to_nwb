# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Add `generate_reconfig_header`, `write_reconfig_trodesconf` and `group_ntrodes_uniformly` to build a reconfigured `.trodesconf` by merging ntrodes (e.g. tetrodes into probe shanks). Each merged ntrode's reference is retargeted to the merged numbering; a merged ntrode keeps the reference of its first source ntrode, with a warning if the others have a different one; a reference that cannot be retargeted (an ntrode not in the header, or a `refChan` outside its ntrode) is written unchanged if it names no channel of the merged header, or dropped if it would name a wrong one, with a warning #113, #189
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
