# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Store all tasks as rows of a single `processing['tasks']['tasks']` table (with a `task_id` column) instead of separate `task_0`, `task_1`, ... tables. Reading files with this layout in Spyglass requires Spyglass >= 0.6.0 #8, #190
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
