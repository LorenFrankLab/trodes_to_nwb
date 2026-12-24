# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Videos are copied or converted to a temporary file and renamed when complete, so an interrupted run no longer leaves a partial video under the final name. An existing video is reused only if it is complete (same size as the source for a copy, same frame count for an mp4) and each reuse is logged. One that is smaller, has fewer frames or cannot be read is replaced, with a warning; one that is larger or has more frames than its source is kept, and the conversion raises #230

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
