# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Replace `BehavioralEvents`, which pynwb 4.0 deprecates. **Breaking for code that reads the files:** the DIO events (`processing/behavior/behavioral_events`) and the analog data (`processing/analog/analog`) are now `BehavioralTimeSeries`, and videos move from `processing/video_files/video/<name>` to `acquisition/<name>` #202
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
