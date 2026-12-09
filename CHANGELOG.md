# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Remove the unrelated `ffmpeg` PyPI dependency (it never provided the ffmpeg executable); `create_nwbs(convert_video=True)` now raises `FileNotFoundError` before any conversion if `ffmpeg` is not on `PATH` #232

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
