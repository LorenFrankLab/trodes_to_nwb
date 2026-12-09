# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Tests: write outputs (NWB files, logs, copied videos) under pytest's `tmp_path` instead of the working directory or data folder, and open the shared non-PTP fixture read-only #243

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
