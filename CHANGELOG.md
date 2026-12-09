# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Unwrap the uint32 Trodes timestamp counter so sysClock-regressed timestamps stay correct past its ~39.77 h wrap, including in split iterators #169
- Reduce `sample_count` memory: reuse the ephys timestamps instead of copying them and stream the Trodes sample counts during the write instead of concatenating them #47, #195

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
