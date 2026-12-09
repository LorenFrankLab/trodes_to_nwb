# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Non-PTP position: estimate the camera-to-MCU lag as the median over all frames, each paired with its camera-tick rising edge by hardware frame count, instead of from the first frame and DIO event (positions were ~7 ms late on the test data). Raise, naming the file, if the ticks have no timing pause or frames cannot be paired with ticks #224

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
