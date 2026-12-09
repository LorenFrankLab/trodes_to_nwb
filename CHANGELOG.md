# Change Log

## [0.1.10] (Unreleased)

### Release Notes

- **Behaviour change (#215):** times computed without a SysClock channel, and
  epoch start times for every recording, now start at the first sample instead
  of at the header's `systemTimeAtCreation`, which records the time the `.rec`
  file was created, seconds before the first sample. Files converted earlier
  are affected as follows:
  - Recordings without SysClock: ephys, DIO, analog, sample-count and
    non-PTP position timestamps, and epoch start and stop times, were early by
    the delay from file creation to the first sample,
    `(first Trodes timestamp - timestampAtCreation) / sampling rate` (1.8 s to
    66.5 s in the test data). Each file has its own delay, so the epochs of a
    session were also shifted relative to each other.
  - Recordings with SysClock: only `intervals/epochs/start_time` and the
    `optogenetic_epochs` start times (copied from the epochs) change. They now
    equal the first sample's SysClock time, as in rec_to_nwb. Data timestamps
    do not change.

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
