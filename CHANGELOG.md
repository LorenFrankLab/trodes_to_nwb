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
  - Recordings with SysClock: data timestamps do not change. Epoch start and
    stop times (and the `optogenetic_epochs` times copied from them) now equal
    the first and last data timestamps (the regressed SysClock), so each epoch
    contains every sample it labels. Starts move later by the creation delay
    (2.2 s and 10.8 s in the test data); stops move by microseconds, from the
    raw to the regressed SysClock.
  - Recordings without SysClock whose header has `timestampAtCreation` 0
    (Trodes 1.8.2 writes 0 when the file is created before streaming starts)
    now raise: the header does not say which Trodes timestamp
    `systemTimeAtCreation` belongs to, so neither anchor is right (both were
    about 95-100 s early in the one lab file that can be checked).

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Non-PTP position: keep the sample at an epoch's start time when selecting
  the epoch's samples; epochs now start exactly on their first sample #215
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
