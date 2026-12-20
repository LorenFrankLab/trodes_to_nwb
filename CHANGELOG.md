# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Decode the multiplexed analog channels (headstage sensors, `Controller_Ain1`) several times faster and with less memory, with identical conversion output: each `.rec` is scanned once for the packets that carry a new value. `get_analogsignal_multiplexed` takes `i_start` and `i_stop`, and accepts a list of channel names #244
- Fix a piece of a split `.rec` asked for some of its multiplexed channels starting each channel from another channel's previous state; the conversion asks for all channels and is not affected #244
- Fix reads with `interpolate_dropped_packets=True` that came back one packet short when the read ended on a filled-in packet, and open-ended reads that raised `TypeError` #217

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
