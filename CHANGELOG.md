# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Fix electrodes table `ntrode_id` and `bad_channel` when an electrode group has several ntrodes: each electrode now takes them from the ntrode whose `map` contains it, and `bad_channels` are read as ntrode-local `map` keys. Inconsistent channel maps now raise a `ValueError` naming the metadata file #219
- Fix `update_electrodes_from_config` writing the corrected config's row number as `ref_elect_id`: after rows are matched by hwChan, each row now points at the existing row of its reference electrode #223
- `update_electrodes_from_config` now checks the config's ntrodes against the metadata, as `create_nwbs` does, instead of failing with a `TypeError` on an ntrode that has no metadata entry #223
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- Fix electrodes table `ref_elect_id` when an electrode group has several ntrodes: each electrode now takes the reference (`refNTrodeID`, `refChan`) of its own ntrode instead of the group's last ntrode. A reference that cannot be resolved (an ntrode that is not in the recording, e.g. a workspace subset, or a `refChan` outside the reference ntrode's channels, which Trodes does not check either) gives `ref_elect_id` -1; the header's `refNTrodeID`/`refChan` of each such ntrode is listed in the `ref_elect_id` column description, and one warning names the header file. An ntrode with spike referencing off (`refOn="0"`) now gets `ref_elect_id` -1, whatever its `refNTrodeID` and `refChan` say. An ntrode that uses a common-average reference group (`groupRefOn="1"`), or whose reference applies only to the LFP or raw band, also gets -1 and is listed there. If a later recording of the session has other references than the first, whose references are used, the description and a warning say which ntrodes. Spyglass's `set_group_by_shank` does not raise when one shank's electrodes have different references (LorenFrankLab/spyglass#1740); pass `references` explicitly for such sessions #223

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
