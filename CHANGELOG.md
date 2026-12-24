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
- Fix electrodes table `ref_elect_id` when an electrode group has several ntrodes: each electrode now takes the reference (`refNTrodeID`, `refChan`) of its own ntrode instead of the group's last ntrode. Spyglass's `set_group_by_shank` does not raise when one shank's electrodes have different references (LorenFrankLab/spyglass#1740); pass `references` explicitly for such sessions #223
- An ntrode with spike referencing off (`refOn="0"`) now gets `ref_elect_id` -1, whatever its `refNTrodeID` and `refChan` say #223
- References that `ref_elect_id` cannot hold are listed in the column's description and in one warning: a reference ntrode that is not in the recording (e.g. a workspace subset), a `refChan` outside the reference ntrode's channels, a common-average reference group (`groupRefOn="1"`), a reference of only the LFP or raw band (all give -1), and those of a later recording that differ from the first recording's #223

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
