# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Raise an error when the same session file name exists in more than one subfolder, instead of silently using one of them #204
- Add `describe_sessions` to list the files a conversion would use per session epoch, without converting, and warn during conversion when an epoch combines several `.rec` files

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
