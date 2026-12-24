# Change Log

## [0.1.10] (Unreleased)

### Release Notes

### General

- Update conversions for use of `pynwb>=3.1` #153, #155
- Add method to rectify nwb converted with incorrect trodes config #166
- Fix `create_nwbs(n_workers>1)` failing before any session converted: the device metadata paths were a generator, which dask cannot tokenize (and which ran out after the first session in serial runs); every failed session is now reported in one `RuntimeError` (chained to the first failure) after the others are written #141
- Pin `ndx_ophys_devices<0.4`: 0.4.0 removed `FiberInsertion`, which `convert_optogenetics` imports (migration tracked in #214) #212
- `create_nwbs` creates `output_dir` and refuses to overwrite existing NWB files unless `overwrite=True`. `output_dir` is checked before any conversion; an existing output fails only its own session, before that session's conversion work and with the log of its earlier conversion kept, so the other sessions still convert. **`overwrite=False` is the new default: scripts that rerun conversions into the same folder must now pass `overwrite=True`.** Each NWB file is written to a temporary file and moved into place only when complete, so a failed session leaves no partial `.nwb` behind #183
- **`create_nwbs` no longer has a default `output_dir`** (it was `/stelmo/nwb/raw`): a call that leaves it out raises `TypeError` instead of writing into the lab's shared NWB folder. Frank Lab scripts that relied on the default must now pass `output_dir="/stelmo/nwb/raw"`. `output_dir` and the arguments after it (`video_directory`, `convert_video`, `fs_gui_dir`, `n_workers`, `query_expression`, `disable_ptp`, `behavior_only`, `overwrite`) are now keyword-only #183
- **Breaking/behaviour change:** `create_nwbs` has a new `strict` argument, **default `True`**. A session now fails if its metadata does not match the metadata schema (checked before conversion; each error names its JSON path; an electrode group's `device_type` must match the `probe_type` of a loaded device metadata file (the included probes by default, or the files passed in `device_metadata_paths`), rather than the schema's list of included probes), or if NWB Inspector finds a DANDI-blocking problem (`CRITICAL`, `PYNWB_VALIDATION`, or `ERROR`, i.e. a check crashed or the file was unreadable) in the written file. In that case no `.nwb` is created; the inspected file is kept as `{animal}{date}.nwb.invalid`, also if the inspector itself fails or is interrupted (with `strict=False`, a file whose inspection fails is written). The external-video-file check is reported but does not fail a session, because videos live in `video_directory`. Pass `strict=False` for the previous report-only behaviour (e.g. for older metadata files). Also fixes metadata validation checking today's date instead of the subject's `date_of_birth` #182
- A session without any `.videoPositionTracking` file no longer gets an empty `processing/behavior/position` (`Position` without a `SpatialSeries`), which fails NWB validation (#93) and so would fail `strict`; `Position` is created with its first series #173
- Likewise a session whose metadata lists no DIO channel (`behavioral_events: []`, e.g. SC127's) no longer gets an empty `processing/behavior/behavioral_events` (`BehavioralEvents` without a `TimeSeries`, invalid NWB) #173

### Optogenetics

- fix hfpy write error when different number of spatial node regions between epochs #135
- Run `add_optogenetic_epochs` in the create nwb function #135
