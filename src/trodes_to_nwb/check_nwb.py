"""Report known converter defects in an existing NWB file, without changing it.

Each check looks for the signature that a known trodes_to_nwb bug leaves in a converted
file, so owners can find the files that need patching or reconversion. Only signatures
that the NWB file alone can confirm are checked.

Usage from the command line::

    python -m trodes_to_nwb.check_nwb FILE.nwb [FILE.nwb ...] [--timestamps]
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import h5py
import numpy as np

ANALOG_PATH = "processing/analog/analog/analog"
DIO_PATH = "processing/behavior/behavioral_events"
VIDEO_PATH = "processing/video_files/video"
ACQUISITION_PATH = "acquisition"  # may hold videos too, next to other series
POSITION_PATH = "processing/behavior/position"
ESERIES_TIMESTAMPS_PATH = "acquisition/e-series/timestamps"
SAMPLE_COUNT_TIMESTAMPS_PATH = "processing/sample_count/sample_count/timestamps"

# Correctly decoded multiplexed channels hold each value until the next update, so they
# almost never step from a non-zero value to exactly 0. In a scan of the lab's NWB files,
# correct files had at most 8 such steps per 100k rows and #157-affected files at least 663.
DEMUX_MAX_ZERO_STEP_RATE = 5e-4
DEMUX_ROWS = 100_000  # analog rows checked, from the start
# (channel read from the wrong bit, channel whose bit it was read from), see #282
DIO_SHARED_BIT_PAIRS = (("Dout25", "Dout17"), ("Dout32", "Dout31"))
UNIX_TIME_2000 = 946_684_800.0  # 2000-01-01T00:00:00Z, in seconds
TIMESTAMP_CHUNK = 10_000_000


@dataclass(frozen=True)
class NwbDefect:
    """A known converter defect found in an NWB file.

    Attributes
    ----------
    issue : str
        The trodes_to_nwb issue or pull request that describes the defect, e.g. "#157".
    location : str
        Path of the affected object inside the NWB file.
    message : str
        What was found and what to do about it.
    """

    issue: str
    location: str
    message: str


def check_nwb(nwb_path: str | Path, check_timestamps: bool = False) -> list[NwbDefect]:
    """Check an NWB file written by trodes_to_nwb for known converter defects.

    The file is opened read-only.

    Parameters
    ----------
    nwb_path : str or Path
        Path to the NWB file.
    check_timestamps : bool, optional
        Whether to scan all timestamps of the recording for backward steps. This reads the
        whole timestamps array (8 bytes per sample, ~9 GB for 10 h at 30 kHz), so
        it takes minutes per large file on a network file server. Use it for single
        files you suspect, not for scanning an archive. By default False.

    Returns
    -------
    list of NwbDefect
        The defects found; empty if none.
    """
    defects = []
    with h5py.File(nwb_path, "r") as nwb:
        defects += _check_multiplexed_demux(nwb)
        defects += _check_duplicate_dio(nwb)
        defects += _check_camera_epoch_time(nwb)
        if check_timestamps:
            defects += _check_backward_timestamps(nwb)
    return defects


def _check_multiplexed_demux(nwb: h5py.File) -> list[NwbDefect]:
    """#157: headstage accelerometer/gyroscope columns read with the wrong update flag."""
    if ANALOG_PATH not in nwb:
        return []
    analog = nwb[ANALOG_PATH]
    names = str(analog.attrs.get("description", "")).split()
    data = analog["data"]
    if data.shape[1:] != (len(names),):
        return []  # column names can't be matched to columns
    columns = [i for i, name in enumerate(names) if "Accel" in name or "Gyro" in name]
    n = min(DEMUX_ROWS, data.shape[0])
    if not columns or n <= 1:
        return []
    block = data[:n, :]
    zero_steps = {}
    for i in columns:
        values = block[:, i]
        zero_steps[names[i]] = int(np.sum((values[1:] == 0) & (values[:-1] != 0)))
    if max(zero_steps.values()) < DEMUX_MAX_ZERO_STEP_RATE * (n - 1):
        return []
    detail = ", ".join(f"{name} {count}" for name, count in zero_steps.items())
    return [
        NwbDefect(
            issue="#157",
            location=ANALOG_PATH,
            message=(
                "Headstage accelerometer/gyroscope columns were decoded with the wrong "
                f"update flag. Steps from a non-zero value to 0 in the first {n} rows: "
                f"{detail}. Correctly decoded data hold their value between updates. "
                "Patch the file with trodes_to_nwb.convert_analog.update_analog_data, "
                "or reconvert it."
            ),
        )
    ]


def _check_duplicate_dio(nwb: h5py.File) -> list[NwbDefect]:
    """#282: Dout25 (Dout32) read from Dout17's (Dout31's) bit, so the series are copies."""
    if DIO_PATH not in nwb:
        return []
    by_channel = {}
    for name, series in nwb[DIO_PATH].items():
        if "data" not in series or "timestamps" not in series:
            continue
        channel = str(series.attrs.get("description", "")).split(",")[0].strip()
        by_channel.setdefault(channel.removeprefix("ECU_"), []).append((name, series))
    defects = []
    for wrong, source in DIO_SHARED_BIT_PAIRS:
        for wrong_name, wrong_series in by_channel.get(wrong, []):
            for source_name, source_series in by_channel.get(source, []):
                data = wrong_series["data"][:]
                if (
                    np.unique(data).size > 1  # identical but unchanging says nothing
                    and np.array_equal(data, source_series["data"][:])
                    and np.array_equal(
                        wrong_series["timestamps"][:], source_series["timestamps"][:]
                    )
                ):
                    defects.append(
                        NwbDefect(
                            issue="#282",
                            location=f"{DIO_PATH}/{wrong_name}",
                            message=(
                                f"DIO series {wrong_name} ({wrong}) is an exact copy "
                                f"of {source_name} ({source}): it was read from "
                                f"{source}'s bit, so {wrong}'s own events are missing. "
                                f"{source_name} is correct. Recovering {wrong} needs a "
                                "reconversion from the .rec with the #282 fix."
                            ),
                        )
                    )
    return defects


def _recording_timestamps(nwb: h5py.File) -> h5py.Dataset | None:
    """Timestamps of the recording's samples: the e-series', or without ephys those of
    the sample counts, which are on the same clock. None if the file has neither."""
    for path in (ESERIES_TIMESTAMPS_PATH, SAMPLE_COUNT_TIMESTAMPS_PATH):
        if path in nwb:
            return nwb[path]
    return None


def _is_image_series(series: h5py.Group) -> bool:
    return series.attrs.get("neurodata_type") == "ImageSeries"


def _check_camera_epoch_time(nwb: h5py.File) -> list[NwbDefect]:
    """#221, #263: video or position timestamps on the camera's own clock (around 1970),
    not Unix time."""
    recording_t = _recording_timestamps(nwb)
    if (
        recording_t is None
        or recording_t.shape[0] == 0
        or float(recording_t[0]) < UNIX_TIME_2000
    ):
        return []
    defects = []
    for issue, location in (
        ("#221", VIDEO_PATH),
        ("#221", ACQUISITION_PATH),
        ("#263", POSITION_PATH),
    ):
        # a camera can lose PTP partway through a file, so look at every frame
        series_timestamps = {
            name: series["timestamps"][:]
            for name, series in nwb.get(location, {}).items()
            if "timestamps" in series
            and (location != ACQUISITION_PATH or _is_image_series(series))
        }
        on_camera_clock = [
            name
            for name, timestamps in series_timestamps.items()
            if (timestamps < UNIX_TIME_2000).any()
        ]
        if on_camera_clock:
            defects.append(
                NwbDefect(
                    issue=issue,
                    location=location,
                    message=(
                        f"{len(on_camera_clock)} of {len(series_timestamps)} series "
                        "have timestamps before 2000 while the recording starts at "
                        f"{float(recording_t[0]):.3f} s (Unix time): "
                        f"{', '.join(on_camera_clock)}. Those timestamps are on the "
                        "camera's own clock and can't be aligned with the recording."
                    ),
                )
            )
    return defects


def _check_backward_timestamps(nwb: h5py.File) -> list[NwbDefect]:
    """#172: timestamps of the recording's samples that go backward."""
    timestamps = _recording_timestamps(nwb)
    if timestamps is None:
        return []
    n = timestamps.shape[0]
    n_backward, first_index = 0, None
    latest, max_drop = -np.inf, 0.0  # latest time so far; largest fall below it
    for start in range(0, max(n - 1, 0), TIMESTAMP_CHUNK):
        # one sample of overlap so steps across chunk boundaries are checked
        chunk = timestamps[start : min(start + TIMESTAMP_CHUNK + 1, n)]
        step = np.diff(chunk)
        if chunk[0] >= latest and (step >= 0).all():  # nearly every chunk
            latest = float(chunk[-1])
            continue
        backward = np.nonzero(step < 0)[0]
        if backward.size:
            n_backward += int(backward.size)
            if first_index is None:
                first_index = start + int(backward[0]) + 1
        running_latest = np.maximum.accumulate(np.maximum(chunk, latest))
        max_drop = max(max_drop, float((running_latest - chunk).max()))
        latest = float(running_latest[-1])
    if not n_backward:
        return []
    return [
        NwbDefect(
            issue="#172",
            location=timestamps.name.removeprefix("/"),
            message=(
                f"{n_backward} backward step(s) in the timestamps, the first "
                f"into sample {first_index}. Timestamps fall up to {max_drop:.6f} s "
                "below an earlier timestamp; times are wrong where they run backward."
            ),
        )
    ]


def main(argv: list[str] | None = None) -> int:
    """Command line: check NWB files and print the defects found.

    Returns 1 if any file has a defect or could not be read, 0 otherwise.
    """
    parser = argparse.ArgumentParser(
        description="Report known trodes_to_nwb defects in existing NWB files."
    )
    parser.add_argument("nwb_paths", nargs="+", help="NWB files to check")
    parser.add_argument(
        "--timestamps",
        action="store_true",
        help="also scan all timestamps of the recording for backward steps (reads the "
        "whole timestamps array: minutes per large file)",
    )
    args = parser.parse_args(argv)
    found = False
    for path in args.nwb_paths:
        try:
            defects = check_nwb(path, check_timestamps=args.timestamps)
        except Exception as err:  # unreadable or malformed: go on with the others
            found = True
            print(f"{path}: could not be checked: {type(err).__name__}: {err}")
            continue
        if not defects:
            print(f"{path}: no known defects found")
        for defect in defects:
            found = True
            print(f"{path}: {defect.issue} {defect.location}: {defect.message}")
    return int(found)


if __name__ == "__main__":
    sys.exit(main())
