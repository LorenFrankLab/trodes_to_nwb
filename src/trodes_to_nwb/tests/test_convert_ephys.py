import os
import re

import numpy as np
import pynwb
import pytest

from trodes_to_nwb import convert_ephys, convert_rec_header, convert_yaml
from trodes_to_nwb.convert_ephys import RecFileDataChunkIterator, add_raw_ephys
from trodes_to_nwb.spike_gadgets_raw_io import SpikeGadgetsRawIO
from trodes_to_nwb.tests.test_convert_rec_header import default_test_xml_tree
from trodes_to_nwb.tests.utils import data_path

MICROVOLTS_PER_VOLT = 1e6


def test_add_raw_ephys_single_rec():
    # load metadata yml and make nwb file
    metadata_path = data_path / "20230622_sample_metadata.yml"
    probe_metadata = [data_path / "tetrode_12.5.yml"]
    metadata, probe_metadata = convert_yaml.load_metadata(metadata_path, probe_metadata)
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    # create the hw_channel map using the reconfig header
    trodesconf_file = data_path / "20230622_sample_01_a1.rec"
    # "reconfig_probeDevice.trodesconf"
    rec_header = convert_rec_header.read_header(trodesconf_file)

    hw_channel_map = convert_rec_header.make_hw_channel_map(
        metadata, rec_header.find("SpikeConfiguration")
    )
    ref_electrode_map = convert_rec_header.make_ref_electrode_map(
        metadata, rec_header.find("SpikeConfiguration")
    )

    convert_yaml.add_electrode_groups(
        nwbfile, metadata, probe_metadata, hw_channel_map, ref_electrode_map
    )

    recfile = [data_path / "20230622_sample_01_a1.rec"]
    rec_to_nwb_file = data_path / "20230622_155936.nwb"  # comparison file

    map_row_ephys_data_to_row_electrodes_table = list(range(len(nwbfile.electrodes)))

    add_raw_ephys(
        nwbfile,
        recfile,
        map_row_ephys_data_to_row_electrodes_table,
    )

    filename = "test_add_raw_ephys_single_rec.nwb"
    with pynwb.NWBHDF5IO(filename, "w") as io:
        io.write(nwbfile)

    with pynwb.NWBHDF5IO(filename, "r", load_namespaces=True) as io:
        read_nwbfile = io.read()
        assert "e-series" in read_nwbfile.acquisition
        assert read_nwbfile.acquisition["e-series"].data.chunks == (16384, 32)

        with pynwb.NWBHDF5IO(rec_to_nwb_file, "r", load_namespaces=True) as io2:
            old_nwbfile = io2.read()
            # check ordering worked correctly
            conversion = (
                read_nwbfile.acquisition["e-series"].conversion * MICROVOLTS_PER_VOLT
            )
            assert (
                (read_nwbfile.acquisition["e-series"].data[0, :] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[0, :]
            ).all()
            # check data shapes match
            assert (
                read_nwbfile.acquisition["e-series"].data.shape
                == old_nwbfile.acquisition["e-series"].data.shape
            )
            # check all values of one of the streams
            assert (
                (read_nwbfile.acquisition["e-series"].data[:, 0] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[:, 0]
            ).all()
            # check that timestamps are less than one sample different
            assert np.allclose(
                read_nwbfile.acquisition["e-series"].timestamps[:],
                old_nwbfile.acquisition["e-series"].timestamps[:],
                rtol=0,
                atol=1.0 / 30000,
            )
    os.remove(filename)


def test_add_raw_ephys_single_rec_probe_configuration():
    # load metadata yml and make nwb file
    metadata_path = data_path / "20230622_sample_metadataProbeReconfig.yml"
    probe_metadata = [data_path / "128c-4s6mm6cm-15um-26um-sl.yml"]
    metadata, probe_metadata = convert_yaml.load_metadata(metadata_path, probe_metadata)
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    # create the hw_channel map using the reconfig header
    trodesconf_file = data_path / "reconfig_probeDevice.trodesconf"
    rec_header = convert_rec_header.read_header(trodesconf_file)

    hw_channel_map = convert_rec_header.make_hw_channel_map(
        metadata, rec_header.find("SpikeConfiguration")
    )
    ref_electrode_map = convert_rec_header.make_ref_electrode_map(
        metadata, rec_header.find("SpikeConfiguration")
    )

    convert_yaml.add_electrode_groups(
        nwbfile, metadata, probe_metadata, hw_channel_map, ref_electrode_map
    )

    recfile = [data_path / "20230622_sample_01_a1.rec"]
    rec_to_nwb_file = (
        data_path / "probe_reconfig_20230622_155936.nwb"
    )  # comparison file

    map_row_ephys_data_to_row_electrodes_table = list(range(len(nwbfile.electrodes)))

    add_raw_ephys(
        nwbfile,
        recfile,
        map_row_ephys_data_to_row_electrodes_table,
    )

    filename = "test_add_raw_ephys_single_rec.nwb"
    with pynwb.NWBHDF5IO(filename, "w") as io:
        io.write(nwbfile)

    with pynwb.NWBHDF5IO(filename, "r", load_namespaces=True) as io:
        read_nwbfile = io.read()
        assert "e-series" in read_nwbfile.acquisition
        assert read_nwbfile.acquisition["e-series"].data.chunks == (16384, 32)

        with pynwb.NWBHDF5IO(rec_to_nwb_file, "r", load_namespaces=True) as io2:
            old_nwbfile = io2.read()
            # check ordering worked correctly
            conversion = (
                read_nwbfile.acquisition["e-series"].conversion * MICROVOLTS_PER_VOLT
            )
            assert (
                (read_nwbfile.acquisition["e-series"].data[0, :] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[0, :]
            ).all()
            # check data shapes match
            assert (
                read_nwbfile.acquisition["e-series"].data.shape
                == old_nwbfile.acquisition["e-series"].data.shape
            )
            # check all values of one of the streams
            assert (
                (read_nwbfile.acquisition["e-series"].data[:, 0] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[:, 0]
            ).all()
            # check that timestamps are less than one sample different
            assert np.allclose(
                read_nwbfile.acquisition["e-series"].timestamps[:],
                old_nwbfile.acquisition["e-series"].timestamps[:],
                rtol=0,
                atol=1.0 / 30000,
            )

    os.remove(filename)


def test_add_raw_ephys_two_epoch():
    # load metadata yml and make nwb file
    metadata_path = data_path / "20230622_sample_metadata.yml"
    probe_metadata = [data_path / "tetrode_12.5.yml"]
    metadata, probe_metadata = convert_yaml.load_metadata(metadata_path, probe_metadata)
    nwbfile = convert_yaml.initialize_nwb(metadata, default_test_xml_tree())

    # create the hw_channel map using the reconfig header
    trodesconf_file = data_path / "20230622_sample_01_a1.rec"
    rec_header = convert_rec_header.read_header(trodesconf_file)

    hw_channel_map = convert_rec_header.make_hw_channel_map(
        metadata, rec_header.find("SpikeConfiguration")
    )
    ref_electrode_map = convert_rec_header.make_ref_electrode_map(
        metadata, rec_header.find("SpikeConfiguration")
    )

    convert_yaml.add_electrode_groups(
        nwbfile, metadata, probe_metadata, hw_channel_map, ref_electrode_map
    )

    recfile = [
        data_path / "20230622_sample_01_a1.rec",
        data_path / "20230622_sample_02_a1.rec",
    ]
    rec_to_nwb_file = data_path / "minirec20230622_.nwb"  # comparison file

    map_row_ephys_data_to_row_electrodes_table = list(range(len(nwbfile.electrodes)))

    add_raw_ephys(
        nwbfile,
        recfile,
        map_row_ephys_data_to_row_electrodes_table,
    )

    filename = "test_add_raw_ephys_single_rec.nwb"
    with pynwb.NWBHDF5IO(filename, "w") as io:
        io.write(nwbfile)

    with pynwb.NWBHDF5IO(filename, "r", load_namespaces=True) as io:
        read_nwbfile = io.read()
        assert "e-series" in read_nwbfile.acquisition
        assert read_nwbfile.acquisition["e-series"].data.chunks == (16384, 32)

        with pynwb.NWBHDF5IO(rec_to_nwb_file, "r", load_namespaces=True) as io2:
            old_nwbfile = io2.read()
            print(
                read_nwbfile.acquisition["e-series"].data.shape,
                old_nwbfile.acquisition["e-series"].data.shape,
            )

            # check ordering worked correctly
            conversion = (
                read_nwbfile.acquisition["e-series"].conversion * MICROVOLTS_PER_VOLT
            )
            assert (
                (read_nwbfile.acquisition["e-series"].data[0, :] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[0, :]
            ).all()
            # check data shapes match
            assert (
                read_nwbfile.acquisition["e-series"].data.shape
                == old_nwbfile.acquisition["e-series"].data.shape
            )
            # check all values of one of the streams
            assert (
                (read_nwbfile.acquisition["e-series"].data[:, 0] * conversion).astype(
                    "int16"
                )
                == old_nwbfile.acquisition["e-series"].data[:, 0]
            ).all()
            # check that timestamps are less than one sample different
            assert np.allclose(
                read_nwbfile.acquisition["e-series"].timestamps[:],
                old_nwbfile.acquisition["e-series"].timestamps[:],
                rtol=0,
                atol=1.0 / 30000,
            )

    os.remove(filename)


SAMPLE_REC = data_path / "20230622_sample_01_a1.rec"
SAMPLING_RATE = 30_000
SYS_CLOCK_START_NS = 1_687_474_800_000_000_000  # an arbitrary 2023 time
N_PACKETS = 300


def _write_rec(
    path,
    counter,
    sys_clock_offset_s=0,
    has_sys_clock=True,
    sys_clock_true_counter=None,
    sys_clock_ns=None,
    bad_sync_packets=(),
):
    """Write a small .rec with the sample's header and first packets.

    Each packet's Trodes timestamp is set to ``counter`` and its SysClock (ns)
    to a clock exactly linear in it, so the regressed time of a packet is
    ``SYS_CLOCK_START_NS / 1e9 + sys_clock_offset_s + counter / SAMPLING_RATE``.
    Pass ``sys_clock_true_counter`` to make SysClock linear in it instead,
    e.g. the unwrapped counter of a recording that wraps, or ``sys_clock_ns``
    to set each packet's SysClock directly.
    With ``has_sys_clock=False`` the header's SysClock device is renamed, so
    the packet layout is unchanged but the converter sees no SysClock.
    The packets at ``bad_sync_packets`` get a sync byte other than 0x55.
    """
    io = SpikeGadgetsRawIO(filename=str(SAMPLE_REC))
    io.parse_header()
    packet_size = io._raw_memmap.shape[1]
    with open(SAMPLE_REC, "rb") as f:
        while b"</Configuration>" not in f.readline():
            pass
        header_size = f.tell()
        f.seek(0)
        content = bytearray(f.read(header_size + len(counter) * packet_size))
    packets = np.frombuffer(content, dtype=np.uint8, offset=header_size).reshape(
        len(counter), packet_size
    )
    ts_byte, sys_byte = io._timestamp_byte, io.sysClock_byte
    packets[:, ts_byte : ts_byte + 4] = (
        np.asarray(counter, dtype="<u4").view(np.uint8).reshape(-1, 4)
    )
    if sys_clock_ns is None:
        sys_clock_ns = (
            SYS_CLOCK_START_NS
            + int(sys_clock_offset_s * 1e9)
            + np.asarray(
                counter if sys_clock_true_counter is None else sys_clock_true_counter,
                dtype=np.int64,
            )
            * 1_000_000_000
            // SAMPLING_RATE
        )
    packets[:, sys_byte : sys_byte + 8] = (
        np.asarray(sys_clock_ns).astype("<i8").view(np.uint8).reshape(-1, 8)
    )
    packets[list(bad_sync_packets), 0] = 0xDE
    if not has_sys_clock:
        header = content[:header_size].replace(b'name="SysClock"', b'name="NoClock"')
        content[:header_size] = header.ljust(header_size)
    path.write_bytes(content)
    return str(path)


def _iterator(paths, **kwargs):
    return RecFileDataChunkIterator(paths, stream_id="trodes", **kwargs)


def test_backward_seam_between_files_raises(tmp_path):
    # the second file starts while the first is still recording
    first = _write_rec(
        tmp_path / "20230622_sample_01_a1.rec", 1000 + np.arange(N_PACKETS)
    )
    second = _write_rec(
        tmp_path / "20230622_sample_02_a1.rec", 1100 + np.arange(N_PACKETS)
    )

    with pytest.raises(ValueError) as error:
        _iterator([first, second])

    message = str(error.value)
    print(message)
    assert f"at the seam between {first} and {second}" in message
    assert "step backward 1 time(s)" in message
    assert f"sample {N_PACKETS - 1} is at" in message
    assert f"{199 / SAMPLING_RATE:.6f} s earlier" in message
    assert "different sessions" in message
    assert "duplicates" not in message


def test_backward_step_inside_file_raises(tmp_path):
    counter = 1000 + np.arange(N_PACKETS)
    counter[150:] -= 100
    path = _write_rec(tmp_path / "20230622_sample_01_a1.rec", counter)

    with pytest.raises(ValueError) as error:
        _iterator([path])

    message = str(error.value)
    print(message)
    assert f"inside {path}" in message
    assert "step backward 1 time(s)" in message
    assert "sample 149 is at" in message
    assert f"{99 / SAMPLING_RATE:.6f} s earlier" in message
    assert "goes from 1149 to 1050 there." in message
    # no known cause matches, so no issue is named
    assert "issue #" not in message


def _wrapped_counter(n_before_jump, n_before_wrap, n_after_wrap):
    """Trodes counter that jumps forward to just below 2**32, then wraps."""
    return np.concatenate(
        [
            1000 + np.arange(n_before_jump),
            2**32 - n_before_wrap + np.arange(n_before_wrap + n_after_wrap),
        ]
    )


def test_counter_wrap_inside_file_names_wrap(tmp_path):
    # with these sizes the SysClock fit keeps a positive slope, so time only
    # steps back at the wrap
    true_counter = _wrapped_counter(150, 100, 50)
    path = tmp_path / "20230622_sample_01_a1.rec"
    _write_rec(path, true_counter % 2**32, sys_clock_true_counter=true_counter)

    with pytest.raises(ValueError) as error:
        _iterator([str(path)])

    message = str(error.value)
    print(message)
    assert f"inside {path}" in message
    assert "step backward 1 time(s)" in message
    assert f"goes from {2**32 - 1} to 0 there" in message
    assert "wrapped past 2**32 (issue #169)" in message


def test_negative_sys_clock_slope_names_wrap(tmp_path):
    # a wrap in the middle of the file makes the SysClock fit's slope negative,
    # so time runs backward through the whole file. Large counter steps (long
    # gaps between packets) stand in for hours of recording on either side of
    # the wrap, so that the backward steps are resolvable in float64 seconds.
    step = 10_000_000
    true_counter = 2**32 - 150 * step + step * np.arange(N_PACKETS)
    path = tmp_path / "20230622_sample_01_a1.rec"
    _write_rec(path, true_counter % 2**32, sys_clock_true_counter=true_counter)

    with pytest.raises(ValueError) as error:
        _iterator([str(path)])

    message = str(error.value)
    print(message)
    assert f"inside {path}" in message
    assert "sample 0 is at" in message
    assert "negative slope" in message
    assert "wrapped past" not in message
    assert "#169" in message


def test_negative_slope_with_one_tick_steps_is_not_called_a_wrap(tmp_path):
    # as in lab files: consecutive packets one tick apart, hours of recording
    # (2**31 ticks) between the packets before and after the wrap. The fit's
    # slope is about -3.3e-5 s per tick, so time steps back between packets
    # whose counter steps forward by one tick: that is not where it wrapped.
    half = N_PACKETS // 2
    true_counter = np.concatenate(
        [2**32 - 2**30 + np.arange(half), 2**32 + 2**30 + np.arange(half)]
    )
    path = tmp_path / "20230622_sample_01_a1.rec"
    _write_rec(path, true_counter % 2**32, sys_clock_true_counter=true_counter)

    with pytest.raises(ValueError) as error:
        _iterator([str(path)])

    message = str(error.value)
    assert f"goes from {2**32 - 2**30} to {2**32 - 2**30 + 1} there" in message
    assert "negative slope" in message
    assert "wrapped past" not in message


def test_garbage_tail_names_garbage(tmp_path):
    # the last two packets of the file hold a near-zero counter
    counter = 1000 + np.arange(N_PACKETS)
    counter[-2:] = [0, 7]
    path = _write_rec(tmp_path / "20230622_sample_01_a1.rec", counter)

    with pytest.raises(ValueError) as error:
        _iterator([path])

    message = str(error.value)
    print(message)
    assert f"inside {path}" in message
    assert f"sample {N_PACKETS - 3} is at" in message
    assert "garbage packets (issue #235)" in message


# SysClock of the garbage packets, in 1973 as in a lab file
GARBAGE_SYS_CLOCK_NS = 100_000_000_000_000_000


@pytest.mark.parametrize(
    "garbage_counter",
    [
        # the counter drops near 0 and near 2**32 in the last packets
        pytest.param([5, 2**32 - 10, 3], id="counter_drops"),
        # the counter keeps counting; only SysClock is garbage
        pytest.param([1297, 1298, 1299], id="sys_clock_only"),
    ],
)
# split at 299: the file's last reader holds only the last packet, so the
# tail is read across two readers
@pytest.mark.parametrize("max_iterator_size", [N_PACKETS, N_PACKETS - 1])
# garbage packets in lab files have a bad sync byte; it must not make the
# tail look like corruption inside the file
@pytest.mark.parametrize("bad_sync", [False, True])
def test_garbage_tail_that_flips_the_fit_names_garbage(
    tmp_path, monkeypatch, garbage_counter, max_iterator_size, bad_sync
):
    # garbage SysClock in the last 1% of packets makes the fit's slope
    # negative, so time steps back from the first sample on
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", max_iterator_size)
    counter = 1000 + np.arange(N_PACKETS)
    counter[-3:] = garbage_counter
    sys_clock_ns = SYS_CLOCK_START_NS + counter * 1_000_000_000 // SAMPLING_RATE
    sys_clock_ns[-3:] = GARBAGE_SYS_CLOCK_NS
    path = _write_rec(
        tmp_path / "20230622_sample_01_a1.rec",
        counter,
        sys_clock_ns=sys_clock_ns,
        bad_sync_packets=range(N_PACKETS - 3, N_PACKETS) if bad_sync else (),
    )

    with pytest.raises(ValueError) as error:
        _iterator([path])

    message = str(error.value)
    print(message)
    assert f"inside {path}" in message
    assert "sample 0 is at" in message
    assert "garbage packets (issue #235)" in message
    assert "#169" not in message
    assert "#272" not in message


def _write_rec_with_corrupt_blocks(path, blocks):
    """Write a .rec whose packets in ``blocks`` were overwritten in place.

    The packets of each block ``(start, stop)`` get a bad sync byte and
    garbage Trodes timestamps and SysClock, as in lab files. The other packets
    count on as if the blocks were intact. The garbage pulls the SysClock fit
    to a negative slope, so time steps back from the first sample on.
    """
    counter = 1000 + np.arange(N_PACKETS)
    sys_clock_ns = SYS_CLOCK_START_NS + counter * 1_000_000_000 // SAMPLING_RATE
    corrupt = np.concatenate([np.arange(start, stop) for start, stop in blocks])
    counter[corrupt] = np.random.default_rng(0).integers(
        2**31, 2**32, size=len(corrupt)
    )
    sys_clock_ns[corrupt] = GARBAGE_SYS_CLOCK_NS
    return _write_rec(
        path, counter, sys_clock_ns=sys_clock_ns, bad_sync_packets=corrupt
    )


def test_corrupt_blocks_near_end_of_file_are_not_called_a_garbage_tail(tmp_path):
    # the SC157 shape (issue #272): blocks overwritten in place late in the
    # file, the last in its last 1% of packets, with valid packets after it
    path = _write_rec_with_corrupt_blocks(
        tmp_path / "20230622_sample_01_a1.rec", [(220, 225), (295, 298)]
    )

    with pytest.raises(ValueError) as error:
        _iterator([path])

    message = str(error.value)
    print(message)
    assert f"first inside {path}" in message
    assert f"{path} is corrupted inside, not only at its end" in message
    assert "8 packet(s) in 2 block(s)" in message
    assert "packet(s) 220-224, 295-297" in message
    assert "overwritten in place" in message
    assert "#272" in message
    assert "#235" not in message
    assert "probably ends in garbage" not in message
    assert "#169" not in message
    # the step at sample 0 is an artifact of the distorted fit
    assert "sample 0" not in message


def test_corrupt_block_early_in_file_is_not_called_a_wrap(tmp_path):
    path = _write_rec_with_corrupt_blocks(
        tmp_path / "20230622_sample_01_a1.rec", [(20, 25)]
    )

    with pytest.raises(ValueError) as error:
        _iterator([path])

    message = str(error.value)
    print(message)
    assert f"{path} is corrupted inside, not only at its end" in message
    assert "5 packet(s) in 1 block(s)" in message
    assert "packet(s) 20-24" in message
    assert "#272" in message
    assert "wrap" not in message
    assert "negative slope" not in message
    assert "#169" not in message


@pytest.mark.parametrize(
    "counter_after, how",
    [
        # the packet was overwritten: the counter after it is 2 past the one
        # before it
        pytest.param(1226, "overwritten in place", id="in_place"),
        # the packet was inserted: the counter continues from the one before
        pytest.param(1225, "inserted", id="inserted"),
    ],
)
def test_single_out_of_sequence_packet_is_named(tmp_path, counter_after, how):
    # the SC57 shape (issue #272): one packet with a valid sync byte whose
    # counter is 80,001 ticks ahead, then the counter goes on from before it
    counter = np.concatenate(
        [
            1000 + np.arange(225),
            [1224 + 80_001],
            counter_after + np.arange(N_PACKETS - 226),
        ]
    )
    path = _write_rec(
        tmp_path / "20230622_sample_01_a1.rec",
        counter,
        sys_clock_true_counter=1000 + np.arange(N_PACKETS),
    )

    with pytest.raises(ValueError) as error:
        _iterator([path])

    message = str(error.value)
    print(message)
    assert f"{path} is corrupted inside, not only at its end" in message
    assert "1 packet(s) in 1 block(s)" in message
    assert "packet(s) 225 " in message
    assert how in message
    assert "#272" in message
    assert "#235" not in message
    assert "#169" not in message


def test_sub_microsecond_step_is_printed_in_ns(tmp_path):
    path = _write_rec(
        tmp_path / "20230622_sample_01_a1.rec", 1000 + np.arange(N_PACKETS)
    )
    timestamps = _iterator([path]).timestamps.copy()
    # sample 200 is 0.3 us before sample 199
    timestamps[200:] -= timestamps[200] - timestamps[199] + 3e-7

    with pytest.raises(ValueError) as error:
        _iterator([path], timestamps=timestamps)

    message = str(error.value)
    print(message)
    step_ns = (timestamps[199] - timestamps[200]) * 1e9
    assert f"{step_ns:.3g} ns earlier" in message


def test_partial_copy_joined_into_session_raises(tmp_path):
    # 15_h1 is a partial copy of 16_h1 saved under the wrong epoch, so it is
    # joined before 15_s8, which was recorded earlier
    later = 5000 + np.arange(N_PACKETS)
    copy = _write_rec(tmp_path / "20230622_sample_15_h1.rec", later[:200])
    earlier = _write_rec(
        tmp_path / "20230622_sample_15_s8.rec", 1000 + np.arange(N_PACKETS)
    )
    original = _write_rec(tmp_path / "20230622_sample_16_h1.rec", later)

    with pytest.raises(ValueError) as error:
        _iterator([copy, earlier, original])

    message = str(error.value)
    print(message)
    assert f"at the seam between {copy} and {earlier}" in message
    assert "step backward 1 time(s)" in message
    assert f"{copy} and {original} start at the same Trodes timestamp" in message
    assert "duplicates or partial copies" in message
    assert "different sessions" not in message


@pytest.mark.parametrize(
    "second_counter_start, second_offset_s",
    [
        # separate epochs: Trodes restarts its counter, the second file is later
        pytest.param(500, 60.0, id="separate_epochs"),
        # one epoch split across two files: the counter continues after a gap
        pytest.param(1000 + N_PACKETS + 30, 0.0, id="split_epoch"),
    ],
)
def test_increasing_sessions_do_not_raise(
    tmp_path, second_counter_start, second_offset_s
):
    first = _write_rec(
        tmp_path / "20230622_sample_01_a1.rec", 1000 + np.arange(N_PACKETS)
    )
    second = _write_rec(
        tmp_path / "20230622_sample_01_a2.rec",
        second_counter_start + np.arange(N_PACKETS),
        sys_clock_offset_s=second_offset_s,
    )

    timestamps = _iterator([first, second]).timestamps

    assert timestamps.shape == (2 * N_PACKETS,)
    assert np.all(np.diff(timestamps) > 0)


def test_passed_timestamps_are_checked(tmp_path):
    path = _write_rec(
        tmp_path / "20230622_sample_01_a1.rec", 1000 + np.arange(N_PACKETS)
    )
    timestamps = _iterator([path]).timestamps.copy()
    timestamps[200:] -= 1.0

    with pytest.raises(ValueError, match=re.escape(f"inside {path}")):
        _iterator([path], timestamps=timestamps)


def test_repeated_timestamp_warns(tmp_path):
    counter = 1000 + np.arange(N_PACKETS)
    counter[150:] -= 1
    path = _write_rec(tmp_path / "20230622_sample_01_a1.rec", counter)

    with pytest.warns(UserWarning, match="1 samples have the same timestamp"):
        _iterator([path])


def test_split_file_without_sys_clock_names_chunk_bug(tmp_path, monkeypatch):
    # without SysClock each part of a split file restarts at the file's
    # creation time (issue #199)
    monkeypatch.setattr(convert_ephys, "MAXIMUM_ITERATOR_SIZE", 100)
    path = _write_rec(
        tmp_path / "20230622_sample_01_a1.rec",
        1000 + np.arange(N_PACKETS),
        has_sys_clock=False,
    )

    with pytest.raises(ValueError) as error:
        _iterator([path])

    message = str(error.value)
    print(message)
    assert f"inside {path}" in message
    assert "step backward 2 time(s)" in message
    assert "#199" in message
