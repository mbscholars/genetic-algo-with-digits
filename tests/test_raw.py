import pytest

from ga_digits.raw import (load_ticks, merge_snapshots, read_snapshot, snapshot_name,
                           split_stretches, write_snapshot)


def test_snapshot_name_uses_utc_time_of_newest_tick():
    assert snapshot_name(0) == "r100_ticks_19700101T000000Z.csv"


def test_write_snapshot_restores_trailing_zeros_and_reads_back(tmp_path):
    path = write_snapshot([(10, 1234.5, 2), (12, 1234.56, 2)], tmp_path)
    assert path.name == snapshot_name(12)
    assert read_snapshot(path) == [(10, "1234.50", 0, 2), (12, "1234.56", 6, 2)]


def test_write_snapshot_never_overwrites(tmp_path):
    write_snapshot([(10, 1234.5, 2)], tmp_path)
    with pytest.raises(FileExistsError):
        write_snapshot([(10, 9999.0, 2)], tmp_path)
    assert read_snapshot(tmp_path / snapshot_name(10)) == [(10, "1234.50", 0, 2)]


def tick(epoch, quote):
    return (epoch, quote, int(quote[-1]), 2)


def test_merge_joins_overlapping_snapshots_by_epoch():
    day1 = [tick(10, "1.10"), tick(12, "1.12")]
    day2 = [tick(12, "1.12"), tick(14, "1.14")]
    rows, used = merge_snapshots([("day2", day2), ("day1", day1)])
    assert [r[0] for r in rows] == [10, 12, 14]
    assert used == ["day1", "day2"]


def test_stream_is_cut_at_a_hole_even_inside_one_snapshot():
    with_hole = [tick(10, "1.10"), tick(12, "1.12"), tick(7200, "2.00"), tick(7202, "2.02")]
    rows, _ = merge_snapshots([("a", with_hole)])
    assert [[r[0] for r in s] for s in split_stretches(rows)] == [[10, 12], [7200, 7202]]


def test_a_later_snapshot_fills_a_hole():
    with_hole = [tick(10, "1.10"), tick(16, "1.16")]
    filler = [tick(12, "1.12"), tick(14, "1.14")]
    rows, _ = merge_snapshots([("a", with_hole), ("b", filler)])
    assert len(split_stretches(rows)) == 1


def test_merge_stops_when_snapshots_disagree():
    with pytest.raises(ValueError, match="disagree at epoch 12"):
        merge_snapshots([("a", [tick(10, "1.10"), tick(12, "1.12")]), ("b", [tick(12, "1.19")])])


def test_load_ticks_reads_every_snapshot(tmp_path):
    write_snapshot([(10, 1.1, 2), (12, 1.12, 2)], tmp_path)
    write_snapshot([(12, 1.12, 2), (14, 1.14, 2)], tmp_path)
    rows, used = load_ticks(tmp_path)
    assert [r[0] for r in rows] == [10, 12, 14] and len(used) == 2


def test_load_ticks_needs_at_least_one_snapshot(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_ticks(tmp_path)
