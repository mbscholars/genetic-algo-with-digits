import json

from ga_digits.pause import PAUSE_JSON, play, run_state, situation

ALWAYS_EVEN = "0" * 520


def test_run_state_and_situation_cover_520_genes():
    assert [run_state(r) for r in (0, 1, 6, 9, -1, -6, -9)] == [0, 1, 6, 6, 7, 12, 12]
    assert situation(0, 0, 0, 0) == 0 and situation(9, 1, 1, -9) == 519


def test_seven_in_a_row_is_counted_once_per_run():
    digits = [1, 1, 1] + [2] * 9          # 9 even digits after the start: one run of 9 right
    r = play(ALWAYS_EVEN, [digits])
    assert r["predictions"] == 9 and r["right"] == 9 and r["runs7"] == 1 and r["longest"] == 9


def test_a_pause_does_not_break_a_run():
    genes = ["0"] * 520
    for k in range(52):                   # pause whenever the last digit is 4
        genes[4 * 52 + k] = "2"
    digits = [1, 1, 1, 2, 2, 2, 4, 3, 2, 2, 2, 2]  # the odd 3 after the 4 is skipped, not a wrong call
    r = play("".join(genes), [digits])
    assert r["predictions"] == 8 and r["runs7"] == 1 and r["longest"] == 8


def test_runs_restart_in_each_stretch():
    r = play(ALWAYS_EVEN, [[1, 1, 1] + [2] * 4, [1, 1, 1] + [2] * 4])
    assert r["runs7"] == 0 and r["longest"] == 4


def test_frozen_genomes_are_well_formed():
    doc = json.loads(PAUSE_JSON.read_text(encoding="utf-8"))
    assert len(doc["genomes"]) == 10 and doc["trained_up_to_epoch"] > 0
    assert all(len(g["genes"]) == 520 and set(g["genes"]) <= set("012") for g in doc["genomes"])
