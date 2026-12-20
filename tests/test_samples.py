import random

from ga_digits.filter import barrier_filter
from ga_digits.samples import build_samples, feature_names


def make_stream(n=60000, seed=0):
    rng = random.Random(seed)
    raw = [rng.randrange(10) for _ in range(n)]
    ticks = barrier_filter(raw)
    return raw, ticks, [raw[i] for i in ticks]


def test_samples_have_all_features_and_splits():
    samples = build_samples(*make_stream())
    assert len(feature_names(samples)) == 17
    splits = [r["split"] for r in samples]
    assert splits == sorted(splits, key=["train", "validation", "test"].index)  # time order kept


def test_features_never_see_the_target_batch():
    raw, ticks, stored = make_stream()
    before = build_samples(raw, ticks, stored)
    # Change every digit from the last sample's target batch onwards; its features must not move
    t = before[-1]["batch_id"]
    first = t * 15
    changed_raw = raw[:ticks[first]] + [0] * (len(raw) - ticks[first])
    changed_stored = stored[:first] + [0] * (len(stored) - first)
    after = build_samples(changed_raw, ticks, changed_stored)
    for name in feature_names(before):
        assert before[-1][name] == after[-1][name], name


def test_warm_up_skips_early_batches():
    samples = build_samples(*make_stream())
    assert samples[0]["batch_id"] >= 4
