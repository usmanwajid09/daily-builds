import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from reservoir_sampler.reservoir_sampler import ReservoirSampler


def test_invalid_k_raises():
    with pytest.raises(ValueError, match="positive"):
        ReservoirSampler(k=0)
    with pytest.raises(ValueError, match="positive"):
        ReservoirSampler(k=-3)
    with pytest.raises(ValueError, match="integer"):
        ReservoirSampler(k=2.5)


def test_invalid_weight_raises():
    sampler = ReservoirSampler(k=3, weighted=True)
    with pytest.raises(ValueError, match="weight"):
        sampler.add("x", weight=0)
    with pytest.raises(ValueError, match="weight"):
        sampler.add("x", weight=-1)
    with pytest.raises(ValueError, match="weight"):
        sampler.add("x", weight=float("nan"))


def test_keeps_everything_until_full():
    sampler = ReservoirSampler(k=5, seed=0)
    sampler.add_many(["a", "b", "c"])
    assert sampler.sample() == ["a", "b", "c"]
    assert sampler.seen == 3
    assert len(sampler) == 3
    assert not sampler.is_full


def test_sample_size_capped_at_k():
    sampler = ReservoirSampler(k=10, seed=0)
    sampler.add_many(range(10000))
    assert len(sampler) == 10
    assert len(sampler.sample()) == 10
    assert sampler.seen == 10000
    assert sampler.is_full


def test_sample_items_come_from_stream_and_are_unique():
    sampler = ReservoirSampler(k=50, seed=3)
    sampler.add_many(range(5000))
    sample = sampler.sample()
    assert len(set(sample)) == 50
    assert all(0 <= item < 5000 for item in sample)


def test_seeded_reproducibility():
    first = ReservoirSampler(k=10, seed=42).add_many(range(1000)).sample()
    second = ReservoirSampler(k=10, seed=42).add_many(range(1000)).sample()
    assert first == second


def test_sample_is_a_copy():
    sampler = ReservoirSampler(k=3, seed=0)
    sampler.add_many([1, 2, 3])
    sampler.sample().append(99)
    assert len(sampler.sample()) == 3


def test_inclusion_probability():
    sampler = ReservoirSampler(k=10, seed=0)
    assert sampler.inclusion_probability == 0.0
    sampler.add_many(range(10))
    assert sampler.inclusion_probability == 1.0
    sampler.add_many(range(90))
    assert sampler.inclusion_probability == pytest.approx(0.1)


def test_uniformity_roughly_even_buckets():
    # Sample mean over many trials should sit near the stream mean.
    means = []
    for trial in range(60):
        sampler = ReservoirSampler(k=20, seed=trial)
        sampler.add_many(range(1000))
        sample = sampler.sample()
        means.append(sum(sample) / len(sample))
    overall = sum(means) / len(means)
    assert overall == pytest.approx(499.5, abs=40)


def test_k_equals_one_picks_one_item():
    sampler = ReservoirSampler(k=1, seed=5)
    sampler.add_many(range(100))
    sample = sampler.sample()
    assert len(sample) == 1
    assert 0 <= sample[0] < 100


def test_reset_clears_state():
    sampler = ReservoirSampler(k=5, seed=0)
    sampler.add_many(range(100))
    sampler.reset()
    assert sampler.seen == 0
    assert sampler.sample() == []
    sampler.add("fresh")
    assert sampler.sample() == ["fresh"]


def test_weighted_keeps_top_k_and_seen_count():
    sampler = ReservoirSampler(k=3, seed=0, weighted=True)
    for i in range(100):
        sampler.add(i, weight=1.0)
    assert len(sampler) == 3
    assert sampler.seen == 100
    assert len(set(sampler.sample())) == 3


def test_weighted_heavy_item_usually_wins():
    wins = 0
    trials = 200
    for trial in range(trials):
        sampler = ReservoirSampler(k=1, seed=trial, weighted=True)
        sampler.add("heavy", weight=100.0)
        for i in range(99):
            sampler.add(i, weight=1.0)
        if sampler.sample() == ["heavy"]:
            wins += 1
    # P(heavy) = 100 / (100 + 99) ~= 0.503; allow generous slack.
    assert 0.35 * trials < wins < 0.65 * trials


def test_weighted_equal_weights_behave_uniformly():
    counts = {0: 0, 1: 0}
    for trial in range(400):
        sampler = ReservoirSampler(k=1, seed=trial, weighted=True)
        sampler.add(0, weight=1.0)
        sampler.add(1, weight=1.0)
        counts[sampler.sample()[0]] += 1
    assert 140 < counts[0] < 260
    assert 140 < counts[1] < 260


def test_add_many_rejects_non_iterable():
    sampler = ReservoirSampler(k=3)
    with pytest.raises(ValueError, match="iterable"):
        sampler.add_many(42)
