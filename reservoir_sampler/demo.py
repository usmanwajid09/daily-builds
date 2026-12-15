import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reservoir_sampler.reservoir_sampler import ReservoirSampler


def main():
    # Uniform sample of 10 from a 100k stream, never storing the stream.
    sampler = ReservoirSampler(k=10, seed=42)
    sampler.add_many(range(100_000))
    sample = sampler.sample()
    print(f"seen {sampler.seen} items, kept {len(sampler)}")
    print(f"uniform sample (sorted): {sorted(sample)}")
    print(f"sample mean {sum(sample) / len(sample):.0f} (stream mean 49999.5)")
    print(f"inclusion probability per item: {sampler.inclusion_probability:.5f}")

    # Weighted A-Res: a heavy item should almost always survive.
    wins = 0
    trials = 200
    for trial in range(trials):
        weighted = ReservoirSampler(k=1, seed=trial, weighted=True)
        weighted.add("heavy", weight=100.0)
        for i in range(99):
            weighted.add(f"light-{i}", weight=1.0)
        if weighted.sample() == ["heavy"]:
            wins += 1
    print(f"weighted: 'heavy' (weight 100 vs 99x weight 1) won {wins}/{trials} trials"
          f" (expected ~50%)")


if __name__ == "__main__":
    main()
