import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from counting_bloom_filter.counting_bloom_filter import CountingBloomFilter


def main():
    bloom = CountingBloomFilter(capacity=10_000, error_rate=0.01)
    print(f"counters: {bloom.size}, hash functions: {bloom.num_hashes}")

    for i in range(10_000):
        bloom.add(f"user-{i}")
    bloom.add("user-7", count=4)  # now stored 5 times

    present = sum(1 for i in range(10_000) if f"user-{i}" in bloom)
    false_positives = sum(1 for i in range(10_000, 20_000) if f"user-{i}" in bloom)
    print(f"stored items found: {present}/10000 (must be all)")
    print(f"false positives on 10000 absent items: {false_positives} "
          f"({false_positives / 100:.2f}%, target ~1%)")
    print(f"estimated false-positive rate: {bloom.false_positive_rate():.4f}")
    print(f"count estimate for user-7: {bloom.count_estimate('user-7')} (actual 5)")

    # Deletion: remove user-7 entirely, others must be unaffected.
    bloom.remove("user-7", count=5)
    print(f"after removing user-7 x5: present={'user-7' in bloom}, "
          f"user-8 still present={'user-8' in bloom}, total stored={len(bloom)}")


if __name__ == "__main__":
    main()
