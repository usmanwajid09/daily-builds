"""Demo: blocked Bloom filter sized from capacity, measured error rate."""

from blocked_bloom_filter.blocked_bloom_filter import BlockedBloomFilter


def main() -> None:
    filt = BlockedBloomFilter.from_capacity(5000, false_positive_rate=0.01)
    members = [f"url-{i}" for i in range(5000)]
    filt.insert_many(members)

    found = sum(1 for item in members if item in filt)
    non_members = [f"other-{i}" for i in range(20000)]
    false_positives = sum(1 for item in non_members if item in filt)

    print(f"Sized for 5000 items at 1% target: {filt.num_blocks} blocks x "
          f"{filt.bits_per_block} bits, {filt.num_hashes} hashes/item")
    print(f"Inserted {len(filt)} items; fill ratio {filt.fill_ratio():.3f} "
          f"({filt.bits_set()}/{filt.total_bits} bits set)")
    print(f"Members found: {found}/{len(members)} (false negatives must be 0)")
    print(f"False positives: {false_positives}/{len(non_members)} "
          f"= {false_positives / len(non_members):.4%} "
          f"(estimate {filt.false_positive_estimate():.4%})")


if __name__ == "__main__":
    main()
