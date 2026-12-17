"""Demo: build an XOR filter over a static set and measure its error rate."""

from xor_filter.xor_filter import XorFilter


def main() -> None:
    members = [f"key-{i}" for i in range(5000)]
    filt = XorFilter(members, fingerprint_bits=8)

    found = sum(1 for item in members if item in filt)
    non_members = [f"absent-{i}" for i in range(20000)]
    false_positives = sum(1 for item in non_members if item in filt)

    print(f"Built XOR filter over {len(filt)} keys: {filt.size} slots, "
          f"seed {filt.seed_used} after {filt.attempts} attempt(s)")
    print(f"Memory: {filt.bits_per_item():.2f} bits/item")
    print(f"Members found: {found}/{len(members)} (false negatives must be 0)")
    print(f"False positives: {false_positives}/{len(non_members)} "
          f"= {false_positives / len(non_members):.4%} "
          f"(estimate {filt.false_positive_estimate():.4%})")


if __name__ == "__main__":
    main()
