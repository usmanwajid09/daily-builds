"""Demo: vacuum filter insert / lookup / delete and false-positive rate."""

from vacuum_filter.vacuum_filter import VacuumFilter


def main() -> None:
    filt = VacuumFilter(
        num_buckets=1024, bucket_size=4, fingerprint_bits=12, alt_range=256
    )
    members = [f"session-{i}" for i in range(3000)]
    filt.insert_many(members)

    found = sum(1 for item in members if item in filt)
    non_members = [f"expired-{i}" for i in range(20000)]
    false_positives = sum(1 for item in non_members if item in filt)

    print(f"Inserted {len(filt)} items into capacity {filt.capacity} "
          f"(load factor {filt.load_factor():.3f}, alt_range {filt.alt_range}, "
          f"stash {filt.stash_size})")
    print(f"Members found: {found}/{len(members)} (false negatives must be 0)")
    print(f"False positives: {false_positives}/{len(non_members)} "
          f"= {false_positives / len(non_members):.4%} "
          f"(estimate {filt.false_positive_estimate():.4%})")

    deleted = sum(1 for item in members[:500] if filt.delete(item))
    still_found = sum(1 for item in members[500:] if item in filt)
    print(f"Deleted {deleted} items; remaining members found: "
          f"{still_found}/{len(members) - 500}, len now {len(filt)}")


if __name__ == "__main__":
    main()
