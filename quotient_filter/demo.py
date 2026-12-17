"""Demo: quotient filter insert / lookup / delete and false-positive rate."""

from quotient_filter.quotient_filter import QuotientFilter


def main() -> None:
    filt = QuotientFilter(quotient_bits=12, remainder_bits=8)
    members = [f"record-{i}" for i in range(3000)]
    filt.insert_many(members)

    found = sum(1 for item in members if item in filt)
    non_members = [f"missing-{i}" for i in range(20000)]
    false_positives = sum(1 for item in non_members if item in filt)

    print(f"Inserted {len(filt)} items into {filt.capacity} slots "
          f"(load factor {filt.load_factor():.3f})")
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
