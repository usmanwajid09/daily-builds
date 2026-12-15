import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hyperloglog_counter.hyperloglog_counter import HyperLogLog


def main():
    # Count distinct visitors in a stream with repeats, in 4 KB.
    hll = HyperLogLog(p=12)
    print(f"registers: {hll.m} bytes, standard error ~{hll.standard_error:.2%}")
    for true_count in (10, 100, 1_000, 10_000, 100_000):
        counter = HyperLogLog(p=12)
        for i in range(true_count):
            counter.add(f"visitor-{i}")
            counter.add(f"visitor-{i}")  # duplicate visit: no effect
        estimate = counter.estimate()
        error = (estimate - true_count) / true_count * 100
        print(f"true {true_count:>7,} distinct -> estimate {estimate:>10,.0f} "
              f"({error:+.2f}%)")

    # Merge two shard counters.
    left, right = HyperLogLog(p=12), HyperLogLog(p=12)
    left.add_many(f"user-{i}" for i in range(5000))
    right.add_many(f"user-{i}" for i in range(2500, 7500))
    left.merge(right)
    print(f"merged shards: estimate {left.count():,} distinct (true 7,500)")


if __name__ == "__main__":
    main()
