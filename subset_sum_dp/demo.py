"""Demo: subset sum and equal partition."""
from subset_sum_dp import subset_sum, count_subsets, reachable_sums, can_partition, partition

def main():
    numbers = [3, 34, 4, 12, 5, 2]
    print("numbers:", numbers, "total:", sum(numbers))
    print("reachable sums:", reachable_sums(numbers))
    for target in (9, 30, 60):
        print(f"target {target}: subset={subset_sum(numbers, target)} "
              f"count={count_subsets(numbers, target)}")
    nums2 = [1, 5, 11, 5]
    print(f"{nums2}: can_partition={can_partition(nums2)} partition={partition(nums2)}")
    print(f"Headline: subset of {numbers} summing to 9 is {subset_sum(numbers, 9)}; "
          f"{nums2} partitions as {partition(nums2)}")

if __name__ == "__main__":
    main()
