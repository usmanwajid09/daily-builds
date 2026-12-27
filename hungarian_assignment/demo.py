try:
    from .hungarian_assignment import hungarian_assignment
except ImportError:
    from hungarian_assignment import hungarian_assignment

if __name__ == "__main__":
    cost = [[9, 2, 7, 8], [6, 4, 3, 7], [5, 8, 1, 8], [7, 6, 9, 4]]
    assignments, total = hungarian_assignment(cost)
    print(f"cost matrix: {cost}")
    print(f"optimal assignments (worker, task): {assignments}")
    print(f"total cost: {total}")
