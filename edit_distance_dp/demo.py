try:
    from .edit_distance_dp import edit_distance, edit_operations, similarity_ratio
except ImportError:
    from edit_distance_dp import edit_distance, edit_operations, similarity_ratio

if __name__ == "__main__":
    a, b = "kitten", "sitting"
    print(f"edit_distance({a!r}, {b!r}) = {edit_distance(a, b)}")
    print("operations:", edit_operations(a, b))
    print(f"similarity_ratio = {similarity_ratio(a, b):.3f}")
    print(f"weighted (substitute=2): {edit_distance(a, b, substitute_cost=2)}")
