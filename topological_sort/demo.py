"""Demo: order a build pipeline, show parallel levels and a cycle."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from topological_sort.topological_sort import (
    CycleError,
    build_graph,
    dependency_levels,
    is_valid_order,
    topological_sort_dfs,
    topological_sort_kahn,
)


def main():
    # {task: [prerequisites]}
    pipeline = {
        "package": ["test", "docs"],
        "test": ["compile"],
        "compile": ["fetch", "codegen"],
        "docs": ["codegen"],
        "codegen": ["fetch"],
        "fetch": [],
        "lint": ["fetch"],
    }
    kahn = topological_sort_kahn(pipeline)
    dfs = topological_sort_dfs(pipeline)
    print("Kahn order:", " -> ".join(kahn))
    print("DFS  order:", " -> ".join(dfs))
    print("both valid:", is_valid_order(pipeline, kahn),
          is_valid_order(pipeline, dfs))
    print("parallel levels:")
    for i, level in enumerate(dependency_levels(pipeline)):
        print(f"  level {i}: {', '.join(level)}")

    from_edges = build_graph([("a", "b"), ("b", "c"), ("a", "c")])
    print("from edges a->b, b->c, a->c:", topological_sort_kahn(from_edges))

    cyclic = {"a": ["c"], "b": ["a"], "c": ["b"]}
    try:
        topological_sort_dfs(cyclic)
    except CycleError as exc:
        print("cycle rejected:", exc)


if __name__ == "__main__":
    main()
