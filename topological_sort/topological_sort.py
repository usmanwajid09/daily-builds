"""Topological sort: order tasks so every dependency comes first.

The graph is a dependency mapping ``{node: [prerequisites]}`` — e.g.
``{"compile": ["fetch", "codegen"], "fetch": [], "codegen": []}`` means
``fetch`` and ``codegen`` must run before ``compile``.  Nodes mentioned
only as prerequisites are included automatically with no prerequisites
of their own.  Ordering is deterministic: ties break by the order
nodes first appear in the mapping, so repeated runs agree.

Two algorithms are provided: Kahn's (repeatedly emit a node whose
prerequisites are all emitted) and iterative DFS post-order.  Both
raise :class:`CycleError` (a ``ValueError``) naming the cycle when the
graph cannot be ordered.  ``dependency_levels`` groups nodes into
layers that could run in parallel.
"""

from collections import deque


class CycleError(ValueError):
    """Raised when a dependency graph contains a cycle."""

    def __init__(self, cycle):
        self.cycle = list(cycle)
        path = " -> ".join(str(n) for n in self.cycle)
        super().__init__(f"dependency cycle detected: {path}")


def _normalise(graph):
    """Validate ``graph``; return (ordered nodes, {node: [prereqs]}).

    Duplicate prerequisites are de-duplicated (order kept); nodes seen
    only as prerequisites are appended in first-seen order.
    """
    if not isinstance(graph, dict):
        raise ValueError(f"graph must be a dict of node -> prerequisites, "
                         f"got {type(graph).__name__}")
    deps = {}
    order = []

    def ensure(node):
        try:
            hash(node)
        except TypeError as exc:
            raise ValueError(f"nodes must be hashable, got {node!r}") from exc
        if node not in deps:
            deps[node] = []
            order.append(node)

    for node, prereqs in graph.items():
        ensure(node)
        if isinstance(prereqs, (str, bytes)) or prereqs is None:
            raise ValueError(f"prerequisites of {node!r} must be an "
                             f"iterable of nodes, got {prereqs!r}")
        try:
            prereq_list = list(prereqs)
        except TypeError as exc:
            raise ValueError(f"prerequisites of {node!r} must be an "
                             f"iterable of nodes, got {prereqs!r}") from exc
        seen = set()
        for prereq in prereq_list:
            ensure(prereq)
            if prereq not in seen:
                seen.add(prereq)
                deps[node].append(prereq)
    return order, deps


def build_graph(edges):
    """Build a dependency graph from ``(before, after)`` edge pairs.

    ``build_graph([("fetch", "compile")])`` gives
    ``{"fetch": [], "compile": ["fetch"]}``.
    """
    if isinstance(edges, (str, bytes)) or edges is None:
        raise ValueError("edges must be an iterable of (before, after) pairs")
    try:
        edge_list = list(edges)
    except TypeError as exc:
        raise ValueError("edges must be an iterable of "
                         "(before, after) pairs") from exc
    graph = {}
    for edge in edge_list:
        if isinstance(edge, (str, bytes)):
            raise ValueError(f"each edge must be a (before, after) pair, "
                             f"got {edge!r}")
        try:
            before, after = edge
        except (TypeError, ValueError) as exc:
            raise ValueError(f"each edge must be a (before, after) pair, "
                             f"got {edge!r}") from exc
        for node in (before, after):
            try:
                hash(node)
            except TypeError as exc:
                raise ValueError(f"nodes must be hashable, got {node!r}") \
                    from exc
            graph.setdefault(node, [])
        if before not in graph[after]:
            graph[after].append(before)
    return graph


def topological_sort_kahn(graph):
    """Order nodes with Kahn's algorithm; CycleError if impossible."""
    order, deps = _normalise(graph)
    # dependents[p] = nodes waiting on p; remaining[n] = unmet prereqs.
    dependents = {node: [] for node in order}
    remaining = {}
    for node in order:
        remaining[node] = len(deps[node])
        for prereq in deps[node]:
            dependents[prereq].append(node)
    ready = deque(node for node in order if remaining[node] == 0)
    result = []
    while ready:
        node = ready.popleft()
        result.append(node)
        for dependent in dependents[node]:
            remaining[dependent] -= 1
            if remaining[dependent] == 0:
                ready.append(dependent)
    if len(result) != len(order):
        stuck = [node for node in order if remaining[node] > 0]
        raise CycleError(_find_cycle(stuck, deps))
    return result


def topological_sort_dfs(graph):
    """Order nodes by iterative DFS post-order; CycleError if cyclic."""
    order, deps = _normalise(graph)
    WHITE, GREY, BLACK = 0, 1, 2
    colour = {node: WHITE for node in order}
    result = []
    for root in order:
        if colour[root] != WHITE:
            continue
        # Stack of (node, prereq-index); path mirrors the GREY chain so
        # a back edge can report the exact cycle.
        stack = [(root, 0)]
        path = [root]
        colour[root] = GREY
        while stack:
            node, idx = stack[-1]
            if idx < len(deps[node]):
                stack[-1] = (node, idx + 1)
                prereq = deps[node][idx]
                if colour[prereq] == GREY:
                    start = path.index(prereq)
                    raise CycleError(path[start:] + [prereq])
                if colour[prereq] == WHITE:
                    colour[prereq] = GREY
                    stack.append((prereq, 0))
                    path.append(prereq)
            else:
                stack.pop()
                path.pop()
                colour[node] = BLACK
                result.append(node)
    return result


def _find_cycle(stuck, deps):
    """Extract one concrete cycle from the nodes Kahn could not emit."""
    stuck_set = set(stuck)
    node = stuck[0]
    seen_at = {}
    path = []
    while node not in seen_at:
        seen_at[node] = len(path)
        path.append(node)
        # Every stuck node has a prerequisite that is also stuck.
        node = next(p for p in deps[node] if p in stuck_set)
    return path[seen_at[node]:] + [node]


def dependency_levels(graph):
    """Group nodes into parallel layers: level 0 has no prerequisites,
    level k depends only on levels < k (and on at least one in k-1)."""
    order, deps = _normalise(graph)
    level = {}
    # Process in topological order so prerequisites are levelled first.
    for node in topological_sort_kahn(graph):
        level[node] = 0 if not deps[node] \
            else 1 + max(level[p] for p in deps[node])
    if not level:
        return []
    levels = [[] for _ in range(max(level.values()) + 1)]
    for node in order:  # keep first-appearance order inside each level
        levels[level[node]].append(node)
    return levels


def is_valid_order(graph, order):
    """True iff ``order`` lists every node once, prerequisites first."""
    nodes, deps = _normalise(graph)
    if isinstance(order, (str, bytes)) or order is None:
        raise ValueError("order must be an iterable of nodes")
    try:
        order = list(order)
    except TypeError as exc:
        raise ValueError("order must be an iterable of nodes") from exc
    if len(order) != len(nodes):
        return False
    try:
        if set(order) != set(nodes):
            return False
    except TypeError:
        return False  # unhashable entries cannot be graph nodes
    position = {node: i for i, node in enumerate(order)}
    return all(position[p] < position[node]
               for node in nodes for p in deps[node])
