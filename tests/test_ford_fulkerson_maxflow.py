import pytest
from ford_fulkerson_maxflow.ford_fulkerson_maxflow import FordFulkerson, MaxFlow


def clrs_network():
    net = FordFulkerson(6)
    for u, v, c in [(0,1,16),(0,2,13),(1,2,10),(2,1,4),(1,3,12),
                    (2,4,14),(3,2,9),(4,3,7),(3,5,20),(4,5,4)]:
        net.add_edge(u, v, c)
    return net

def test_single_edge():
    net = FordFulkerson(2); net.add_edge(0, 1, 7)
    assert net.max_flow(0, 1) == 7

def test_no_path():
    net = FordFulkerson(3); net.add_edge(0, 1, 5)
    assert net.max_flow(0, 2) == 0

def test_parallel_paths():
    net = FordFulkerson(4)
    for u, v, c in [(0,1,3),(0,2,2),(1,3,3),(2,3,2)]:
        net.add_edge(u, v, c)
    assert net.max_flow(0, 3) == 5

def test_bottleneck():
    net = FordFulkerson(3)
    net.add_edge(0, 1, 10); net.add_edge(1, 2, 4)
    assert net.max_flow(0, 2) == 4

def test_clrs_max_flow_23():
    assert clrs_network().max_flow(0, 5) == 23

def test_min_cut_capacity_equals_flow():
    value, reachable, cut = clrs_network().min_cut(0, 5)
    assert value == 23
    assert sum(c for _, _, c in cut) == value
    assert 0 in reachable and 5 not in reachable
    assert all(u in reachable and v not in reachable for u, v, _ in cut)

def test_flow_on_edge_within_capacity():
    net = clrs_network(); net.max_flow(0, 5)
    assert 0 <= net.flow_on_edge(0, 1) <= 16
    assert net.flow_on_edge(5, 0) == 0

def test_recompute_is_idempotent():
    net = clrs_network()
    assert net.max_flow(0, 5) == net.max_flow(0, 5) == 23

def test_float_capacities():
    net = FordFulkerson(2); net.add_edge(0, 1, 2.5)
    assert net.max_flow(0, 1) == 2.5

def test_alias():
    assert MaxFlow is FordFulkerson

def test_invalid_construction_and_edges():
    with pytest.raises(ValueError):
        FordFulkerson(1)
    net = FordFulkerson(3)
    with pytest.raises(ValueError):
        net.add_edge(0, 0, 1)
    with pytest.raises(ValueError):
        net.add_edge(0, 3, 1)
    with pytest.raises(ValueError):
        net.add_edge(0, 1, -1)
    with pytest.raises(ValueError):
        net.add_edge(0, 1, float("inf"))

def test_invalid_source_sink():
    net = FordFulkerson(2); net.add_edge(0, 1, 1)
    with pytest.raises(ValueError):
        net.max_flow(0, 0)
    with pytest.raises(ValueError):
        net.max_flow(0, 5)
