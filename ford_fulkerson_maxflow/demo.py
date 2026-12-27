try:
    from .ford_fulkerson_maxflow import FordFulkerson
except ImportError:
    from ford_fulkerson_maxflow import FordFulkerson

if __name__ == "__main__":
    # Classic CLRS-style network; max flow 0 -> 5 is 23.
    net = FordFulkerson(6)
    for u, v, c in [(0,1,16),(0,2,13),(1,2,10),(2,1,4),(1,3,12),
                    (2,4,14),(3,2,9),(4,3,7),(3,5,20),(4,5,4)]:
        net.add_edge(u, v, c)
    value, reachable, cut = net.min_cut(0, 5)
    print(f"max flow 0 -> 5: {value}")
    print(f"min-cut source side: {sorted(reachable)}")
    print(f"cut edges (u, v, capacity): {cut}  total={sum(c for _,_,c in cut)}")
