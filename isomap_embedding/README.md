# Isomap Embedding

Isomap manifold learning from scratch: symmetric kNN graph → Dijkstra
geodesic distances → classical MDS embedding. Unrolls curved manifolds
(e.g. a Swiss roll) that PCA would squash.

- API: `fit`, `fit_transform`, approximate out-of-sample `transform`.
- Attributes: `embedding_`, `geodesic_distances_`, `stress_` (Kruskal).
- Raises a clear error if the kNN graph is disconnected.
- Run: `python isomap_embedding/demo.py` · Tests: `pytest tests/test_isomap_embedding.py`
