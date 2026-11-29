# text_clustering

Document clustering: TF-IDF vectors + k-means (k-means++ init),
cluster keywords from centroid weights, and silhouette-style
cohesion reporting. numpy only.

## What it does

- **TF-IDF** — sublinear term frequencies, smoothed IDF, L2
  normalized rows, small built-in stopword list.
- **k-means** — k-means++ seeding, cosine distance (vectors are
  unit length), deterministic with `random_state`.
- `cluster_keywords(cluster, top_n=5)` — most characteristic terms
  per cluster, ranked by centroid weight.
- `cohesion(cluster)` — mean cosine similarity of a cluster's
  documents to its centroid (1.0 = perfectly tight).
- `silhouette_score()` — mean silhouette over all documents using
  cosine distance, in [-1, 1]; higher is better separated.
- `summary()` — per-cluster size, keywords and cohesion.
- `cluster_documents(documents, k)` — one-call helper returning a
  fitted `TextClusterer`.

Bad input raises clear errors: `ValueError` for empty document
lists, empty documents, `k < 2`, `k` larger than the document
count, documents with no indexable terms, or calling methods before
`fit`; `TypeError` for non-string documents.

## How to run

```bash
python text_clustering/demo.py
python -m pytest tests/test_text_clustering.py -q
```

## Example output

Nine short documents from three topics (cats, space, cooking)
clustered into k=3 — the clusters line up exactly with the topics:

```
Documents: 9, vocabulary: 71 terms, k=3

Assignments (doc -> cluster):
  doc 0 [cats   ] -> cluster 0: The kitten purred softly while the cat slept on the ...
  doc 1 [cats   ] -> cluster 0: Cats groom their fur and chase toys, and the kitten ...
  doc 2 [cats   ] -> cluster 0: My cat loves tuna and naps in sunny windows, a sleep...
  doc 3 [space  ] -> cluster 1: The rocket launched into space carrying astronauts t...
  doc 4 [space  ] -> cluster 1: Astronomers observed a distant planet and bright sta...
  doc 5 [space  ] -> cluster 1: Mars rovers explore the red planet searching for anc...
  doc 6 [cooking] -> cluster 2: Chop the onions and garlic then fry them gently in o...
  doc 7 [cooking] -> cluster 2: Bake the bread in a hot oven until the crust turns g...
  doc 8 [cooking] -> cluster 2: Season the soup with salt and fresh herbs before ser...

Cluster summary:
  cluster 0: size=3 cohesion=0.657 keywords=['cat', 'kitten', 'softly', 'purred', 'slept']
  cluster 1: size=3 cohesion=0.646 keywords=['stars', 'planet', 'space', 'astronomers', 'observed']
  cluster 2: size=3 cohesion=0.620 keywords=['food', 'recipe', 'cook', 'fresh', 'serving']

Mean silhouette score: 0.116
Cluster purity vs true topics: 9/9 docs in majority-topic clusters
```
