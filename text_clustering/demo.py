"""Demo: TF-IDF + k-means document clustering.

Nine short documents from three clear topics (cats, space, cooking)
are clustered into k=3. The demo prints the assignment, the top
keywords per cluster, per-cluster cohesion and the mean silhouette
score — the clusters should line up with the three topics.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from text_clustering import TextClusterer

DOCS = [
    # Cats (share: cat, kitten)
    "The kitten purred softly while the cat slept on the warm sofa.",
    "Cats groom their fur and chase toys, and the kitten plays with the cat all day.",
    "My cat loves tuna and naps in sunny windows, a sleepy kitten in the house.",
    # Space (share: space, planet, stars)
    "The rocket launched into space carrying astronauts to the space station to study the planet and stars.",
    "Astronomers observed a distant planet and bright stars through the telescope.",
    "Mars rovers explore the red planet searching for ancient water among the stars.",
    # Cooking (share: cook, recipe, food)
    "Chop the onions and garlic then fry them gently in olive oil to cook the food.",
    "Bake the bread in a hot oven until the crust turns golden, a simple recipe to cook.",
    "Season the soup with salt and fresh herbs before serving the food, a tasty recipe.",
]
TOPICS = ["cats", "cats", "cats", "space", "space", "space", "cooking", "cooking", "cooking"]


def main():
    clusterer = TextClusterer(random_state=42).fit(DOCS, k=3)
    print("Documents: %d, vocabulary: %d terms, k=3" % (len(DOCS), len(clusterer.vocabulary_)))
    print()
    print("Assignments (doc -> cluster):")
    for i, (doc, label) in enumerate(zip(DOCS, clusterer.labels_)):
        print("  doc %d [%-7s] -> cluster %d: %s" % (i, TOPICS[i], label, doc[:52] + "..."))
    print()
    print("Cluster summary:")
    for info in clusterer.summary():
        print("  cluster %(cluster)d: size=%(size)d cohesion=%(cohesion).3f keywords=%(keywords)s" % info)
    print()
    print("Mean silhouette score: %.3f" % clusterer.silhouette_score())
    # Purity check: how many docs share a cluster with their true topic.
    pure = 0
    for c in range(3):
        topics = [TOPICS[i] for i, lbl in enumerate(clusterer.labels_) if lbl == c]
        pure += max(topics.count(t) for t in set(topics)) if topics else 0
    print("Cluster purity vs true topics: %d/%d docs in majority-topic clusters" % (pure, len(DOCS)))


if __name__ == "__main__":
    main()
