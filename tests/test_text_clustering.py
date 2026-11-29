"""Tests for text_clustering (TF-IDF + k-means)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from text_clustering import TextClusterer, cluster_documents

DOCS = [
    "The kitten purred softly while the cat slept on the warm sofa.",
    "Cats groom their fur and chase toys, and the kitten plays with the cat all day.",
    "My cat loves tuna and naps in sunny windows, a sleepy kitten in the house.",
    "The rocket launched into space carrying astronauts to the space station to study the planet and stars.",
    "Astronomers observed a distant planet and bright stars through the telescope.",
    "Mars rovers explore the red planet searching for ancient water among the stars.",
    "Chop the onions and garlic then fry them gently in olive oil to cook the food.",
    "Bake the bread in a hot oven until the crust turns golden, a simple recipe to cook.",
    "Season the soup with salt and fresh herbs before serving the food, a tasty recipe.",
]
TOPICS = ["cats"] * 3 + ["space"] * 3 + ["cooking"] * 3


@pytest.fixture(scope="module")
def fitted():
    return TextClusterer(random_state=42).fit(DOCS, k=3)


def test_labels_cover_all_documents(fitted):
    assert len(fitted.labels_) == len(DOCS)
    assert set(fitted.labels_.tolist()) == {0, 1, 2}


def test_clusters_recover_topics(fitted):
    # Every cluster's majority topic should hold all 3 of its docs.
    for cluster in range(3):
        topics = [TOPICS[i] for i, label in enumerate(fitted.labels_) if label == cluster]
        assert len(topics) == 3
        assert len(set(topics)) == 1


def test_cluster_keywords_are_topical(fitted):
    all_keywords = set()
    for cluster in range(3):
        keywords = [word for word, _ in fitted.cluster_keywords(cluster, top_n=5)]
        assert len(keywords) == 5
        all_keywords.update(keywords)
    assert {"cat", "kitten"} & all_keywords
    assert {"planet", "stars", "space"} & all_keywords
    assert {"food", "recipe", "cook"} & all_keywords


def test_keyword_weights_are_positive(fitted):
    for word, weight in fitted.cluster_keywords(0, top_n=3):
        assert weight > 0


def test_cohesion_in_unit_interval(fitted):
    for cluster in range(3):
        cohesion = fitted.cohesion(cluster)
        assert 0.0 <= cohesion <= 1.0
    assert fitted.cohesion(0) > 0.5  # tight topical clusters


def test_silhouette_in_range(fitted):
    score = fitted.silhouette_score()
    assert -1.0 <= score <= 1.0
    assert score > 0.0  # clusters better than random


def test_summary_sizes_add_up(fitted):
    summary = fitted.summary()
    assert len(summary) == 3
    assert sum(entry["size"] for entry in summary) == len(DOCS)
    assert all(entry["keywords"] for entry in summary)


def test_tfidf_shape_and_normalization(fitted):
    assert fitted.tfidf_.shape[0] == len(DOCS)
    assert fitted.tfidf_.shape[1] == len(fitted.vocabulary_)
    import numpy as np

    norms = np.linalg.norm(fitted.tfidf_, axis=1)
    assert all(abs(n - 1.0) < 1e-9 for n in norms)


def test_k_equals_two_works():
    clusterer = TextClusterer(random_state=1).fit(DOCS, k=2)
    assert len(set(clusterer.labels_.tolist())) == 2


def test_deterministic_with_same_seed():
    a = TextClusterer(random_state=7).fit(DOCS, k=3)
    b = TextClusterer(random_state=7).fit(DOCS, k=3)
    assert (a.labels_ == b.labels_).all()


def test_cluster_documents_helper():
    clusterer = cluster_documents(DOCS, k=3)
    assert len(clusterer.labels_) == len(DOCS)


def test_k_too_large_raises():
    with pytest.raises(ValueError):
        TextClusterer().fit(DOCS, k=10)


def test_k_below_two_raises():
    with pytest.raises(ValueError):
        TextClusterer().fit(DOCS, k=1)
    with pytest.raises(ValueError):
        TextClusterer().fit(DOCS, k=0)


def test_empty_documents_raise():
    with pytest.raises(ValueError):
        TextClusterer().fit([], k=2)


def test_empty_string_document_raises():
    with pytest.raises(ValueError):
        TextClusterer().fit(["A real document.", "   "], k=2)


def test_non_string_document_raises():
    with pytest.raises(TypeError):
        TextClusterer().fit(["A real document.", 42], k=2)


def test_methods_before_fit_raise():
    fresh = TextClusterer()
    with pytest.raises(ValueError):
        fresh.cluster_keywords(0)
    with pytest.raises(ValueError):
        fresh.cohesion(0)
    with pytest.raises(ValueError):
        fresh.silhouette_score()
    with pytest.raises(ValueError):
        fresh.summary()


def test_invalid_cluster_index(fitted):
    with pytest.raises(ValueError):
        fitted.cluster_keywords(3)
    with pytest.raises(ValueError):
        fitted.cohesion(-1)


def test_stopword_only_documents_raise():
    with pytest.raises(ValueError):
        TextClusterer().fit(["the and of", "a an the"], k=2)
