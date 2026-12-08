import numpy as np
import pytest

from bag_of_visual_words.bovw import (
    BoVWClassifier, build_codebook, chi_square_distance, encode_histogram,
    extract_patch_descriptors, kmeans,
)
from bag_of_visual_words.demo import make_checker, make_stripes


def train_data():
    images = [make_stripes(s) for s in range(6)] + [make_checker(s) for s in range(6)]
    return images, ["stripes"] * 6 + ["checker"] * 6


def test_descriptor_shape():
    d = extract_patch_descriptors(make_stripes(0), patch_size=8)
    assert d.shape == (36, 66)  # 6x6 grid, 8*8+2


def test_descriptor_stride():
    d = extract_patch_descriptors(make_stripes(0), patch_size=8, stride=4)
    assert d.shape[0] == 121  # 11x11


def test_kmeans_recovers_two_clusters():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(0, 0.1, (50, 2)), rng.normal(10, 0.1, (50, 2))])
    centroids, labels = kmeans(x, k=2, seed=0)
    assert sorted(centroids[:, 0]) == pytest.approx([0, 10], abs=0.2)
    assert len(set(labels[:50])) == 1 and len(set(labels[50:])) == 1


def test_kmeans_deterministic():
    x = np.random.default_rng(1).normal(size=(40, 3))
    a, _ = kmeans(x, k=4, seed=7)
    b, _ = kmeans(x, k=4, seed=7)
    assert np.allclose(a, b)


def test_codebook_shape():
    images, _ = train_data()
    assert build_codebook(images, k=10, patch_size=8).shape == (10, 66)


def test_histogram_sums_to_one():
    images, _ = train_data()
    book = build_codebook(images, k=10, patch_size=8)
    hist = encode_histogram(images[0], book, patch_size=8)
    assert hist.shape == (10,) and hist.sum() == pytest.approx(1.0)
    assert (hist >= 0).all()


def test_chi_square_identical_zero_and_symmetric():
    a = np.array([0.5, 0.5, 0.0]); b = np.array([0.25, 0.75, 0.0])
    assert chi_square_distance(a, a) == 0.0
    assert chi_square_distance(a, b) == pytest.approx(chi_square_distance(b, a))
    assert chi_square_distance(a, b) > 0


def test_classifier_accuracy_on_held_out():
    images, labels = train_data()
    clf = BoVWClassifier(k=12, patch_size=8, seed=0).fit(images, labels)
    assert clf.predict([make_stripes(100), make_checker(100)]) == ["stripes", "checker"]


def test_classifier_rgb_input():
    images, labels = train_data()
    rgb = [np.stack([im] * 3, axis=2) for im in images]
    clf = BoVWClassifier(k=8, patch_size=8).fit(rgb, labels)
    assert clf.predict_one(np.stack([make_checker(5)] * 3, axis=2)) == "checker"


def test_predict_before_fit_raises():
    with pytest.raises(ValueError):
        BoVWClassifier().predict_one(make_stripes(0))


def test_label_mismatch_raises():
    images, _ = train_data()
    with pytest.raises(ValueError):
        BoVWClassifier().fit(images, ["only-one"])


def test_patch_larger_than_image_raises():
    with pytest.raises(ValueError):
        extract_patch_descriptors(np.zeros((6, 6)), patch_size=8)


def test_histogram_dim_mismatch_raises():
    images, _ = train_data()
    book = build_codebook(images, k=6, patch_size=8)
    with pytest.raises(ValueError):
        encode_histogram(images[0], book, patch_size=6)


@pytest.mark.parametrize("fn", [
    lambda: kmeans(np.zeros((5, 2)), k=6),
    lambda: kmeans(np.zeros((5, 2)), k=0),
    lambda: build_codebook([], k=4),
    lambda: chi_square_distance([0.5, 0.5], [1.0]),
    lambda: chi_square_distance([-0.5, 1.5], [0.5, 0.5]),
    lambda: extract_patch_descriptors("nope"),
    lambda: BoVWClassifier(k=0),
])
def test_invalid_inputs_raise(fn):
    with pytest.raises(ValueError):
        fn()
