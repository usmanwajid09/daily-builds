"""Tests for fruit_ripeness_classifier."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fruit_ripeness_classifier.model import (
    FruitRipenessClassifier, extract_features, rgb_to_hsv)
from fruit_ripeness_classifier.demo import make_fruit_image, BASE_COLOURS


@pytest.fixture(scope="module")
def clf():
    return FruitRipenessClassifier.with_default_data()


def _solid_image(rgb, size=40):
    return np.zeros((size, size, 3), dtype=np.uint8) + np.array(rgb, dtype=np.uint8)


def test_green_fruit_is_unripe(clf):
    result = clf.predict(_solid_image((60, 180, 60)))
    assert result["label"] == "unripe"


def test_red_fruit_is_ripe(clf):
    result = clf.predict(_solid_image((205, 45, 40)))
    assert result["label"] == "ripe"


def test_brown_fruit_is_overripe(clf):
    result = clf.predict(_solid_image((140, 110, 70)))
    assert result["label"] == "overripe"


def test_noisy_images_classified_correctly(clf):
    for label, colour in BASE_COLOURS.items():
        for seed in (1, 2, 3):
            result = clf.predict(make_fruit_image(colour, seed=seed))
            assert result["label"] == label


def test_confidence_in_range(clf):
    result = clf.predict(_solid_image((205, 45, 40)))
    assert 0.0 < result["confidence"] <= 1.0
    assert len(result["nearest_distances"]) == 3


def test_extract_features_green():
    features = extract_features(_solid_image((60, 180, 60)))
    assert 90.0 <= features[0] <= 140.0  # green hue
    assert features[2] > 1.0  # more green than red


def test_extract_features_red():
    features = extract_features(_solid_image((205, 45, 40)))
    assert features[0] < 20.0 or features[0] > 340.0  # red hue near 0/360
    assert features[2] < 1.0  # more red than green


def test_rgb_to_hsv_pure_colours():
    hue, sat = rgb_to_hsv(_solid_image((255, 0, 0), size=2))
    assert hue[0, 0] == pytest.approx(0.0)
    assert sat[0, 0] == pytest.approx(1.0)
    hue, sat = rgb_to_hsv(_solid_image((0, 255, 0), size=2))
    assert hue[0, 0] == pytest.approx(120.0)


def test_predict_features_direct(clf):
    result = clf.predict_features([115.0, 0.55, 1.45])
    assert result["label"] == "unripe"


def test_invalid_image_raises(clf):
    with pytest.raises(ValueError):
        clf.predict(np.zeros((40, 40), dtype=np.uint8))
    with pytest.raises(ValueError):
        clf.predict(np.zeros((40, 40, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        clf.predict(np.zeros((0, 0, 3), dtype=np.uint8))


def test_predict_before_fit_raises():
    clf = FruitRipenessClassifier()
    with pytest.raises(ValueError):
        clf.predict(_solid_image((60, 180, 60)))


def test_fit_rejects_bad_label():
    clf = FruitRipenessClassifier()
    with pytest.raises(ValueError):
        clf.fit([[115.0, 0.5, 1.4]], ["mouldy"])


def test_fit_rejects_k_larger_than_training_set():
    clf = FruitRipenessClassifier(k=5)
    with pytest.raises(ValueError):
        clf.fit([[115.0, 0.5, 1.4], [5.0, 0.7, 0.4]], ["unripe", "ripe"])


def test_bad_k_raises():
    with pytest.raises(ValueError):
        FruitRipenessClassifier(k=0)


def test_bad_feature_vector_raises(clf):
    with pytest.raises(ValueError):
        clf.predict_features([115.0, 0.55])
