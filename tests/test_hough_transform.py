import numpy as np
import pytest

from hough_transform import detect_lines, find_peaks, hough_accumulator, line_endpoints


def test_horizontal_line():
    edges = np.zeros((80, 100), bool); edges[20, 10:90] = True
    lines = detect_lines(edges, threshold=40)
    assert len(lines) == 1
    rho, theta, votes = lines[0]
    assert rho == pytest.approx(20, abs=1) and theta == pytest.approx(90, abs=1)
    assert votes == 80


def test_vertical_line():
    edges = np.zeros((80, 100), bool); edges[5:75, 30] = True
    rho, theta, votes = detect_lines(edges, threshold=40)[0]
    assert rho == pytest.approx(30, abs=1) and theta == pytest.approx(0, abs=1)
    assert votes == 70


def test_diagonal_line():
    edges = np.zeros((80, 100), bool)
    for t in range(60):
        edges[10 + t, 15 + t] = True  # y = x - 5
    rho, theta, votes = detect_lines(edges, threshold=40)[0]
    assert theta == pytest.approx(135, abs=1)
    assert rho == pytest.approx(-5 / np.sqrt(2), abs=1)
    assert votes >= 58


def test_two_lines_both_found_strongest_first():
    edges = np.zeros((80, 100), bool)
    edges[20, 10:90] = True
    for t in range(60):
        edges[10 + t, 15 + t] = True
    lines = detect_lines(edges, threshold=40)
    assert len(lines) == 2 and lines[0][2] >= lines[1][2]


def test_empty_edge_map_no_lines():
    assert detect_lines(np.zeros((50, 50), bool), threshold=5) == []
    acc, rhos, thetas = hough_accumulator(np.zeros((50, 50), bool))
    assert acc.sum() == 0 and len(thetas) == 180


def test_threshold_filters_short_lines():
    edges = np.zeros((50, 50), bool); edges[10, 5:15] = True  # 10 px
    assert detect_lines(edges, threshold=20) == []
    assert len(detect_lines(edges, threshold=10)) == 1


def test_accumulator_peak_equals_line_length():
    edges = np.zeros((60, 80), bool); edges[30, :] = True
    acc, rhos, thetas = hough_accumulator(edges)
    i, j = np.unravel_index(np.argmax(acc), acc.shape)
    assert acc[i, j] == 80 and rhos[i] == pytest.approx(30) and thetas[j] == 90


def test_max_lines():
    edges = np.zeros((80, 100), bool)
    edges[20, :] = True; edges[50, :] = True; edges[:, 40] = True
    assert len(detect_lines(edges, threshold=30, max_lines=2)) == 2


def test_line_endpoints_horizontal_and_vertical():
    (x1, y1), (x2, y2) = line_endpoints(20, 90, 100, 80)
    assert {round(x1), round(x2)} == {0, 99} and y1 == pytest.approx(20) == pytest.approx(y2)
    (x1, y1), (x2, y2) = line_endpoints(30, 0, 100, 80)
    assert x1 == pytest.approx(30) == pytest.approx(x2) and {round(y1), round(y2)} == {0, 79}


def test_line_endpoints_outside_image_is_none():
    assert line_endpoints(500, 90, 100, 80) is None


def test_find_peaks_suppresses_neighbours():
    acc = np.zeros((50, 180), int); acc[25, 90] = 100; acc[26, 91] = 95; acc[10, 10] = 60
    peaks = find_peaks(acc, np.arange(50.), np.arange(180.), threshold=50)
    assert [p[2] for p in peaks] == [100, 60]


def test_numeric_edge_map_accepted():
    edges = np.zeros((40, 40)); edges[10, :] = 255
    assert len(detect_lines(edges, threshold=30)) == 1


def test_validates_parameters():
    edges = np.zeros((20, 20), bool)
    for kwargs in ({"theta_step_deg": 0}, {"theta_step_deg": 200}, {"rho_step": -1}):
        with pytest.raises(ValueError):
            hough_accumulator(edges, **kwargs)
    with pytest.raises(ValueError):
        detect_lines(edges, threshold=0)
    with pytest.raises(ValueError):
        detect_lines(np.zeros((5,)), threshold=1)
    with pytest.raises(ValueError):
        line_endpoints(0, 0, 0, 10)
