"""Tests for the unit_converter_api Flask app, using Flask's test client."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from unit_converter_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _convert(client, category, from_unit, to_unit, value):
    return client.post("/convert", json={
        "category": category, "from": from_unit, "to": to_unit, "value": value})


def test_length_km_to_mi(client):
    resp = _convert(client, "length", "km", "mi", 10)
    assert resp.status_code == 200
    assert resp.get_json()["result"] == pytest.approx(6.213712, abs=1e-6)


def test_length_identity(client):
    resp = _convert(client, "length", "m", "m", 42)
    assert resp.get_json()["result"] == 42.0


def test_length_ft_to_cm(client):
    assert _convert(client, "length", "ft", "cm", 6).get_json()["result"] == pytest.approx(182.88, abs=1e-6)


def test_weight_lb_to_kg(client):
    resp = _convert(client, "weight", "lb", "kg", 5)
    assert resp.get_json()["result"] == pytest.approx(2.267962, abs=1e-6)


def test_weight_oz_to_g(client):
    resp = _convert(client, "weight", "oz", "g", 16)
    assert resp.get_json()["result"] == pytest.approx(453.59237, abs=1e-5)


def test_temperature_c_to_f(client):
    assert _convert(client, "temperature", "C", "F", 100).get_json()["result"] == 212.0


def test_temperature_f_to_k(client):
    assert _convert(client, "temperature", "F", "K", 32).get_json()["result"] == 273.15


def test_temperature_k_to_c(client):
    assert _convert(client, "temperature", "K", "C", 0).get_json()["result"] == -273.15


def test_volume_gal_to_l(client):
    resp = _convert(client, "volume", "gal", "L", 2)
    assert resp.get_json()["result"] == pytest.approx(7.57082, abs=1e-6)


def test_units_lists_all_categories(client):
    units = client.get("/units").get_json()
    assert units["length"] == ["cm", "ft", "in", "km", "m", "mi"]
    assert units["weight"] == ["g", "kg", "lb", "oz"]
    assert units["temperature"] == ["C", "F", "K"]
    assert units["volume"] == ["L", "cup", "gal", "mL"]


def test_unknown_category_rejected(client):
    assert _convert(client, "speed", "km", "mi", 1).status_code == 400


def test_unknown_unit_rejected(client):
    assert _convert(client, "length", "km", "parsec", 1).status_code == 400
    assert _convert(client, "weight", "stone", "kg", 1).status_code == 400
    assert _convert(client, "temperature", "C", "R", 100).status_code == 400


def test_negative_kelvin_rejected(client):
    resp = _convert(client, "temperature", "K", "C", -5)
    assert resp.status_code == 400
    assert "Kelvin" in resp.get_json()["error"]


def test_non_numeric_value_rejected(client):
    assert _convert(client, "length", "m", "km", "ten").status_code == 400


def test_response_echoes_request(client):
    body = _convert(client, "length", "km", "m", 3).get_json()
    assert body["category"] == "length"
    assert body["from"] == "km"
    assert body["to"] == "m"
    assert body["value"] == 3
