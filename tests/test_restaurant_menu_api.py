"""Tests for the restaurant_menu_api Flask app, using Flask's test client."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from restaurant_menu_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _add(client, name="Margherita Pizza", category="mains", price=850, vegetarian=True):
    return client.post("/dishes", json={
        "name": name, "category": category, "price": price,
        "vegetarian": vegetarian})


def _seed(client):
    dishes = [
        ("Margherita Pizza", "mains", 850, True),
        ("Chicken Karahi", "mains", 1200, False),
        ("Daal Fry", "mains", 450, True),
        ("Gulab Jamun", "desserts", 300, True),
        ("Kulfi", "desserts", 250, True),
    ]
    return [_add(client, *d).get_json() for d in dishes]


def test_menu_starts_empty(client):
    assert client.get("/menu").get_json() == []


def test_add_dish_returns_201(client):
    resp = _add(client)
    assert resp.status_code == 201
    assert resp.get_json()["id"] == 1
    assert resp.get_json()["name"] == "Margherita Pizza"


def test_list_menu(client):
    _seed(client)
    assert len(client.get("/menu").get_json()) == 5


def test_filter_by_category(client):
    _seed(client)
    mains = client.get("/menu", query_string={"category": "mains"}).get_json()
    assert len(mains) == 3
    assert all(d["category"] == "mains" for d in mains)


def test_filter_by_vegetarian(client):
    _seed(client)
    veg = client.get("/menu", query_string={"vegetarian": "true"}).get_json()
    assert len(veg) == 4
    assert all(d["vegetarian"] for d in veg)
    non_veg = client.get("/menu", query_string={"vegetarian": "false"}).get_json()
    assert len(non_veg) == 1
    assert non_veg[0]["name"] == "Chicken Karahi"


def test_filter_by_both(client):
    _seed(client)
    veg_mains = client.get("/menu", query_string={
        "category": "mains", "vegetarian": "true"}).get_json()
    assert len(veg_mains) == 2


def test_get_dish_by_id(client):
    dish = _add(client).get_json()
    assert client.get(f"/menu/{dish['id']}").get_json()["name"] == "Margherita Pizza"


def test_get_unknown_dish_404(client):
    assert client.get("/menu/99").status_code == 404


def test_update_dish(client):
    dish = _add(client).get_json()
    resp = client.put(f"/dishes/{dish['id']}", json={"price": 900})
    assert resp.status_code == 200
    assert resp.get_json()["price"] == 900
    assert resp.get_json()["name"] == "Margherita Pizza"


def test_update_unknown_dish_404(client):
    assert client.put("/dishes/99", json={"price": 100}).status_code == 404


def test_update_bad_price_rejected(client):
    dish = _add(client).get_json()
    assert client.put(f"/dishes/{dish['id']}", json={"price": 0}).status_code == 400


def test_delete_dish(client):
    dish = _add(client).get_json()
    resp = client.delete(f"/dishes/{dish['id']}")
    assert resp.status_code == 200
    assert client.get("/menu").get_json() == []
    assert client.get(f"/menu/{dish['id']}").status_code == 404


def test_delete_unknown_dish_404(client):
    assert client.delete("/dishes/99").status_code == 404


def test_specials_cheapest_per_category(client):
    _seed(client)
    specials = client.get("/menu/specials").get_json()
    by_category = {d["category"]: d for d in specials}
    assert by_category["mains"]["name"] == "Daal Fry"
    assert by_category["mains"]["price"] == 450
    assert by_category["desserts"]["name"] == "Kulfi"
    assert by_category["desserts"]["price"] == 250


def test_specials_empty_menu(client):
    assert client.get("/menu/specials").get_json() == []


def test_price_must_be_positive(client):
    assert _add(client, price=0).status_code == 400
    assert _add(client, price=-50).status_code == 400


def test_missing_fields_rejected(client):
    assert client.post("/dishes", json={"name": "X", "price": 100}).status_code == 400
