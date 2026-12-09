"""Tests for food_bank_api, using Flask's test client."""
import pytest

from food_bank_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _donate(client, item="rice", quantity=50, expiry="2027-06-01", **over):
    resp = client.post("/donations", json={"item": item, "quantity": quantity,
                                           "expiry_date": expiry, **over})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _parcel(client, items, **over):
    return client.post("/parcels", json={"recipient": "Family A", "date": "2026-12-09",
                                         "items": items, **over})


def test_donation_defaults(client):
    lot = _donate(client)
    assert lot == {"id": 1, "item": "rice", "quantity": 50,
                   "expiry_date": "2027-06-01", "donor": "anonymous"}


def test_donation_validation(client):
    for payload in ({}, {"item": "rice", "quantity": 0, "expiry_date": "2027-01-01"},
                    {"item": "rice", "quantity": -1, "expiry_date": "2027-01-01"},
                    {"item": "rice", "quantity": 5, "expiry_date": "01-01-2027"},
                    {"item": " ", "quantity": 5, "expiry_date": "2027-01-01"}):
        assert client.post("/donations", json=payload).status_code == 400, payload
    assert client.post("/donations", json="nope").status_code == 400


def test_inventory_aggregates_lots(client):
    _donate(client, quantity=30, expiry="2027-06-01")
    _donate(client, quantity=20, expiry="2027-01-01")
    _donate(client, item="milk", quantity=8, expiry="2026-12-12")
    inventory = client.get("/inventory").get_json()
    assert inventory == [
        {"item": "milk", "quantity": 8, "earliest_expiry": "2026-12-12"},
        {"item": "rice", "quantity": 50, "earliest_expiry": "2027-01-01"}]
    assert len(client.get("/donations").get_json()) == 3


def test_low_stock(client):
    _donate(client, quantity=50)
    _donate(client, item="milk", quantity=8, expiry="2026-12-12")
    assert [e["item"] for e in client.get("/low-stock?threshold=10").get_json()] == ["milk"]
    assert client.get("/low-stock?threshold=0").get_json() == []
    assert client.get("/low-stock?threshold=x").status_code == 400
    assert client.get("/low-stock?threshold=-1").status_code == 400


def test_expiring_soon_and_expired_flag(client):
    _donate(client, item="milk", quantity=8, expiry="2026-12-12")
    _donate(client, item="yogurt", quantity=4, expiry="2026-12-01")
    _donate(client, quantity=50, expiry="2027-06-01")
    result = client.get("/expiring-soon?as_of=2026-12-09&days=7").get_json()
    assert [(r["item"], r["expired"]) for r in result] == [("yogurt", True), ("milk", False)]
    assert result[1]["days_until_expiry"] == 3
    assert client.get("/expiring-soon?as_of=nope").status_code == 400
    assert client.get("/expiring-soon?days=-1").status_code == 400


def test_parcel_distribution_deducts_stock(client):
    _donate(client, quantity=50)
    _donate(client, item="milk", quantity=8, expiry="2026-12-12")
    resp = _parcel(client, [{"item": "rice", "quantity": 5},
                            {"item": "milk", "quantity": 2}])
    assert resp.status_code == 201
    parcel = resp.get_json()
    assert parcel["recipient"] == "Family A" and len(parcel["items"]) == 2
    inventory = {e["item"]: e["quantity"] for e in client.get("/inventory").get_json()}
    assert inventory == {"milk": 6, "rice": 45}
    assert client.get(f"/parcels/{parcel['id']}").get_json() == parcel


def test_parcel_fifo_earliest_expiry_first(client):
    _donate(client, quantity=10, expiry="2027-06-01")
    _donate(client, quantity=10, expiry="2027-01-01")
    assert _parcel(client, [{"item": "rice", "quantity": 12}]).status_code == 201
    lots = client.get("/donations").get_json()
    assert lots[0]["quantity"] == 8 and lots[1]["quantity"] == 0


def test_parcel_insufficient_stock_409_no_deduction(client):
    _donate(client, quantity=5)
    resp = _parcel(client, [{"item": "rice", "quantity": 6}])
    assert resp.status_code == 409
    assert client.get("/inventory").get_json()[0]["quantity"] == 5
    assert client.get("/parcels").get_json() == []


def test_parcel_expired_stock_not_distributed(client):
    _donate(client, item="milk", quantity=10, expiry="2026-12-01")
    assert _parcel(client, [{"item": "milk", "quantity": 1}]).status_code == 409


def test_parcel_validation(client):
    _donate(client)
    for payload in ({"recipient": "", "items": [{"item": "rice", "quantity": 1}]},
                    {"recipient": "A", "items": []},
                    {"recipient": "A", "items": [{"item": "rice", "quantity": 0}]},
                    {"recipient": "A", "items": [{"quantity": 1}]},
                    {"recipient": "A", "date": "nope",
                     "items": [{"item": "rice", "quantity": 1}]}):
        assert client.post("/parcels", json=payload).status_code == 400, payload
    assert client.post("/parcels", json="nope").status_code == 400


def test_parcel_duplicate_items_combined(client):
    _donate(client, quantity=10)
    parcel = _parcel(client, [{"item": "rice", "quantity": 2},
                              {"item": "rice", "quantity": 3}]).get_json()
    assert parcel["items"] == [{"item": "rice", "quantity": 5}]
    assert client.get("/inventory").get_json()[0]["quantity"] == 5


def test_missing_parcel_404(client):
    assert client.get("/parcels/99").status_code == 404


def test_list_parcels(client):
    _donate(client, quantity=20)
    _parcel(client, [{"item": "rice", "quantity": 1}])
    _parcel(client, [{"item": "rice", "quantity": 2}], recipient="Family B")
    parcels = client.get("/parcels").get_json()
    assert [p["recipient"] for p in parcels] == ["Family A", "Family B"]
