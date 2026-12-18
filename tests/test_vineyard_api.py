import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from vineyard_api.vineyard_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/batches", json={"name": "Reserve Red", "varietal": "Cabernet Sauvignon",
                             "vintage": 2021, "bottles": 120, "price_per_bottle": 28})
    c.post("/batches", json={"name": "Estate White", "varietal": "Chardonnay",
                             "vintage": 2023, "bottles": 80, "price_per_bottle": 22})
    c.post("/tastings", json={"date": "2026-12-26", "start_hour": 14, "capacity": 12})
    return c


def test_create_and_get_batch(client):
    b = client.get("/batches/1").get_json()
    assert b["varietal"] == "Cabernet Sauvignon" and b["bottles"] == 120 and b["vintage"] == 2021


def test_batch_validation(client):
    base = {"name": "X", "varietal": "Merlot", "vintage": 2020, "bottles": 10, "price_per_bottle": 15}
    assert client.post("/batches", json={**base, "name": ""}).status_code == 400
    assert client.post("/batches", json={**base, "varietal": ""}).status_code == 400
    assert client.post("/batches", json={**base, "vintage": 1800}).status_code == 400
    assert client.post("/batches", json={**base, "bottles": -1}).status_code == 400
    assert client.post("/batches", json={**base, "bottles": True}).status_code == 400
    assert client.post("/batches", json={**base, "price_per_bottle": 0}).status_code == 400
    assert client.get("/batches/99").status_code == 404


def test_batch_duplicate_name_409(client):
    r = client.post("/batches", json={"name": "reserve red", "varietal": "Merlot",
                                      "vintage": 2022, "bottles": 5, "price_per_bottle": 10})
    assert r.status_code == 409


def test_list_batches_by_varietal(client):
    names = [b["name"] for b in client.get("/batches?varietal=chardonnay").get_json()["batches"]]
    assert names == ["Estate White"]


def test_tasting_validation_and_clash(client):
    assert client.post("/tastings", json={"date": "26-12-2026", "start_hour": 14, "capacity": 10}).status_code == 400
    assert client.post("/tastings", json={"date": "2026-12-27", "start_hour": 24, "capacity": 10}).status_code == 400
    assert client.post("/tastings", json={"date": "2026-12-27", "start_hour": 14, "capacity": 0}).status_code == 400
    assert client.post("/tastings", json={"date": "2026-12-26", "start_hour": 14, "capacity": 10}).status_code == 409
    assert client.get("/tastings/99").status_code == 404


def test_tasting_booking_total_and_spots(client):
    b = client.post("/bookings", json={"tasting_id": 1, "guest": "Usman", "party_size": 4}).get_json()
    assert b["total"] == 100.0 and b["status"] == "confirmed"
    t = client.get("/tastings/1").get_json()
    assert t["booked"] == 4 and t["spots_left"] == 8


def test_tasting_over_capacity_409(client):
    client.post("/bookings", json={"tasting_id": 1, "guest": "Usman", "party_size": 10})
    assert client.post("/bookings", json={"tasting_id": 1, "guest": "Sara", "party_size": 3}).status_code == 409
    assert client.post("/bookings", json={"tasting_id": 1, "guest": "Sara", "party_size": 2}).status_code == 201


def test_booking_validation(client):
    assert client.post("/bookings", json={"tasting_id": "1", "guest": "X", "party_size": 2}).status_code == 400
    assert client.post("/bookings", json={"tasting_id": 99, "guest": "X", "party_size": 2}).status_code == 404
    assert client.post("/bookings", json={"tasting_id": 1, "guest": "", "party_size": 2}).status_code == 400
    assert client.post("/bookings", json={"tasting_id": 1, "guest": "X", "party_size": 0}).status_code == 400


def test_cancel_booking_frees_spots(client):
    client.post("/bookings", json={"tasting_id": 1, "guest": "Usman", "party_size": 12})
    client.post("/bookings/1/cancel")
    assert client.get("/tastings/1").get_json()["spots_left"] == 12
    assert client.post("/bookings/1/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404


def test_cancel_tasting_cancels_bookings(client):
    client.post("/bookings", json={"tasting_id": 1, "guest": "Usman", "party_size": 4})
    assert client.post("/tastings/1/cancel").get_json()["status"] == "cancelled"
    assert client.get("/bookings").get_json()["bookings"][0]["status"] == "cancelled"
    assert client.post("/bookings", json={"tasting_id": 1, "guest": "Ali", "party_size": 2}).status_code == 409
    assert client.post("/tastings/1/cancel").status_code == 409


def test_bottle_sale_decrements_stock(client):
    s = client.post("/sales", json={"batch_id": 1, "customer": "Usman", "bottles": 6}).get_json()
    assert s["total"] == 168.0 and s["unit_price"] == 28.0
    assert client.get("/batches/1").get_json()["bottles"] == 114


def test_bottle_sale_stock_check_409(client):
    assert client.post("/sales", json={"batch_id": 2, "customer": "X", "bottles": 81}).status_code == 409
    assert client.get("/batches/2").get_json()["bottles"] == 80


def test_sale_validation(client):
    assert client.post("/sales", json={"batch_id": "1", "customer": "X", "bottles": 1}).status_code == 400
    assert client.post("/sales", json={"batch_id": 99, "customer": "X", "bottles": 1}).status_code == 404
    assert client.post("/sales", json={"batch_id": 1, "customer": "", "bottles": 1}).status_code == 400
    assert client.post("/sales", json={"batch_id": 1, "customer": "X", "bottles": 0}).status_code == 400


def test_cancel_sale_restocks(client):
    client.post("/sales", json={"batch_id": 1, "customer": "Usman", "bottles": 6})
    client.post("/sales/1/cancel")
    assert client.get("/batches/1").get_json()["bottles"] == 120
    assert client.post("/sales/1/cancel").status_code == 409
    assert client.post("/sales/99/cancel").status_code == 404


def test_revenue_split(client):
    client.post("/bookings", json={"tasting_id": 1, "guest": "Usman", "party_size": 10})
    client.post("/sales", json={"batch_id": 1, "customer": "Usman", "bottles": 6})
    client.post("/sales", json={"batch_id": 2, "customer": "Ali", "bottles": 3})
    rev = client.get("/revenue").get_json()
    assert rev["tasting_revenue"] == 250.0 and rev["bottle_revenue"] == 234.0
    assert rev["total_revenue"] == 484.0 and rev["bottles_sold"] == 9 and rev["tasting_guests"] == 10
