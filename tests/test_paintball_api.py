import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from paintball_api.paintball_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/fields", json={"name": "Woodland", "capacity": 20, "price_per_hour": 40})
    c.post("/fields", json={"name": "Speedball", "capacity": 10})
    return c


def book(client, **kw):
    payload = {"field_id": 1, "customer": "Usman", "date": "2026-12-20",
               "start_hour": 10, "hours": 2, "players": 10,
               "equipment_rentals": 8, "paintball_packs": 4}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_and_list_fields(client):
    r = client.get("/fields")
    assert r.status_code == 200 and len(r.get_json()["fields"]) == 2
    assert r.get_json()["fields"][1]["price_per_hour"] == 40.0  # default


def test_field_validation_and_duplicate(client):
    assert client.post("/fields", json={"name": "Woodland",
                                        "capacity": 10}).status_code == 409
    assert client.post("/fields", json={"name": "", "capacity": 10}).status_code == 400
    assert client.post("/fields", json={"name": "X", "capacity": 1}).status_code == 400
    assert client.post("/fields", json={"name": "X", "capacity": 10,
                                        "price_per_hour": -5}).status_code == 400
    assert client.get("/fields/99").status_code == 404


def test_booking_pricing_breakdown(client):
    r = book(client)
    assert r.status_code == 201
    b = r.get_json()
    assert b["field_cost"] == 80.0        # 2h x $40
    assert b["equipment_cost"] == 120.0   # 8 x $15
    assert b["paintball_cost"] == 40.0    # 4 x $10
    assert b["total"] == 240.0 and b["end_hour"] == 12


def test_rentals_default_to_players(client):
    r = client.post("/bookings", json={"field_id": 1, "customer": "Ali",
                                       "date": "2026-12-20", "start_hour": 10,
                                       "players": 6})
    assert r.get_json()["equipment_rentals"] == 6
    assert r.get_json()["paintball_packs"] == 0


def test_slot_conflict_409(client):
    book(client)
    assert book(client, start_hour=11, customer="Ali").status_code == 409
    assert book(client, start_hour=12, customer="Ali").status_code == 201
    assert book(client, field_id=2, players=6, equipment_rentals=6,
                customer="Ali").status_code == 201


def test_over_capacity_409(client):
    assert book(client, players=21, equipment_rentals=0).status_code == 409
    assert book(client, players=20, equipment_rentals=0).status_code == 201


def test_booking_validation(client):
    assert book(client, field_id=99).status_code == 404
    assert book(client, customer=" ").status_code == 400
    assert book(client, date="2026/12/20").status_code == 400
    assert book(client, players=0).status_code == 400
    assert book(client, equipment_rentals=11).status_code == 400
    assert book(client, paintball_packs=-1).status_code == 400
    assert book(client, start_hour=23, hours=2).status_code == 400


def test_list_and_get_booking(client):
    book(client)
    assert len(client.get("/bookings?date=2026-12-20").get_json()["bookings"]) == 1
    assert len(client.get("/bookings?date=2026-12-21").get_json()["bookings"]) == 0
    assert client.get("/bookings/1").status_code == 200
    assert client.get("/bookings/99").status_code == 404


def test_cancel_frees_slot(client):
    book(client)
    assert client.post("/bookings/1/cancel").status_code == 200
    assert client.post("/bookings/1/cancel").status_code == 409
    assert book(client, customer="Ali").status_code == 201


def test_revenue_breakdown_excludes_cancelled(client):
    book(client)
    book(client, field_id=2, players=4, equipment_rentals=4, paintball_packs=0,
         hours=1, customer="Sara")
    client.post("/bookings/2/cancel")
    data = client.get("/revenue").get_json()
    assert data["bookings"] == 1
    assert data["field_revenue"] == 80.0
    assert data["equipment_revenue"] == 120.0
    assert data["paintball_revenue"] == 40.0
    assert data["total_revenue"] == 240.0


def test_custom_field_price(client):
    client.post("/fields", json={"name": "Premium", "capacity": 30,
                                 "price_per_hour": 75})
    r = book(client, field_id=3, hours=2, players=5, equipment_rentals=0,
             paintball_packs=0)
    assert r.get_json()["field_cost"] == 150.0


def test_hours_bounds(client):
    assert book(client, hours=0).status_code == 400
    assert book(client, hours=7).status_code == 400
    assert book(client, hours=6, start_hour=10).status_code == 201


def test_missing_field_id_400(client):
    r = client.post("/bookings", json={"customer": "Usman", "date": "2026-12-20",
                                       "start_hour": 10, "players": 4})
    assert r.status_code == 400
