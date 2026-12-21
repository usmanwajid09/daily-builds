"""Tests for ice_rink_api."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from ice_rink_api.ice_rink_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/skates", json={"size": 42, "quantity": 3})
    c.post("/sessions", json={"title": "Public Skate", "date": "2026-12-21",
           "start_hour": 14, "duration_hours": 2, "capacity": 10, "price": 12})
    return c


def book(client, **kw):
    payload = {"session_id": 1, "skater": "Usman", "spots": 2,
               "skate_rentals": 2, "skate_size": 42}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def private(client, **kw):
    payload = {"name": "Hockey Club", "date": "2026-12-21", "start_hour": 18,
               "duration_hours": 2, "price_per_hour": 150, "guests": 20}
    payload.update(kw)
    return client.post("/private-bookings", json=payload)


def test_create_and_get_session(client):
    s = client.get("/sessions/1").get_json()
    assert s["capacity"] == 10 and s["spots_left"] == 10
    assert client.get("/sessions/99").status_code == 404


def test_session_validation(client):
    base = {"title": "X", "date": "2026-12-22", "start_hour": 10,
            "duration_hours": 2, "capacity": 50, "price": 10}
    for bad in ({"title": ""}, {"date": "22/12/2026"}, {"date": "2026-02-30"},
                {"capacity": 0}, {"capacity": 201}, {"capacity": True},
                {"price": 0}, {"duration_hours": 5},
                {"start_hour": 22, "duration_hours": 2}):
        assert client.post("/sessions", json={**base, **bad}).status_code == 400, bad


def test_skate_stock_adds_up(client):
    assert client.post("/skates", json={"size": 42, "quantity": 2}).get_json()["stock"] == 5
    assert client.post("/skates", json={"size": 20, "quantity": 2}).status_code == 400
    assert client.post("/skates", json={"size": 42, "quantity": True}).status_code == 400
    assert client.get("/skates").get_json()["skates"] == [{"size": 42, "stock": 5}]


def test_booking_total(client):
    b = book(client).get_json()
    assert b["total"] == 34.0 and b["status"] == "confirmed"  # 24 + 10
    assert client.get("/sessions/1").get_json()["spots_left"] == 8


def test_booking_validation(client):
    assert book(client, skater="").status_code == 400
    assert book(client, spots=0).status_code == 400
    assert book(client, spots=True).status_code == 400
    assert book(client, session_id="1").status_code == 400
    assert book(client, session_id=99).status_code == 404
    assert book(client, skate_rentals=3).status_code == 400
    assert book(client, skate_size=20).status_code == 400
    assert book(client, skate_rentals=0).status_code == 400  # size without rentals


def test_skate_stock_409(client):
    assert book(client, spots=4, skate_rentals=4).status_code == 409
    book(client)  # 2 of 3 pairs out
    assert book(client, skater="Ali", spots=2, skate_rentals=2).status_code == 409
    assert book(client, skater="Ali", spots=1, skate_rentals=1).status_code == 201


def test_over_capacity_409(client):
    assert book(client, spots=11, skate_rentals=0, skate_size=None).status_code == 409
    book(client, spots=10, skate_rentals=0, skate_size=None)
    assert book(client, skater="Ali", spots=1, skate_rentals=0,
                skate_size=None).status_code == 409


def test_duplicate_booking_409(client):
    book(client)
    assert book(client, skater="usman", spots=1, skate_rentals=0,
                skate_size=None).status_code == 409


def test_private_booking_total(client):
    p = private(client).get_json()
    assert p["total"] == 300.0 and p["status"] == "confirmed"
    assert len(client.get("/private-bookings").get_json()["private_bookings"]) == 1


def test_private_clashes_with_session_409(client):
    assert private(client, start_hour=15, duration_hours=1).status_code == 409
    assert private(client, start_hour=16, duration_hours=2).status_code == 201


def test_session_clashes_with_private_409(client):
    private(client)
    r = client.post("/sessions", json={"title": "Late", "date": "2026-12-21",
                    "start_hour": 19, "duration_hours": 1, "capacity": 10, "price": 10})
    assert r.status_code == 409


def test_private_validation(client):
    assert private(client, name="").status_code == 400
    assert private(client, price_per_hour=0).status_code == 400
    assert private(client, guests=0).status_code == 400
    assert private(client, guests=True).status_code == 400
    assert private(client, date="2026-13-01").status_code == 400


def test_cancel_frees_spots_and_private(client):
    book(client, spots=10, skate_rentals=0, skate_size=None)
    assert client.post("/bookings/1/cancel").get_json()["status"] == "cancelled"
    assert book(client, skater="Ali").status_code == 201
    private(client)
    client.post("/private-bookings/1/cancel")
    assert private(client, name="Other").status_code == 201


def test_cancel_errors(client):
    book(client)
    client.post("/bookings/1/cancel")
    assert client.post("/bookings/1/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404
    assert client.post("/private-bookings/99/cancel").status_code == 404
    assert client.get("/bookings/99").status_code == 404


def test_revenue_and_summary(client):
    book(client)
    private(client)
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 334.0 and rev["spots_sold"] == 2
    assert rev["skate_rental_revenue"] == 10.0 and rev["private_revenue"] == 300.0
    assert rev["by_session"] == {"1": 34.0}
    assert client.get("/summary").get_json() == rev


def test_revenue_excludes_cancelled(client):
    book(client)
    client.post("/bookings/1/cancel")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 0 and rev["bookings"] == 0
