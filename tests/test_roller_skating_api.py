"""Tests for roller_skating_api."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from roller_skating_api.roller_skating_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/skates", json={"size": 40, "quantity": 5})
    c.post("/sessions", json={"title": "Disco Skate", "date": "2026-12-21",
           "start_hour": 17, "duration_hours": 3, "capacity": 20, "price": 10,
           "party_price_per_guest": 15})
    return c


def book(client, **kw):
    payload = {"session_id": 1, "skater": "Usman", "spots": 2,
               "skate_rentals": 2, "skate_size": 40}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def party(client, **kw):
    payload = {"session_id": 1, "host": "Ayesha", "guests": 10}
    payload.update(kw)
    return client.post("/parties", json=payload)


def test_create_and_get_session(client):
    s = client.get("/sessions/1").get_json()
    assert s["capacity"] == 20 and s["spots_left"] == 20
    assert s["party_price_per_guest"] == 15.0
    assert client.get("/sessions/99").status_code == 404


def test_session_validation(client):
    base = {"title": "X", "date": "2026-12-22", "start_hour": 10,
            "duration_hours": 2, "capacity": 50, "price": 10}
    for bad in ({"title": ""}, {"date": "22/12/2026"}, {"date": "2026-02-30"},
                {"capacity": 0}, {"capacity": 151}, {"capacity": True},
                {"price": -1}, {"party_price_per_guest": 0},
                {"duration_hours": 5}, {"start_hour": 22, "duration_hours": 2}):
        assert client.post("/sessions", json={**base, **bad}).status_code == 400, bad


def test_party_price_defaults_to_price(client):
    s = client.post("/sessions", json={"title": "Morning", "date": "2026-12-22",
                    "start_hour": 10, "duration_hours": 2, "capacity": 30,
                    "price": 8}).get_json()
    assert s["party_price_per_guest"] == 8.0


def test_skate_stock(client):
    assert client.post("/skates", json={"size": 40, "quantity": 5}).get_json()["stock"] == 10
    assert client.post("/skates", json={"size": 99, "quantity": 1}).status_code == 400
    assert client.post("/skates", json={"size": 40, "quantity": 0}).status_code == 400


def test_booking_total(client):
    b = book(client).get_json()
    assert b["total"] == 28.0 and b["status"] == "confirmed"  # 20 + 8
    assert client.get("/sessions/1").get_json()["spots_left"] == 18


def test_booking_validation(client):
    assert book(client, skater="").status_code == 400
    assert book(client, spots=0).status_code == 400
    assert book(client, spots=True).status_code == 400
    assert book(client, session_id="1").status_code == 400
    assert book(client, session_id=99).status_code == 404
    assert book(client, skate_rentals=3).status_code == 400
    assert book(client, skate_rentals=0).status_code == 400  # size without rentals


def test_party_total_and_capacity(client):
    p = party(client, skate_rentals=3, skate_size=40).get_json()
    assert p["total"] == 162.0  # 150 + 12
    assert client.get("/sessions/1").get_json()["spots_left"] == 10


def test_party_validation(client):
    assert party(client, host="").status_code == 400
    assert party(client, guests=1).status_code == 400
    assert party(client, guests=61).status_code == 400
    assert party(client, guests=True).status_code == 400
    assert party(client, session_id=99).status_code == 404
    assert party(client, skate_rentals=11, skate_size=40).status_code == 400


def test_party_over_capacity_409(client):
    book(client, spots=15, skate_rentals=0, skate_size=None)
    assert party(client, guests=6).status_code == 409
    assert party(client, guests=5).status_code == 201


def test_booking_over_capacity_409(client):
    party(client, guests=20)
    assert book(client, spots=1, skate_rentals=0, skate_size=None).status_code == 409


def test_duplicate_booking_and_party_409(client):
    book(client)
    assert book(client, skater="USMAN", spots=1, skate_rentals=0,
                skate_size=None).status_code == 409
    party(client)
    assert party(client, host="ayesha", guests=2).status_code == 409


def test_skate_stock_shared_409(client):
    book(client)  # 2 of 5 pairs out
    assert party(client, skate_rentals=4, skate_size=40).status_code == 409
    assert party(client, skate_rentals=3, skate_size=40).status_code == 201


def test_cancel_frees_spots(client):
    party(client, guests=20)
    assert client.post("/parties/1/cancel").get_json()["status"] == "cancelled"
    assert book(client).status_code == 201
    client.post("/bookings/1/cancel")
    assert client.get("/sessions/1").get_json()["spots_left"] == 20


def test_cancel_errors(client):
    party(client)
    client.post("/parties/1/cancel")
    assert client.post("/parties/1/cancel").status_code == 409
    assert client.post("/parties/99/cancel").status_code == 404
    assert client.post("/bookings/99/cancel").status_code == 404
    assert client.get("/parties/99").status_code == 404


def test_lists_filter(client):
    book(client)
    party(client)
    assert len(client.get("/bookings?session_id=1").get_json()["bookings"]) == 1
    assert len(client.get("/parties?session_id=2").get_json()["parties"]) == 0
    assert len(client.get("/sessions?date=2026-12-21").get_json()["sessions"]) == 1


def test_revenue_and_summary(client):
    book(client)
    party(client, skate_rentals=3, skate_size=40)
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 190.0 and rev["spots_sold"] == 12
    assert rev["party_revenue"] == 162.0 and rev["skate_rental_revenue"] == 20.0
    assert rev["by_session"] == {"1": 190.0}
    assert client.get("/summary").get_json() == rev


def test_revenue_excludes_cancelled(client):
    party(client)
    client.post("/parties/1/cancel")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 0 and rev["parties"] == 0
