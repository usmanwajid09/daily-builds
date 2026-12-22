"""Tests for fencing_club_api."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from fencing_club_api.fencing_club_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/gear", json={"weapon": "foil", "quantity": 3})
    c.post("/pistes", json={"name": "Piste 1", "price_per_hour": 20})
    c.post("/pistes", json={"name": "Piste 2", "price_per_hour": 20})
    c.post("/sessions", json={"piste_id": 1, "title": "Foil Class", "kind": "class",
           "weapon": "foil", "date": "2026-12-21", "start_hour": 17,
           "duration_hours": 2, "capacity": 12, "price": 25})
    c.post("/sessions", json={"piste_id": 2, "title": "Epee Bout", "kind": "bout",
           "weapon": "epee", "date": "2026-12-21", "start_hour": 17,
           "duration_hours": 1, "price": 15})
    return c


def book(client, **kw):
    payload = {"session_id": 1, "fencer": "Usman", "spots": 2, "gear_rentals": 2}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_and_get_piste(client):
    assert client.get("/pistes/1").get_json()["name"] == "Piste 1"
    assert len(client.get("/pistes").get_json()["pistes"]) == 2
    assert client.get("/pistes/99").status_code == 404
    assert client.post("/pistes", json={"name": "piste 1",
                                        "price_per_hour": 10}).status_code == 409
    assert client.post("/pistes", json={"name": "",
                                        "price_per_hour": 10}).status_code == 400


def test_gear_stock(client):
    assert client.post("/gear", json={"weapon": "foil", "quantity": 2}).get_json()["stock"] == 5
    assert client.post("/gear", json={"weapon": "katana", "quantity": 1}).status_code == 400
    assert client.post("/gear", json={"weapon": "foil", "quantity": True}).status_code == 400


def test_session_view(client):
    s = client.get("/sessions/1").get_json()
    assert s["capacity"] == 12 and s["spots_left"] == 12 and s["weapon"] == "foil"
    bout = client.get("/sessions/2").get_json()
    assert bout["kind"] == "bout" and bout["capacity"] == 2
    assert client.get("/sessions/99").status_code == 404


def test_session_validation(client):
    base = {"piste_id": 1, "title": "X", "kind": "class", "weapon": "sabre",
            "date": "2026-12-22", "start_hour": 10, "duration_hours": 1,
            "capacity": 10, "price": 20}
    for bad in ({"title": ""}, {"kind": "duel"}, {"weapon": "katana"},
                {"date": "22/12/2026"}, {"date": "2026-02-30"},
                {"capacity": 0}, {"capacity": 21}, {"capacity": True},
                {"price": 0}, {"duration_hours": 4},
                {"start_hour": 23, "duration_hours": 1}):
        assert client.post("/sessions", json={**base, **bad}).status_code == 400, bad
    assert client.post("/sessions", json={**base, "piste_id": "1"}).status_code == 400
    assert client.post("/sessions", json={**base, "piste_id": 99}).status_code == 404


def test_bout_capacity_must_be_two(client):
    r = client.post("/sessions", json={"piste_id": 1, "title": "Big Bout",
                    "kind": "bout", "weapon": "foil", "date": "2026-12-22",
                    "start_hour": 10, "duration_hours": 1, "capacity": 4,
                    "price": 15})
    assert r.status_code == 400


def test_piste_clash_409(client):
    r = client.post("/sessions", json={"piste_id": 1, "title": "Clash",
                    "kind": "class", "weapon": "sabre", "date": "2026-12-21",
                    "start_hour": 18, "duration_hours": 1, "price": 20})
    assert r.status_code == 409
    ok = client.post("/sessions", json={"piste_id": 1, "title": "Later",
                     "kind": "class", "weapon": "sabre", "date": "2026-12-21",
                     "start_hour": 19, "duration_hours": 1, "price": 20})
    assert ok.status_code == 201


def test_sessions_list_filter(client):
    assert len(client.get("/sessions?weapon=FOIL").get_json()["sessions"]) == 1
    assert len(client.get("/sessions?kind=bout").get_json()["sessions"]) == 1
    assert len(client.get("/sessions?piste_id=2").get_json()["sessions"]) == 1


def test_booking_total(client):
    b = book(client).get_json()
    assert b["total"] == 62.0 and b["status"] == "confirmed"  # 50 + 12
    assert client.get("/sessions/1").get_json()["spots_left"] == 10


def test_booking_validation(client):
    assert book(client, fencer="").status_code == 400
    assert book(client, spots=0).status_code == 400
    assert book(client, spots=True).status_code == 400
    assert book(client, session_id="1").status_code == 400
    assert book(client, session_id=99).status_code == 404
    assert book(client, gear_rentals=3).status_code == 400


def test_gear_stock_409(client):
    book(client)  # 2 of 3 foil sets out
    assert book(client, fencer="Ali", spots=2, gear_rentals=2).status_code == 409
    assert book(client, fencer="Ali", spots=1, gear_rentals=1).status_code == 201
    # No epee gear in stock at all.
    assert book(client, session_id=2, fencer="Bilal", spots=1,
                gear_rentals=1).status_code == 409


def test_over_capacity_409(client):
    assert book(client, session_id=2, spots=3, gear_rentals=0).status_code == 409
    book(client, session_id=2, spots=2, gear_rentals=0)
    assert book(client, session_id=2, fencer="Ali", spots=1,
                gear_rentals=0).status_code == 409


def test_duplicate_booking_409(client):
    book(client)
    assert book(client, fencer="usman", spots=1, gear_rentals=0).status_code == 409
    assert book(client, session_id=2, spots=1, gear_rentals=0).status_code == 201


def test_cancel_frees_spots_and_gear(client):
    book(client, spots=3, gear_rentals=3)
    assert client.post("/bookings/1/cancel").get_json()["status"] == "cancelled"
    assert book(client, fencer="Ali", spots=3, gear_rentals=3).status_code == 201


def test_cancel_errors(client):
    book(client)
    client.post("/bookings/1/cancel")
    assert client.post("/bookings/1/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404
    assert client.get("/bookings/99").status_code == 404


def test_revenue_and_summary(client):
    book(client)
    book(client, session_id=2, fencer="Ali", spots=1, gear_rentals=0)
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 77.0 and rev["spots_sold"] == 3
    assert rev["gear_rental_revenue"] == 12.0
    assert rev["by_weapon"] == {"foil": 62.0, "epee": 15.0}
    assert rev["by_piste"] == {"1": 62.0, "2": 15.0}
    assert client.get("/summary").get_json() == rev


def test_revenue_excludes_cancelled(client):
    book(client)
    client.post("/bookings/1/cancel")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 0 and rev["bookings"] == 0
