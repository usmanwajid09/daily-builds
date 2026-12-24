"""Tests for skate_park_api (ramps, sessions, bookings, helmets)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from skate_park_api.skate_park_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/ramps", json={"name": "Main Half-Pipe",
                           "difficulty": "advanced", "capacity": 20})
    c.post("/ramps", json={"name": "Beginner Bowl", "capacity": 10})
    # Session 1: 10 spots at 8.00, 4 helmets at 2.50.
    c.post("/sessions", json={
        "ramp_id": 1, "date": "2026-12-27", "start_time": "16:00",
        "duration_hours": 2, "capacity": 10, "price_per_skater": 8.0,
        "helmet_stock": 4, "helmet_price": 2.5})
    return c


def book(client, **kw):
    payload = {"session_id": 1, "customer": "Usman", "skaters": 2,
               "helmets": 1}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_and_get_ramp(client):
    ramp = client.get("/ramps/1").get_json()
    assert ramp["name"] == "Main Half-Pipe"
    assert ramp["difficulty"] == "advanced" and ramp["capacity"] == 20
    assert client.get("/ramps/2").get_json()["difficulty"] == "beginner"
    assert len(client.get("/ramps").get_json()["ramps"]) == 2
    resp = client.post("/ramps", json={"name": "Street Course",
                                       "difficulty": "intermediate",
                                       "capacity": 15})
    assert resp.status_code == 201 and resp.get_json()["id"] == 3


def test_ramp_validation_and_duplicate(client):
    base = {"name": "New Ramp", "capacity": 10}
    for bad in ({"name": ""}, {"name": None}, {"difficulty": "extreme"},
                {"capacity": 0}, {"capacity": -1}, {"capacity": 501},
                {"capacity": 2.5}, {"capacity": True}, {"capacity": None}):
        assert client.post("/ramps",
                           json={**base, **bad}).status_code == 400, bad
    dup = client.post("/ramps", json={"name": "main half-pipe",
                                      "capacity": 5})
    assert dup.status_code == 409
    assert client.get("/ramps/99").status_code == 404


def test_create_session_defaults_and_view(client):
    resp = client.post("/sessions", json={
        "ramp_id": 2, "date": "2026-12-28", "start_time": "10:00",
        "price_per_skater": 5})
    assert resp.status_code == 201
    session = resp.get_json()
    assert session["capacity"] == 10  # defaults to ramp capacity
    assert session["duration_hours"] == 2.0
    assert session["helmet_stock"] == 0 and session["helmet_price"] == 0
    assert session["booked"] == 0 and session["spots_left"] == 10
    assert session["helmets_left"] == 0
    assert len(client.get("/sessions").get_json()["sessions"]) == 2
    assert client.get("/sessions/99").status_code == 404


def test_session_validation(client):
    base = {"ramp_id": 1, "date": "2026-12-29", "start_time": "09:00",
            "price_per_skater": 8}
    for bad in ({"ramp_id": "1"}, {"ramp_id": None},
                {"date": "29-12-2026"}, {"date": "2026-02-30"},
                {"date": None}, {"start_time": "9am"},
                {"start_time": "24:00"}, {"start_time": "16:60"},
                {"duration_hours": 0}, {"duration_hours": 13},
                {"capacity": 0}, {"capacity": 21},  # over ramp capacity
                {"capacity": 2.5}, {"price_per_skater": -1},
                {"price_per_skater": None}, {"helmet_stock": -1},
                {"helmet_stock": 1.5}, {"helmet_price": -0.5}):
        assert client.post("/sessions",
                           json={**base, **bad}).status_code == 400, bad
    assert client.post("/sessions",
                       json={**base, "ramp_id": 99}).status_code == 404
    assert len(client.get("/sessions").get_json()["sessions"]) == 1


def test_session_clash_same_ramp_time_409(client):
    clash = client.post("/sessions", json={
        "ramp_id": 1, "date": "2026-12-27", "start_time": "16:00",
        "price_per_skater": 8})
    assert clash.status_code == 409
    # Same time on a different ramp, or same ramp at a new time, is fine.
    assert client.post("/sessions", json={
        "ramp_id": 2, "date": "2026-12-27", "start_time": "16:00",
        "price_per_skater": 5}).status_code == 201
    assert client.post("/sessions", json={
        "ramp_id": 1, "date": "2026-12-27", "start_time": "18:00",
        "price_per_skater": 8}).status_code == 201


def test_booking_total_and_session_view(client):
    resp = book(client, skaters=4, helmets=3)
    assert resp.status_code == 201
    booking = resp.get_json()
    assert booking["total"] == 4 * 8.0 + 3 * 2.5
    assert booking["status"] == "confirmed"
    view = client.get("/sessions/1").get_json()
    assert view["booked"] == 4 and view["spots_left"] == 6
    assert view["helmets_left"] == 1
    assert client.get(f"/bookings/{booking['id']}").get_json() == booking
    assert len(client.get("/bookings").get_json()["bookings"]) == 1


def test_booking_without_helmets_defaults_zero(client):
    resp = client.post("/bookings", json={
        "session_id": 1, "customer": "Pro", "skaters": 1})
    assert resp.status_code == 201
    assert resp.get_json()["helmets"] == 0
    assert resp.get_json()["total"] == 8.0


def test_booking_capacity_409_leaves_session_untouched(client):
    assert book(client, skaters=8, helmets=0).status_code == 201
    resp = book(client, customer="Too Many", skaters=3, helmets=0)
    assert resp.status_code == 409
    assert "2 spots left" in resp.get_json()["error"]
    view = client.get("/sessions/1").get_json()
    assert view["booked"] == 8 and view["spots_left"] == 2
    # Exactly filling the session works; one more does not.
    assert book(client, skaters=2, helmets=0).status_code == 201
    assert book(client, skaters=1, helmets=0).status_code == 409


def test_helmet_stock_409(client):
    assert book(client, skaters=3, helmets=3).status_code == 201
    resp = book(client, customer="Careful", skaters=2, helmets=2)
    assert resp.status_code == 409
    assert "1 helmets left" in resp.get_json()["error"]
    view = client.get("/sessions/1").get_json()
    assert view["booked"] == 3 and view["helmets_left"] == 1
    assert book(client, skaters=2, helmets=1).status_code == 201
    assert client.get("/sessions/1").get_json()["helmets_left"] == 0


def test_booking_validation(client):
    for bad in ({"customer": ""}, {"customer": None},
                {"session_id": "1"}, {"session_id": None},
                {"skaters": 0}, {"skaters": -2}, {"skaters": 1.5},
                {"skaters": True}, {"helmets": -1}, {"helmets": 1.5},
                {"skaters": 2, "helmets": 3}):  # more helmets than skaters
        assert book(client, **bad).status_code == 400, bad
    assert book(client, session_id=99).status_code == 404
    assert client.get("/bookings/99").status_code == 404
    assert client.get("/sessions/1").get_json()["booked"] == 0


def test_cancel_booking_frees_spots_and_helmets(client):
    booking = book(client, skaters=10, helmets=4).get_json()
    assert book(client, skaters=1, helmets=0).status_code == 409
    resp = client.post(f"/bookings/{booking['id']}/cancel")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "cancelled"
    view = client.get("/sessions/1").get_json()
    assert view["spots_left"] == 10 and view["helmets_left"] == 4
    assert book(client, skaters=10, helmets=4).status_code == 201


def test_double_cancel_409_and_unknown_404(client):
    booking = book(client).get_json()
    assert client.post(f"/bookings/{booking['id']}/cancel").status_code == 200
    assert client.post(f"/bookings/{booking['id']}/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404


def test_revenue_endpoint(client):
    book(client, skaters=4, helmets=3)                    # 32 + 7.5
    cancelled = book(client, customer="Nope", skaters=2,
                     helmets=1).get_json()                # excluded
    client.post(f"/bookings/{cancelled['id']}/cancel")
    book(client, customer="Ayesha", skaters=2, helmets=0)  # 16
    revenue = client.get("/revenue").get_json()
    assert revenue["ramps"] == 2 and revenue["sessions"] == 1
    assert revenue["bookings"] == 2
    assert revenue["cancelled_bookings"] == 1
    assert revenue["skaters"] == 6 and revenue["helmets_rented"] == 3
    assert revenue["ticket_revenue"] == 48.0
    assert revenue["helmet_revenue"] == 7.5
    assert revenue["revenue"] == 55.5
    assert client.get("/summary").get_json() == revenue


def test_revenue_empty_and_free_session(client):
    revenue = client.get("/revenue").get_json()
    assert revenue["revenue"] == 0 and revenue["bookings"] == 0
    client.post("/sessions", json={
        "ramp_id": 2, "date": "2026-12-27", "start_time": "12:00",
        "price_per_skater": 0, "helmet_stock": 5, "helmet_price": 0})
    resp = client.post("/bookings", json={
        "session_id": 2, "customer": "Free Day", "skaters": 3,
        "helmets": 3})
    assert resp.status_code == 201 and resp.get_json()["total"] == 0
    assert client.get("/revenue").get_json()["skaters"] == 3


def test_unknown_route_404_and_fresh_app_is_empty():
    fresh = create_app().test_client()
    assert fresh.get("/ramps").get_json() == {"ramps": []}
    assert fresh.get("/nope").status_code == 404
    assert fresh.get("/nope").get_json() == {"error": "not found"}
    assert fresh.post("/bookings", json={}).status_code == 400
