"""Tests for diving_school_api (cert/depth rules, gear stock, revenue)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from diving_school_api.diving_school_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    # course 1: Open Water course, 18 m, capacity 2
    c.post("/courses", json={"name": "Open Water Diver", "max_depth_m": 18,
                             "price": 350, "capacity": 2})
    # dive 1: 30 m wreck, advanced required, capacity 2
    c.post("/dives", json={"site": "Wreck", "date": "2026-12-28",
                           "max_depth_m": 30, "price": 120, "capacity": 2,
                           "required_certification": "advanced"})
    # dive 2: 12 m reef, no certification needed, capacity 1
    c.post("/dives", json={"site": "Reef", "date": "2026-12-29",
                           "max_depth_m": 12, "price": 60, "capacity": 1})
    # gear 1: BCD x2 @15, gear 2: regulator x1 @20
    c.post("/gear", json={"name": "BCD", "rental_price": 15, "stock": 2})
    c.post("/gear", json={"name": "Regulator", "rental_price": 20,
                          "stock": 1})
    return c


def test_create_and_get_course_and_dive(client):
    course = client.get("/courses/1").get_json()
    assert course["name"] == "Open Water Diver"
    assert course["required_certification"] == "none"  # default
    assert course["booked"] == 0 and course["spots_left"] == 2
    dive = client.get("/dives/1").get_json()
    assert dive["site"] == "Wreck" and dive["max_depth_m"] == 30.0
    assert len(client.get("/courses").get_json()["courses"]) == 1
    assert len(client.get("/dives").get_json()["dives"]) == 2
    resp = client.post("/courses", json={
        "name": "Rescue Diver", "max_depth_m": 40, "price": 400,
        "required_certification": "advanced"})
    assert resp.status_code == 201
    assert resp.get_json()["capacity"] == 8  # default


def test_course_validation(client):
    base = {"name": "X", "max_depth_m": 18, "price": 100}
    for bad in ({"name": ""}, {"name": None}, {"max_depth_m": 0},
                {"max_depth_m": 41}, {"max_depth_m": "18"},
                {"price": 0}, {"price": -5}, {"capacity": 0},
                {"capacity": 1.5}, {"capacity": True},
                {"required_certification": "master"}):
        assert client.post("/courses",
                           json={**base, **bad}).status_code == 400, bad


def test_dive_validation_and_duplicates(client):
    base = {"site": "Cave", "date": "2027-01-05", "max_depth_m": 20,
            "price": 90}
    for bad in ({"site": " "}, {"date": "05-01-2027"}, {"date": "2027-02-30"},
                {"date": None}, {"max_depth_m": 45}):
        assert client.post("/dives",
                           json={**base, **bad}).status_code == 400, bad
    assert client.post("/dives", json={**base, "site": "wreck"}
                       ).status_code == 409
    assert client.post("/courses", json={
        "name": "open water diver", "max_depth_m": 18, "price": 1}
    ).status_code == 409


def test_gear_crud_and_validation(client):
    assert client.get("/gear/1").get_json()["stock"] == 2
    assert len(client.get("/gear").get_json()["gear"]) == 2
    base = {"name": "Wetsuit", "rental_price": 10, "stock": 5}
    for bad in ({"name": ""}, {"rental_price": 0}, {"rental_price": "10"},
                {"stock": -1}, {"stock": 2.5}, {"stock": True}):
        assert client.post("/gear",
                           json={**base, **bad}).status_code == 400, bad
    assert client.post("/gear", json={**base, "name": "bcd"}
                       ).status_code == 409
    resp = client.post("/gear", json={"name": "Fins", "rental_price": 5})
    assert resp.status_code == 201 and resp.get_json()["stock"] == 0


def test_booking_course_with_gear(client):
    resp = client.post("/bookings", json={
        "customer": "Usman", "certification": "open_water", "course_id": 1,
        "gear": [{"gear_id": 1, "quantity": 1},
                 {"gear_id": 2, "quantity": 1}]})
    assert resp.status_code == 201
    booking = resp.get_json()
    assert booking["total"] == 385.0  # 350 + 15 + 20
    assert booking["gear_total"] == 35.0
    assert booking["status"] == "confirmed" and booking["dive_id"] is None
    assert client.get("/gear/1").get_json()["stock"] == 1
    assert client.get("/gear/2").get_json()["stock"] == 0
    assert client.get("/courses/1").get_json()["spots_left"] == 1
    assert client.get(f"/bookings/{booking['id']}").status_code == 200


def test_booking_defaults_for_beginner(client):
    # No certification field -> "none", fine for the 12 m reef dive.
    resp = client.post("/bookings", json={"customer": "Ayesha",
                                          "dive_id": 2})
    assert resp.status_code == 201
    assert resp.get_json()["certification"] == "none"
    assert resp.get_json()["total"] == 60.0
    assert resp.get_json()["gear"] == []


def test_required_certification_enforced(client):
    resp = client.post("/bookings", json={
        "customer": "Usman", "certification": "open_water", "dive_id": 1})
    assert resp.status_code == 409
    assert "advanced" in resp.get_json()["error"]
    ok = client.post("/bookings", json={
        "customer": "Usman", "certification": "rescue", "dive_id": 1})
    assert ok.status_code == 201  # higher than required is fine


def test_depth_limit_enforced_even_if_requirement_low(client):
    # A 25 m dive that only *requires* open_water: the 18 m legal
    # limit for that certification must still block the booking.
    deep = client.post("/dives", json={
        "site": "Wall", "date": "2027-01-06", "max_depth_m": 25,
        "price": 80, "required_certification": "open_water"}).get_json()
    resp = client.post("/bookings", json={
        "customer": "Usman", "certification": "open_water",
        "dive_id": deep["id"]})
    assert resp.status_code == 409
    assert "18" in resp.get_json()["error"]
    assert client.post("/bookings", json={
        "customer": "Usman", "certification": "advanced",
        "dive_id": deep["id"]}).status_code == 201
    # Uncertified divers are capped at 12 m.
    assert client.post("/bookings", json={
        "customer": "Bilal", "certification": "none",
        "course_id": 1}).status_code == 409  # course goes to 18 m


def test_capacity_full(client):
    assert client.post("/bookings", json={
        "customer": "A", "dive_id": 2}).status_code == 201  # capacity 1
    resp = client.post("/bookings", json={"customer": "B", "dive_id": 2})
    assert resp.status_code == 409
    assert "fully booked" in resp.get_json()["error"]


def test_gear_shortage_changes_nothing(client):
    resp = client.post("/bookings", json={
        "customer": "Usman", "certification": "advanced", "dive_id": 1,
        "gear": [{"gear_id": 1, "quantity": 1},
                 {"gear_id": 2, "quantity": 5}]})  # only 1 regulator
    assert resp.status_code == 409
    assert client.get("/gear/1").get_json()["stock"] == 2  # untouched
    assert client.get("/gear/2").get_json()["stock"] == 1
    assert client.get("/bookings").get_json()["bookings"] == []


def test_duplicate_gear_entries_are_merged(client):
    resp = client.post("/bookings", json={
        "customer": "Usman", "certification": "advanced", "dive_id": 1,
        "gear": [{"gear_id": 1}, {"gear_id": 1, "quantity": 1}]})
    assert resp.status_code == 201
    assert resp.get_json()["gear"][0]["quantity"] == 2
    assert resp.get_json()["gear_total"] == 30.0
    assert client.get("/gear/1").get_json()["stock"] == 0


def test_booking_validation_and_unknown_ids(client):
    cases = [
        ({"customer": "", "dive_id": 2}, 400),
        ({"customer": "X"}, 400),                              # neither id
        ({"customer": "X", "course_id": 1, "dive_id": 2}, 400),  # both
        ({"customer": "X", "course_id": "1"}, 400),
        ({"customer": "X", "certification": "pro", "dive_id": 2}, 400),
        ({"customer": "X", "dive_id": 2, "gear": "BCD"}, 400),
        ({"customer": "X", "dive_id": 2,
          "gear": [{"gear_id": 1, "quantity": 0}]}, 400),
        ({"customer": "X", "dive_id": 2,
          "gear": [{"gear_id": 1, "quantity": True}]}, 400),
        ({"customer": "X", "dive_id": 2, "gear": [{"quantity": 1}]}, 400),
        ({"customer": "X", "course_id": 99}, 404),
        ({"customer": "X", "dive_id": 99}, 404),
        ({"customer": "X", "dive_id": 2, "gear": [{"gear_id": 99}]}, 404),
    ]
    for payload, expected in cases:
        resp = client.post("/bookings", json=payload)
        assert resp.status_code == expected, payload
        assert "error" in resp.get_json()


def test_duplicate_booking_rejected(client):
    payload = {"customer": "Usman", "certification": "advanced",
               "dive_id": 1}
    assert client.post("/bookings", json=payload).status_code == 201
    assert client.post("/bookings", json={
        **payload, "customer": "usman"}).status_code == 409
    assert client.post("/bookings", json={
        **payload, "customer": "Hamza"}).status_code == 201


def test_cancel_restocks_and_frees_spot(client):
    booking = client.post("/bookings", json={
        "customer": "A", "dive_id": 2,
        "gear": [{"gear_id": 1, "quantity": 2}]}).get_json()
    assert client.get("/gear/1").get_json()["stock"] == 0
    cancelled = client.post(f"/bookings/{booking['id']}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.get_json()["status"] == "cancelled"
    assert client.get("/gear/1").get_json()["stock"] == 2
    # The freed reef spot (capacity 1) can be booked again, even by A.
    assert client.post("/bookings", json={
        "customer": "A", "dive_id": 2}).status_code == 201
    assert client.post(
        f"/bookings/{booking['id']}/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404


def test_summary_revenue_split(client):
    client.post("/bookings", json={
        "customer": "Usman", "certification": "advanced", "dive_id": 1,
        "gear": [{"gear_id": 1, "quantity": 2}]})          # 120 + 30
    gone = client.post("/bookings", json={
        "customer": "Hamza", "dive_id": 2,
        "gear": [{"gear_id": 2, "quantity": 1}]}).get_json()  # 60 + 20
    client.post(f"/bookings/{gone['id']}/cancel")          # excluded
    summary = client.get("/summary").get_json()
    assert summary["courses"] == 1 and summary["dives"] == 2
    assert summary["bookings"] == 1
    assert summary["cancelled_bookings"] == 1
    assert summary["revenue"] == 150.0
    assert summary["activity_revenue"] == 120.0
    assert summary["gear_revenue"] == 30.0
    assert summary["gear_items_rented"] == 2
    assert summary["gear_in_stock"] == 1  # regulator returned


def test_unknown_routes_and_ids_are_json_404(client):
    for path in ("/courses/99", "/dives/99", "/gear/99", "/bookings/99",
                 "/sharks"):
        resp = client.get(path)
        assert resp.status_code == 404, path
        assert resp.get_json() == {"error": "not found"} or \
            "error" in resp.get_json()
