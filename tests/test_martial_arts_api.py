"""Tests for martial_arts_api."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from martial_arts_api.martial_arts_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/classes", json={"title": "Karate Fundamentals",
           "instructor": "Sensei Akira", "discipline": "karate",
           "date": "2026-12-21", "start_hour": 17, "duration_hours": 2,
           "capacity": 20, "price": 25})
    c.post("/classes", json={"title": "BJJ Advanced",
           "instructor": "Coach Maria", "discipline": "bjj",
           "date": "2026-12-21", "start_hour": 19, "duration_hours": 2,
           "capacity": 12, "price": 40, "min_belt": "blue"})
    return c


def book(client, **kw):
    payload = {"class_id": 1, "student": "Usman", "spots": 2, "belt": "yellow"}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_and_get_class(client):
    c = client.get("/classes/1").get_json()
    assert c["capacity"] == 20 and c["spots_left"] == 20
    assert c["min_belt"] == "white" and c["discipline"] == "karate"


def test_class_validation(client):
    base = {"title": "X", "instructor": "Jo", "discipline": "judo",
            "date": "2026-12-22", "start_hour": 10, "duration_hours": 2,
            "capacity": 10, "price": 20}
    for bad in ({"title": ""}, {"instructor": " "}, {"discipline": "sumo"},
                {"date": "22/12/2026"}, {"date": "2026-02-30"},
                {"capacity": 0}, {"capacity": 41}, {"capacity": True},
                {"price": 0}, {"price": -5}, {"min_belt": "pink"},
                {"duration_hours": 5}, {"start_hour": 22, "duration_hours": 2}):
        assert client.post("/classes", json={**base, **bad}).status_code == 400, bad
    assert client.get("/classes/99").status_code == 404


def test_mat_clash_409(client):
    r = client.post("/classes", json={"title": "Clash", "instructor": "Omar",
                    "discipline": "judo", "date": "2026-12-21", "start_hour": 18,
                    "duration_hours": 1, "capacity": 10, "price": 20})
    assert r.status_code == 409
    ok = {"title": "Morning Judo", "instructor": "Omar", "discipline": "judo",
          "date": "2026-12-21", "start_hour": 9, "duration_hours": 2,
          "capacity": 10, "price": 20}
    assert client.post("/classes", json=ok).status_code == 201


def test_list_classes_filter(client):
    titles = [c["title"] for c in
              client.get("/classes?discipline=BJJ").get_json()["classes"]]
    assert titles == ["BJJ Advanced"]
    assert len(client.get("/classes?date=2026-12-21").get_json()["classes"]) == 2
    assert len(client.get("/classes?min_belt=blue").get_json()["classes"]) == 1


def test_booking_total(client):
    b = book(client).get_json()
    assert b["total"] == 50.0 and b["spots"] == 2 and b["status"] == "confirmed"


def test_booking_validation(client):
    assert book(client, student="").status_code == 400
    assert book(client, spots=0).status_code == 400
    assert book(client, spots=True).status_code == 400
    assert book(client, class_id="1").status_code == 400
    assert book(client, class_id=99).status_code == 404
    assert book(client, belt="pink").status_code == 400


def test_min_belt_enforced(client):
    assert book(client, class_id=2, belt="white").status_code == 400
    assert book(client, class_id=2, belt="green").status_code == 400
    assert book(client, class_id=2, belt="blue").status_code == 201
    assert book(client, class_id=2, student="Ali", belt="black").status_code == 201


def test_booking_over_capacity_409(client):
    assert book(client, spots=21).status_code == 409
    book(client, spots=20)
    assert book(client, student="Ali", spots=1).status_code == 409


def test_duplicate_booking_409(client):
    book(client)
    assert book(client, student="usman", spots=1).status_code == 409
    assert book(client, class_id=2, spots=1, belt="brown").status_code == 201


def test_cancel_frees_spots(client):
    book(client, spots=20)
    assert client.post("/bookings/1/cancel").get_json()["status"] == "cancelled"
    assert book(client, student="Ali", spots=20).status_code == 201


def test_cancel_errors(client):
    book(client)
    client.post("/bookings/1/cancel")
    assert client.post("/bookings/1/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404
    assert client.get("/bookings/99").status_code == 404


def test_class_view_counts(client):
    book(client)
    c = client.get("/classes/1").get_json()
    assert c["spots_taken"] == 2 and c["spots_left"] == 18


def test_revenue_and_summary(client):
    book(client)
    book(client, class_id=2, student="Ali", spots=1, belt="brown")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 90.0 and rev["spots_sold"] == 3
    assert rev["by_class"] == {"1": 50.0, "2": 40.0}
    assert rev["by_discipline"] == {"karate": 50.0, "bjj": 40.0}
    assert client.get("/summary").get_json() == rev


def test_revenue_excludes_cancelled(client):
    book(client)
    client.post("/bookings/1/cancel")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 0 and rev["bookings"] == 0


def test_bookings_list_filter(client):
    book(client)
    book(client, class_id=2, student="Ali", spots=1, belt="brown")
    items = client.get("/bookings?class_id=2").get_json()["bookings"]
    assert len(items) == 1 and items[0]["student"] == "Ali"
