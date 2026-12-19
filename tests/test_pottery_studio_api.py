import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from pottery_studio_api.pottery_studio_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/workshops", json={"title": "Wheel Basics", "instructor": "Maya",
           "date": "2026-12-20", "start_hour": 10, "duration_hours": 3,
           "wheels": 8, "price": 45})
    c.post("/workshops", json={"title": "Glazing Night", "instructor": "Maya",
           "date": "2026-12-20", "start_hour": 18, "duration_hours": 2,
           "wheels": 6, "price": 30, "level": "intermediate"})
    return c


def book(client, **kw):
    payload = {"workshop_id": 1, "customer": "Usman", "seats": 2}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_and_get_workshop(client):
    w = client.get("/workshops/1").get_json()
    assert w["wheels"] == 8 and w["price"] == 45.0 and w["seats_left"] == 8
    assert w["level"] == "beginner" and w["clay_kg_per_person"] == 1.5


def test_workshop_validation(client):
    base = {"title": "X", "instructor": "Jo", "date": "2026-12-21",
            "start_hour": 10, "duration_hours": 2, "wheels": 4, "price": 20}
    for bad in ({"title": ""}, {"instructor": " "}, {"date": "21-12-2026"},
                {"start_hour": 24}, {"duration_hours": 0}, {"wheels": 0},
                {"wheels": True}, {"price": -1}, {"level": "expert"},
                {"clay_kg_per_person": 0}, {"start_hour": 21, "duration_hours": 2}):
        assert client.post("/workshops", json={**base, **bad}).status_code == 400, bad
    assert client.get("/workshops/99").status_code == 404


def test_instructor_clash_409(client):
    r = client.post("/workshops", json={"title": "Clash", "instructor": "maya",
                    "date": "2026-12-20", "start_hour": 12, "duration_hours": 2,
                    "wheels": 4, "price": 20})
    assert r.status_code == 409


def test_back_to_back_and_other_instructor_ok(client):
    ok = {"title": "Next", "instructor": "Maya", "date": "2026-12-20",
          "start_hour": 13, "duration_hours": 2, "wheels": 4, "price": 20}
    assert client.post("/workshops", json=ok).status_code == 201
    assert client.post("/workshops", json={**ok, "instructor": "Jo",
                       "start_hour": 10}).status_code == 201


def test_list_workshops_filter(client):
    titles = [w["title"] for w in
              client.get("/workshops?level=intermediate").get_json()["workshops"]]
    assert titles == ["Glazing Night"]
    assert len(client.get("/workshops?date=2026-12-20").get_json()["workshops"]) == 2


def test_booking_total_and_clay(client):
    b = book(client).get_json()
    assert b["total"] == 90.0 and b["clay_kg"] == 3.0 and b["status"] == "confirmed"


def test_booking_validation(client):
    assert book(client, customer="").status_code == 400
    assert book(client, seats=0).status_code == 400
    assert book(client, workshop_id="1").status_code == 400
    assert book(client, workshop_id=99).status_code == 404


def test_booking_over_capacity_409(client):
    assert book(client, seats=9).status_code == 409
    book(client, seats=8)
    assert book(client, customer="Ali", seats=1).status_code == 409


def test_duplicate_booking_409(client):
    book(client)
    assert book(client, customer="usman", seats=1).status_code == 409
    assert book(client, workshop_id=2, seats=1).status_code == 201


def test_cancel_frees_wheels(client):
    book(client, seats=8)
    assert client.post("/bookings/1/cancel").get_json()["status"] == "cancelled"
    assert book(client, customer="Ali", seats=8).status_code == 201


def test_cancel_errors(client):
    book(client)
    client.post("/bookings/1/cancel")
    assert client.post("/bookings/1/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404
    assert client.get("/bookings/99").status_code == 404


def test_workshop_view_counts(client):
    book(client)
    w = client.get("/workshops/1").get_json()
    assert w["seats_taken"] == 2 and w["seats_left"] == 6


def test_revenue(client):
    book(client)
    book(client, workshop_id=2, customer="Ali", seats=3)
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 180.0 and rev["seats_sold"] == 5
    assert rev["clay_kg_total"] == 7.5 and rev["by_workshop"] == {"1": 90.0, "2": 90.0}


def test_revenue_excludes_cancelled(client):
    book(client)
    client.post("/bookings/1/cancel")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 0 and rev["bookings"] == 0
