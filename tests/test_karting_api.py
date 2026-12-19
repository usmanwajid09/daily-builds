import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from karting_api.karting_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/heats", json={"title": "Morning Sprint", "date": "2026-12-20",
           "start_hour": 10, "duration_minutes": 30, "karts": 10,
           "price_per_driver": 25, "laps": 20})
    c.post("/heats", json={"title": "Junior Heat", "date": "2026-12-20",
           "start_hour": 12, "duration_minutes": 20, "karts": 8,
           "price_per_driver": 18, "min_height_cm": 120, "laps": 12})
    return c


def book(client, **kw):
    payload = {"heat_id": 1, "customer": "Usman", "drivers": 4,
               "shortest_height_cm": 150}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_and_get_heat(client):
    h = client.get("/heats/1").get_json()
    assert h["karts"] == 10 and h["karts_left"] == 10
    assert h["min_height_cm"] == 140 and h["start_minute"] == 0


def test_heat_validation(client):
    base = {"title": "X", "date": "2026-12-21", "start_hour": 10,
            "duration_minutes": 30, "karts": 6, "price_per_driver": 20}
    for bad in ({"title": ""}, {"date": "2026-12-32"}, {"start_hour": 8},
                {"start_minute": 10}, {"duration_minutes": 12},
                {"duration_minutes": 65}, {"karts": 0}, {"karts": True},
                {"price_per_driver": 0}, {"min_height_cm": 90}, {"laps": 2},
                {"start_hour": 21, "start_minute": 45, "duration_minutes": 30}):
        assert client.post("/heats", json={**base, **bad}).status_code == 400, bad
    assert client.get("/heats/99").status_code == 404


def test_track_clash_409(client):
    r = client.post("/heats", json={"title": "Clash", "date": "2026-12-20",
                    "start_hour": 10, "start_minute": 15,
                    "duration_minutes": 30, "karts": 6, "price_per_driver": 20})
    assert r.status_code == 409


def test_back_to_back_heat_ok(client):
    ok = {"title": "Next", "date": "2026-12-20", "start_hour": 10,
          "start_minute": 30, "duration_minutes": 30, "karts": 6,
          "price_per_driver": 20}
    assert client.post("/heats", json=ok).status_code == 201
    assert client.post("/heats", json={**ok, "date": "2026-12-21",
                       "start_hour": 10, "start_minute": 0}).status_code == 201


def test_list_heats_filter(client):
    assert len(client.get("/heats?date=2026-12-20").get_json()["heats"]) == 2
    assert client.get("/heats?date=2026-12-25").get_json()["heats"] == []


def test_booking_total_and_laps(client):
    b = book(client).get_json()
    assert b["total"] == 100.0 and b["driver_laps"] == 80
    assert b["status"] == "confirmed"


def test_booking_validation(client):
    assert book(client, customer="").status_code == 400
    assert book(client, drivers=0).status_code == 400
    assert book(client, heat_id="1").status_code == 400
    assert book(client, heat_id=99).status_code == 404
    assert book(client, shortest_height_cm=None).status_code == 400


def test_min_height_rule(client):
    assert book(client, drivers=1, shortest_height_cm=139).status_code == 400
    assert book(client, drivers=1, shortest_height_cm=140).status_code == 201
    assert book(client, heat_id=2, customer="Ali", drivers=1,
                shortest_height_cm=125).status_code == 201


def test_booking_over_capacity_409(client):
    assert book(client, drivers=11).status_code == 409
    book(client, drivers=10)
    assert book(client, customer="Ali", drivers=1).status_code == 409


def test_duplicate_booking_409(client):
    book(client)
    assert book(client, customer="USMAN", drivers=1).status_code == 409


def test_cancel_frees_karts(client):
    book(client, drivers=10)
    assert client.post("/bookings/1/cancel").get_json()["status"] == "cancelled"
    assert book(client, customer="Ali", drivers=10).status_code == 201


def test_cancel_errors(client):
    book(client)
    client.post("/bookings/1/cancel")
    assert client.post("/bookings/1/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404
    assert client.get("/bookings/99").status_code == 404


def test_revenue(client):
    book(client)
    book(client, heat_id=2, customer="Ali", drivers=2, shortest_height_cm=130)
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 136.0 and rev["drivers"] == 6
    assert rev["driver_laps"] == 104 and rev["by_heat"] == {"1": 100.0, "2": 36.0}


def test_revenue_excludes_cancelled(client):
    book(client)
    client.post("/bookings/1/cancel")
    assert client.get("/revenue").get_json()["total_revenue"] == 0
