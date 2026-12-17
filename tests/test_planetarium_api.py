import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from planetarium_api.planetarium_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/shows", json={"title": "Journey to Mars", "date": "2026-12-20",
                           "start_hour": 18, "duration_minutes": 45,
                           "seats": 10, "price": 12})
    return c


def book(client, **kw):
    payload = {"show_id": 1, "customer": "Usman", "seats": 4}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_show_and_seats_left(client):
    s = client.get("/shows/1").get_json()
    assert s["seats"] == 10 and s["seats_left"] == 10 and s["end_minutes"] == 18 * 60 + 45


def test_show_validation(client):
    base = {"title": "X", "date": "2026-12-21", "start_hour": 18, "seats": 10}
    assert client.post("/shows", json={**base, "title": ""}).status_code == 400
    assert client.post("/shows", json={**base, "date": "bad"}).status_code == 400
    assert client.post("/shows", json={**base, "start_hour": 24}).status_code == 400
    assert client.post("/shows", json={**base, "start_minute": 60}).status_code == 400
    assert client.post("/shows", json={**base, "seats": 0}).status_code == 400
    assert client.post("/shows", json={**base, "duration_minutes": 5}).status_code == 400
    assert client.post("/shows", json={**base, "price": -1}).status_code == 400
    assert client.get("/shows/99").status_code == 404


def test_show_clash_409(client):
    clash = client.post("/shows", json={"title": "Clash", "date": "2026-12-20",
                                        "start_hour": 18, "start_minute": 30,
                                        "seats": 10})
    assert clash.status_code == 409
    # Back-to-back at 18:45 is fine, as is the same time on another day.
    ok = client.post("/shows", json={"title": "Next", "date": "2026-12-20",
                                     "start_hour": 18, "start_minute": 45,
                                     "seats": 10})
    assert ok.status_code == 201
    other_day = client.post("/shows", json={"title": "Tomorrow",
                                            "date": "2026-12-21",
                                            "start_hour": 18, "seats": 10})
    assert other_day.status_code == 201


def test_show_past_midnight_400(client):
    r = client.post("/shows", json={"title": "Late", "date": "2026-12-21",
                                    "start_hour": 23, "start_minute": 30,
                                    "duration_minutes": 60, "seats": 10})
    assert r.status_code == 400


def test_booking_pricing_and_seats_left(client):
    r = book(client)
    assert r.status_code == 201 and r.get_json()["total"] == 48.0
    assert client.get("/shows/1").get_json()["seats_left"] == 6


def test_booking_full_409(client):
    assert book(client, seats=11).status_code == 409
    assert book(client, seats=10).status_code == 201
    assert book(client, seats=1).status_code == 409


def test_booking_validation(client):
    assert book(client, show_id=99).status_code == 404
    assert book(client, show_id="x").status_code == 400
    assert book(client, customer="").status_code == 400
    assert book(client, seats=0).status_code == 400
    assert client.get("/bookings/99").status_code == 404


def test_booking_cancel_frees_seats(client):
    book(client, seats=10)
    assert book(client, seats=1).status_code == 409
    assert client.post("/bookings/1/cancel").status_code == 200
    assert client.post("/bookings/1/cancel").status_code == 409
    assert book(client, seats=1).status_code == 201


def test_show_cancel_cancels_bookings(client):
    book(client)
    assert client.post("/shows/1/cancel").status_code == 200
    assert client.get("/bookings/1").get_json()["status"] == "cancelled"
    assert book(client).status_code == 409
    assert client.post("/shows/1/cancel").status_code == 409
    assert client.get("/revenue").get_json()["total_revenue"] == 0


def test_cancelled_show_frees_time_slot(client):
    client.post("/shows/1/cancel")
    r = client.post("/shows", json={"title": "Replacement", "date": "2026-12-20",
                                    "start_hour": 18, "seats": 10})
    assert r.status_code == 201


def test_schedule_sorted_and_filtered(client):
    client.post("/shows", json={"title": "Early", "date": "2026-12-20",
                                "start_hour": 10, "seats": 10})
    client.post("/shows", json={"title": "Other Day", "date": "2026-12-21",
                                "start_hour": 10, "seats": 10})
    sched = client.get("/schedule?date=2026-12-20").get_json()["schedule"]
    assert [s["title"] for s in sched] == ["Early", "Journey to Mars"]
    assert client.get("/schedule").status_code == 400
    assert client.get("/schedule?date=bad").status_code == 400


def test_list_shows_by_date(client):
    client.post("/shows", json={"title": "Tomorrow", "date": "2026-12-21",
                                "start_hour": 18, "seats": 10})
    assert len(client.get("/shows").get_json()["shows"]) == 2
    assert len(client.get("/shows?date=2026-12-21").get_json()["shows"]) == 1


def test_revenue(client):
    book(client)
    book(client, seats=2)
    rev = client.get("/revenue").get_json()
    assert rev == {"total_revenue": 72.0, "seats_sold": 6, "bookings": 2}
