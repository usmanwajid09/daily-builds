import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from surf_school_api.surf_school_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/lessons", json={"title": "First Waves", "instructor": "Kai",
           "date": "2026-12-20", "start_hour": 9, "duration_hours": 2,
           "capacity": 8, "price": 60})
    c.post("/lessons", json={"title": "Reef Break", "instructor": "Kai",
           "date": "2026-12-20", "start_hour": 14, "duration_hours": 3,
           "capacity": 6, "price": 90, "level": "advanced", "min_age": 14})
    return c


def book(client, **kw):
    payload = {"lesson_id": 1, "customer": "Usman", "seats": 2,
               "youngest_age": 12, "wetsuit_count": 2}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_and_get_lesson(client):
    lesson = client.get("/lessons/1").get_json()
    assert lesson["capacity"] == 8 and lesson["seats_left"] == 8
    assert lesson["min_age"] == 8 and lesson["board_included"] is True


def test_lesson_validation(client):
    base = {"title": "X", "instructor": "Jo", "date": "2026-12-21",
            "start_hour": 10, "duration_hours": 2, "capacity": 4, "price": 50}
    for bad in ({"title": ""}, {"date": "2026-13-01"}, {"capacity": 0},
                {"capacity": True}, {"price": 0}, {"level": "pro"},
                {"min_age": 3}, {"duration_hours": 7}):
        assert client.post("/lessons", json={**base, **bad}).status_code == 400, bad
    assert client.get("/lessons/99").status_code == 404


def test_daylight_rule(client):
    base = {"title": "Dawn", "instructor": "Jo", "date": "2026-12-21",
            "duration_hours": 2, "capacity": 4, "price": 50}
    assert client.post("/lessons", json={**base, "start_hour": 5}).status_code == 400
    assert client.post("/lessons", json={**base, "start_hour": 18}).status_code == 400
    assert client.post("/lessons", json={**base, "start_hour": 17}).status_code == 201


def test_instructor_clash_409(client):
    r = client.post("/lessons", json={"title": "Clash", "instructor": "kai",
                    "date": "2026-12-20", "start_hour": 10, "duration_hours": 2,
                    "capacity": 4, "price": 50})
    assert r.status_code == 409
    ok = {"title": "Next", "instructor": "Kai", "date": "2026-12-20",
          "start_hour": 11, "duration_hours": 2, "capacity": 4, "price": 50}
    assert client.post("/lessons", json=ok).status_code == 201


def test_list_lessons_filter(client):
    titles = [x["title"] for x in
              client.get("/lessons?level=advanced").get_json()["lessons"]]
    assert titles == ["Reef Break"]


def test_booking_total_with_wetsuits(client):
    b = book(client).get_json()
    assert b["total"] == 136.0 and b["status"] == "confirmed"


def test_booking_validation(client):
    assert book(client, customer="").status_code == 400
    assert book(client, seats=0).status_code == 400
    assert book(client, lesson_id="1").status_code == 400
    assert book(client, lesson_id=99).status_code == 404
    assert book(client, youngest_age=None).status_code == 400
    assert book(client, wetsuit_count=3).status_code == 400
    assert book(client, wetsuit_count=-1).status_code == 400


def test_min_age_rule(client):
    assert book(client, lesson_id=2, seats=1, wetsuit_count=0,
                youngest_age=10).status_code == 400
    assert book(client, lesson_id=2, seats=1, wetsuit_count=0,
                youngest_age=14).status_code == 201


def test_booking_over_capacity_409(client):
    assert book(client, seats=9, wetsuit_count=0).status_code == 409
    book(client, seats=8, wetsuit_count=0)
    assert book(client, customer="Ali", seats=1, wetsuit_count=0).status_code == 409


def test_duplicate_booking_409(client):
    book(client)
    assert book(client, customer="USMAN", seats=1, wetsuit_count=0).status_code == 409


def test_cancel_frees_seats(client):
    book(client, seats=8, wetsuit_count=0)
    assert client.post("/bookings/1/cancel").get_json()["status"] == "cancelled"
    assert book(client, customer="Ali", seats=8, wetsuit_count=0).status_code == 201


def test_cancel_errors(client):
    book(client)
    client.post("/bookings/1/cancel")
    assert client.post("/bookings/1/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404
    assert client.get("/bookings/99").status_code == 404


def test_revenue(client):
    book(client)
    book(client, lesson_id=2, customer="Ali", seats=1, youngest_age=20,
         wetsuit_count=0)
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 226.0 and rev["students"] == 3
    assert rev["wetsuit_rentals"] == 2 and rev["by_lesson"] == {"1": 136.0, "2": 90.0}


def test_revenue_excludes_cancelled(client):
    book(client)
    client.post("/bookings/1/cancel")
    assert client.get("/revenue").get_json()["total_revenue"] == 0
