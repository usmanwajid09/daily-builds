"""Tests for equestrian_api (suitability, arena clashes, revenue)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from equestrian_api.equestrian_api import create_app


@pytest.fixture()
def client():
    return create_app().test_client()


def add_horse(client, **over):
    body = {"name": "Biscuit", "age_years": 9, "max_rider_weight_kg": 60,
            "level": "beginner", "price_per_hour": 40}
    body.update(over)
    return client.post("/horses", json=body)


def book(client, horse_id, **over):
    body = {"rider_name": "Ayesha", "rider_weight_kg": 50,
            "rider_level": "beginner", "horse_id": horse_id,
            "arena": "Indoor", "date": "2026-12-27", "start_time": "10:00",
            "duration_minutes": 60}
    body.update(over)
    return client.post("/lessons", json=body)


def test_create_and_get_horse(client):
    r = add_horse(client, breed="Welsh pony")
    assert r.status_code == 201
    horse = r.get_json()
    assert horse["name"] == "Biscuit" and horse["id"] == 1
    assert client.get("/horses/1").get_json() == horse
    assert len(client.get("/horses").get_json()["horses"]) == 1


def test_horse_defaults(client):
    r = client.post("/horses", json={"name": "Nutmeg", "age_years": 5,
                                     "max_rider_weight_kg": 70})
    assert r.status_code == 201
    assert r.get_json()["level"] == "beginner"
    assert r.get_json()["price_per_hour"] == 40.0


def test_duplicate_horse_name_409(client):
    assert add_horse(client).status_code == 201
    assert add_horse(client, name="biscuit").status_code == 409


def test_invalid_horse_400(client):
    for over in ({"name": " "}, {"age_years": 0}, {"age_years": "9"},
                 {"max_rider_weight_kg": 10}, {"level": "pro"},
                 {"price_per_hour": 0}, {"breed": 3}):
        assert add_horse(client, **over).status_code == 400, over


def test_unknown_horse_and_route_404(client):
    assert client.get("/horses/99").status_code == 404
    assert book(client, 99).status_code == 404
    assert client.get("/stables").status_code == 404


def test_book_lesson_price_prorated(client):
    hid = add_horse(client).get_json()["id"]
    r = book(client, hid, duration_minutes=90)
    assert r.status_code == 201
    lesson = r.get_json()
    assert lesson["price"] == 60.0 and lesson["status"] == "confirmed"
    assert client.get(f"/lessons/{lesson['id']}").get_json() == lesson


def test_rider_too_heavy_409(client):
    hid = add_horse(client).get_json()["id"]
    assert book(client, hid, rider_weight_kg=60).status_code == 201
    r = book(client, hid, rider_weight_kg=60.1, start_time="12:00")
    assert r.status_code == 409
    assert "too heavy" in r.get_json()["error"]


def test_rider_level_too_low_409(client):
    hid = add_horse(client, name="Tempest", level="advanced",
                    max_rider_weight_kg=90).get_json()["id"]
    assert book(client, hid, rider_level="intermediate").status_code == 409
    assert book(client, hid, rider_level="advanced").status_code == 201


def test_arena_clash_409_but_other_arena_ok(client):
    h1 = add_horse(client).get_json()["id"]
    h2 = add_horse(client, name="Nutmeg").get_json()["id"]
    assert book(client, h1).status_code == 201
    # Same arena, overlapping, different horse -> clash.
    assert book(client, h2, start_time="10:30").status_code == 409
    # Same time, different arena and horse -> fine.
    assert book(client, h2, arena="Outdoor").status_code == 201


def test_horse_double_booked_409(client):
    hid = add_horse(client).get_json()["id"]
    assert book(client, hid).status_code == 201
    r = book(client, hid, arena="Outdoor", start_time="10:45")
    assert r.status_code == 409
    assert "already has a lesson" in r.get_json()["error"]


def test_back_to_back_and_other_day_ok(client):
    hid = add_horse(client).get_json()["id"]
    assert book(client, hid).status_code == 201          # 10:00-11:00
    assert book(client, hid, start_time="11:00").status_code == 201
    assert book(client, hid, date="2026-12-28").status_code == 201


def test_invalid_lesson_400(client):
    hid = add_horse(client).get_json()["id"]
    for over in ({"rider_name": ""}, {"rider_weight_kg": 5},
                 {"rider_level": "pro"}, {"arena": " "},
                 {"date": "27-12-2026"}, {"date": "2026-02-30"},
                 {"start_time": "25:00"}, {"start_time": "10am"},
                 {"duration_minutes": 20}, {"duration_minutes": 300},
                 {"start_time": "23:30", "duration_minutes": 60}):
        assert book(client, hid, **over).status_code == 400, over
    assert client.post("/lessons", json={"rider_name": "X"}).status_code == 400


def test_cancel_frees_slot_and_revenue(client):
    hid = add_horse(client).get_json()["id"]
    lid = book(client, hid).get_json()["id"]
    assert client.post(f"/lessons/{lid}/cancel").get_json()["status"] \
        == "cancelled"
    assert client.post(f"/lessons/{lid}/cancel").status_code == 409
    assert client.post("/lessons/99/cancel").status_code == 404
    # Slot is free again after cancellation.
    assert book(client, hid).status_code == 201
    summary = client.get("/summary").get_json()
    assert summary == {"horses": 1, "lessons": 1, "cancelled_lessons": 1,
                       "lesson_minutes": 60, "revenue": 40.0}


def test_summary_revenue_sums_confirmed_only(client):
    h1 = add_horse(client).get_json()["id"]
    h2 = add_horse(client, name="Tempest", level="advanced",
                   max_rider_weight_kg=90,
                   price_per_hour=60).get_json()["id"]
    book(client, h1, duration_minutes=30)                       # 20
    book(client, h2, rider_level="advanced", arena="Outdoor",
         duration_minutes=120)                                  # 120
    summary = client.get("/summary").get_json()
    assert summary["revenue"] == 140.0
    assert summary["lesson_minutes"] == 150 and summary["horses"] == 2
    assert len(client.get("/lessons").get_json()["lessons"]) == 2
