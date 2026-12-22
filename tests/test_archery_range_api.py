"""Tests for archery_range_api."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from archery_range_api.archery_range_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/bows", json={"draw_weight": 25, "quantity": 1})
    c.post("/lanes", json={"name": "Lane 1", "price_per_hour": 12, "max_distance_m": 30})
    c.post("/lanes", json={"name": "Lane 2", "price_per_hour": 18, "max_distance_m": 70})
    return c


def book(client, **kw):
    payload = {"lane_id": 1, "archer": "Usman", "date": "2026-12-21",
               "start_hour": 10, "duration_hours": 2, "experience": "beginner",
               "instructor": "Coach Sara", "bow_draw_weight": 25}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_and_get_lane(client):
    lane = client.get("/lanes/1").get_json()
    assert lane["name"] == "Lane 1" and lane["bookings"] == 0
    assert len(client.get("/lanes").get_json()["lanes"]) == 2
    assert client.get("/lanes/99").status_code == 404


def test_lane_validation(client):
    assert client.post("/lanes", json={"name": "", "price_per_hour": 10}).status_code == 400
    assert client.post("/lanes", json={"name": "X", "price_per_hour": 0}).status_code == 400
    assert client.post("/lanes", json={"name": "X", "price_per_hour": True}).status_code == 400
    assert client.post("/lanes", json={"name": "X", "price_per_hour": 10,
                                       "max_distance_m": 5}).status_code == 400
    assert client.post("/lanes", json={"name": "lane 1",
                                       "price_per_hour": 10}).status_code == 409


def test_bow_stock(client):
    assert client.post("/bows", json={"draw_weight": 25, "quantity": 2}).get_json()["stock"] == 3
    assert client.post("/bows", json={"draw_weight": 22, "quantity": 1}).status_code == 400
    assert client.post("/bows", json={"draw_weight": True, "quantity": 1}).status_code == 400
    assert client.post("/bows", json={"draw_weight": 30, "quantity": 0}).status_code == 400


def test_booking_total(client):
    b = book(client).get_json()
    assert b["total"] == 62.0 and b["status"] == "confirmed"  # 24 + 8 + 30
    assert client.get("/lanes/1").get_json()["bookings"] == 1


def test_booking_validation(client):
    for bad in ({"archer": ""}, {"date": "21/12/2026"}, {"date": "2026-02-30"},
                {"duration_hours": 4}, {"duration_hours": True},
                {"start_hour": 22, "duration_hours": 2},
                {"experience": "pro"}, {"bow_draw_weight": 22},
                {"instructor": " "}):
        assert book(client, **bad).status_code == 400, bad
    assert book(client, lane_id="1").status_code == 400
    assert book(client, lane_id=99).status_code == 404


def test_beginner_requires_instructor(client):
    assert book(client, instructor=None).status_code == 400
    payload = {"lane_id": 1, "archer": "Usman", "date": "2026-12-21",
               "start_hour": 10, "duration_hours": 1}
    assert client.post("/bookings", json=payload).status_code == 400  # default beginner
    assert book(client, experience="intermediate", instructor=None).status_code == 201


def test_lane_clash_409(client):
    book(client)
    assert book(client, archer="Ali", start_hour=11, duration_hours=1,
                experience="advanced", instructor=None,
                bow_draw_weight=None).status_code == 409
    # Back-to-back and another lane at the same time are fine.
    assert book(client, archer="Ali", start_hour=12, duration_hours=1,
                experience="advanced", instructor=None,
                bow_draw_weight=None).status_code == 201
    assert book(client, lane_id=2, archer="Ali", experience="advanced",
                instructor=None, bow_draw_weight=None).status_code == 201


def test_bow_stock_409(client):
    book(client)  # the only 25lb bow is out 10:00-12:00
    assert book(client, lane_id=2, archer="Ali").status_code == 409
    assert book(client, lane_id=2, archer="Ali", start_hour=12,
                duration_hours=1).status_code == 201
    # A weight with no stock at all also conflicts.
    assert book(client, lane_id=2, archer="Bilal", start_hour=14,
                duration_hours=1, bow_draw_weight=40).status_code == 409


def test_advanced_no_extras_total(client):
    b = book(client, lane_id=2, experience="advanced", instructor=None,
             bow_draw_weight=None, duration_hours=1).get_json()
    assert b["total"] == 18.0 and b["instructor"] is None


def test_cancel_frees_lane_and_bow(client):
    book(client)
    assert client.post("/bookings/1/cancel").get_json()["status"] == "cancelled"
    assert book(client, archer="Ali").status_code == 201


def test_cancel_errors(client):
    book(client)
    client.post("/bookings/1/cancel")
    assert client.post("/bookings/1/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404
    assert client.get("/bookings/99").status_code == 404


def test_bookings_list_filter(client):
    book(client)
    book(client, lane_id=2, archer="Ali", experience="advanced",
         instructor=None, bow_draw_weight=None, date="2026-12-22")
    assert len(client.get("/bookings?lane_id=2").get_json()["bookings"]) == 1
    assert len(client.get("/bookings?date=2026-12-21").get_json()["bookings"]) == 1


def test_revenue_and_summary(client):
    book(client)
    book(client, lane_id=2, archer="Ali", experience="advanced",
         instructor=None, bow_draw_weight=None, duration_hours=1)
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 80.0 and rev["bookings"] == 2
    assert rev["bow_rental_revenue"] == 8.0 and rev["instructor_revenue"] == 30.0
    assert rev["by_lane"] == {"1": 62.0, "2": 18.0}
    assert rev["by_experience"] == {"beginner": 62.0, "advanced": 18.0}
    assert client.get("/summary").get_json() == rev


def test_revenue_excludes_cancelled(client):
    book(client)
    client.post("/bookings/1/cancel")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 0 and rev["bookings"] == 0
