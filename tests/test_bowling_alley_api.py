import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from bowling_alley_api.bowling_alley_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/lanes", json={"number": 1})
    c.post("/lanes", json={"number": 2})
    return c


def book(client, **kw):
    payload = {"lane_id": 1, "customer": "Usman", "date": "2026-12-20",
               "start_hour": 18, "games": 2, "players": 4, "shoe_rentals": 3}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_and_list_lanes(client):
    r = client.get("/lanes")
    assert r.status_code == 200 and len(r.get_json()["lanes"]) == 2


def test_duplicate_lane_number_409(client):
    assert client.post("/lanes", json={"number": 1}).status_code == 409


def test_invalid_lane_400(client):
    assert client.post("/lanes", json={"number": 0}).status_code == 400
    assert client.post("/lanes", json={}).status_code == 400


def test_get_lane_and_404(client):
    assert client.get("/lanes/1").get_json()["number"] == 1
    assert client.get("/lanes/99").status_code == 404


def test_booking_pricing(client):
    r = book(client)
    assert r.status_code == 201
    b = r.get_json()
    assert b["game_cost"] == 48.0 and b["shoe_cost"] == 10.5 and b["total"] == 58.5
    assert b["end_hour"] == 20


def test_booking_defaults_shoes_to_players(client):
    r = client.post("/bookings", json={"lane_id": 1, "customer": "A", "date": "2026-12-20",
                                       "start_hour": 10, "games": 1, "players": 2})
    assert r.get_json()["shoe_rentals"] == 2


def test_time_slot_clash_409(client):
    book(client)
    assert book(client, customer="Ali", start_hour=19, games=1).status_code == 409


def test_adjacent_slot_ok_and_other_lane_ok(client):
    book(client)
    assert book(client, start_hour=20, games=1).status_code == 201
    assert book(client, lane_id=2).status_code == 201


def test_booking_validation(client):
    assert book(client, players=7).status_code == 400
    assert book(client, games=0).status_code == 400
    assert book(client, customer=" ").status_code == 400
    assert book(client, shoe_rentals=9).status_code == 400
    assert book(client, start_hour=23, games=2).status_code == 400


def test_booking_missing_lane_404(client):
    assert book(client, lane_id=99).status_code == 404


def test_cancel_frees_slot(client):
    bid = book(client).get_json()["id"]
    assert client.post(f"/bookings/{bid}/cancel").status_code == 200
    assert book(client, customer="Ali").status_code == 201


def test_double_cancel_409_and_missing_404(client):
    bid = book(client).get_json()["id"]
    client.post(f"/bookings/{bid}/cancel")
    assert client.post(f"/bookings/{bid}/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404
    assert client.get("/bookings/99").status_code == 404


def test_revenue_summary_excludes_cancelled(client):
    book(client)
    bid = book(client, lane_id=2, games=1, players=2, shoe_rentals=0).get_json()["id"]
    client.post(f"/bookings/{bid}/cancel")
    rev = client.get("/revenue").get_json()
    assert rev == {"bookings": 1, "game_revenue": 48.0,
                   "shoe_revenue": 10.5, "total_revenue": 58.5}


def test_list_bookings_filter_by_date(client):
    book(client)
    assert len(client.get("/bookings?date=2026-12-20").get_json()["bookings"]) == 1
    assert len(client.get("/bookings?date=2026-12-21").get_json()["bookings"]) == 0
