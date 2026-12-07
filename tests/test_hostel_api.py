"""Tests for the hostel_api Flask app, using Flask's test client."""
import pytest

from hostel_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _room(client, number="Dorm A", beds=6, price=1500):
    resp = client.post("/rooms", json={"room_number": number, "beds": beds,
                                       "price_per_night": price})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _book(client, room_id, bed=1, check_in="2026-12-20", check_out="2026-12-23"):
    return client.post("/bookings", json={"guest_name": "Usman", "room_id": room_id,
                                          "bed_number": bed, "check_in": check_in,
                                          "check_out": check_out})


def test_create_room_with_numbered_beds(client):
    room = _room(client)
    assert room["bed_count"] == 6
    assert [b["bed_number"] for b in room["beds"]] == [1, 2, 3, 4, 5, 6]
    assert client.get(f"/rooms/{room['id']}").get_json() == room
    assert len(client.get("/rooms").get_json()) == 1


def test_room_validation_and_duplicate(client):
    _room(client)
    assert client.post("/rooms", json={"room_number": "dorm a", "beds": 2,
                                       "price_per_night": 100}).status_code == 409
    assert client.post("/rooms", json={"room_number": "", "beds": 2,
                                       "price_per_night": 100}).status_code == 400
    assert client.post("/rooms", json={"room_number": "B", "beds": 0,
                                       "price_per_night": 100}).status_code == 400
    assert client.post("/rooms", json={"room_number": "B", "beds": 2,
                                       "price_per_night": 0}).status_code == 400
    assert client.get("/rooms/99").status_code == 404


def test_booking_nights_and_total(client):
    booking = _book(client, _room(client)["id"])
    assert booking.status_code == 201
    body = booking.get_json()
    assert body["nights"] == 3 and body["total_price"] == 4500.0
    assert body["status"] == "booked"


def test_overlapping_bed_booking_409(client):
    room_id = _room(client)["id"]
    assert _book(client, room_id).status_code == 201
    assert _book(client, room_id, check_in="2026-12-22",
                 check_out="2026-12-25").status_code == 409
    assert _book(client, room_id, check_in="2026-12-18",
                 check_out="2026-12-21").status_code == 409


def test_checkout_day_and_other_bed_free(client):
    room_id = _room(client)["id"]
    assert _book(client, room_id).status_code == 201
    assert _book(client, room_id, check_in="2026-12-23",
                 check_out="2026-12-24").status_code == 201
    assert _book(client, room_id, bed=2).status_code == 201


def test_booking_validation(client):
    room_id = _room(client, beds=2)["id"]
    assert _book(client, room_id, bed=3).status_code == 400
    assert _book(client, room_id, check_out="2026-12-20").status_code == 400
    assert _book(client, room_id, check_in="nope").status_code == 400
    assert _book(client, 99).status_code == 404
    resp = client.post("/bookings", json={"guest_name": " ", "room_id": room_id,
                                          "bed_number": 1, "check_in": "2026-12-20",
                                          "check_out": "2026-12-21"})
    assert resp.status_code == 400


def test_check_in_out_flow(client):
    booking = _book(client, _room(client)["id"]).get_json()
    assert client.post(f"/bookings/{booking['id']}/check-out").status_code == 409
    assert client.post(f"/bookings/{booking['id']}/check-in").get_json()["status"] == "checked_in"
    assert client.post(f"/bookings/{booking['id']}/check-in").status_code == 409
    assert client.post(f"/bookings/{booking['id']}/check-out").get_json()["status"] == "checked_out"


def test_cancel_frees_bed(client):
    room_id = _room(client)["id"]
    booking = _book(client, room_id).get_json()
    assert client.post(f"/bookings/{booking['id']}/cancel").get_json()["status"] == "cancelled"
    assert _book(client, room_id).status_code == 201
    assert client.post("/bookings/99/cancel").status_code == 404


def test_availability(client):
    room_id = _room(client, beds=3)["id"]
    _book(client, room_id, bed=2)
    resp = client.get(f"/rooms/{room_id}/availability"
                      "?check_in=2026-12-21&check_out=2026-12-22")
    assert resp.get_json()["available_beds"] == [1, 3]
    resp = client.get(f"/rooms/{room_id}/availability"
                      "?check_in=2026-12-23&check_out=2026-12-24")
    assert resp.get_json()["available_beds"] == [1, 2, 3]


def test_availability_validation(client):
    room_id = _room(client)["id"]
    assert client.get(f"/rooms/{room_id}/availability").status_code == 400
    assert client.get(f"/rooms/{room_id}/availability"
                      "?check_in=2026-12-22&check_out=2026-12-21").status_code == 400
    assert client.get("/rooms/99/availability"
                      "?check_in=2026-12-21&check_out=2026-12-22").status_code == 404


def test_occupancy(client):
    room_id = _room(client, beds=4)["id"]
    _book(client, room_id, bed=1)
    _book(client, room_id, bed=2)
    occ = client.get("/occupancy?date=2026-12-21").get_json()
    assert occ == {"date": "2026-12-21", "total_beds": 4, "occupied_beds": 2,
                   "available_beds": 2, "occupancy_percent": 50.0}
    assert client.get("/occupancy?date=2026-12-23").get_json()["occupied_beds"] == 0
    assert client.get("/occupancy").status_code == 400


def test_list_bookings_filters(client):
    room_id = _room(client)["id"]
    booking = _book(client, room_id).get_json()
    assert [b["id"] for b in client.get(f"/bookings?room_id={room_id}").get_json()] == [booking["id"]]
    assert client.get("/bookings?status=checked_in").get_json() == []
    assert client.get("/bookings?status=bogus").status_code == 400
    assert client.get("/bookings/99").status_code == 404
