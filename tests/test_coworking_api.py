"""Tests for coworking_api, using Flask's test client."""
import pytest

from coworking_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _space(client, name="Room A", **over):
    resp = client.post("/spaces", json={"name": name, **over})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _booking(client, sid, **over):
    payload = {"space_id": sid, "member_name": "Usman", "date": "2026-12-10",
               "start_time": "09:00", "end_time": "11:00", **over}
    return client.post("/bookings", json=payload)


def test_create_space_defaults(client):
    assert _space(client, name="Desk 1") == {
        "id": 1, "name": "Desk 1", "kind": "desk", "capacity": 1}
    room = _space(client, kind="room")
    assert room["capacity"] == 4
    assert client.get(f"/spaces/{room['id']}").get_json() == room


def test_space_validation_and_duplicate(client):
    for payload in ({}, {"name": " "}, {"name": "A", "kind": "office"},
                    {"name": "A", "capacity": 0}, {"name": "A", "capacity": "4"}):
        assert client.post("/spaces", json=payload).status_code == 400, payload
    assert client.post("/spaces", json="nope").status_code == 400
    _space(client)
    assert client.post("/spaces", json={"name": "room a"}).status_code == 409


def test_missing_space_and_booking_404(client):
    assert client.get("/spaces/99").status_code == 404
    assert client.get("/bookings/99").status_code == 404
    assert client.get("/spaces/99/availability?date=2026-12-10").status_code == 404


def test_book_space(client):
    room = _space(client, kind="room", capacity=6)
    resp = _booking(client, room["id"], attendees=4)
    assert resp.status_code == 201
    booking = resp.get_json()
    assert booking["status"] == "active" and booking["attendees"] == 4
    assert client.get(f"/bookings/{booking['id']}").get_json() == booking


def test_booking_validation(client):
    room = _space(client, kind="room", capacity=6)
    for over in ({"member_name": ""}, {"date": "10-12-2026"}, {"start_time": "9am"},
                 {"end_time": "09:00"}, {"start_time": "11:00", "end_time": "10:00"},
                 {"attendees": 0}, {"space_id": "1"}):
        assert _booking(client, room["id"], **over).status_code == 400, over
    assert client.post("/bookings", json="nope").status_code == 400


def test_booking_unknown_space_404(client):
    assert _booking(client, 99).status_code == 404


def test_overlap_conflict(client):
    room = _space(client, kind="room", capacity=6)
    assert _booking(client, room["id"]).status_code == 201
    assert _booking(client, room["id"], member_name="Hamza",
                    start_time="10:00", end_time="12:00").status_code == 409


def test_adjacent_and_other_space_allowed(client):
    room = _space(client, kind="room", capacity=6)
    other = _space(client, name="Room B", kind="room", capacity=6)
    assert _booking(client, room["id"]).status_code == 201
    assert _booking(client, room["id"], start_time="11:00",
                    end_time="12:00").status_code == 201
    assert _booking(client, other["id"]).status_code == 201
    assert _booking(client, room["id"], date="2026-12-11").status_code == 201


def test_capacity_exceeded_409(client):
    room = _space(client, kind="room", capacity=4)
    assert _booking(client, room["id"], attendees=5).status_code == 409
    assert _booking(client, room["id"], attendees=4).status_code == 201


def test_cancel_frees_slot(client):
    room = _space(client, kind="room", capacity=6)
    booking = _booking(client, room["id"]).get_json()
    cancelled = client.post(f"/bookings/{booking['id']}/cancel")
    assert cancelled.get_json()["status"] == "cancelled"
    assert _booking(client, room["id"], member_name="Hamza").status_code == 201
    assert client.post(f"/bookings/{booking['id']}/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404


def test_availability(client):
    room = _space(client, kind="room", capacity=6)
    _booking(client, room["id"])
    _booking(client, room["id"], start_time="13:00", end_time="14:00")
    result = client.get(f"/spaces/{room['id']}/availability?date=2026-12-10").get_json()
    assert result["space"]["name"] == "Room A" and len(result["bookings"]) == 2
    empty = client.get(f"/spaces/{room['id']}/availability?date=2026-12-12").get_json()
    assert empty["bookings"] == []
    assert client.get(f"/spaces/{room['id']}/availability").status_code == 400


def test_list_filters(client):
    room = _space(client, kind="room", capacity=6)
    desk = _space(client, name="Desk 1")
    _booking(client, room["id"])
    booking = _booking(client, desk["id"]).get_json()
    client.post(f"/bookings/{booking['id']}/cancel")
    assert len(client.get("/bookings").get_json()) == 2
    assert len(client.get(f"/bookings?space_id={room['id']}").get_json()) == 1
    assert len(client.get("/bookings?status=cancelled").get_json()) == 1
    assert len(client.get("/bookings?date=2026-12-10").get_json()) == 2
    assert client.get("/bookings?space_id=x").status_code == 400
    assert client.get("/bookings?status=done").status_code == 400


def test_list_spaces(client):
    _space(client, kind="room", capacity=6)
    _space(client, name="Desk 1")
    assert [s["name"] for s in client.get("/spaces").get_json()] == ["Room A", "Desk 1"]
