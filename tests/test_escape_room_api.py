"""Tests for the escape_room_api Flask app, using Flask's test client."""
import pytest

from escape_room_api.escape_room_api import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _room(client, name="Pharaoh's Tomb", capacity=6, **kwargs):
    payload = {"name": name, "capacity": capacity,
               "difficulty": "hard", "duration_minutes": 60, **kwargs}
    resp = client.post("/rooms", json=payload)
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _booking(client, room_id, start="18:00", size=4, team="Overthinkers",
             day="2026-12-20"):
    resp = client.post("/bookings", json={
        "room_id": room_id, "team_name": team, "team_size": size,
        "date": day, "start_time": start})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_room_validation_and_duplicate(client):
    _room(client)
    assert client.post("/rooms", json={"name": "pharaoh's tomb",
                                       "capacity": 4}).status_code == 409
    for payload in ({"name": " ", "capacity": 4}, {"name": "X", "capacity": 0},
                    {"name": "X", "capacity": 21},
                    {"name": "X", "capacity": 4, "difficulty": "impossible"},
                    {"name": "X", "capacity": 4, "duration_minutes": 5},
                    {"name": "X", "capacity": 4, "price_per_person": 0}):
        assert client.post("/rooms", json=payload).status_code == 400, payload


def test_rooms_by_difficulty(client):
    _room(client)
    _room(client, "Bank Heist", 4, difficulty="medium")
    assert [r["name"] for r in client.get("/rooms?difficulty=hard").get_json()] \
        == ["Pharaoh's Tomb"]
    assert len(client.get("/rooms").get_json()) == 2
    assert client.get("/rooms?difficulty=impossible").status_code == 400
    assert client.get("/rooms/99").status_code == 404


def test_booking_happy_path_and_price(client):
    room = _room(client, price_per_person=1500)
    booking = _booking(client, room["id"], size=4)
    assert booking["end_time"] == "19:00"
    assert booking["total_price"] == 6000
    assert booking["status"] == "booked"
    assert client.get(f"/bookings/{booking['id']}").get_json() == booking


def test_team_size_vs_capacity(client):
    room = _room(client, capacity=4)
    resp = client.post("/bookings", json={
        "room_id": room["id"], "team_name": "Big", "team_size": 5,
        "date": "2026-12-20", "start_time": "18:00"})
    assert resp.status_code == 400
    _booking(client, room["id"], size=4)  # exactly capacity is fine


def test_booking_validation(client):
    room = _room(client)
    base = {"room_id": room["id"], "team_name": "T", "team_size": 3,
            "date": "2026-12-20", "start_time": "18:00"}
    for payload in ({**base, "team_name": " "}, {**base, "team_size": 0},
                    {**base, "team_size": "3"}, {**base, "date": "20-12-2026"},
                    {**base, "start_time": "6pm"}, {**base, "start_time": "23:30"},
                    {**base, "room_id": "1"}):
        assert client.post("/bookings", json=payload).status_code == 400, payload
    assert client.post("/bookings", json={**base, "room_id": 99}).status_code == 404


def test_slot_clash_prevention(client):
    room = _room(client)  # 60 minutes
    _booking(client, room["id"], "18:00")
    for start in ("18:00", "18:30", "17:30"):
        resp = client.post("/bookings", json={
            "room_id": room["id"], "team_name": "Clash", "team_size": 2,
            "date": "2026-12-20", "start_time": start})
        assert resp.status_code == 409, start


def test_back_to_back_other_room_and_day_ok(client):
    room = _room(client)
    other = _room(client, "Bank Heist", 4)
    _booking(client, room["id"], "18:00")
    _booking(client, room["id"], "19:00")                    # back-to-back
    _booking(client, other["id"], "18:00")                   # other room
    _booking(client, room["id"], "18:00", day="2026-12-21")  # other day
    assert len(client.get("/bookings").get_json()) == 4


def test_cancel_frees_slot(client):
    room = _room(client)
    booking = _booking(client, room["id"])
    assert client.post(f"/bookings/{booking['id']}/cancel").get_json()["status"] \
        == "cancelled"
    _booking(client, room["id"])  # same slot free again
    assert client.post(f"/bookings/{booking['id']}/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404


def test_complete_escaped(client):
    room = _room(client)
    booking = _booking(client, room["id"])
    done = client.post(f"/bookings/{booking['id']}/complete",
                       json={"escaped": True, "completion_minutes": 47}).get_json()
    assert done["status"] == "completed"
    assert done["escaped"] is True
    assert done["completion_minutes"] == 47
    assert client.post(f"/bookings/{booking['id']}/complete",
                       json={"escaped": True,
                             "completion_minutes": 40}).status_code == 409


def test_complete_not_escaped_defaults_to_duration(client):
    room = _room(client)
    booking = _booking(client, room["id"])
    done = client.post(f"/bookings/{booking['id']}/complete",
                       json={"escaped": False}).get_json()
    assert done["escaped"] is False
    assert done["completion_minutes"] == 60


def test_complete_validation(client):
    room = _room(client)
    booking = _booking(client, room["id"])
    for payload in ({"escaped": "yes", "completion_minutes": 30},
                    {"escaped": True},                       # time required
                    {"escaped": True, "completion_minutes": 0},
                    {"escaped": True, "completion_minutes": 61},
                    {"escaped": False, "completion_minutes": 999}):
        resp = client.post(f"/bookings/{booking['id']}/complete", json=payload)
        assert resp.status_code == 400, payload
    assert client.post("/bookings/99/complete",
                       json={"escaped": True,
                             "completion_minutes": 30}).status_code == 404


def test_leaderboard_fastest_first(client):
    room = _room(client)
    for team, start, minutes in (("Slow", "14:00", 55),
                                 ("Fast", "16:00", 38),
                                 ("Mid", "18:00", 47)):
        booking = _booking(client, room["id"], start, team=team)
        client.post(f"/bookings/{booking['id']}/complete",
                    json={"escaped": True, "completion_minutes": minutes})
    failed = _booking(client, room["id"], "20:00", team="Trapped")
    client.post(f"/bookings/{failed['id']}/complete", json={"escaped": False})
    board = client.get("/leaderboard").get_json()
    assert [(e["rank"], e["team_name"]) for e in board] == [
        (1, "Fast"), (2, "Mid"), (3, "Slow")]
    assert client.get("/leaderboard?limit=2").get_json() == board[:2]
    assert client.get("/leaderboard?limit=0").status_code == 400


def test_room_leaderboard_and_stats(client):
    room = _room(client)
    other = _room(client, "Bank Heist", 4)
    booking = _booking(client, room["id"])
    client.post(f"/bookings/{booking['id']}/complete",
                json={"escaped": True, "completion_minutes": 44})
    assert len(client.get(f"/rooms/{room['id']}/leaderboard").get_json()) == 1
    assert client.get(f"/rooms/{other['id']}/leaderboard").get_json() == []
    assert client.get("/rooms/99/leaderboard").status_code == 404
    stats = client.get("/stats").get_json()
    assert stats["escape_rate"] == 1.0
    assert stats["fastest_minutes"] == 44
