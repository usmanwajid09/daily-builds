"""Tests for the board_game_cafe_api Flask app, using Flask's test client."""
import pytest

from board_game_cafe_api.board_game_cafe_api import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _game(client, title="Catan", min_p=3, max_p=4, copies=2):
    resp = client.post("/games", json={"title": title, "min_players": min_p,
                                       "max_players": max_p, "copies": copies})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _table(client, name="Window 1", seats=4):
    resp = client.post("/tables", json={"name": name, "seats": seats})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _booking(client, table_id, start="18:00", end="20:00", party=4,
             day="2026-12-20"):
    resp = client.post("/bookings", json={
        "table_id": table_id, "customer_name": "Usman", "party_size": party,
        "date": day, "start_time": start, "end_time": end})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_game_validation_and_duplicate(client):
    _game(client)
    assert client.post("/games", json={"title": "catan", "min_players": 2,
                                       "max_players": 4}).status_code == 409
    for payload in ({"title": " ", "min_players": 2, "max_players": 4},
                    {"title": "X", "min_players": 0, "max_players": 4},
                    {"title": "X", "min_players": 5, "max_players": 4},
                    {"title": "X", "min_players": 2, "max_players": 4, "copies": 0}):
        assert client.post("/games", json=payload).status_code == 400, payload


def test_games_for_party_size(client):
    _game(client)
    _game(client, "Chess", 2, 2)
    assert [g["title"] for g in client.get("/games?players=4").get_json()] == ["Catan"]
    assert [g["title"] for g in client.get("/games?players=2").get_json()] == ["Chess"]
    assert client.get("/games?players=x").status_code == 400
    assert client.get("/games/99").status_code == 404


def test_table_validation_and_duplicate(client):
    _table(client)
    assert client.post("/tables", json={"name": "window 1",
                                        "seats": 2}).status_code == 409
    assert client.post("/tables", json={"name": "T2", "seats": 0}).status_code == 400
    assert client.post("/tables", json={"name": " ", "seats": 2}).status_code == 400
    assert len(client.get("/tables").get_json()) == 1


def test_booking_happy_path(client):
    table = _table(client)
    booking = _booking(client, table["id"])
    assert booking["status"] == "booked"
    assert client.get(f"/bookings/{booking['id']}").get_json() == booking
    assert len(client.get("/bookings?date=2026-12-20").get_json()) == 1
    assert client.get("/bookings?date=2026-12-21").get_json() == []


def test_booking_overlap_conflict(client):
    table = _table(client)
    _booking(client, table["id"], "18:00", "20:00")
    for start, end in (("19:00", "21:00"), ("17:00", "18:30"),
                       ("18:00", "20:00"), ("18:30", "19:30")):
        resp = client.post("/bookings", json={
            "table_id": table["id"], "customer_name": "Hamza", "party_size": 2,
            "date": "2026-12-20", "start_time": start, "end_time": end})
        assert resp.status_code == 409, (start, end)


def test_back_to_back_and_other_day_or_table_ok(client):
    table = _table(client)
    other = _table(client, "Corner", 6)
    _booking(client, table["id"], "18:00", "20:00")
    _booking(client, table["id"], "20:00", "22:00")          # back-to-back
    _booking(client, table["id"], "18:00", "20:00", day="2026-12-21")
    _booking(client, other["id"], "18:00", "20:00")          # different table
    assert len(client.get("/bookings").get_json()) == 4


def test_booking_validation(client):
    table = _table(client, seats=4)
    base = {"table_id": table["id"], "customer_name": "Usman", "party_size": 2,
            "date": "2026-12-20", "start_time": "18:00", "end_time": "20:00"}
    for payload in ({**base, "party_size": 5}, {**base, "party_size": 0},
                    {**base, "customer_name": " "}, {**base, "date": "20-12-2026"},
                    {**base, "start_time": "6pm"}, {**base, "end_time": "18:00"},
                    {**base, "start_time": "25:00"}, {**base, "table_id": "1"}):
        assert client.post("/bookings", json=payload).status_code == 400, payload
    assert client.post("/bookings", json={**base, "table_id": 99}).status_code == 404


def test_cancel_frees_slot(client):
    table = _table(client)
    booking = _booking(client, table["id"])
    cancelled = client.post(f"/bookings/{booking['id']}/cancel").get_json()
    assert cancelled["status"] == "cancelled"
    _booking(client, table["id"])  # same slot now free
    assert client.post(f"/bookings/{booking['id']}/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404


def test_checkout_and_return(client):
    game, table = _game(client), _table(client)
    booking = _booking(client, table["id"])
    resp = client.post("/checkouts", json={"booking_id": booking["id"],
                                           "game_id": game["id"]})
    assert resp.status_code == 201
    checkout = resp.get_json()
    assert client.get(f"/games/{game['id']}").get_json()["copies_available"] == 1
    returned = client.post(f"/checkouts/{checkout['id']}/return").get_json()
    assert returned["status"] == "returned"
    assert client.get(f"/games/{game['id']}").get_json()["copies_available"] == 2
    assert client.post(f"/checkouts/{checkout['id']}/return").status_code == 409


def test_checkout_conflicts(client):
    game, table = _game(client, copies=1), _table(client)
    other_table = _table(client, "Corner", 4)
    first = _booking(client, table["id"])
    second = _booking(client, other_table["id"])
    client.post("/checkouts", json={"booking_id": first["id"], "game_id": game["id"]})
    # Same game again to the same table, and the only copy is out.
    assert client.post("/checkouts", json={
        "booking_id": first["id"], "game_id": game["id"]}).status_code == 409
    assert client.post("/checkouts", json={
        "booking_id": second["id"], "game_id": game["id"]}).status_code == 409
    assert client.post("/checkouts", json={
        "booking_id": 99, "game_id": game["id"]}).status_code == 404
    assert client.post("/checkouts", json={
        "booking_id": first["id"], "game_id": 99}).status_code == 404


def test_checkout_player_count_mismatch(client):
    chess, table = _game(client, "Chess", 2, 2), _table(client)
    booking = _booking(client, table["id"], party=4)
    assert client.post("/checkouts", json={
        "booking_id": booking["id"], "game_id": chess["id"]}).status_code == 400


def test_checkout_on_cancelled_booking(client):
    game, table = _game(client), _table(client)
    booking = _booking(client, table["id"])
    client.post(f"/bookings/{booking['id']}/cancel")
    assert client.post("/checkouts", json={
        "booking_id": booking["id"], "game_id": game["id"]}).status_code == 409


def test_session_billing_per_person_hour(client):
    table = _table(client)
    booking = _booking(client, table["id"], party=4)
    bill = client.post(f"/bookings/{booking['id']}/bill",
                       json={"hours_played": 2.5}).get_json()
    assert bill["total"] == 4 * 2.5 * 300
    assert client.get(f"/bookings/{booking['id']}").get_json()["status"] == "completed"
    assert client.post(f"/bookings/{booking['id']}/bill",
                       json={}).status_code == 409


def test_billing_defaults_and_validation(client):
    table = _table(client)
    booking = _booking(client, table["id"], "18:00", "20:00", party=2)
    assert client.post(f"/bookings/{booking['id']}/bill",
                       json={"hours_played": 0}).status_code == 400
    assert client.post(f"/bookings/{booking['id']}/bill",
                       json={"rate_per_person_hour": -5}).status_code == 400
    bill = client.post(f"/bookings/{booking['id']}/bill",
                       json={"rate_per_person_hour": 100}).get_json()
    assert bill["hours_played"] == 2  # from the booked slot
    assert bill["total"] == 2 * 2 * 100
    assert client.post("/bookings/99/bill", json={}).status_code == 404
