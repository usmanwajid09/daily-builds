import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from axe_throwing_api.axe_throwing_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/lanes", json={"number": 1})
    c.post("/lanes", json={"number": 2})
    return c


def book(client, **kw):
    payload = {"lane_id": 1, "customer": "Usman", "date": "2026-12-20",
               "start_hour": 19, "hours": 1, "players": 3}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def throw(client, player, score, booking=1):
    return client.post(f"/bookings/{booking}/throws",
                       json={"player": player, "score": score})


def test_create_and_list_lanes(client):
    r = client.get("/lanes")
    assert r.status_code == 200 and len(r.get_json()["lanes"]) == 2


def test_duplicate_lane_409_and_invalid(client):
    assert client.post("/lanes", json={"number": 1}).status_code == 409
    assert client.post("/lanes", json={"number": -1}).status_code == 400
    assert client.get("/lanes/99").status_code == 404


def test_booking_pricing(client):
    r = book(client, hours=2, players=4)
    assert r.status_code == 201 and r.get_json()["total"] == 160.0
    assert r.get_json()["end_hour"] == 21


def test_slot_conflict_409(client):
    book(client)
    assert book(client, customer="Ali").status_code == 409
    assert book(client, lane_id=2, customer="Ali").status_code == 201
    assert book(client, start_hour=20, customer="Ali").status_code == 201


def test_booking_validation(client):
    assert book(client, lane_id=99).status_code == 404
    assert book(client, customer="").status_code == 400
    assert book(client, date="20/12/2026").status_code == 400
    assert book(client, players=7).status_code == 400
    assert book(client, players=0).status_code == 400
    assert book(client, start_hour=23, hours=2).status_code == 400


def test_record_throws_and_rounds(client):
    book(client)
    for i, s in enumerate([6, 5, 8, 4, 6, 3], start=1):
        r = throw(client, "Usman", s)
        assert r.status_code == 201
        assert r.get_json()["throw_number"] == i
    assert r.get_json()["round"] == 2  # 6th throw starts round 2


def test_throw_score_validation(client):
    book(client)
    assert throw(client, "Usman", 7).status_code == 400   # no 7 ring
    assert throw(client, "Usman", -1).status_code == 400
    assert throw(client, "", 6).status_code == 400
    assert throw(client, "Usman", 8).status_code == 201   # killshot
    assert throw(client, "Usman", 6, booking=99).status_code == 404


def test_scoreboard_standings(client):
    book(client)
    for s in [6, 5, 8, 4, 6]:
        throw(client, "Usman", s)
    for s in [3, 6, 2, 5, 1]:
        throw(client, "Ali", s)
    board = client.get("/bookings/1/scoreboard").get_json()
    assert board["leader"] == "Usman"
    top = board["standings"][0]
    assert top["total"] == 29 and top["bullseyes"] == 2 and top["killshots"] == 1
    assert board["standings"][1]["total"] == 17


def test_scoreboard_missing_booking_404(client):
    assert client.get("/bookings/99/scoreboard").status_code == 404
    book(client)
    empty = client.get("/bookings/1/scoreboard").get_json()
    assert empty["standings"] == [] and empty["leader"] is None


def test_leaderboard_across_bookings(client):
    book(client)
    throw(client, "Usman", 6)
    book(client, lane_id=2, customer="Sara")
    throw(client, "Sara", 8, booking=2)
    throw(client, "Usman", 5, booking=2)
    board = client.get("/leaderboard").get_json()["leaderboard"]
    assert board[0]["player"] == "Usman" and board[0]["total"] == 11
    assert board[1]["player"] == "Sara" and board[1]["killshots"] == 1


def test_cancel_blocks_throws_and_frees_slot(client):
    book(client)
    assert client.post("/bookings/1/cancel").status_code == 200
    assert client.post("/bookings/1/cancel").status_code == 409
    assert throw(client, "Usman", 6).status_code == 409
    assert book(client, customer="Ali").status_code == 201


def test_list_bookings_filter(client):
    book(client)
    book(client, lane_id=2, date="2026-12-21", customer="Sara")
    assert len(client.get("/bookings?date=2026-12-20").get_json()["bookings"]) == 1
    assert client.get("/bookings/99").status_code == 404


def test_revenue_excludes_cancelled(client):
    book(client, hours=2, players=4)
    book(client, lane_id=2, customer="Sara")
    client.post("/bookings/2/cancel")
    throw(client, "Usman", 6)
    data = client.get("/revenue").get_json()
    assert data["bookings"] == 1 and data["total_revenue"] == 160.0
    assert data["throws_recorded"] == 1
