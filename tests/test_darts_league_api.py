"""Tests for darts_league_api."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from darts_league_api.darts_league_api import create_app


def match_payload(**kw):
    payload = {"player_a": 1, "player_b": 2, "date": "2026-12-22",
               "legs_a": 5, "legs_b": 3, "one_eighties_a": 2,
               "one_eighties_b": 1, "checkout_a": 121, "checkout_b": 64}
    payload.update(kw)
    return payload


@pytest.fixture()
def client():
    c = create_app().test_client()
    for name in ("Usman", "Hamza", "Ali", "Sara"):
        c.post("/players", json={"name": name})
    return c


def test_register_and_get_player(client):
    p = client.get("/players/1").get_json()
    assert p["name"] == "Usman" and p["played"] == 0 and p["points"] == 0
    assert len(client.get("/players").get_json()["players"]) == 4


def test_player_validation(client):
    assert client.post("/players", json={"name": ""}).status_code == 400
    assert client.post("/players",
                       json={"name": "New", "nickname": " "}).status_code == 400
    assert client.post("/players",
                       json={"name": "New", "nickname": 5}).status_code == 400
    r = client.post("/players", json={"name": "Zain", "nickname": "Zen"})
    assert r.status_code == 201 and r.get_json()["nickname"] == "Zen"


def test_duplicate_player_409(client):
    assert client.post("/players", json={"name": "usman"}).status_code == 409


def test_unknown_ids_404(client):
    assert client.get("/players/99").status_code == 404
    assert client.post("/matches", json=match_payload(player_b=99)).status_code == 404
    assert client.post("/matches", json=match_payload(player_a="1")).status_code == 400
    assert client.get("/matches/99").status_code == 404


def test_match_winner_recorded(client):
    m = client.post("/matches", json=match_payload()).get_json()
    assert m["winner"] == 1
    m2 = client.post("/matches", json=match_payload(
        player_a=3, player_b=4, legs_a=2, legs_b=5)).get_json()
    assert m2["winner"] == 4


def test_match_validation(client):
    assert client.post("/matches", json=match_payload(player_b=1)).status_code == 400
    assert client.post("/matches",
                       json=match_payload(date="22/12/2026")).status_code == 400
    assert client.post("/matches", json=match_payload(legs_a=11)).status_code == 400
    assert client.post("/matches", json=match_payload(legs_b=-1)).status_code == 400
    assert client.post("/matches",
                       json=match_payload(legs_a=True)).status_code == 400
    assert client.post("/matches",
                       json=match_payload(one_eighties_a=21)).status_code == 400
    assert client.post("/matches",
                       json=match_payload(checkout_a=171)).status_code == 400
    assert client.post("/matches",
                       json=match_payload(checkout_b=1)).status_code == 400


def test_drawn_match_rejected(client):
    assert client.post("/matches",
                       json=match_payload(legs_a=4, legs_b=4)).status_code == 400


def test_duplicate_match_409(client):
    client.post("/matches", json=match_payload())
    assert client.post("/matches", json=match_payload()).status_code == 409
    # Reversed fixture on the same day is also a duplicate.
    assert client.post("/matches", json=match_payload(
        player_a=2, player_b=1, legs_a=3, legs_b=5)).status_code == 409
    # Same pair on another day is fine.
    assert client.post("/matches", json=match_payload(
        date="2026-12-23")).status_code == 201


def test_player_stats(client):
    client.post("/matches", json=match_payload())
    client.post("/matches", json=match_payload(
        player_b=4, date="2026-12-23", legs_a=5, legs_b=4,
        one_eighties_a=1, one_eighties_b=0, checkout_a=98, checkout_b=None))
    p = client.get("/players/1").get_json()
    assert (p["played"], p["wins"], p["losses"]) == (2, 2, 0)
    assert p["legs_for"] == 10 and p["legs_against"] == 7 and p["leg_diff"] == 3
    assert p["points"] == 4 and p["one_eighties"] == 3
    assert p["best_checkout"] == 121


def test_standings_order(client):
    client.post("/matches", json=match_payload())  # Usman beats Hamza 5-3
    client.post("/matches", json=match_payload(
        player_a=3, player_b=4, legs_a=2, legs_b=5,
        one_eighties_a=0, one_eighties_b=3, checkout_a=None, checkout_b=170))
    client.post("/matches", json=match_payload(
        player_a=1, player_b=4, date="2026-12-23", legs_a=5, legs_b=4,
        one_eighties_a=1, one_eighties_b=0, checkout_a=98, checkout_b=None))
    client.post("/matches", json=match_payload(
        player_a=2, player_b=3, date="2026-12-23", legs_a=5, legs_b=1,
        one_eighties_a=1, one_eighties_b=0, checkout_a=76, checkout_b=None))
    rows = client.get("/standings").get_json()["standings"]
    assert [r["name"] for r in rows] == ["Usman", "Sara", "Hamza", "Ali"]
    assert [r["position"] for r in rows] == [1, 2, 3, 4]
    # Sara and Hamza both have 2 points; Sara's leg diff (+2) beats Hamza's (+2)
    # on legs won (9 vs 8).
    assert rows[1]["points"] == rows[2]["points"] == 2
    assert rows[1]["legs_for"] > rows[2]["legs_for"]


def test_leaderboard_alias(client):
    client.post("/matches", json=match_payload())
    board = client.get("/leaderboard").get_json()["leaderboard"]
    assert board[0]["name"] == "Usman" and board[0]["points"] == 2


def test_list_matches_filter(client):
    client.post("/matches", json=match_payload())
    client.post("/matches", json=match_payload(
        player_a=3, player_b=4, legs_a=2, legs_b=5))
    assert len(client.get("/matches?player_id=1").get_json()["matches"]) == 1
    assert len(client.get("/matches?date=2026-12-22").get_json()["matches"]) == 2
    assert client.get("/matches/1").get_json()["winner"] == 1


def test_defaults_optional_fields(client):
    m = client.post("/matches", json={
        "player_a": 1, "player_b": 2, "date": "2026-12-22",
        "legs_a": 3, "legs_b": 0}).get_json()
    assert m["one_eighties_a"] == 0 and m["checkout_a"] is None
    assert client.get("/players/1").get_json()["best_checkout"] is None


def test_summary(client):
    assert client.get("/summary").get_json()["leader"] is None
    client.post("/matches", json=match_payload())
    s = client.get("/summary").get_json()
    assert s == {"players": 4, "matches": 1, "legs_played": 8,
                 "one_eighties": 3, "leader": "Usman"}
