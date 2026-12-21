"""Tests for curling_api."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from curling_api.curling_api import create_app


def game_payload(**kw):
    payload = {"sheet_id": 1, "team_a": "Rocks", "team_b": "Sweepers",
               "players_a": ["A1", "A2", "A3", "A4"],
               "players_b": ["B1", "B2", "B3", "B4"],
               "date": "2026-12-21", "start_hour": 18, "duration_hours": 2,
               "ends": 8, "stone_rentals": 16, "broom_rentals": 8}
    payload.update(kw)
    return payload


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/sheets", json={"name": "Sheet 1", "price_per_hour": 40})
    c.post("/sheets", json={"name": "Sheet 2", "price_per_hour": 35})
    return c


def test_create_and_get_sheet(client):
    s = client.get("/sheets/1").get_json()
    assert s["name"] == "Sheet 1" and s["games"] == 0
    assert len(client.get("/sheets").get_json()["sheets"]) == 2


def test_sheet_validation(client):
    assert client.post("/sheets", json={"name": "", "price_per_hour": 10}).status_code == 400
    assert client.post("/sheets", json={"name": "X", "price_per_hour": 0}).status_code == 400
    assert client.post("/sheets", json={"name": "X", "price_per_hour": True}).status_code == 400
    assert client.get("/sheets/99").status_code == 404


def test_duplicate_sheet_409(client):
    r = client.post("/sheets", json={"name": "sheet 1", "price_per_hour": 10})
    assert r.status_code == 409


def test_game_total(client):
    g = client.post("/games", json=game_payload()).get_json()
    assert g["total"] == 136.0 and g["status"] == "confirmed"  # 80 + 32 + 24
    assert client.get("/sheets/1").get_json()["games"] == 1


def test_game_validation(client):
    for bad in ({"team_a": ""}, {"team_b": "rocks"}, {"date": "21/12/2026"},
                {"date": "2026-02-30"}, {"ends": 0}, {"ends": 11},
                {"ends": True}, {"stone_rentals": 17}, {"broom_rentals": -1},
                {"duration_hours": 5}, {"start_hour": 22, "duration_hours": 2}):
        assert client.post("/games", json=game_payload(**bad)).status_code == 400, bad
    assert client.post("/games", json=game_payload(sheet_id="1")).status_code == 400
    assert client.post("/games", json=game_payload(sheet_id=99)).status_code == 404


def test_teams_of_four_enforced(client):
    assert client.post("/games", json=game_payload(
        players_a=["A1", "A2", "A3"])).status_code == 400
    assert client.post("/games", json=game_payload(
        players_a=["A1", "A1", "A3", "A4"])).status_code == 400
    assert client.post("/games", json=game_payload(
        players_b=["A1", "B2", "B3", "B4"])).status_code == 400
    assert client.post("/games", json=game_payload(
        players_a="A1A2A3A4")).status_code == 400


def test_sheet_clash_409(client):
    client.post("/games", json=game_payload())
    assert client.post("/games", json=game_payload(
        team_a="Late", team_b="Comers", start_hour=19,
        players_a=["C1", "C2", "C3", "C4"],
        players_b=["D1", "D2", "D3", "D4"])).status_code == 409
    # Same time on another sheet is fine; back-to-back on sheet 1 is fine.
    assert client.post("/games", json=game_payload(sheet_id=2)).status_code == 201
    assert client.post("/games", json=game_payload(
        start_hour=20, stone_rentals=0, broom_rentals=0)).status_code == 201


def test_rental_stock_409(client):
    client.post("/games", json=game_payload())
    client.post("/games", json=game_payload(sheet_id=2))
    client.post("/sheets", json={"name": "Sheet 3", "price_per_hour": 30})
    # 32 stones / 16 brooms already out at 18:00.
    assert client.post("/games", json=game_payload(
        sheet_id=3, stone_rentals=1, broom_rentals=0)).status_code == 409
    assert client.post("/games", json=game_payload(
        sheet_id=3, stone_rentals=0, broom_rentals=1)).status_code == 409
    assert client.post("/games", json=game_payload(
        sheet_id=3, stone_rentals=0, broom_rentals=0)).status_code == 201


def test_default_ends(client):
    payload = game_payload()
    del payload["ends"]
    assert client.post("/games", json=payload).get_json()["ends"] == 8


def test_cancel_frees_sheet(client):
    client.post("/games", json=game_payload())
    assert client.post("/games/1/cancel").get_json()["status"] == "cancelled"
    assert client.post("/games", json=game_payload()).status_code == 201


def test_cancel_errors(client):
    client.post("/games", json=game_payload())
    client.post("/games/1/cancel")
    assert client.post("/games/1/cancel").status_code == 409
    assert client.post("/games/99/cancel").status_code == 404
    assert client.get("/games/99").status_code == 404


def test_games_list_filter(client):
    client.post("/games", json=game_payload())
    client.post("/games", json=game_payload(sheet_id=2, date="2026-12-22"))
    assert len(client.get("/games?sheet_id=2").get_json()["games"]) == 1
    assert len(client.get("/games?date=2026-12-21").get_json()["games"]) == 1


def test_revenue_and_summary(client):
    client.post("/games", json=game_payload())
    client.post("/games", json=game_payload(sheet_id=2, stone_rentals=0, broom_rentals=0))
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 206.0 and rev["games"] == 2
    assert rev["rental_revenue"] == 56.0
    assert rev["by_sheet"] == {"1": 136.0, "2": 70.0}
    assert client.get("/summary").get_json() == rev


def test_revenue_excludes_cancelled(client):
    client.post("/games", json=game_payload())
    client.post("/games/1/cancel")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 0 and rev["games"] == 0
