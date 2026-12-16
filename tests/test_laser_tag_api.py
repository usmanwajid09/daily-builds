import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from laser_tag_api.laser_tag_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/arenas", json={"name": "Nebula", "capacity": 4})
    c.post("/games", json={"arena_id": 1, "date": "2026-12-20", "start_hour": 18})
    return c


def add(client, name, team, game=1):
    return client.post(f"/games/{game}/players", json={"name": name, "team": team})


def test_create_and_list_arenas(client):
    r = client.get("/arenas")
    assert r.status_code == 200 and r.get_json()["arenas"][0]["capacity"] == 4


def test_arena_validation_and_duplicate(client):
    assert client.post("/arenas", json={"name": "Nebula", "capacity": 10}).status_code == 409
    assert client.post("/arenas", json={"name": "", "capacity": 10}).status_code == 400
    assert client.post("/arenas", json={"name": "X", "capacity": 1}).status_code == 400
    assert client.get("/arenas/99").status_code == 404


def test_game_slot_conflict_409(client):
    clash = client.post("/games", json={"arena_id": 1, "date": "2026-12-20",
                                        "start_hour": 18})
    assert clash.status_code == 409
    ok = client.post("/games", json={"arena_id": 1, "date": "2026-12-20",
                                     "start_hour": 19})
    assert ok.status_code == 201


def test_game_validation(client):
    assert client.post("/games", json={"arena_id": 99, "date": "2026-12-20",
                                       "start_hour": 18}).status_code == 404
    assert client.post("/games", json={"arena_id": 1, "date": "bad",
                                       "start_hour": 18}).status_code == 400
    assert client.post("/games", json={"arena_id": 1, "date": "2026-12-20",
                                       "start_hour": 23, "hours": 2}).status_code == 400


def test_add_players(client):
    r = add(client, "Usman", "red")
    assert r.status_code == 201 and r.get_json()["score"] == 0
    assert client.get("/games/1").get_json()["player_count"] == 1


def test_player_validation(client):
    assert add(client, "", "red").status_code == 400
    assert add(client, "Usman", "green").status_code == 400
    assert add(client, "Usman", "red", game=99).status_code == 404


def test_duplicate_player_409(client):
    add(client, "Usman", "red")
    assert add(client, "usman", "blue").status_code == 409


def test_capacity_409(client):
    for i in range(4):
        assert add(client, f"P{i}", "red").status_code == 201
    assert add(client, "Extra", "blue").status_code == 409


def test_scoring_and_team_totals(client):
    add(client, "Usman", "red")
    add(client, "Ali", "red")
    add(client, "Sara", "blue")
    client.post("/games/1/players/1/score", json={"points": 300})
    client.post("/games/1/players/2/score", json={"points": 100})
    client.post("/games/1/players/3/score", json={"points": 250})
    board = client.get("/games/1/scoreboard").get_json()
    assert board["team_totals"] == {"red": 400, "blue": 250}
    assert board["winner"] == "red"
    assert board["players"][0]["name"] == "Usman"


def test_score_validation(client):
    add(client, "Usman", "red")
    assert client.post("/games/1/players/1/score",
                       json={"points": 0}).status_code == 400
    assert client.post("/games/1/players/99/score",
                       json={"points": 10}).status_code == 404
    assert client.get("/games/99/scoreboard").status_code == 404


def test_draw_winner(client):
    add(client, "Usman", "red")
    add(client, "Sara", "blue")
    client.post("/games/1/players/1/score", json={"points": 100})
    client.post("/games/1/players/2/score", json={"points": 100})
    assert client.get("/games/1/scoreboard").get_json()["winner"] == "draw"


def test_finish_blocks_players_and_scores(client):
    add(client, "Usman", "red")
    assert client.post("/games/1/finish").status_code == 409  # needs 2 players
    add(client, "Sara", "blue")
    assert client.post("/games/1/finish").status_code == 200
    assert add(client, "Late", "red").status_code == 409
    assert client.post("/games/1/players/1/score",
                       json={"points": 10}).status_code == 409


def test_cancel_and_revenue(client):
    add(client, "Usman", "red")
    add(client, "Sara", "blue")
    data = client.get("/revenue").get_json()
    assert data["players"] == 2 and data["total_revenue"] == 24.0
    assert client.post("/games/1/cancel").status_code == 200
    assert client.get("/revenue").get_json()["total_revenue"] == 0
    # cancelled game frees the slot
    assert client.post("/games", json={"arena_id": 1, "date": "2026-12-20",
                                       "start_hour": 18}).status_code == 201
