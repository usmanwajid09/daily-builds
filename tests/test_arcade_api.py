import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from arcade_api.arcade_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/machines", json={"name": "Pac-Man", "genre": "maze", "token_cost": 2})
    c.post("/machines", json={"name": "Racer X", "token_cost": 3})
    c.post("/players", json={"name": "Usman"})
    c.post("/players", json={"name": "Ali"})
    return c


def test_create_and_list_machines(client):
    machines = client.get("/machines").get_json()["machines"]
    assert len(machines) == 2 and machines[0]["token_cost"] == 2


def test_duplicate_machine_and_player_409(client):
    assert client.post("/machines", json={"name": "pac-man"}).status_code == 409
    assert client.post("/players", json={"name": "Usman"}).status_code == 409


def test_machine_validation(client):
    assert client.post("/machines", json={"name": ""}).status_code == 400
    assert client.post("/machines", json={"name": "X", "token_cost": 0}).status_code == 400


def test_get_machine_player_and_404s(client):
    assert client.get("/machines/1").get_json()["name"] == "Pac-Man"
    assert client.get("/machines/99").status_code == 404
    assert client.get("/players/1").get_json()["tokens"] == 0
    assert client.get("/players/99").status_code == 404


def test_token_purchase(client):
    r = client.post("/token-purchases", json={"player_id": 1, "tokens": 20})
    assert r.status_code == 201
    assert r.get_json() == {"player_id": 1, "tokens": 20, "total_cost": 5.0, "balance": 20}


def test_token_purchase_validation(client):
    assert client.post("/token-purchases", json={"player_id": 1, "tokens": 0}).status_code == 400
    assert client.post("/token-purchases", json={"player_id": 99, "tokens": 5}).status_code == 404


def test_play_deducts_tokens(client):
    client.post("/token-purchases", json={"player_id": 1, "tokens": 10})
    r = client.post("/play-sessions", json={"player_id": 1, "machine_id": 1, "score": 500})
    assert r.status_code == 201
    assert r.get_json()["tokens_remaining"] == 8
    assert client.get("/players/1").get_json()["tokens"] == 8
    assert client.get("/machines/1").get_json()["plays"] == 1


def test_insufficient_tokens_409(client):
    client.post("/token-purchases", json={"player_id": 1, "tokens": 1})
    r = client.post("/play-sessions", json={"player_id": 1, "machine_id": 2, "score": 10})
    assert r.status_code == 409
    assert client.get("/players/1").get_json()["tokens"] == 1  # not deducted


def test_play_missing_entities_404(client):
    assert client.post("/play-sessions", json={"player_id": 99, "machine_id": 1}).status_code == 404
    assert client.post("/play-sessions", json={"player_id": 1, "machine_id": 99}).status_code == 404


def test_play_validation(client):
    client.post("/token-purchases", json={"player_id": 1, "tokens": 10})
    assert client.post("/play-sessions", json={"player_id": 1, "machine_id": 1, "score": -5}).status_code == 400


def test_high_score_tracking(client):
    client.post("/token-purchases", json={"player_id": 1, "tokens": 10})
    client.post("/token-purchases", json={"player_id": 2, "tokens": 10})
    client.post("/play-sessions", json={"player_id": 1, "machine_id": 1, "score": 900})
    r = client.post("/play-sessions", json={"player_id": 2, "machine_id": 1, "score": 700})
    assert r.get_json()["new_high_score"] is False
    assert client.get("/machines/1").get_json()["high_score"] == {"player": "Usman", "score": 900}


def test_leaderboard_sorted_and_filtered(client):
    client.post("/token-purchases", json={"player_id": 1, "tokens": 20})
    client.post("/token-purchases", json={"player_id": 2, "tokens": 20})
    client.post("/play-sessions", json={"player_id": 1, "machine_id": 1, "score": 900})
    client.post("/play-sessions", json={"player_id": 2, "machine_id": 1, "score": 1500})
    client.post("/play-sessions", json={"player_id": 1, "machine_id": 2, "score": 300})
    board = client.get("/leaderboard").get_json()["leaderboard"]
    assert [e["score"] for e in board] == [1500, 900, 300]
    board1 = client.get("/leaderboard?machine_id=1").get_json()["leaderboard"]
    assert [e["score"] for e in board1] == [1500, 900]
    assert client.get("/leaderboard?machine_id=99").status_code == 404


def test_revenue(client):
    client.post("/token-purchases", json={"player_id": 1, "tokens": 20})
    client.post("/play-sessions", json={"player_id": 1, "machine_id": 1, "score": 1})
    assert client.get("/revenue").get_json() == {
        "token_purchases": 1, "tokens_sold": 20, "total_revenue": 5.0, "play_sessions": 1}
