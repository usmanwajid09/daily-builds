"""Tests for chess_club_api, using Flask's test client."""
import pytest

from chess_club_api.app import create_app, expected_score


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _member(client, name="Usman", **over):
    resp = client.post("/members", json={"name": name, **over})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _match(client, white, black, result):
    return client.post("/matches", json={"white_id": white, "black_id": black, "result": result})


def test_create_member_defaults(client):
    member = _member(client)
    assert member == {"id": 1, "name": "Usman", "rating": 1200.0,
                      "wins": 0, "draws": 0, "losses": 0, "games": 0}
    assert client.get("/members/1").get_json() == member


def test_create_member_validation(client):
    for payload in ({}, {"name": " "}, {"name": "A", "rating": 50},
                    {"name": "A", "rating": 3001}, {"name": "A", "rating": "1200"}):
        assert client.post("/members", json=payload).status_code == 400, payload
    assert client.post("/members", json="nope").status_code == 400


def test_duplicate_member_conflict(client):
    _member(client)
    assert client.post("/members", json={"name": "usman"}).status_code == 409


def test_missing_member_404(client):
    assert client.get("/members/99").status_code == 404


def test_expected_score_equal_ratings():
    assert expected_score(1200, 1200) == pytest.approx(0.5)
    assert expected_score(1600, 1200) > 0.9


def test_win_updates_elo_equal_ratings(client):
    a, b = _member(client), _member(client, "Hamza")
    match = _match(client, a["id"], b["id"], "white").get_json()
    assert match["white_rating_after"] == 1216.0  # 1200 + 32*(1-0.5)
    assert match["black_rating_after"] == 1184.0
    assert client.get(f"/members/{a['id']}").get_json()["wins"] == 1
    assert client.get(f"/members/{b['id']}").get_json()["losses"] == 1


def test_black_win(client):
    a, b = _member(client), _member(client, "Hamza")
    match = _match(client, a["id"], b["id"], "black").get_json()
    assert match["black_rating_after"] == 1216.0 and match["white_rating_after"] == 1184.0


def test_draw_equal_ratings_no_change(client):
    a, b = _member(client), _member(client, "Hamza")
    match = _match(client, a["id"], b["id"], "draw").get_json()
    assert match["white_rating_after"] == 1200.0 and match["black_rating_after"] == 1200.0
    member = client.get(f"/members/{a['id']}").get_json()
    assert member["draws"] == 1 and member["games"] == 1


def test_upset_win_gains_more(client):
    weak, strong = _member(client), _member(client, "Hamza", rating=1600)
    match = _match(client, weak["id"], strong["id"], "white").get_json()
    assert match["white_rating_after"] - 1200 > 28  # expected ~0.09, gain ~29


def test_match_validation(client):
    a = _member(client)
    assert _match(client, a["id"], a["id"], "white").status_code == 400
    assert _match(client, a["id"], 2, "won").status_code == 400
    assert client.post("/matches", json={"white_id": "1", "black_id": 2,
                                         "result": "draw"}).status_code == 400
    assert client.post("/matches", json="nope").status_code == 400


def test_match_unknown_member_404(client):
    a = _member(client)
    assert _match(client, a["id"], 99, "white").status_code == 404
    assert _match(client, 99, a["id"], "white").status_code == 404


def test_list_members_and_matches_filter(client):
    a, b, c = _member(client), _member(client, "Hamza"), _member(client, "Sara")
    _match(client, a["id"], b["id"], "draw")
    _match(client, b["id"], c["id"], "white")
    assert len(client.get("/members").get_json()) == 3
    assert len(client.get("/matches").get_json()) == 2
    assert len(client.get(f"/matches?member_id={a['id']}").get_json()) == 1
    assert client.get("/matches?member_id=x").status_code == 400


def test_leaderboard_order(client):
    a, b = _member(client), _member(client, "Hamza", rating=1400)
    _match(client, a["id"], b["id"], "black")
    board = client.get("/leaderboard").get_json()
    assert [(m["rank"], m["name"]) for m in board] == [(1, "Hamza"), (2, "Usman")]
    assert board[0]["rating"] > 1400
