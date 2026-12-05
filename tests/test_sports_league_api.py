"""Tests for the sports_league_api Flask app (in-memory store)."""
import pytest

from sports_league_api.app import create_app


@pytest.fixture()
def client():
    return create_app().test_client()


def _team(client, name):
    resp = client.post("/teams", json={"name": name})
    assert resp.status_code == 201
    return resp.get_json()


def _fixture(client, home_id, away_id, date="2026-12-05"):
    resp = client.post(
        "/fixtures",
        json={"home_team_id": home_id, "away_team_id": away_id, "date": date},
    )
    assert resp.status_code == 201
    return resp.get_json()


def _result(client, fixture_id, home_score, away_score, scorers=None):
    payload = {"home_score": home_score, "away_score": away_score}
    if scorers is not None:
        payload["scorers"] = scorers
    return client.post(f"/fixtures/{fixture_id}/result", json=payload)


def test_create_and_list_teams(client):
    arsenal = _team(client, "Arsenal")
    _team(client, "Chelsea")
    assert arsenal["name"] == "Arsenal"
    listed = client.get("/teams").get_json()
    assert [t["name"] for t in listed] == ["Arsenal", "Chelsea"]
    fetched = client.get(f"/teams/{arsenal['id']}").get_json()
    assert fetched["name"] == "Arsenal"


def test_get_missing_team_returns_404(client):
    resp = client.get("/teams/99")
    assert resp.status_code == 404
    assert "error" in resp.get_json()


def test_create_team_requires_name(client):
    resp = client.post("/teams", json={"name": "   "})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_duplicate_team_name_returns_409(client):
    _team(client, "Arsenal")
    resp = client.post("/teams", json={"name": "Arsenal"})
    assert resp.status_code == 409
    assert "error" in resp.get_json()


def test_create_fixture_and_get_it(client):
    arsenal = _team(client, "Arsenal")
    chelsea = _team(client, "Chelsea")
    fixture = _fixture(client, arsenal["id"], chelsea["id"], "2026-12-05")
    assert fixture["status"] == "scheduled"
    assert fixture["date"] == "2026-12-05"
    assert fixture["home_score"] is None
    fetched = client.get(f"/fixtures/{fixture['id']}").get_json()
    assert fetched["home_team"] == "Arsenal"
    assert fetched["away_team"] == "Chelsea"


def test_fixture_same_team_returns_400(client):
    arsenal = _team(client, "Arsenal")
    resp = client.post(
        "/fixtures",
        json={"home_team_id": arsenal["id"], "away_team_id": arsenal["id"]},
    )
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_fixture_unknown_team_returns_404(client):
    arsenal = _team(client, "Arsenal")
    resp = client.post(
        "/fixtures", json={"home_team_id": arsenal["id"], "away_team_id": 99}
    )
    assert resp.status_code == 404


def test_fixture_bad_date_returns_400(client):
    arsenal = _team(client, "Arsenal")
    chelsea = _team(client, "Chelsea")
    resp = client.post(
        "/fixtures",
        json={
            "home_team_id": arsenal["id"],
            "away_team_id": chelsea["id"],
            "date": "05/12/2026",
        },
    )
    assert resp.status_code == 400


def test_record_result_sets_played_and_scores(client):
    arsenal = _team(client, "Arsenal")
    chelsea = _team(client, "Chelsea")
    fixture = _fixture(client, arsenal["id"], chelsea["id"])
    resp = _result(client, fixture["id"], 3, 1)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "played"
    assert body["home_score"] == 3
    assert body["away_score"] == 1


def test_record_result_negative_score_returns_400(client):
    arsenal = _team(client, "Arsenal")
    chelsea = _team(client, "Chelsea")
    fixture = _fixture(client, arsenal["id"], chelsea["id"])
    resp = _result(client, fixture["id"], -1, 2)
    assert resp.status_code == 400
    assert client.get(f"/fixtures/{fixture['id']}").get_json()["status"] == "scheduled"


def test_record_result_missing_fixture_returns_404(client):
    resp = _result(client, 99, 1, 0)
    assert resp.status_code == 404


def test_re_recording_result_returns_409(client):
    arsenal = _team(client, "Arsenal")
    chelsea = _team(client, "Chelsea")
    fixture = _fixture(client, arsenal["id"], chelsea["id"])
    assert _result(client, fixture["id"], 2, 0).status_code == 200
    resp = _result(client, fixture["id"], 1, 1)
    assert resp.status_code == 409
    assert "error" in resp.get_json()


def test_scorer_for_other_team_returns_400(client):
    arsenal = _team(client, "Arsenal")
    chelsea = _team(client, "Chelsea")
    liverpool = _team(client, "Liverpool")
    fixture = _fixture(client, arsenal["id"], chelsea["id"])
    resp = _result(
        client,
        fixture["id"],
        2,
        0,
        scorers=[{"player": "Salah", "team_id": liverpool["id"], "goals": 1}],
    )
    assert resp.status_code == 400


def test_scorer_goals_exceeding_score_returns_400(client):
    arsenal = _team(client, "Arsenal")
    chelsea = _team(client, "Chelsea")
    fixture = _fixture(client, arsenal["id"], chelsea["id"])
    resp = _result(
        client,
        fixture["id"],
        1,
        0,
        scorers=[{"player": "Saka", "team_id": arsenal["id"], "goals": 2}],
    )
    assert resp.status_code == 400


def test_table_points_goal_difference_and_form(client):
    arsenal = _team(client, "Arsenal")
    chelsea = _team(client, "Chelsea")
    liverpool = _team(client, "Liverpool")
    spurs = _team(client, "Spurs")
    _team(client, "NoGames FC")  # no matches: zeros, form ""
    f1 = _fixture(client, arsenal["id"], chelsea["id"])
    f2 = _fixture(client, liverpool["id"], spurs["id"])
    f3 = _fixture(client, chelsea["id"], liverpool["id"])
    _result(client, f1["id"], 3, 1)  # Arsenal win, GD +2
    _result(client, f2["id"], 2, 2)  # draw
    _result(client, f3["id"], 0, 2)  # Liverpool win, GD +2, 4 pts

    table = client.get("/table").get_json()
    by_name = {row["team"]: row for row in table}
    assert [row["team"] for row in table] == [
        "Liverpool",
        "Arsenal",
        "Spurs",
        "NoGames FC",  # 0 pts but GD 0 beats Chelsea's GD -4
        "Chelsea",
    ]
    # Liverpool: win + draw = 4 pts, GD +2, GF 4; Arsenal: win, 3 pts, GD +2
    assert by_name["Liverpool"]["points"] == 4
    assert by_name["Liverpool"]["goal_difference"] == 2
    assert by_name["Liverpool"]["goals_for"] == 4
    assert by_name["Liverpool"]["form"] == "DW"
    assert by_name["Arsenal"]["points"] == 3
    assert by_name["Arsenal"]["form"] == "W"
    assert by_name["Spurs"]["points"] == 1
    assert by_name["Spurs"]["drawn"] == 1
    assert by_name["Chelsea"]["played"] == 2
    assert by_name["Chelsea"]["lost"] == 2
    assert by_name["Chelsea"]["form"] == "LL"
    # Team with no matches: all zeros, empty form.
    no_games = by_name["NoGames FC"]
    assert no_games["played"] == 0
    assert no_games["points"] == 0
    assert no_games["goals_for"] == 0
    assert no_games["goal_difference"] == 0
    assert no_games["form"] == ""


def test_table_goal_difference_breaks_points_tie(client):
    a = _team(client, "Team A")
    b = _team(client, "Team B")
    c = _team(client, "Team C")
    f1 = _fixture(client, a["id"], c["id"])
    f2 = _fixture(client, b["id"], c["id"])
    _result(client, f1["id"], 4, 0)  # A: 3 pts, GD +4
    _result(client, f2["id"], 1, 0)  # B: 3 pts, GD +1
    table = client.get("/table").get_json()
    assert [row["team"] for row in table] == ["Team A", "Team B", "Team C"]


def test_form_keeps_only_last_five(client):
    a = _team(client, "Team A")
    b = _team(client, "Team B")
    for i in range(6):
        fixture = _fixture(client, a["id"], b["id"], f"2026-12-{i + 1:02d}")
        # A wins the first, then draws, then loses the last four.
        if i == 0:
            _result(client, fixture["id"], 2, 0)
        elif i == 1:
            _result(client, fixture["id"], 1, 1)
        else:
            _result(client, fixture["id"], 0, 1)
    table = client.get("/table").get_json()
    row = next(r for r in table if r["team"] == "Team A")
    assert row["form"] == "DLLLL"
    assert row["played"] == 6


def test_top_scorers_ordering_and_aggregation(client):
    arsenal = _team(client, "Arsenal")
    chelsea = _team(client, "Chelsea")
    liverpool = _team(client, "Liverpool")
    f1 = _fixture(client, arsenal["id"], chelsea["id"])
    f2 = _fixture(client, liverpool["id"], arsenal["id"])
    _result(client, f1["id"], 3, 1, scorers=[
        {"player": "Saka", "team_id": arsenal["id"], "goals": 2},
        {"player": "Odegaard", "team_id": arsenal["id"], "goals": 1},
        {"player": "Palmer", "team_id": chelsea["id"], "goals": 1},
    ])
    _result(client, f2["id"], 1, 2, scorers=[
        {"player": "Salah", "team_id": liverpool["id"], "goals": 1},
        {"player": "Saka", "team_id": arsenal["id"], "goals": 1},
        {"player": "Odegaard", "team_id": arsenal["id"], "goals": 1},
    ])
    scorers = client.get("/top-scorers").get_json()
    assert [(s["player"], s["goals"]) for s in scorers] == [
        ("Saka", 3),
        ("Odegaard", 2),
        ("Palmer", 1),
        ("Salah", 1),
    ]
    # Tied on 1 goal: name ascending (Palmer before Salah).
    assert scorers[2]["player"] == "Palmer"
    assert scorers[3]["player"] == "Salah"


def test_top_scorers_empty_without_results(client):
    _team(client, "Arsenal")
    assert client.get("/top-scorers").get_json() == []
    assert client.get("/table").get_json()[0]["points"] == 0
