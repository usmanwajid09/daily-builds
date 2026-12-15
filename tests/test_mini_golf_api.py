import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from mini_golf_api.mini_golf_api import create_app

PARS = [2, 3, 2, 3]  # total par 10


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/courses", json={"name": "Pirate Cove", "pars": PARS})
    return c


def make_round(client, player="Usman"):
    return client.post("/rounds", json={"course_id": 1, "player": player}).get_json()["id"]


def play(client, rid, scores):
    view = None
    for hole, strokes in enumerate(scores, start=1):
        view = client.post(f"/rounds/{rid}/scores", json={"hole": hole, "strokes": strokes})
    return view


def test_create_course(client):
    course = client.get("/courses/1").get_json()
    assert course["holes"] == 4 and course["total_par"] == 10


def test_duplicate_course_409(client):
    assert client.post("/courses", json={"name": "pirate cove", "pars": [3]}).status_code == 409


def test_course_validation(client):
    assert client.post("/courses", json={"name": "X", "pars": []}).status_code == 400
    assert client.post("/courses", json={"name": "X", "pars": [1]}).status_code == 400
    assert client.post("/courses", json={"name": "X", "pars": [6]}).status_code == 400
    assert client.post("/courses", json={"name": "", "pars": [3]}).status_code == 400


def test_get_course_404(client):
    assert client.get("/courses/99").status_code == 404


def test_create_round(client):
    r = client.post("/rounds", json={"course_id": 1, "player": "Usman"})
    assert r.status_code == 201
    view = r.get_json()
    assert view["status"] == "in_progress" and view["total"] == 0 and view["vs_par"] == 0


def test_round_validation(client):
    assert client.post("/rounds", json={"course_id": 99, "player": "A"}).status_code == 404
    assert client.post("/rounds", json={"course_id": 1, "player": ""}).status_code == 400


def test_score_and_hole_result(client):
    rid = make_round(client)
    r = client.post(f"/rounds/{rid}/scores", json={"hole": 2, "strokes": 2})
    assert r.status_code == 201
    assert r.get_json()["hole_result"] == "birdie"
    r = client.post(f"/rounds/{rid}/scores", json={"hole": 1, "strokes": 4})
    assert r.get_json()["hole_result"] == "bogey"


def test_duplicate_hole_409(client):
    rid = make_round(client)
    client.post(f"/rounds/{rid}/scores", json={"hole": 1, "strokes": 2})
    assert client.post(f"/rounds/{rid}/scores", json={"hole": 1, "strokes": 3}).status_code == 409


def test_score_validation(client):
    rid = make_round(client)
    assert client.post(f"/rounds/{rid}/scores", json={"hole": 5, "strokes": 2}).status_code == 400
    assert client.post(f"/rounds/{rid}/scores", json={"hole": 1, "strokes": 0}).status_code == 400
    assert client.post("/rounds/99/scores", json={"hole": 1, "strokes": 2}).status_code == 404


def test_complete_round_total_and_vs_par(client):
    rid = make_round(client)
    view = play(client, rid, [2, 2, 3, 3]).get_json()
    assert view["status"] == "complete"
    assert view["total"] == 10 and view["vs_par"] == 0 and view["holes_played"] == 4


def test_vs_par_mid_round_uses_played_holes(client):
    rid = make_round(client)
    view = client.post(f"/rounds/{rid}/scores", json={"hole": 1, "strokes": 1}).get_json()
    assert view["total"] == 1 and view["vs_par"] == -1


def test_get_round_and_404(client):
    rid = make_round(client)
    assert client.get(f"/rounds/{rid}").get_json()["player"] == "Usman"
    assert client.get("/rounds/99").status_code == 404


def test_leaderboard_completed_only_sorted(client):
    play(client, make_round(client, "Ali"), [3, 3, 3, 3])      # 12
    play(client, make_round(client, "Usman"), [2, 2, 2, 3])    # 9
    make_round(client, "Sara")                                  # incomplete, excluded
    board = client.get("/leaderboard?course_id=1").get_json()["leaderboard"]
    assert [(e["player"], e["total"], e["vs_par"]) for e in board] == [
        ("Usman", 9, -1), ("Ali", 12, 2)]


def test_leaderboard_unknown_course_404(client):
    assert client.get("/leaderboard?course_id=99").status_code == 404
