"""Tests for the savings_goal_api Flask app, using Flask's test client."""
import pytest

from savings_goal_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _goal(client, name="New laptop", target=150000, deadline="2027-06-30"):
    return client.post("/goals", json={"name": name, "target": target, "deadline": deadline})


def test_list_goals_starts_empty(client):
    assert client.get("/goals").get_json() == []


def test_create_goal_returns_201_with_zero_progress(client):
    resp = _goal(client)
    assert resp.status_code == 201
    body = resp.get_json()
    assert body["name"] == "New laptop"
    assert body["saved"] == 0
    assert body["progress_pct"] == 0.0
    assert body["remaining"] == 150000
    assert body["on_track"] is True
    assert body["complete"] is False


def test_create_goal_rejects_non_positive_target(client):
    assert _goal(client, target=0).status_code == 400
    assert _goal(client, target=-100).status_code == 400


def test_create_goal_rejects_bad_or_past_deadline(client):
    assert _goal(client, deadline="30-06-2027").status_code == 400
    assert _goal(client, deadline="2020-01-01").status_code == 400


def test_create_goal_rejects_missing_name(client):
    assert client.post("/goals", json={"target": 1000, "deadline": "2027-01-01"}).status_code == 400


def test_list_goals_sorted_by_deadline(client):
    _goal(client, "Late", 1000, "2027-12-31")
    _goal(client, "Early", 1000, "2027-01-31")
    _goal(client, "Mid", 1000, "2027-06-30")
    names = [g["name"] for g in client.get("/goals").get_json()]
    assert names == ["Early", "Mid", "Late"]


def test_deposit_updates_progress(client):
    goal_id = _goal(client, target=1000).get_json()["id"]
    resp = client.post(f"/goals/{goal_id}/deposit", json={"amount": 250})
    assert resp.status_code == 200
    assert resp.get_json()["saved"] == 250
    assert resp.get_json()["progress_pct"] == 25.0
    assert resp.get_json()["remaining"] == 750


def test_deposit_rejects_bad_amount(client):
    goal_id = _goal(client).get_json()["id"]
    assert client.post(f"/goals/{goal_id}/deposit", json={"amount": 0}).status_code == 400
    assert client.post(f"/goals/{goal_id}/deposit", json={"amount": -5}).status_code == 400
    assert client.post(f"/goals/{goal_id}/deposit", json={}).status_code == 400


def test_withdraw_and_overdraw_rejected(client):
    goal_id = _goal(client, target=1000).get_json()["id"]
    client.post(f"/goals/{goal_id}/deposit", json={"amount": 400})
    resp = client.post(f"/goals/{goal_id}/withdraw", json={"amount": 150})
    assert resp.get_json()["saved"] == 250
    assert client.post(f"/goals/{goal_id}/withdraw", json={"amount": 251}).status_code == 400


def test_goal_complete_at_target(client):
    goal_id = _goal(client, target=100).get_json()["id"]
    body = client.post(f"/goals/{goal_id}/deposit", json={"amount": 100}).get_json()
    assert body["complete"] is True
    assert body["progress_pct"] == 100.0


def test_missing_goal_returns_404(client):
    assert client.get("/goals/999").status_code == 404
    assert client.post("/goals/999/deposit", json={"amount": 1}).status_code == 404


def test_summary_totals(client):
    first = _goal(client, "A", 1000, "2027-01-31").get_json()["id"]
    second = _goal(client, "B", 2000, "2027-06-30").get_json()["id"]
    client.post(f"/goals/{first}/deposit", json={"amount": 1000})
    client.post(f"/goals/{second}/deposit", json={"amount": 500})
    summary = client.get("/goals/summary").get_json()
    assert summary["total_goals"] == 2
    assert summary["total_target"] == 3000
    assert summary["total_saved"] == 1500
    assert summary["overall_progress_pct"] == 50.0
    assert summary["goals_complete"] == 1


def test_delete_goal(client):
    goal_id = _goal(client).get_json()["id"]
    assert client.delete(f"/goals/{goal_id}").status_code == 200
    assert client.get(f"/goals/{goal_id}").status_code == 404
    assert client.delete("/goals/999").status_code == 404
