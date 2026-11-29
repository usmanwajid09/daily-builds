"""Tests for the maintenance_api Flask app, using Flask's test client."""
from datetime import date, timedelta

import pytest

from maintenance_api.app import create_app

TODAY = date.today().isoformat()
YESTERDAY = (date.today() - timedelta(days=1)).isoformat()
TOMORROW = (date.today() + timedelta(days=1)).isoformat()


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _create(client, title="Leaking tap", category="plumbing",
            priority="high", due_date=TOMORROW, description=""):
    return client.post("/requests", json={
        "title": title, "description": description, "category": category,
        "priority": priority, "due_date": due_date})


def test_list_requests_starts_empty(client):
    assert client.get("/requests").get_json() == []
    assert client.get("/requests/overdue").get_json() == []


def test_create_request_returns_201_open_unassigned(client):
    resp = _create(client)
    assert resp.status_code == 201
    req = resp.get_json()
    assert req["id"] == 1 and req["title"] == "Leaking tap"
    assert req["status"] == "open" and req["assignee"] is None
    assert req["due_date"] == TOMORROW


def test_create_request_validates_fields(client):
    assert client.post("/requests", json={
        "category": "plumbing", "priority": "high"}).status_code == 400
    assert _create(client, category="roofing").status_code == 400
    assert _create(client, priority="critical").status_code == 400
    assert _create(client, due_date="29-11-2026").status_code == 400
    assert _create(client, due_date=None).status_code == 201


def test_get_unknown_request_is_404(client):
    assert client.get("/requests/99").status_code == 404


def test_update_request(client):
    _create(client)
    resp = client.put("/requests/1", json={"priority": "urgent"})
    assert resp.status_code == 200
    assert resp.get_json()["priority"] == "urgent"
    assert resp.get_json()["title"] == "Leaking tap"
    assert client.put("/requests/99", json={"priority": "low"}).status_code == 404
    assert client.put("/requests/1", json={"category": "nope"}).status_code == 400


def test_delete_request(client):
    _create(client)
    assert client.delete("/requests/1").status_code == 200
    assert client.get("/requests/1").status_code == 404
    assert client.delete("/requests/1").status_code == 404


def test_status_workflow_open_to_in_progress_to_resolved(client):
    _create(client)
    step1 = client.post("/requests/1/status", json={"status": "in_progress"})
    assert step1.status_code == 200
    assert step1.get_json()["status"] == "in_progress"
    step2 = client.post("/requests/1/status", json={"status": "resolved"})
    assert step2.status_code == 200
    assert step2.get_json()["status"] == "resolved"


def test_status_open_to_resolved_directly(client):
    _create(client)
    resp = client.post("/requests/1/status", json={"status": "resolved"})
    assert resp.status_code == 200


def test_status_resolved_is_terminal(client):
    _create(client)
    client.post("/requests/1/status", json={"status": "resolved"})
    for target in ("open", "in_progress"):
        assert client.post("/requests/1/status",
                           json={"status": target}).status_code == 400


def test_status_same_value_is_409_and_bad_value_is_400(client):
    _create(client)
    assert client.post("/requests/1/status",
                       json={"status": "open"}).status_code == 409
    assert client.post("/requests/1/status",
                       json={"status": "done"}).status_code == 400
    assert client.post("/requests/99/status",
                       json={"status": "resolved"}).status_code == 404


def test_status_can_reopen_from_in_progress(client):
    _create(client)
    client.post("/requests/1/status", json={"status": "in_progress"})
    resp = client.post("/requests/1/status", json={"status": "open"})
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "open"


def test_assign_moves_open_to_in_progress(client):
    _create(client)
    resp = client.post("/requests/1/assign", json={"assignee": "Ahmed"})
    assert resp.status_code == 200
    assert resp.get_json()["assignee"] == "Ahmed"
    assert resp.get_json()["status"] == "in_progress"
    assert client.post("/requests/1/assign", json={"assignee": ""}).status_code == 400
    assert client.post("/requests/99/assign",
                       json={"assignee": "X"}).status_code == 404


def test_overdue_flags_only_unresolved_past_due(client):
    _create(client, "Old leak", due_date=YESTERDAY)
    _create(client, "Old light", "electrical", "low", YESTERDAY)
    _create(client, "Future job", "hvac", "low", TOMORROW)
    client.post("/requests/2/status", json={"status": "resolved"})
    overdue = client.get("/requests/overdue").get_json()
    assert [r["id"] for r in overdue] == [1]


def test_list_filters(client):
    _create(client, "Tap", "plumbing", "high")
    _create(client, "Light", "electrical", "low")
    _create(client, "AC", "hvac", "urgent")
    client.post("/requests/1/assign", json={"assignee": "Ahmed"})
    assert len(client.get("/requests?category=plumbing").get_json()) == 1
    assert len(client.get("/requests?priority=urgent").get_json()) == 1
    assert len(client.get("/requests?status=in_progress").get_json()) == 1
    assert len(client.get("/requests?assignee=Ahmed").get_json()) == 1
    assert client.get("/requests?status=bogus").status_code == 400


def test_stats_counts(client):
    _create(client, "A", due_date=YESTERDAY)
    _create(client, "B", "electrical", "low", TOMORROW)
    _create(client, "C", "hvac", "low", TOMORROW)
    client.post("/requests/2/status", json={"status": "resolved"})
    client.post("/requests/3/assign", json={"assignee": "Sara"})
    stats = client.get("/stats").get_json()
    assert stats == {"total_requests": 3, "open": 1, "in_progress": 1,
                     "resolved": 1, "overdue": 1}
