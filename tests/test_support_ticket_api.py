"""Tests for the support_ticket_api Flask app, using Flask's test client."""
from datetime import datetime, timedelta, timezone

import pytest

from support_ticket_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _ticket(client, title="Login fails", **overrides):
    payload = {"title": title}
    payload.update(overrides)
    return client.post("/tickets", json=payload)


def _old_ticket(client, hours, **overrides):
    past = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    return _ticket(client, created_at=past, **overrides)


def test_create_ticket_defaults():
    client = create_app().test_client()
    resp = _ticket(client, description="500 on submit")
    assert resp.status_code == 201
    ticket = resp.get_json()
    assert ticket["id"] == 1
    assert ticket["title"] == "Login fails"
    assert ticket["description"] == "500 on submit"
    assert ticket["priority"] == "medium"
    assert ticket["assignee"] is None
    assert ticket["status"] == "open"
    assert ticket["created_at"]
    # created_at parses as a recent UTC timestamp
    created = datetime.fromisoformat(ticket["created_at"].replace("Z", "+00:00"))
    assert abs((datetime.now(timezone.utc) - created).total_seconds()) < 60


def test_create_ticket_with_priority_and_assignee():
    client = create_app().test_client()
    resp = _ticket(client, priority="urgent", assignee="ali")
    assert resp.status_code == 201
    ticket = resp.get_json()
    assert ticket["priority"] == "urgent"
    assert ticket["assignee"] == "ali"


def test_create_ticket_rejects_missing_title():
    client = create_app().test_client()
    resp = client.post("/tickets", json={"priority": "high"})
    assert resp.status_code == 400
    assert "title" in resp.get_json()["error"]


def test_create_ticket_rejects_blank_and_non_string_title():
    client = create_app().test_client()
    assert client.post("/tickets", json={"title": "   "}).status_code == 400
    assert client.post("/tickets", json={"title": 42}).status_code == 400


def test_create_ticket_rejects_bad_priority_description_and_assignee():
    client = create_app().test_client()
    assert _ticket(client, priority="critical").status_code == 400
    assert _ticket(client, description=123).status_code == 400
    assert _ticket(client, assignee="  ").status_code == 400
    assert _ticket(client, assignee=7).status_code == 400


def test_create_ticket_rejects_non_json_body():
    client = create_app().test_client()
    resp = client.post("/tickets", data="not json", content_type="text/plain")
    assert resp.status_code == 400


def test_create_ticket_accepts_and_rejects_created_at():
    client = create_app().test_client()
    past = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    resp = _ticket(client, created_at=past)
    assert resp.status_code == 201
    assert resp.get_json()["created_at"] == past
    assert _ticket(client, created_at="yesterday").status_code == 400
    assert _ticket(client, created_at=12345).status_code == 400


def test_get_ticket_and_404():
    client = create_app().test_client()
    created = _ticket(client).get_json()
    resp = client.get(f"/tickets/{created['id']}")
    assert resp.status_code == 200
    assert resp.get_json()["title"] == "Login fails"
    assert client.get("/tickets/999").status_code == 404
    assert "not found" in client.get("/tickets/999").get_json()["error"]


def test_list_tickets_and_filters():
    client = create_app().test_client()
    _ticket(client, title="A", priority="high", assignee="ali")
    _ticket(client, title="B", priority="low", assignee="usman")
    _ticket(client, title="C", priority="high", assignee="ali")
    client.post("/tickets/2/status", json={"status": "closed"})

    assert len(client.get("/tickets").get_json()) == 3
    high = client.get("/tickets", query_string={"priority": "high"}).get_json()
    assert [t["title"] for t in high] == ["A", "C"]
    ali = client.get("/tickets", query_string={"assignee": "ali"}).get_json()
    assert [t["title"] for t in ali] == ["A", "C"]
    closed = client.get("/tickets", query_string={"status": "closed"}).get_json()
    assert [t["title"] for t in closed] == ["B"]
    assert client.get("/tickets", query_string={"status": "bogus"}).status_code == 400
    assert client.get("/tickets", query_string={"priority": "bogus"}).status_code == 400


def test_update_ticket():
    client = create_app().test_client()
    ticket = _ticket(client).get_json()
    resp = client.put(
        f"/tickets/{ticket['id']}",
        json={"title": "Login fails on Safari", "priority": "high", "assignee": "ali"},
    )
    assert resp.status_code == 200
    updated = resp.get_json()
    assert updated["title"] == "Login fails on Safari"
    assert updated["priority"] == "high"
    assert updated["assignee"] == "ali"
    assert updated["status"] == "open"  # unchanged


def test_update_ticket_clears_assignee():
    client = create_app().test_client()
    ticket = _ticket(client, assignee="ali").get_json()
    resp = client.put(f"/tickets/{ticket['id']}", json={"assignee": None})
    assert resp.status_code == 200
    assert resp.get_json()["assignee"] is None


def test_update_ticket_rejects_status_field_and_bad_values():
    client = create_app().test_client()
    ticket = _ticket(client).get_json()
    resp = client.put(f"/tickets/{ticket['id']}", json={"status": "closed"})
    assert resp.status_code == 400
    assert "status" in resp.get_json()["error"]
    assert client.put(f"/tickets/{ticket['id']}", json={}).status_code == 400
    assert client.put(f"/tickets/{ticket['id']}", json={"title": ""}).status_code == 400
    assert (
        client.put(f"/tickets/{ticket['id']}", json={"priority": "huge"}).status_code
        == 400
    )
    assert client.put("/tickets/999", json={"title": "x"}).status_code == 404


def test_status_happy_path_workflow():
    client = create_app().test_client()
    ticket = _ticket(client).get_json()
    for status in ("in_progress", "resolved", "closed"):
        resp = client.post(f"/tickets/{ticket['id']}/status", json={"status": status})
        assert resp.status_code == 200
        assert resp.get_json()["status"] == status


def test_status_direct_close_and_reopen_paths():
    client = create_app().test_client()
    # open -> closed directly
    first = _ticket(client, title="A").get_json()
    assert (
        client.post(f"/tickets/{first['id']}/status", json={"status": "closed"}).status_code
        == 200
    )
    # in_progress -> open (send back)
    second = _ticket(client, title="B").get_json()
    client.post(f"/tickets/{second['id']}/status", json={"status": "in_progress"})
    resp = client.post(f"/tickets/{second['id']}/status", json={"status": "open"})
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "open"
    # resolved -> in_progress (reopen)
    third = _ticket(client, title="C").get_json()
    client.post(f"/tickets/{third['id']}/status", json={"status": "in_progress"})
    client.post(f"/tickets/{third['id']}/status", json={"status": "resolved"})
    resp = client.post(f"/tickets/{third['id']}/status", json={"status": "in_progress"})
    assert resp.status_code == 200


def test_status_rejects_illegal_transitions():
    client = create_app().test_client()
    ticket = _ticket(client).get_json()
    # open -> resolved is not allowed
    resp = client.post(f"/tickets/{ticket['id']}/status", json={"status": "resolved"})
    assert resp.status_code == 400
    assert "in_progress" in resp.get_json()["error"]
    assert "closed" in resp.get_json()["error"]
    # closed is terminal
    client.post(f"/tickets/{ticket['id']}/status", json={"status": "closed"})
    resp = client.post(
        f"/tickets/{ticket['id']}/status", json={"status": "in_progress"}
    )
    assert resp.status_code == 400
    assert "closed" in resp.get_json()["error"]


def test_status_rejects_unknown_status_and_unknown_ticket():
    client = create_app().test_client()
    ticket = _ticket(client).get_json()
    resp = client.post(f"/tickets/{ticket['id']}/status", json={"status": "done"})
    assert resp.status_code == 400
    assert client.post("/tickets/999/status", json={"status": "closed"}).status_code == 404
    assert client.post(
        f"/tickets/{ticket['id']}/status", json={}
    ).status_code == 400


def test_assign_ticket():
    client = create_app().test_client()
    ticket = _ticket(client).get_json()
    resp = client.post(f"/tickets/{ticket['id']}/assign", json={"assignee": "usman"})
    assert resp.status_code == 200
    assert resp.get_json()["assignee"] == "usman"
    # reassign
    resp = client.post(f"/tickets/{ticket['id']}/assign", json={"assignee": "ali"})
    assert resp.get_json()["assignee"] == "ali"


def test_assign_rejects_bad_assignee_and_unknown_ticket():
    client = create_app().test_client()
    ticket = _ticket(client).get_json()
    assert client.post(
        f"/tickets/{ticket['id']}/assign", json={"assignee": ""}
    ).status_code == 400
    assert client.post(f"/tickets/{ticket['id']}/assign", json={}).status_code == 400
    assert client.post("/tickets/999/assign", json={"assignee": "ali"}).status_code == 404


def test_sla_breached_urgent_and_high():
    client = create_app().test_client()
    old_urgent = _old_ticket(client, 10, title="Urgent old", priority="urgent").get_json()
    _old_ticket(client, 2, title="Urgent fresh", priority="urgent")
    old_high = _old_ticket(client, 30, title="High old", priority="high").get_json()
    _old_ticket(client, 10, title="High fresh", priority="high")

    breached = client.get("/tickets/sla-breached").get_json()
    assert [t["id"] for t in breached] == [old_urgent["id"], old_high["id"]]
    for ticket in breached:
        assert ticket["sla_breached"] is True
        assert ticket["age_hours"] > 0
    urgent = breached[0]
    assert 9.9 < urgent["age_hours"] < 10.1


def test_sla_breached_medium_and_low_thresholds():
    client = create_app().test_client()
    old_medium = _old_ticket(client, 80, title="Medium old", priority="medium").get_json()
    _old_ticket(client, 50, title="Medium fresh", priority="medium")
    old_low = _old_ticket(client, 130, title="Low old", priority="low").get_json()
    _old_ticket(client, 100, title="Low fresh", priority="low")

    breached = client.get("/tickets/sla-breached").get_json()
    assert [t["id"] for t in breached] == [old_medium["id"], old_low["id"]]


def test_sla_breached_ignores_resolved_and_closed():
    client = create_app().test_client()
    old = _old_ticket(client, 100, title="Old urgent", priority="urgent").get_json()
    assert len(client.get("/tickets/sla-breached").get_json()) == 1
    client.post(f"/tickets/{old['id']}/status", json={"status": "in_progress"})
    # still breached while in_progress
    assert len(client.get("/tickets/sla-breached").get_json()) == 1
    client.post(f"/tickets/{old['id']}/status", json={"status": "resolved"})
    # resolved: no longer counted
    assert client.get("/tickets/sla-breached").get_json() == []


def test_sla_breached_route_not_swallowed_by_ticket_id_route():
    client = create_app().test_client()
    resp = client.get("/tickets/sla-breached")
    assert resp.status_code == 200
    assert resp.get_json() == []


def test_delete_ticket():
    client = create_app().test_client()
    ticket = _ticket(client).get_json()
    resp = client.delete(f"/tickets/{ticket['id']}")
    assert resp.status_code == 200
    assert resp.get_json() == {"deleted": ticket["id"]}
    assert client.get(f"/tickets/{ticket['id']}").status_code == 404
    assert client.get("/tickets").get_json() == []
    assert client.delete("/tickets/999").status_code == 404


def test_fresh_store_per_app():
    app1 = create_app()
    app1.test_client().post("/tickets", json={"title": "A"})
    app2 = create_app()
    assert app2.test_client().get("/tickets").get_json() == []
