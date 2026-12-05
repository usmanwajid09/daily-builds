"""Tests for the complaint_api Flask app, using Flask's test client."""
from datetime import datetime, timedelta, timezone

import pytest

from complaint_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _file(client, **overrides):
    payload = {
        "title": "Wrong amount charged",
        "description": "Charged twice.",
        "category": "billing",
        "priority": "high",
    }
    payload.update(overrides)
    return client.post("/complaints", json=payload)


def test_list_starts_empty(client):
    assert client.get("/complaints").get_json() == []


def test_create_complaint_returns_201_with_defaults(client):
    resp = _file(client)
    assert resp.status_code == 201
    body = resp.get_json()
    assert body["id"] == 1
    assert body["status"] == "open"
    assert body["sla_hours"] == 24  # high priority
    assert body["sla_breached"] is False
    assert body["created_at"]


def test_get_and_delete_round_trip(client):
    created = _file(client).get_json()
    complaint_id = created["id"]
    fetched = client.get(f"/complaints/{complaint_id}").get_json()
    assert fetched["title"] == "Wrong amount charged"
    assert fetched["category"] == "billing"
    deleted = client.delete(f"/complaints/{complaint_id}").get_json()
    assert deleted == {"deleted": complaint_id}
    assert client.get(f"/complaints/{complaint_id}").status_code == 404


def test_create_rejects_invalid_category_and_priority(client):
    resp = _file(client, category="refund")
    assert resp.status_code == 400
    assert "category" in resp.get_json()["error"]
    resp = _file(client, priority="critical")
    assert resp.status_code == 400
    assert "priority" in resp.get_json()["error"]


def test_create_rejects_missing_title_and_bad_created_at(client):
    assert _file(client, title="   ").status_code == 400
    payload = {
        "title": "x",
        "category": "service",
        "priority": "low",
        "created_at": "not-a-date",
    }
    resp = client.post("/complaints", json=payload)
    assert resp.status_code == 400
    assert "created_at" in resp.get_json()["error"]


def test_get_missing_complaint_is_404(client):
    resp = client.get("/complaints/999")
    assert resp.status_code == 404
    assert "error" in resp.get_json()


def test_list_filters_by_status_and_category(client):
    _file(client, category="billing", priority="low")
    _file(client, title="Late parcel", category="delivery", priority="urgent")
    _file(client, title="Broken item", category="product", priority="medium")
    assert len(client.get("/complaints").get_json()) == 3
    billing = client.get("/complaints", query_string={"category": "billing"})
    assert [c["category"] for c in billing.get_json()] == ["billing"]
    open_only = client.get("/complaints", query_string={"status": "open"})
    assert len(open_only.get_json()) == 3
    assert client.get(
        "/complaints", query_string={"status": "bogus"}
    ).status_code == 400
    assert client.get(
        "/complaints", query_string={"category": "bogus"}
    ).status_code == 400


def test_valid_status_workflow(client):
    created = _file(client).get_json()
    complaint_id = created["id"]
    for expected in ("in_progress", "resolved", "closed"):
        resp = client.patch(
            f"/complaints/{complaint_id}", json={"status": expected}
        )
        assert resp.status_code == 200
        assert resp.get_json()["status"] == expected


def test_invalid_status_transition_is_400(client):
    created = _file(client).get_json()
    complaint_id = created["id"]
    # Skipping a step: open -> resolved is not allowed.
    resp = client.patch(f"/complaints/{complaint_id}", json={"status": "resolved"})
    assert resp.status_code == 400
    assert "transition" in resp.get_json()["error"]
    # Backwards: in_progress -> open is not allowed.
    client.patch(f"/complaints/{complaint_id}", json={"status": "in_progress"})
    resp = client.patch(f"/complaints/{complaint_id}", json={"status": "open"})
    assert resp.status_code == 400
    # Unknown status value is also 400.
    resp = client.patch(
        f"/complaints/{complaint_id}", json={"status": "archived"}
    )
    assert resp.status_code == 400
    # Patching a missing complaint is 404.
    assert client.patch("/complaints/999", json={"status": "closed"}).status_code == 404


def test_sla_breach_flag_old_urgent_vs_fresh(client):
    now = datetime.now(timezone.utc)
    old = _file(
        client,
        title="Old urgent",
        category="service",
        priority="urgent",
        created_at=(now - timedelta(hours=6)).isoformat(),
    ).get_json()
    assert old["sla_hours"] == 4
    assert old["sla_breached"] is True
    fresh = _file(
        client, title="Fresh urgent", category="service", priority="urgent"
    ).get_json()
    assert fresh["sla_breached"] is False
    # A resolved complaint is never breached, however old it is.
    resolved = _file(
        client,
        title="Old but resolved",
        category="service",
        priority="urgent",
        created_at=(now - timedelta(hours=6)).isoformat(),
    ).get_json()
    for status in ("in_progress", "resolved"):
        client.patch(
            f"/complaints/{resolved['id']}", json={"status": status}
        )
    assert client.get(f"/complaints/{resolved['id']}").get_json()[
        "sla_breached"
    ] is False


def test_summary_endpoint(client):
    now = datetime.now(timezone.utc)
    _file(client, category="billing", priority="low")
    _file(client, title="Late parcel", category="delivery", priority="medium")
    _file(
        client,
        title="Old urgent",
        category="service",
        priority="urgent",
        created_at=(now - timedelta(hours=6)).isoformat(),
    )
    summary = client.get("/complaints/summary").get_json()
    assert summary["total"] == 3
    assert summary["by_category"]["billing"] == 1
    assert summary["by_category"]["delivery"] == 1
    assert summary["by_category"]["service"] == 1
    assert summary["by_category"]["product"] == 0
    assert summary["by_status"]["open"] == 3
    assert summary["by_status"]["closed"] == 0
    assert summary["total_breached"] == 1
