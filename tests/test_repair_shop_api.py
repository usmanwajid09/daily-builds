"""Tests for repair_shop_api, using Flask's test client."""
import pytest

from repair_shop_api.app import STATUS_FLOW, create_app, next_status


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _ticket(client, **over):
    payload = {"customer_name": "Usman", "device": "laptop",
               "issue": "cracked screen", **over}
    resp = client.post("/tickets", json=payload)
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_create_ticket_defaults(client):
    ticket = _ticket(client)
    assert ticket == {"id": 1, "customer_name": "Usman", "device": "laptop",
                      "issue": "cracked screen", "contact": "",
                      "estimated_cost": 0.0, "status": "received"}
    assert client.get("/tickets/1").get_json() == ticket


def test_ticket_validation(client):
    for payload in ({}, {"customer_name": "A", "device": "phone"},
                    {"customer_name": "A", "device": "phone", "issue": " "},
                    {"customer_name": "A", "device": "phone", "issue": "x",
                     "estimated_cost": -5},
                    {"customer_name": "A", "device": "phone", "issue": "x",
                     "estimated_cost": "50"}):
        assert client.post("/tickets", json=payload).status_code == 400, payload
    assert client.post("/tickets", json="nope").status_code == 400


def test_missing_ticket_404(client):
    assert client.get("/tickets/99").status_code == 404
    assert client.post("/tickets/99/advance").status_code == 404


def test_next_status_helper():
    assert [next_status(s) for s in STATUS_FLOW] == [
        "diagnosing", "repairing", "ready", "collected", None]
    assert next_status("unknown") is None


def test_full_status_flow_via_advance(client):
    ticket = _ticket(client)
    seen = []
    for _ in range(4):
        ticket = client.post(f"/tickets/{ticket['id']}/advance").get_json()
        seen.append(ticket["status"])
    assert seen == ["diagnosing", "repairing", "ready", "collected"]


def test_advance_past_collected_409(client):
    ticket = _ticket(client)
    for _ in range(4):
        client.post(f"/tickets/{ticket['id']}/advance")
    assert client.post(f"/tickets/{ticket['id']}/advance").status_code == 409


def test_status_endpoint_next_step_only(client):
    ticket = _ticket(client)
    resp = client.post(f"/tickets/{ticket['id']}/status", json={"status": "diagnosing"})
    assert resp.get_json()["status"] == "diagnosing"
    # Skipping repairing is a conflict; going backwards too.
    assert client.post(f"/tickets/{ticket['id']}/status",
                       json={"status": "ready"}).status_code == 409
    assert client.post(f"/tickets/{ticket['id']}/status",
                       json={"status": "received"}).status_code == 409


def test_status_validation(client):
    ticket = _ticket(client)
    assert client.post(f"/tickets/{ticket['id']}/status",
                       json={"status": "done"}).status_code == 400
    assert client.post(f"/tickets/{ticket['id']}/status", json={}).status_code == 400
    assert client.post("/tickets/99/status",
                       json={"status": "diagnosing"}).status_code == 404


def test_estimate_update(client):
    ticket = _ticket(client, estimated_cost=120)
    updated = client.post(f"/tickets/{ticket['id']}/estimate",
                          json={"estimated_cost": 145.5}).get_json()
    assert updated["estimated_cost"] == 145.5
    assert client.get(f"/tickets/{ticket['id']}").get_json()["estimated_cost"] == 145.5


def test_estimate_validation(client):
    ticket = _ticket(client)
    for payload in ({}, {"estimated_cost": -1}, {"estimated_cost": "10"}):
        assert client.post(f"/tickets/{ticket['id']}/estimate",
                           json=payload).status_code == 400
    assert client.post("/tickets/99/estimate",
                       json={"estimated_cost": 10}).status_code == 404


def test_estimate_after_collected_409(client):
    ticket = _ticket(client)
    for _ in range(4):
        client.post(f"/tickets/{ticket['id']}/advance")
    assert client.post(f"/tickets/{ticket['id']}/estimate",
                       json={"estimated_cost": 10}).status_code == 409


def test_list_filter_by_status(client):
    first, second = _ticket(client), _ticket(client, device="phone", issue="battery")
    client.post(f"/tickets/{first['id']}/advance")
    assert len(client.get("/tickets").get_json()) == 2
    assert [t["id"] for t in client.get("/tickets?status=diagnosing").get_json()] == [first["id"]]
    assert [t["id"] for t in client.get("/tickets?status=received").get_json()] == [second["id"]]
    assert client.get("/tickets?status=done").status_code == 400


def test_stats(client):
    _ticket(client, estimated_cost=100)
    second = _ticket(client, device="phone", issue="battery", estimated_cost=50.25)
    client.post(f"/tickets/{second['id']}/advance")
    stats = client.get("/stats").get_json()
    assert stats["total_tickets"] == 2
    assert stats["by_status"]["received"] == 1 and stats["by_status"]["diagnosing"] == 1
    assert stats["total_estimated_cost"] == 150.25
