"""Tests for the waitlist_api Flask app, using Flask's test client."""
import pytest

from waitlist_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _waitlist(client, name="Dinner", capacity=3):
    return client.post("/waitlists", json={"name": name, "capacity": capacity})


def _join(client, wid, name, email, **extra):
    payload = {"name": name, "email": email}
    payload.update(extra)
    return client.post(f"/waitlists/{wid}/join", json=payload)


def _entries(client, wid):
    return client.get(f"/waitlists/{wid}/entries").get_json()


def test_list_starts_empty(client):
    assert client.get("/waitlists").get_json() == []


def test_create_waitlist_returns_201(client):
    resp = _waitlist(client, "Friday dinner", 5)
    assert resp.status_code == 201
    assert resp.get_json() == {
        "id": 1, "name": "Friday dinner", "capacity": 5, "entries": [],
    }


def test_create_validation_errors(client):
    assert _waitlist(client, "").status_code == 400
    assert _waitlist(client, "   ").status_code == 400
    assert _waitlist(client, 42).status_code == 400
    assert _waitlist(client, "X", 0).status_code == 400
    assert _waitlist(client, "X", -2).status_code == 400
    assert _waitlist(client, "X", 2.5).status_code == 400
    assert _waitlist(client, "X", "3").status_code == 400
    assert client.post("/waitlists", json={"name": "No capacity"}).status_code == 400
    assert client.post("/waitlists", json={"capacity": 3}).status_code == 400
    assert client.post("/waitlists", json="not an object").status_code == 400


def test_get_waitlist_and_404(client):
    wid = _waitlist(client, "Lunch").get_json()["id"]
    got = client.get(f"/waitlists/{wid}").get_json()
    assert got["name"] == "Lunch"
    assert got["entries"] == []
    assert client.get("/waitlists/999").status_code == 404
    assert client.get("/waitlists/999").get_json()["error"]


def test_join_defaults_and_positions(client):
    wid = _waitlist(client, "Dinner", 5).get_json()["id"]
    ali = _join(client, wid, "Ali", "ali@example.com")
    assert ali.status_code == 201
    ali = ali.get_json()
    assert ali["position"] == 1
    assert ali["priority"] == "standard"
    assert ali["status"] == "waiting"
    assert ali["joined_at"]
    omar = _join(client, wid, "Omar", "omar@example.com").get_json()
    assert omar["position"] == 2
    assert [e["name"] for e in _entries(client, wid)] == ["Ali", "Omar"]


def test_vip_jumps_ahead_of_standard(client):
    wid = _waitlist(client, "Dinner", 5).get_json()["id"]
    _join(client, wid, "Ali", "ali@example.com")
    _join(client, wid, "Omar", "omar@example.com")
    sara = _join(client, wid, "Sara", "sara@example.com", priority="vip").get_json()
    assert sara["position"] == 1
    assert [e["name"] for e in _entries(client, wid)] == ["Sara", "Ali", "Omar"]
    assert [e["position"] for e in _entries(client, wid)] == [1, 2, 3]


def test_vip_first_come_first_served_within_priority(client):
    wid = _waitlist(client, "Dinner", 5).get_json()["id"]
    _join(client, wid, "Sara", "sara@example.com", priority="vip")
    _join(client, wid, "Zara", "zara@example.com", priority="vip")
    _join(client, wid, "Ali", "ali@example.com")
    assert [e["name"] for e in _entries(client, wid)] == ["Sara", "Zara", "Ali"]


def test_join_validation_errors(client):
    wid = _waitlist(client, "Dinner", 5).get_json()["id"]
    assert _join(client, wid, "", "a@example.com").status_code == 400
    assert _join(client, wid, "   ", "a@example.com").status_code == 400
    assert _join(client, wid, 42, "a@example.com").status_code == 400
    assert _join(client, wid, "No email", "").status_code == 400
    assert _join(client, wid, "No at", "not-an-email").status_code == 400
    assert _join(client, wid, "Bad priority", "b@example.com",
                 priority="gold").status_code == 400
    assert _join(client, 999, "Ghost", "g@example.com").status_code == 404


def test_duplicate_email_is_409(client):
    wid = _waitlist(client, "Dinner", 5).get_json()["id"]
    _join(client, wid, "Ali", "ali@example.com")
    dup = _join(client, wid, "Ali again", "ali@example.com")
    assert dup.status_code == 409
    assert "already on this waitlist" in dup.get_json()["error"]
    # Same email on a different waitlist is fine.
    other = _waitlist(client, "Brunch", 5).get_json()["id"]
    assert _join(client, other, "Ali", "ali@example.com").status_code == 201


def test_capacity_enforced_with_409(client):
    wid = _waitlist(client, "Tiny", 2).get_json()["id"]
    _join(client, wid, "Ali", "ali@example.com")
    _join(client, wid, "Omar", "omar@example.com")
    full = _join(client, wid, "Zara", "zara@example.com")
    assert full.status_code == 409
    assert "full" in full.get_json()["error"]
    # A spot freed by removal can be taken again.
    entries = _entries(client, wid)
    client.delete(f"/waitlists/{wid}/entries/{entries[0]['id']}")
    assert _join(client, wid, "Zara", "zara@example.com").status_code == 201


def test_promote_top_entry_and_renumber(client):
    wid = _waitlist(client, "Dinner", 5).get_json()["id"]
    _join(client, wid, "Ali", "ali@example.com")
    _join(client, wid, "Sara", "sara@example.com", priority="vip")
    _join(client, wid, "Omar", "omar@example.com")
    promoted = client.post(f"/waitlists/{wid}/promote").get_json()
    assert promoted["name"] == "Sara"
    assert promoted["status"] == "promoted"
    assert promoted["position"] is None
    assert [e["name"] for e in _entries(client, wid)] == ["Ali", "Omar"]
    assert [e["position"] for e in _entries(client, wid)] == [1, 2]
    # Promoted entry is still on the waitlist record.
    got = client.get(f"/waitlists/{wid}").get_json()
    sara = next(e for e in got["entries"] if e["name"] == "Sara")
    assert sara["status"] == "promoted"


def test_promote_empty_waitlist_is_409(client):
    wid = _waitlist(client, "Empty", 2).get_json()["id"]
    resp = client.post(f"/waitlists/{wid}/promote")
    assert resp.status_code == 409
    assert client.post("/waitlists/999/promote").status_code == 404


def test_remove_entry_and_renumber(client):
    wid = _waitlist(client, "Dinner", 5).get_json()["id"]
    _join(client, wid, "Ali", "ali@example.com")
    omar = _join(client, wid, "Omar", "omar@example.com").get_json()
    _join(client, wid, "Zara", "zara@example.com")
    removed = client.delete(f"/waitlists/{wid}/entries/{omar['id']}").get_json()
    assert removed["name"] == "Omar"
    assert removed["status"] == "removed"
    assert removed["position"] is None
    assert [e["name"] for e in _entries(client, wid)] == ["Ali", "Zara"]
    assert [e["position"] for e in _entries(client, wid)] == [1, 2]


def test_remove_unknown_entry_is_404(client):
    wid = _waitlist(client, "Dinner", 5).get_json()["id"]
    assert client.delete(f"/waitlists/{wid}/entries/999").status_code == 404
    assert client.delete("/waitlists/999/entries/1").status_code == 404


def test_remove_already_removed_or_promoted_is_409(client):
    wid = _waitlist(client, "Dinner", 5).get_json()["id"]
    omar = _join(client, wid, "Omar", "omar@example.com").get_json()
    client.delete(f"/waitlists/{wid}/entries/{omar['id']}")
    assert client.delete(
        f"/waitlists/{wid}/entries/{omar['id']}").status_code == 409
    ali = _join(client, wid, "Ali", "ali@example.com").get_json()
    client.post(f"/waitlists/{wid}/promote")
    assert client.delete(
        f"/waitlists/{wid}/entries/{ali['id']}").status_code == 409


def test_entries_endpoint_lists_waiting_only(client):
    wid = _waitlist(client, "Dinner", 5).get_json()["id"]
    _join(client, wid, "Ali", "ali@example.com")
    _join(client, wid, "Omar", "omar@example.com")
    client.post(f"/waitlists/{wid}/promote")
    entries = _entries(client, wid)
    assert [e["name"] for e in entries] == ["Omar"]
    assert entries[0]["position"] == 1


def test_promote_all_then_empty_again(client):
    wid = _waitlist(client, "Solo", 1).get_json()["id"]
    _join(client, wid, "Ali", "ali@example.com")
    assert client.post(f"/waitlists/{wid}/promote").status_code == 200
    assert client.post(f"/waitlists/{wid}/promote").status_code == 409
    assert _entries(client, wid) == []


def test_fresh_store_per_app(client):
    other = create_app().test_client()
    assert other.get("/waitlists").get_json() == []


def test_unknown_route_is_404(client):
    assert client.get("/nope").status_code == 404
