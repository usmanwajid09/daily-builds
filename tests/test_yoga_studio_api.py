"""Tests for yoga_studio_api, using Flask's test client."""
import pytest

from yoga_studio_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _session(client, **over):
    payload = {"title": "Sunrise Flow", "instructor": "Ayesha", "level": "beginner",
               "day": "tuesday", "time": "06:30", "capacity": 2}
    payload.update(over)
    resp = client.post("/sessions", json=payload)
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _book(client, session_id, name):
    return client.post(f"/sessions/{session_id}/book", json={"member_name": name})


def test_create_and_fetch(client):
    s = _session(client)
    assert s["spots_left"] == 2 and s["booked"] == []
    assert client.get(f"/sessions/{s['id']}").get_json() == s


def test_defaults_level_all_capacity_15(client):
    resp = client.post("/sessions", json={"title": "Open", "instructor": "Ayesha",
                                          "day": "friday", "time": "10:00"})
    assert resp.get_json()["level"] == "all" and resp.get_json()["capacity"] == 15


def test_create_validation(client):
    for payload in ({"instructor": "A", "day": "monday", "time": "7"},
                    {"title": "X", "instructor": "A", "day": "funday", "time": "7"},
                    {"title": "X", "instructor": "A", "day": "monday", "time": "7", "level": "pro"},
                    {"title": "X", "instructor": "A", "day": "monday", "time": "7", "capacity": 0},
                    {"title": "X", "instructor": " ", "day": "monday", "time": "7"}):
        assert client.post("/sessions", json=payload).status_code == 400, payload
    assert client.post("/sessions", json="nope").status_code == 400


def test_missing_session_404(client):
    assert client.get("/sessions/99").status_code == 404
    assert _book(client, 99, "Usman").status_code == 404


def test_book(client):
    s = _session(client)
    resp = _book(client, s["id"], "Usman")
    assert resp.status_code == 201 and resp.get_json()["spots_left"] == 1


def test_full_session_conflict(client):
    s = _session(client, capacity=1)
    _book(client, s["id"], "Usman")
    resp = _book(client, s["id"], "Hamza")
    assert resp.status_code == 409 and "full" in resp.get_json()["error"]


def test_duplicate_booking_conflict(client):
    s = _session(client)
    _book(client, s["id"], "Usman")
    assert _book(client, s["id"], "usman").status_code == 409


def test_book_validation(client):
    s = _session(client)
    assert client.post(f"/sessions/{s['id']}/book", json={}).status_code == 400


def test_cancel_booking(client):
    s = _session(client, capacity=1)
    _book(client, s["id"], "Usman")
    resp = client.post(f"/sessions/{s['id']}/cancel", json={"member_name": "Usman"})
    assert resp.get_json()["spots_left"] == 1
    assert _book(client, s["id"], "Hamza").status_code == 201


def test_cancel_unknown_404(client):
    s = _session(client)
    assert client.post(f"/sessions/{s['id']}/cancel",
                       json={"member_name": "Ghost"}).status_code == 404


def test_schedule_filter_by_day(client):
    _session(client)
    _session(client, title="Evening", day="wednesday", time="18:00")
    tuesday = client.get("/sessions?day=tuesday").get_json()
    assert [s["title"] for s in tuesday] == ["Sunrise Flow"]
    assert client.get("/sessions?day=bogus").status_code == 400


def test_filter_by_level_includes_all(client):
    _session(client)
    _session(client, title="Open", level="all", time="09:00")
    _session(client, title="Power", level="advanced", time="18:00")
    titles = [s["title"] for s in client.get("/sessions?level=beginner").get_json()]
    assert titles == ["Sunrise Flow", "Open"]
    assert client.get("/sessions?level=pro").status_code == 400


def test_filter_by_instructor_and_order(client):
    _session(client, day="wednesday", time="06:30")
    _session(client, title="Early", instructor="Bilal", day="monday", time="06:00")
    assert len(client.get("/sessions?instructor=ayesha").get_json()) == 1
    assert [s["day"] for s in client.get("/sessions").get_json()] == ["monday", "wednesday"]
