"""Tests for music_lesson_api, using Flask's test client."""
import pytest

from music_lesson_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _lesson(client, **over):
    payload = {"teacher": "Ms Khan", "student": "Usman", "instrument": "piano",
               "slot": "2026-12-09 16:00"}
    payload.update(over)
    resp = client.post("/lessons", json=payload)
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_create_and_fetch(client):
    lesson = _lesson(client)
    assert lesson["status"] == "scheduled" and lesson["duration_minutes"] == 45
    assert client.get(f"/lessons/{lesson['id']}").get_json() == lesson


def test_create_validation(client):
    for payload in ({"student": "U", "instrument": "piano", "slot": "s"},
                    {"teacher": "T", "student": "U", "instrument": "banjo", "slot": "s"},
                    {"teacher": "T", "student": " ", "instrument": "piano", "slot": "s"},
                    {"teacher": "T", "student": "U", "instrument": "piano"},
                    {"teacher": "T", "student": "U", "instrument": "piano", "slot": "s",
                     "duration_minutes": 10},
                    {"teacher": "T", "student": "U", "instrument": "piano", "slot": "s",
                     "duration_minutes": 181}):
        assert client.post("/lessons", json=payload).status_code == 400, payload
    assert client.post("/lessons", json="nope").status_code == 400


def test_teacher_slot_conflict(client):
    _lesson(client)
    resp = client.post("/lessons", json={"teacher": "ms khan", "student": "Hamza",
                                         "instrument": "guitar", "slot": "2026-12-09 16:00"})
    assert resp.status_code == 409 and "teacher" in resp.get_json()["error"]


def test_student_slot_conflict(client):
    _lesson(client)
    resp = client.post("/lessons", json={"teacher": "Mr Ali", "student": "Usman",
                                         "instrument": "violin", "slot": "2026-12-09 16:00"})
    assert resp.status_code == 409 and "student" in resp.get_json()["error"]


def test_different_slot_ok(client):
    _lesson(client)
    assert _lesson(client, slot="2026-12-09 17:00")["id"] == 2


def test_cancel_frees_slot(client):
    lesson = _lesson(client)
    client.post(f"/lessons/{lesson['id']}/cancel")
    assert _lesson(client, student="Hamza")["student"] == "Hamza"


def test_complete_frees_slot(client):
    lesson = _lesson(client)
    client.post(f"/lessons/{lesson['id']}/complete")
    assert _lesson(client, student="Hamza")["status"] == "scheduled"


def test_complete_and_cancel_transitions(client):
    a, b = _lesson(client), _lesson(client, slot="2026-12-10 16:00")
    assert client.post(f"/lessons/{a['id']}/complete").get_json()["status"] == "completed"
    assert client.post(f"/lessons/{b['id']}/cancel").get_json()["status"] == "cancelled"


def test_double_transition_conflict(client):
    lesson = _lesson(client)
    client.post(f"/lessons/{lesson['id']}/complete")
    assert client.post(f"/lessons/{lesson['id']}/complete").status_code == 409
    assert client.post(f"/lessons/{lesson['id']}/cancel").status_code == 409


def test_missing_lesson_404(client):
    assert client.get("/lessons/99").status_code == 404
    assert client.post("/lessons/99/complete").status_code == 404
    assert client.post("/lessons/99/cancel").status_code == 404


def test_list_filters(client):
    _lesson(client)
    _lesson(client, teacher="Mr Ali", student="Hamza", instrument="guitar",
            slot="2026-12-09 17:00")
    assert len(client.get("/lessons").get_json()) == 2
    assert len(client.get("/lessons?teacher=khan").get_json()) == 1
    assert len(client.get("/lessons?student=hamza").get_json()) == 1
    assert len(client.get("/lessons?instrument=guitar").get_json()) == 1
    assert client.get("/lessons?instrument=banjo").status_code == 400


def test_status_filter(client):
    lesson = _lesson(client)
    _lesson(client, slot="2026-12-10 16:00")
    client.post(f"/lessons/{lesson['id']}/complete")
    assert len(client.get("/lessons?status=completed").get_json()) == 1
    assert len(client.get("/lessons?status=scheduled").get_json()) == 1
    assert client.get("/lessons?status=bogus").status_code == 400


def test_custom_duration(client):
    assert _lesson(client, duration_minutes=60)["duration_minutes"] == 60
