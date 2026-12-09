"""Tests for physiotherapy_api, using Flask's test client."""
import pytest

from physiotherapy_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _therapist(client, name="Ayesha", **over):
    resp = client.post("/therapists", json={"name": name, **over})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _appt(client, tid, **over):
    payload = {"patient_name": "Usman", "therapist_id": tid,
               "date": "2026-12-10", "time": "10:00", **over}
    return client.post("/appointments", json=payload)


def test_create_therapist_defaults(client):
    therapist = _therapist(client)
    assert therapist == {"id": 1, "name": "Ayesha", "specialty": "general"}
    assert client.get("/therapists/1").get_json() == therapist


def test_therapist_validation_and_duplicate(client):
    assert client.post("/therapists", json={}).status_code == 400
    assert client.post("/therapists", json={"name": " "}).status_code == 400
    assert client.post("/therapists", json="nope").status_code == 400
    _therapist(client)
    assert client.post("/therapists", json={"name": "ayesha"}).status_code == 409


def test_missing_therapist_404(client):
    assert client.get("/therapists/99").status_code == 404


def test_book_appointment_defaults(client):
    therapist = _therapist(client, specialty="sports")
    resp = _appt(client, therapist["id"], reason="knee rehab")
    assert resp.status_code == 201
    appt = resp.get_json()
    assert appt["duration_minutes"] == 45 and appt["status"] == "scheduled"
    assert client.get(f"/appointments/{appt['id']}").get_json() == appt


def test_appointment_validation(client):
    therapist = _therapist(client)
    for over in ({"patient_name": ""}, {"date": "10-12-2026"}, {"time": "25:00"},
                 {"duration_minutes": 10}, {"duration_minutes": 121},
                 {"therapist_id": "1"}, {"time": "23:45", "duration_minutes": 30}):
        assert _appt(client, therapist["id"], **over).status_code == 400, over
    assert client.post("/appointments", json="nope").status_code == 400


def test_appointment_unknown_therapist_404(client):
    assert _appt(client, 99).status_code == 404


def test_therapist_slot_conflict(client):
    therapist = _therapist(client)
    assert _appt(client, therapist["id"]).status_code == 201
    clash = _appt(client, therapist["id"], patient_name="Hamza", time="10:30")
    assert clash.status_code == 409


def test_adjacent_slot_allowed(client):
    therapist = _therapist(client)
    assert _appt(client, therapist["id"]).status_code == 201  # 10:00-10:45
    assert _appt(client, therapist["id"], patient_name="Hamza",
                 time="10:45").status_code == 201


def test_patient_overlap_conflict(client):
    a, b = _therapist(client), _therapist(client, "Bilal")
    assert _appt(client, a["id"]).status_code == 201
    assert _appt(client, b["id"], time="10:15").status_code == 409


def test_cancel_frees_slot(client):
    therapist = _therapist(client)
    appt = _appt(client, therapist["id"]).get_json()
    cancelled = client.post(f"/appointments/{appt['id']}/cancel")
    assert cancelled.get_json()["status"] == "cancelled"
    assert _appt(client, therapist["id"], patient_name="Hamza").status_code == 201


def test_complete_and_terminal_transitions(client):
    therapist = _therapist(client)
    appt = _appt(client, therapist["id"]).get_json()
    assert client.post(f"/appointments/{appt['id']}/complete").get_json()["status"] == "completed"
    assert client.post(f"/appointments/{appt['id']}/cancel").status_code == 409
    assert client.post(f"/appointments/{appt['id']}/complete").status_code == 409
    assert client.post("/appointments/99/cancel").status_code == 404


def test_list_filters(client):
    a, b = _therapist(client), _therapist(client, "Bilal")
    _appt(client, a["id"])
    _appt(client, b["id"], patient_name="Hamza", date="2026-12-11")
    assert len(client.get("/appointments").get_json()) == 2
    assert len(client.get(f"/appointments?therapist_id={a['id']}").get_json()) == 1
    assert len(client.get("/appointments?date=2026-12-11").get_json()) == 1
    assert len(client.get("/appointments?status=scheduled").get_json()) == 2
    assert client.get("/appointments?therapist_id=x").status_code == 400
    assert client.get("/appointments?status=done").status_code == 400


def test_patient_list(client):
    therapist = _therapist(client)
    first = _appt(client, therapist["id"]).get_json()
    _appt(client, therapist["id"], time="12:00")
    _appt(client, therapist["id"], patient_name="Hamza", time="14:00")
    client.post(f"/appointments/{first['id']}/complete")
    patients = client.get("/patients").get_json()
    assert patients == [
        {"patient_name": "Hamza", "total": 1, "scheduled": 1, "completed": 0, "cancelled": 0},
        {"patient_name": "Usman", "total": 2, "scheduled": 1, "completed": 1, "cancelled": 0}]
    assert len(client.get("/therapists").get_json()) == 1
