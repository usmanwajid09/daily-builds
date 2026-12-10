"""Tests for optician_api, using Flask's test client."""
import pytest

from optician_api.app import create_app, fee_for


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _optometrist(client, name="Dr Sara"):
    resp = client.post("/optometrists", json={"name": name})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _appt(client, oid, **over):
    payload = {"patient_name": "Usman", "optometrist_id": oid,
               "date": "2026-12-10", "time": "10:00", **over}
    return client.post("/appointments", json=payload)


def test_create_optometrist(client):
    optometrist = _optometrist(client)
    assert optometrist == {"id": 1, "name": "Dr Sara"}
    assert client.get("/optometrists/1").get_json() == optometrist
    assert len(client.get("/optometrists").get_json()) == 1


def test_optometrist_validation_and_duplicate(client):
    assert client.post("/optometrists", json={}).status_code == 400
    assert client.post("/optometrists", json={"name": " "}).status_code == 400
    assert client.post("/optometrists", json="nope").status_code == 400
    _optometrist(client)
    assert client.post("/optometrists",
                       json={"name": "dr sara"}).status_code == 409


def test_missing_optometrist_404(client):
    assert client.get("/optometrists/99").status_code == 404


def test_fee_for_types():
    assert fee_for("routine") == 40.0
    assert fee_for("child") == 30.0
    assert fee_for("diabetic") == 65.0
    assert fee_for("unknown") is None


def test_book_appointment_defaults(client):
    optometrist = _optometrist(client)
    resp = _appt(client, optometrist["id"])
    assert resp.status_code == 201
    appt = resp.get_json()
    assert appt["test_type"] == "routine" and appt["fee"] == 40.0
    assert appt["duration_minutes"] == 30 and appt["status"] == "scheduled"
    assert client.get(f"/appointments/{appt['id']}").get_json() == appt


def test_book_appointment_test_type_fee(client):
    optometrist = _optometrist(client)
    appt = _appt(client, optometrist["id"],
                 test_type="contact_lens").get_json()
    assert appt["fee"] == 55.0


def test_appointment_validation(client):
    optometrist = _optometrist(client)
    for over in ({"patient_name": ""}, {"test_type": "spa"},
                 {"date": "10-12-2026"}, {"time": "25:00"},
                 {"duration_minutes": 5}, {"duration_minutes": 200},
                 {"optometrist_id": "1"},
                 {"time": "23:45", "duration_minutes": 30}):
        assert _appt(client, optometrist["id"], **over).status_code == 400, over
    assert client.post("/appointments", json="nope").status_code == 400


def test_appointment_unknown_optometrist_404(client):
    assert _appt(client, 99).status_code == 404


def test_overlap_conflict(client):
    optometrist = _optometrist(client)
    assert _appt(client, optometrist["id"]).status_code == 201  # 10:00-10:30
    clash = _appt(client, optometrist["id"], patient_name="Hamza",
                  time="10:15")
    assert clash.status_code == 409
    assert "error" in clash.get_json()


def test_adjacent_and_other_optometrist_allowed(client):
    first, other = _optometrist(client), _optometrist(client, "Dr Ali")
    assert _appt(client, first["id"]).status_code == 201
    assert _appt(client, first["id"], patient_name="Hamza",
                 time="10:30").status_code == 201
    assert _appt(client, other["id"], patient_name="Hamza").status_code == 201


def test_cancel_frees_slot(client):
    optometrist = _optometrist(client)
    appt = _appt(client, optometrist["id"]).get_json()
    cancelled = client.post(f"/appointments/{appt['id']}/cancel").get_json()
    assert cancelled["status"] == "cancelled"
    assert _appt(client, optometrist["id"],
                 patient_name="Hamza").status_code == 201


def test_complete_and_terminal_transitions(client):
    optometrist = _optometrist(client)
    appt = _appt(client, optometrist["id"]).get_json()
    done = client.post(f"/appointments/{appt['id']}/complete").get_json()
    assert done["status"] == "completed"
    assert client.post(f"/appointments/{appt['id']}/cancel").status_code == 409
    assert client.post(f"/appointments/{appt['id']}/complete").status_code == 409
    assert client.post("/appointments/99/complete").status_code == 404
    assert client.get("/appointments/99").status_code == 404


def test_list_by_date_and_filters(client):
    first, other = _optometrist(client), _optometrist(client, "Dr Ali")
    _appt(client, first["id"])
    _appt(client, other["id"], patient_name="Hamza", date="2026-12-11")
    assert len(client.get("/appointments").get_json()) == 2
    day = client.get("/appointments?date=2026-12-10").get_json()
    assert [a["patient_name"] for a in day] == ["Usman"]
    mine = client.get(f"/appointments?optometrist_id={other['id']}").get_json()
    assert [a["patient_name"] for a in mine] == ["Hamza"]
    assert client.get("/appointments?status=scheduled").status_code == 200
    assert client.get("/appointments?status=nope").status_code == 400
    assert client.get("/appointments?date=nope").status_code == 400
    assert client.get("/appointments?optometrist_id=x").status_code == 400
