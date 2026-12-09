"""Tests for pet_grooming_api, using Flask's test client."""
import pytest

from pet_grooming_api.app import create_app, price_for


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _groomer(client, name="Sara"):
    resp = client.post("/groomers", json={"name": name})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _appt(client, gid, **over):
    payload = {"pet_name": "Bruno", "owner_name": "Usman", "pet_size": "large",
               "service": "full_groom", "groomer_id": gid,
               "date": "2026-12-10", "time": "10:00", **over}
    return client.post("/appointments", json=payload)


def test_create_groomer(client):
    groomer = _groomer(client)
    assert groomer == {"id": 1, "name": "Sara"}
    assert client.get("/groomers/1").get_json() == groomer
    assert len(client.get("/groomers").get_json()) == 1


def test_groomer_validation_and_duplicate(client):
    assert client.post("/groomers", json={}).status_code == 400
    assert client.post("/groomers", json={"name": " "}).status_code == 400
    assert client.post("/groomers", json="nope").status_code == 400
    _groomer(client)
    assert client.post("/groomers", json={"name": "sara"}).status_code == 409


def test_missing_groomer_404(client):
    assert client.get("/groomers/99").status_code == 404


def test_price_for_sizes():
    assert price_for("bath", "small") == 20.0
    assert price_for("bath", "medium") == 25.0
    assert price_for("full_groom", "large") == 82.5
    assert price_for("unknown", "small") is None
    assert price_for("bath", "huge") is None


def test_pricing_endpoint(client):
    pricing = client.get("/pricing").get_json()
    assert pricing["haircut"] == {"small": 35.0, "medium": 43.75, "large": 52.5}
    assert set(pricing) == {"bath", "haircut", "full_groom", "nail_trim"}


def test_book_appointment_price_and_duration(client):
    groomer = _groomer(client)
    resp = _appt(client, groomer["id"])
    assert resp.status_code == 201
    appt = resp.get_json()
    assert appt["price"] == 82.5 and appt["duration_minutes"] == 90
    assert appt["status"] == "scheduled"
    assert client.get(f"/appointments/{appt['id']}").get_json() == appt


def test_appointment_validation(client):
    groomer = _groomer(client)
    for over in ({"pet_name": ""}, {"owner_name": ""}, {"service": "spa"},
                 {"pet_size": "huge"}, {"date": "10-12-2026"}, {"time": "25:00"},
                 {"duration_minutes": 5}, {"groomer_id": "1"},
                 {"time": "23:30", "duration_minutes": 60}):
        assert _appt(client, groomer["id"], **over).status_code == 400, over
    assert client.post("/appointments", json="nope").status_code == 400


def test_appointment_unknown_groomer_404(client):
    assert _appt(client, 99).status_code == 404


def test_groomer_slot_conflict(client):
    groomer = _groomer(client)
    assert _appt(client, groomer["id"]).status_code == 201  # 10:00-11:30
    clash = _appt(client, groomer["id"], pet_name="Milo", service="bath",
                  pet_size="small", time="11:00")
    assert clash.status_code == 409


def test_adjacent_and_other_groomer_allowed(client):
    groomer, other = _groomer(client), _groomer(client, "Ali")
    assert _appt(client, groomer["id"]).status_code == 201
    assert _appt(client, groomer["id"], pet_name="Milo", time="11:30").status_code == 201
    assert _appt(client, other["id"], pet_name="Milo").status_code == 201


def test_cancel_frees_slot(client):
    groomer = _groomer(client)
    appt = _appt(client, groomer["id"]).get_json()
    assert client.post(f"/appointments/{appt['id']}/cancel").get_json()["status"] == "cancelled"
    assert _appt(client, groomer["id"], pet_name="Milo").status_code == 201


def test_complete_and_terminal_transitions(client):
    groomer = _groomer(client)
    appt = _appt(client, groomer["id"]).get_json()
    assert client.post(f"/appointments/{appt['id']}/complete").get_json()["status"] == "completed"
    assert client.post(f"/appointments/{appt['id']}/cancel").status_code == 409
    assert client.post(f"/appointments/{appt['id']}/complete").status_code == 409
    assert client.post("/appointments/99/complete").status_code == 404


def test_list_filters(client):
    groomer, other = _groomer(client), _groomer(client, "Ali")
    _appt(client, groomer["id"])
    _appt(client, other["id"], pet_name="Milo", date="2026-12-11",
          service="nail_trim", pet_size="small")
    assert len(client.get("/appointments").get_json()) == 2
    assert len(client.get(f"/appointments?groomer_id={groomer['id']}").get_json()) == 1
    assert len(client.get("/appointments?date=2026-12-11").get_json()) == 1
    assert len(client.get("/appointments?status=scheduled").get_json()) == 2
    assert client.get("/appointments?groomer_id=x").status_code == 400
    assert client.get("/appointments?status=done").status_code == 400
