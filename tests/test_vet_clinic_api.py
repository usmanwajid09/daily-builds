"""Tests for the vet_clinic_api Flask app, using Flask's test client."""
import pytest

from vet_clinic_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _owner(client, name="Usman", phone="0300-1111111"):
    return client.post("/owners", json={"name": name, "phone": phone})


def _pet(client, owner_id, name="Simba", species="cat", age=3):
    return client.post(
        "/pets", json={"owner_id": owner_id, "name": name, "species": species, "age": age}
    )


def _appt(client, pet_id, vet="Dr. Sana", date="2026-12-03", start="10:00", duration=30):
    return client.post(
        "/appointments",
        json={"pet_id": pet_id, "vet": vet, "date": date, "start_time": start,
              "duration_min": duration},
    )


@pytest.fixture
def pet_id(client):
    owner_id = _owner(client).get_json()["id"]
    return _pet(client, owner_id).get_json()["id"]


def test_owners_and_pets_crud(client):
    owner = _owner(client).get_json()
    assert owner["name"] == "Usman"
    pet = _pet(client, owner["id"]).get_json()
    assert pet["species"] == "cat"
    detail = client.get(f"/owners/{owner['id']}").get_json()
    assert len(detail["pets"]) == 1
    assert client.get(f"/pets/{pet['id']}").get_json()["name"] == "Simba"


def test_create_owner_rejects_missing_fields(client):
    assert client.post("/owners", json={"name": "X"}).status_code == 400
    assert client.post("/owners", json={"phone": "0300"}).status_code == 400
    assert client.get("/owners/999").status_code == 404


def test_create_pet_requires_existing_owner(client):
    assert _pet(client, 999).status_code == 404
    owner_id = _owner(client).get_json()["id"]
    assert _pet(client, owner_id, age=-1).status_code == 400
    assert _pet(client, owner_id, species="").status_code == 400
    assert client.get("/pets/999").status_code == 404


def test_book_appointment_returns_201(client, pet_id):
    resp = _appt(client, pet_id)
    assert resp.status_code == 201
    body = resp.get_json()
    assert body["status"] == "scheduled"
    assert body["pet_name"] == "Simba"
    assert body["notes"] == []


def test_book_appointment_rejects_bad_input(client, pet_id):
    assert _appt(client, 999).status_code == 404
    assert _appt(client, pet_id, date="03-12-2026").status_code == 400
    assert _appt(client, pet_id, start="25:00").status_code == 400
    assert _appt(client, pet_id, duration=0).status_code == 400
    assert _appt(client, pet_id, vet="").status_code == 400


def test_double_booking_same_vet_returns_409(client, pet_id):
    assert _appt(client, pet_id, start="10:00").status_code == 201
    assert _appt(client, pet_id, start="10:15").status_code == 409
    assert _appt(client, pet_id, start="10:29").status_code == 409
    # Back-to-back is fine: first slot ends at 10:30.
    assert _appt(client, pet_id, start="10:30").status_code == 201


def test_same_time_different_vet_or_date_is_fine(client, pet_id):
    assert _appt(client, pet_id, vet="Dr. Sana").status_code == 201
    assert _appt(client, pet_id, vet="Dr. Ali").status_code == 201
    assert _appt(client, pet_id, vet="Dr. Sana", date="2026-12-04").status_code == 201


def test_cancelled_appointment_frees_the_slot(client, pet_id):
    appt_id = _appt(client, pet_id, start="10:00").get_json()["id"]
    client.patch(f"/appointments/{appt_id}/status", json={"status": "cancelled"})
    assert _appt(client, pet_id, start="10:00").status_code == 201


def test_appointment_status_flow(client, pet_id):
    appt_id = _appt(client, pet_id).get_json()["id"]
    resp = client.patch(f"/appointments/{appt_id}/status", json={"status": "completed"})
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "completed"
    assert client.patch(f"/appointments/{appt_id}/status", json={"status": "cancelled"}).status_code == 400
    assert client.patch(f"/appointments/{appt_id}/status", json={"status": "bogus"}).status_code == 400
    assert client.patch("/appointments/999/status", json={"status": "completed"}).status_code == 404


def test_notes_and_visit_history(client, pet_id):
    first = _appt(client, pet_id, date="2026-12-03").get_json()["id"]
    second = _appt(client, pet_id, date="2026-12-04", start="09:00").get_json()["id"]
    resp = client.post(f"/appointments/{first}/notes", json={"note": "Vaccination given."})
    assert resp.status_code == 200
    assert resp.get_json()["notes"] == ["Vaccination given."]
    assert client.post(f"/appointments/{first}/notes", json={"note": " "}).status_code == 400
    visits = client.get(f"/pets/{pet_id}/visits").get_json()
    assert [v["id"] for v in visits] == [second, first]  # newest first
    assert visits[1]["notes"] == ["Vaccination given."]
    assert client.get("/pets/999/visits").status_code == 404


def test_list_appointments_filtered(client, pet_id):
    _appt(client, pet_id, date="2026-12-03", start="10:00")
    _appt(client, pet_id, vet="Dr. Ali", date="2026-12-03", start="11:00")
    day = client.get("/appointments", query_string={"date": "2026-12-03"}).get_json()
    assert len(day) == 2
    sana = client.get("/appointments", query_string={"vet": "Dr. Sana"}).get_json()
    assert len(sana) == 1
