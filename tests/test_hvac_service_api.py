import pytest
from hvac_service_api import create_app, price_for

@pytest.fixture()
def client():
    return create_app().test_client()

def book(client, **over):
    payload = {"customer": "Hotel Pearl", "service": "maintenance",
               "date": "2027-01-12", "time": "10:00"}
    payload.update(over)
    return client.post("/appointments", json=payload)

def test_prices(client):
    data = client.get("/prices").get_json()
    assert data["base_prices"]["maintenance"] == 6000
    assert data["system_surcharge"]["central"] == 3000
    assert data["contract_discount"] == 0.20

def test_price_for_units_surcharge_contract():
    assert price_for("maintenance", "split_ac", 1) == 6000
    assert price_for("maintenance", "central", 4) == 36000
    assert price_for("maintenance", "central", 4, contract=True) == 28800.0

def test_create_appointment(client):
    r = book(client, system_type="central", units=4, contract=True)
    assert r.status_code == 201
    appt = r.get_json()
    assert appt["price"] == 28800.0 and appt["status"] == "booked"

def test_defaults(client):
    appt = book(client).get_json()
    assert appt["system_type"] == "split_ac" and appt["units"] == 1
    assert appt["price"] == 6000

def test_slot_clash_409(client):
    assert book(client).status_code == 201
    assert book(client, customer="Dana").status_code == 409

def test_cancelled_slot_frees_up(client):
    appt = book(client).get_json()
    client.post(f"/appointments/{appt['id']}/cancel")
    assert book(client, customer="Dana").status_code == 201

def test_invalid_service_and_system_400(client):
    assert book(client, service="plumbing").status_code == 400
    assert book(client, system_type="window").status_code == 400

def test_invalid_date_time_units_400(client):
    assert book(client, date="2027-13-01").status_code == 400
    assert book(client, time="9am").status_code == 400
    assert book(client, units=0).status_code == 400
    assert book(client, units=21).status_code == 400
    assert book(client, customer="").status_code == 400
    assert book(client, contract="yes").status_code == 400

def test_missing_body_400(client):
    assert client.post("/appointments", data="x",
                       content_type="text/plain").status_code == 400

def test_get_and_404(client):
    appt = book(client).get_json()
    assert client.get(f"/appointments/{appt['id']}").status_code == 200
    assert client.get("/appointments/999").status_code == 404
    assert client.post("/appointments/999/cancel").status_code == 404

def test_complete_and_revenue(client):
    appt = book(client, units=2).get_json()
    client.post(f"/appointments/{appt['id']}/complete")
    assert client.get("/revenue").get_json() == {
        "total_revenue": 12000, "completed_appointments": 1}

def test_double_transition_409(client):
    appt = book(client).get_json()
    client.post(f"/appointments/{appt['id']}/cancel")
    assert client.post(f"/appointments/{appt['id']}/complete").status_code == 409
    assert client.post(f"/appointments/{appt['id']}/cancel").status_code == 409

def test_list_filter_and_summary(client):
    a = book(client).get_json()
    book(client, customer="Dana", service="repair", time="13:00")
    client.post(f"/appointments/{a['id']}/complete")
    assert len(client.get("/appointments?status=booked").get_json()["appointments"]) == 1
    assert client.get("/appointments?status=nope").status_code == 400
    s = client.get("/summary").get_json()
    assert s["total_appointments"] == 2 and s["completed"] == 1
    assert s["total_revenue"] == 6000
    assert s["revenue_by_service"] == {"maintenance": 6000}
