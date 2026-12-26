import pytest
from electrician_api import create_app, price_for

@pytest.fixture()
def client():
    return create_app().test_client()

def book(client, **over):
    payload = {"customer": "Ayesha", "service": "wiring",
               "date": "2027-01-10", "time": "09:00"}
    payload.update(over)
    return client.post("/jobs", json=payload)

def test_prices(client):
    data = client.get("/prices").get_json()
    assert data["base_prices"]["wiring"] == 8000
    assert data["hourly_rate"] == 1500

def test_price_for_hours_and_emergency():
    assert price_for("wiring", 1) == 8000
    assert price_for("wiring", 3) == 11000
    assert price_for("repair", 1, emergency=True) == 6000

def test_create_job(client):
    r = book(client, hours=3)
    assert r.status_code == 201
    job = r.get_json()
    assert job["price"] == 11000 and job["status"] == "booked" and job["id"] == 1

def test_slot_clash_409(client):
    assert book(client).status_code == 201
    assert book(client, customer="Bilal").status_code == 409

def test_cancelled_slot_frees_up(client):
    job = book(client).get_json()
    client.post(f"/jobs/{job['id']}/cancel")
    assert book(client, customer="Bilal").status_code == 201

def test_invalid_service_400(client):
    assert book(client, service="plumbing").status_code == 400

def test_invalid_date_and_time_400(client):
    assert book(client, date="10-01-2027").status_code == 400
    assert book(client, date="2027-02-30").status_code == 400
    assert book(client, time="25:00").status_code == 400

def test_invalid_hours_and_customer_400(client):
    assert book(client, hours=0).status_code == 400
    assert book(client, hours=13).status_code == 400
    assert book(client, customer="  ").status_code == 400
    assert book(client, emergency="yes").status_code == 400

def test_missing_body_400(client):
    assert client.post("/jobs", data="x", content_type="text/plain").status_code == 400

def test_get_and_404(client):
    job = book(client).get_json()
    assert client.get(f"/jobs/{job['id']}").status_code == 200
    assert client.get("/jobs/999").status_code == 404
    assert client.post("/jobs/999/complete").status_code == 404

def test_complete_and_revenue(client):
    job = book(client, hours=3).get_json()
    r = client.post(f"/jobs/{job['id']}/complete")
    assert r.get_json()["status"] == "completed"
    assert client.get("/revenue").get_json() == {"total_revenue": 11000, "completed_jobs": 1}

def test_double_transition_409(client):
    job = book(client).get_json()
    client.post(f"/jobs/{job['id']}/complete")
    assert client.post(f"/jobs/{job['id']}/complete").status_code == 409
    assert client.post(f"/jobs/{job['id']}/cancel").status_code == 409

def test_list_filter_and_summary(client):
    a = book(client).get_json()
    book(client, customer="Bilal", service="repair", time="11:00")
    client.post(f"/jobs/{a['id']}/complete")
    assert len(client.get("/jobs?status=booked").get_json()["jobs"]) == 1
    assert client.get("/jobs?status=nope").status_code == 400
    s = client.get("/summary").get_json()
    assert s["total_jobs"] == 2 and s["completed"] == 1
    assert s["total_revenue"] == 8000 and s["revenue_by_service"] == {"wiring": 8000}
