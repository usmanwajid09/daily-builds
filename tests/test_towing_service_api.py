import pytest

from towing_service_api.towing_service_api import create_app


@pytest.fixture()
def client():
    return create_app().test_client()


def tow(client, **over):
    payload = {"customer": "Ayesha", "vehicle_class": "car",
               "distance_km": 12, "pickup_hour": 14}
    payload.update(over)
    return client.post("/requests", json=payload)


def test_health_and_rates(client):
    assert client.get("/health").get_json()["status"] == "ok"
    assert client.get("/rates").get_json()["hookup_fee"] == 65.0


def test_car_pricing(client):
    r = tow(client).get_json()  # 65 + 3.5*12
    assert r["price"] == 107.0 and r["after_hours"] is False


def test_vehicle_multiplier(client):
    r = tow(client, vehicle_class="truck", distance_km=10).get_json()
    assert r["price"] == 160.0  # (65+35)*1.6


def test_after_hours_from_pickup_hour(client):
    r = tow(client, pickup_hour=23).get_json()
    assert r["after_hours"] is True
    assert r["after_hours_surcharge"] == 42.8 and r["price"] == 149.8


def test_after_hours_explicit_flag(client):
    r = tow(client, pickup_hour=12, after_hours=True).get_json()
    assert r["price"] == 149.8


def test_invalid_vehicle_class(client):
    assert tow(client, vehicle_class="plane").status_code == 400


def test_invalid_distance_and_hour(client):
    assert tow(client, distance_km=0).status_code == 400
    assert tow(client, pickup_hour=25).status_code == 400


def test_unknown_request_404(client):
    assert client.get("/requests/999").status_code == 404


def test_assign_and_complete(client):
    truck = client.post("/trucks", json={"name": "Tow-1"}).get_json()
    req = tow(client).get_json()
    r = client.post(f"/requests/{req['id']}/assign", json={"truck_id": truck["id"]})
    assert r.get_json()["status"] == "assigned"
    assert client.post(f"/requests/{req['id']}/complete").get_json()["status"] == "completed"


def test_busy_truck_conflict(client):
    truck = client.post("/trucks", json={"name": "Tow-1"}).get_json()
    r1, r2 = tow(client).get_json(), tow(client, customer="Bilal").get_json()
    client.post(f"/requests/{r1['id']}/assign", json={"truck_id": truck["id"]})
    assert client.post(f"/requests/{r2['id']}/assign",
                       json={"truck_id": truck["id"]}).status_code == 409
    # truck frees up after completion
    client.post(f"/requests/{r1['id']}/complete")
    assert client.post(f"/requests/{r2['id']}/assign",
                       json={"truck_id": truck["id"]}).status_code == 200


def test_assign_unknown_truck_404(client):
    req = tow(client).get_json()
    assert client.post(f"/requests/{req['id']}/assign",
                       json={"truck_id": 999}).status_code == 404


def test_complete_pending_conflict(client):
    req = tow(client).get_json()
    assert client.post(f"/requests/{req['id']}/complete").status_code == 409


def test_summary_revenue_and_availability(client):
    truck = client.post("/trucks", json={"name": "Tow-1"}).get_json()
    req = tow(client).get_json()
    client.post(f"/requests/{req['id']}/assign", json={"truck_id": truck["id"]})
    assert client.get("/summary").get_json()["trucks_available"] == 0
    client.post(f"/requests/{req['id']}/complete")
    s = client.get("/summary").get_json()
    assert s["completed"] == 1 and s["revenue"] == 107.0
    assert s["trucks_available"] == 1
