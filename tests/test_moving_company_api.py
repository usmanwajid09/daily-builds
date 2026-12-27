import pytest

from moving_company_api.moving_company_api import create_app


@pytest.fixture()
def client():
    return create_app().test_client()


def book(client, **over):
    payload = {"customer": "Ayesha", "truck_size": "medium",
               "date": "2026-12-30", "distance_km": 25, "volume_m3": 12,
               "crew_size": 3}
    payload.update(over)
    return client.post("/bookings", json=payload)


def test_health_and_trucks(client):
    assert client.get("/health").get_json()["status"] == "ok"
    assert client.get("/trucks").get_json()["trucks"]["large"]["fleet"] == 1


def test_pricing_math(client):
    b = book(client).get_json()  # 350 + 25*2 + 12*10 + 1*40
    assert b["price"] == 560.0 and b["crew_fee"] == 40.0


def test_deposit_is_quarter(client):
    assert book(client).get_json()["deposit_due"] == 140.0


def test_included_crew_free(client):
    b = book(client, crew_size=2).get_json()
    assert b["crew_fee"] == 0.0 and b["price"] == 520.0


def test_invalid_truck_size(client):
    assert book(client, truck_size="huge").status_code == 400


def test_negative_distance_rejected(client):
    assert book(client, distance_km=-5).status_code == 400


def test_crew_out_of_range(client):
    assert book(client, crew_size=9).status_code == 400


def test_bad_date_rejected(client):
    assert book(client, date="30/12/2026").status_code == 400


def test_unknown_booking_404(client):
    assert client.get("/bookings/999").status_code == 404


def test_daily_capacity_conflict(client):
    assert book(client, truck_size="large").status_code == 201
    assert book(client, truck_size="large", customer="Bilal").status_code == 409
    # a different day is fine
    assert book(client, truck_size="large", date="2026-12-31").status_code == 201


def test_cancel_frees_capacity(client):
    b = book(client, truck_size="large").get_json()
    client.post(f"/bookings/{b['id']}/cancel")
    assert book(client, truck_size="large", customer="Bilal").status_code == 201


def test_availability(client):
    book(client, truck_size="large")
    a = client.get("/availability?date=2026-12-30").get_json()["availability"]
    assert a["large"]["available"] == 0 and a["small"]["available"] == 3


def test_summary(client):
    b1 = book(client).get_json()
    book(client, truck_size="small", distance_km=8, volume_m3=4, crew_size=2)
    client.post(f"/bookings/{b1['id']}/complete")
    s = client.get("/summary").get_json()
    assert s["completed"] == 1 and s["revenue"] == 560.0
    assert s["booked_value"] == 560.0 + 244.0  # small: 200+12+32
