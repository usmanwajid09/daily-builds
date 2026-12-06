"""Tests for the car_wash_api Flask app, using Flask's test client."""
import pytest

from car_wash_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


BASIC = {"name": "Basic Wash", "price": 800, "duration_minutes": 30}
PREMIUM = {"name": "Premium Wash", "price": 2000, "duration_minutes": 60}


def _make_package(client, **overrides):
    payload = {**BASIC, **overrides}
    resp = client.post("/packages", json=payload)
    assert resp.status_code == 201
    return resp.get_json()


def _book(client, package_id, date="2026-12-20", start_time="10:00", **overrides):
    payload = {
        "customer_name": "Usman Wajid",
        "car_plate": "LHR-123",
        "package_id": package_id,
        "date": date,
        "start_time": start_time,
    }
    payload.update(overrides)
    return client.post("/bookings", json=payload)


def test_create_package_returns_201_with_id(client):
    resp = client.post("/packages", json=BASIC)
    assert resp.status_code == 201
    data = resp.get_json()
    assert data["id"] == 1
    assert data["name"] == "Basic Wash"
    assert data["price"] == 800
    assert data["duration_minutes"] == 30


def test_create_package_validation_errors_are_400(client):
    assert client.post("/packages", json={"price": 800, "duration_minutes": 30}).status_code == 400
    assert client.post("/packages", json={"name": "", "price": 800, "duration_minutes": 30}).status_code == 400
    assert client.post("/packages", json={"name": "X", "price": 0, "duration_minutes": 30}).status_code == 400
    assert client.post("/packages", json={"name": "X", "price": -50, "duration_minutes": 30}).status_code == 400
    assert client.post("/packages", json={"name": "X", "price": "free", "duration_minutes": 30}).status_code == 400
    assert client.post("/packages", json={"name": "X", "price": 800, "duration_minutes": 0}).status_code == 400
    assert client.post("/packages", json={"name": "X", "price": 800, "duration_minutes": 30.5}).status_code == 400


def test_list_and_get_packages(client):
    basic = _make_package(client)
    premium = _make_package(client, **PREMIUM)
    packages = client.get("/packages").get_json()
    assert [p["id"] for p in packages] == [basic["id"], premium["id"]]
    assert client.get(f"/packages/{premium['id']}").get_json()["name"] == "Premium Wash"


def test_get_missing_package_is_404(client):
    resp = client.get("/packages/99")
    assert resp.status_code == 404
    assert "error" in resp.get_json()


def test_create_booking_returns_201_with_price_snapshot(client):
    package = _make_package(client, **PREMIUM)
    resp = _book(client, package["id"])
    assert resp.status_code == 201
    data = resp.get_json()
    assert data["status"] == "booked"
    assert data["price"] == 2000
    assert data["date"] == "2026-12-20"
    assert data["start_time"] == "10:00"


def test_create_booking_missing_fields_are_400(client):
    package = _make_package(client)
    assert _book(client, package["id"], customer_name="").status_code == 400
    assert _book(client, package["id"], car_plate="").status_code == 400
    assert _book(client, package["id"], date="").status_code == 400
    resp = client.post(
        "/bookings",
        json={"customer_name": "Usman", "car_plate": "LHR-1", "date": "2026-12-20", "start_time": "10:00"},
    )
    assert resp.status_code == 400


def test_create_booking_bad_date_or_time_is_400(client):
    package = _make_package(client)
    assert _book(client, package["id"], date="20-12-2026").status_code == 400
    assert _book(client, package["id"], date="2026-13-01").status_code == 400
    assert _book(client, package["id"], start_time="10am").status_code == 400
    assert _book(client, package["id"], start_time="25:00").status_code == 400


def test_create_booking_unknown_package_is_404(client):
    resp = _book(client, 99)
    assert resp.status_code == 404
    assert "error" in resp.get_json()


def test_slot_conflict_is_409_and_cancelled_slot_frees_up(client):
    package = _make_package(client)
    assert _book(client, package["id"]).status_code == 201
    clash = _book(client, package["id"])
    assert clash.status_code == 409
    booking = client.get("/bookings").get_json()[0]
    assert client.post(f"/bookings/{booking['id']}/cancel").status_code == 200
    assert _book(client, package["id"]).status_code == 201


def test_get_bookings_and_date_filter(client):
    package = _make_package(client)
    _book(client, package["id"], date="2026-12-20", start_time="10:00")
    _book(client, package["id"], date="2026-12-21", start_time="10:00")
    assert len(client.get("/bookings").get_json()) == 2
    filtered = client.get("/bookings?date=2026-12-21").get_json()
    assert len(filtered) == 1
    assert filtered[0]["date"] == "2026-12-21"
    assert client.get("/bookings?date=not-a-date").status_code == 400


def test_get_missing_booking_is_404(client):
    assert client.get("/bookings/99").status_code == 404


def test_complete_booking_and_conflicts(client):
    package = _make_package(client)
    booking = _book(client, package["id"]).get_json()
    resp = client.post(f"/bookings/{booking['id']}/complete")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "completed"
    assert client.post(f"/bookings/{booking['id']}/complete").status_code == 409
    assert client.post(f"/bookings/{booking['id']}/cancel").status_code == 409


def test_cancel_booking_and_conflicts(client):
    package = _make_package(client)
    booking = _book(client, package["id"]).get_json()
    resp = client.post(f"/bookings/{booking['id']}/cancel")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "cancelled"
    assert client.post(f"/bookings/{booking['id']}/cancel").status_code == 409
    assert client.post(f"/bookings/{booking['id']}/complete").status_code == 409


def test_complete_or_cancel_missing_booking_is_404(client):
    assert client.post("/bookings/99/complete").status_code == 404
    assert client.post("/bookings/99/cancel").status_code == 404


def test_revenue_counts_completed_only(client):
    package = _make_package(client)
    premium = _make_package(client, **PREMIUM)
    b1 = _book(client, premium["id"], start_time="10:00").get_json()
    b2 = _book(client, package["id"], start_time="11:00").get_json()
    b3 = _book(client, package["id"], date="2026-12-21", start_time="10:00").get_json()
    client.post(f"/bookings/{b1['id']}/complete")
    client.post(f"/bookings/{b2['id']}/cancel")
    revenue = client.get("/revenue").get_json()
    assert revenue == {"completed_bookings": 1, "total_revenue": 2000}
    day = client.get("/revenue?date=2026-12-20").get_json()
    assert day == {"completed_bookings": 1, "total_revenue": 2000}
    other = client.get("/revenue?date=2026-12-21").get_json()
    assert other == {"completed_bookings": 0, "total_revenue": 0}
    assert client.get("/revenue?date=nope").status_code == 400
