"""Tests for the window_cleaning_api Flask app, using Flask's test client."""
import pytest

from window_cleaning_api.window_cleaning_api import create_app, price_for


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _booking(client, size="medium", day="2026-12-16", time="09:00",
             windows=10, recurring=False, customer="Usman"):
    resp = client.post("/bookings", json={
        "customer_name": customer, "address": "12 Main Boulevard",
        "property_size": size, "date": day, "time": time,
        "windows": windows, "recurring": recurring})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_prices(client):
    prices = client.get("/prices").get_json()
    assert prices["base_prices"]["small"] < prices["base_prices"]["commercial"]
    assert prices["recurring_discount"] == 0.15


def test_price_by_size_and_windows(client):
    assert _booking(client, size="small")["price"] == 3000
    assert _booking(client, size="large", time="11:00", windows=20)["price"] == 9000
    assert price_for("commercial", 10, False) == 15000
    assert price_for("small", 5, False) == 3000  # under included windows: no discount


def test_recurring_discount(client):
    booking = _booking(client, windows=16, recurring=True)
    assert booking["price"] == 4760  # (5000 + 6*100) * 0.85


def test_booking_validation(client):
    base = {"customer_name": "A", "address": "1 Street", "property_size": "small",
            "date": "2026-12-16", "time": "09:00"}
    for payload in ({**base, "customer_name": " "}, {**base, "address": ""},
                    {**base, "property_size": "huge"}, {**base, "date": "2026-02-30"},
                    {**base, "time": "9am"}, {**base, "windows": 0},
                    {**base, "windows": 2.5}, {**base, "recurring": "yes"}):
        assert client.post("/bookings", json=payload).status_code == 400, payload
    assert client.post("/bookings", json="nope").status_code == 400


def test_slot_clash_conflict(client):
    _booking(client)
    resp = client.post("/bookings", json={
        "customer_name": "B", "address": "2 Street", "property_size": "small",
        "date": "2026-12-16", "time": "09:00"})
    assert resp.status_code == 409
    _booking(client, time="10:00")                 # different time is fine
    _booking(client, day="2026-12-17")             # different day is fine


def test_missing_booking_404(client):
    assert client.get("/bookings/99").status_code == 404
    assert client.post("/bookings/99/complete").status_code == 404
    assert client.post("/bookings/99/cancel").status_code == 404
    assert client.post("/bookings/99/reschedule",
                       json={"date": "2026-12-17", "time": "09:00"}).status_code == 404


def test_complete_one_off(client):
    booking = _booking(client)
    done = client.post(f"/bookings/{booking['id']}/complete").get_json()
    assert done["status"] == "completed" and done["next_booking_id"] is None
    assert client.post(f"/bookings/{booking['id']}/complete").status_code == 409
    assert client.post(f"/bookings/{booking['id']}/cancel").status_code == 409


def test_complete_recurring_rebooks_four_weeks_later(client):
    booking = _booking(client, recurring=True)
    done = client.post(f"/bookings/{booking['id']}/complete").get_json()
    assert done["next_date"] == "2027-01-13"
    nxt = client.get(f"/bookings/{done['next_booking_id']}").get_json()
    assert nxt["status"] == "booked" and nxt["date"] == "2027-01-13"
    assert nxt["price"] == booking["price"] and nxt["recurring"] is True


def test_recurring_rebook_skipped_if_slot_taken(client):
    _booking(client, day="2027-01-13", customer="Someone Else")
    booking = _booking(client, recurring=True)
    done = client.post(f"/bookings/{booking['id']}/complete").get_json()
    assert done["status"] == "completed" and done["next_booking_id"] is None


def test_cancel_frees_slot(client):
    booking = _booking(client)
    assert client.post(f"/bookings/{booking['id']}/cancel").get_json()["status"] == "cancelled"
    _booking(client, customer="Replacement")
    assert client.post(f"/bookings/{booking['id']}/cancel").status_code == 409


def test_reschedule(client):
    booking = _booking(client)
    other = _booking(client, time="11:00", customer="Other")
    moved = client.post(f"/bookings/{booking['id']}/reschedule",
                        json={"date": "2026-12-18", "time": "08:00"}).get_json()
    assert (moved["date"], moved["time"]) == ("2026-12-18", "08:00")
    clash = client.post(f"/bookings/{booking['id']}/reschedule",
                        json={"date": "2026-12-16", "time": "11:00"})
    assert clash.status_code == 409
    assert client.post(f"/bookings/{booking['id']}/reschedule",
                       json={"date": "bogus", "time": "08:00"}).status_code == 400
    client.post(f"/bookings/{other['id']}/cancel")
    assert client.post(f"/bookings/{other['id']}/reschedule",
                       json={"date": "2026-12-19", "time": "08:00"}).status_code == 409


def test_list_filters(client):
    _booking(client, recurring=True)
    _booking(client, time="11:00", customer="One Off")
    assert len(client.get("/bookings?recurring=true").get_json()) == 1
    assert len(client.get("/bookings?recurring=false").get_json()) == 1
    assert len(client.get("/bookings?status=booked").get_json()) == 2
    assert client.get("/bookings?status=bogus").status_code == 400
    assert client.get("/bookings?recurring=maybe").status_code == 400


def test_revenue(client):
    done = _booking(client, windows=16, recurring=True)
    _booking(client, time="11:00", customer="Pending")
    assert client.get("/revenue").get_json()["total_revenue"] == 0
    client.post(f"/bookings/{done['id']}/complete")
    revenue = client.get("/revenue").get_json()
    assert revenue == {"completed_bookings": 1, "total_revenue": 4760,
                       "recurring_customers": 1}
