"""Tests for salon_booking_api."""
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from salon_booking_api.app import create_app


@pytest.fixture
def client():
    return create_app().test_client()


@pytest.fixture
def setup(client):
    service = client.post("/services", json={
        "name": "Haircut", "duration_minutes": 45, "price": 1500}).get_json()
    stylist = client.post("/stylists", json={
        "name": "Ayesha", "specialties": ["Haircut"]}).get_json()
    return service, stylist


def test_create_and_list_services(client):
    r = client.post("/services", json={
        "name": "Colour", "duration_minutes": 90, "price": 4000})
    assert r.status_code == 201
    assert r.get_json()["name"] == "Colour"
    assert len(client.get("/services").get_json()) == 1


def test_create_service_rejects_bad_duration(client):
    r = client.post("/services", json={"name": "Cut", "duration_minutes": 0})
    assert r.status_code == 400
    assert "duration_minutes" in r.get_json()["error"]


def test_create_service_rejects_missing_name(client):
    r = client.post("/services", json={"duration_minutes": 30})
    assert r.status_code == 400


def test_get_missing_service_404(client):
    assert client.get("/services/999").status_code == 404


def test_booking_created_with_end_time(client, setup):
    service, stylist = setup
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    r = client.post("/bookings", json={
        "service_id": service["id"], "stylist_id": stylist["id"],
        "customer_name": "Usman", "date": tomorrow, "start_time": "10:00"})
    assert r.status_code == 201
    assert r.get_json()["end_time"] == "10:45"


def test_double_booking_rejected(client, setup):
    service, stylist = setup
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    payload = {"service_id": service["id"], "stylist_id": stylist["id"],
               "customer_name": "Usman", "date": tomorrow, "start_time": "10:00"}
    assert client.post("/bookings", json=payload).status_code == 201
    clash = client.post("/bookings", json={**payload, "start_time": "10:30"})
    assert clash.status_code == 409
    assert "already booked" in clash.get_json()["error"]


def test_non_overlapping_booking_allowed(client, setup):
    service, stylist = setup
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    base = {"service_id": service["id"], "stylist_id": stylist["id"],
            "date": tomorrow}
    assert client.post("/bookings", json={
        **base, "customer_name": "A", "start_time": "10:00"}).status_code == 201
    assert client.post("/bookings", json={
        **base, "customer_name": "B", "start_time": "11:00"}).status_code == 201


def test_booking_rejects_unknown_service_and_bad_time(client, setup):
    _, stylist = setup
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    r = client.post("/bookings", json={
        "service_id": 999, "stylist_id": stylist["id"],
        "customer_name": "Usman", "date": tomorrow, "start_time": "10:00"})
    assert r.status_code == 400
    r = client.post("/bookings", json={
        "service_id": 1, "stylist_id": stylist["id"],
        "customer_name": "Usman", "date": tomorrow, "start_time": "25:00"})
    assert r.status_code == 400


def test_availability_and_cancel(client, setup):
    service, stylist = setup
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    booking = client.post("/bookings", json={
        "service_id": service["id"], "stylist_id": stylist["id"],
        "customer_name": "Usman", "date": tomorrow,
        "start_time": "10:00"}).get_json()
    avail = client.get(
        f"/stylists/{stylist['id']}/availability?date={tomorrow}").get_json()
    assert len(avail["booked_slots"]) == 1
    assert client.delete(f"/bookings/{booking['id']}").status_code == 200
    assert client.get(f"/bookings/{booking['id']}").status_code == 404
    assert client.get(
        f"/stylists/{stylist['id']}/availability?date={tomorrow}").get_json()[
        "booked_slots"] == []
