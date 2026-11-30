"""Tests for carbon_footprint_api."""
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from carbon_footprint_api.app import create_app

TODAY = date.today().isoformat()
YESTERDAY = (date.today() - timedelta(days=1)).isoformat()


@pytest.fixture
def client():
    return create_app().test_client()


def test_factors_endpoint_lists_known_categories(client):
    factors = client.get("/factors").get_json()
    assert factors["car"]["kg_co2e_per_unit"] == 0.21
    assert factors["car"]["unit"] == "km"
    assert "electricity" in factors


def test_add_activity_computes_co2(client):
    r = client.post("/activities", json={
        "category": "car", "amount": 10, "date": TODAY,
        "description": "Drive to uni"})
    assert r.status_code == 201
    assert r.get_json()["kg_co2e"] == 2.1
    r = client.post("/activities", json={
        "category": "beef", "amount": 0.5, "date": TODAY})
    assert r.get_json()["kg_co2e"] == 13.5


def test_add_activity_rejects_unknown_category(client):
    r = client.post("/activities", json={
        "category": "rocket", "amount": 10, "date": TODAY})
    assert r.status_code == 400
    assert "category" in r.get_json()["error"]


def test_add_activity_rejects_bad_amount_and_date(client):
    assert client.post("/activities", json={
        "category": "car", "amount": 0, "date": TODAY}).status_code == 400
    assert client.post("/activities", json={
        "category": "car", "amount": -5, "date": TODAY}).status_code == 400
    assert client.post("/activities", json={
        "category": "car", "amount": 5, "date": "30-11-2026"}).status_code == 400


def test_daily_summary_totals(client):
    client.post("/activities", json={
        "category": "car", "amount": 10, "date": TODAY})
    client.post("/activities", json={
        "category": "electricity", "amount": 4, "date": TODAY})
    client.post("/activities", json={
        "category": "bus", "amount": 10, "date": YESTERDAY})
    daily = client.get(f"/summary/daily?date={TODAY}").get_json()
    assert daily["activity_count"] == 2
    assert daily["total_kg_co2e"] == 4.1
    assert daily["by_category"] == {"car": 2.1, "electricity": 2.0}


def test_weekly_summary_covers_seven_days(client):
    week_start = (date.today() - timedelta(
        days=date.today().weekday())).isoformat()
    in_week = (date.today() + timedelta(days=2)).isoformat()
    client.post("/activities", json={
        "category": "car", "amount": 10, "date": TODAY})
    client.post("/activities", json={
        "category": "bus", "amount": 10, "date": in_week})
    # Yesterday is in the previous week (today is a Monday), so it must not count.
    client.post("/activities", json={
        "category": "bus", "amount": 10, "date": YESTERDAY})
    weekly = client.get(f"/summary/weekly?start={week_start}").get_json()
    assert weekly["activity_count"] == 2
    assert weekly["total_kg_co2e"] == 2.99


def test_summary_requires_valid_date(client):
    assert client.get("/summary/daily").status_code == 400
    assert client.get("/summary/weekly?start=bad").status_code == 400


def test_list_filter_delete_and_404(client):
    act = client.post("/activities", json={
        "category": "car", "amount": 10, "date": TODAY}).get_json()
    assert len(client.get("/activities?category=car").get_json()) == 1
    assert client.get("/activities?category=bus").get_json() == []
    assert client.get(f"/activities/{act['id']}").status_code == 200
    assert client.get("/activities/999").status_code == 404
    assert client.delete(f"/activities/{act['id']}").status_code == 200
    assert client.delete(f"/activities/{act['id']}").status_code == 404
