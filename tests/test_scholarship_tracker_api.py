"""Tests for scholarship_tracker_api."""
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from scholarship_tracker_api.app import create_app


@pytest.fixture
def client():
    return create_app().test_client()


def _add(client, name="HEC Scholarship", days=20, status="saved", amount=150000):
    deadline = (date.today() + timedelta(days=days)).isoformat()
    return client.post("/scholarships", json={
        "name": name, "provider": "HEC", "amount": amount,
        "deadline": deadline, "status": status})


def test_create_and_list_scholarships(client):
    r = _add(client)
    assert r.status_code == 201
    assert r.get_json()["status"] == "saved"
    assert len(client.get("/scholarships").get_json()) == 1


def test_create_rejects_bad_status_amount_deadline(client):
    base = {"name": "X", "provider": "Y", "amount": 1000,
            "deadline": (date.today() + timedelta(days=5)).isoformat()}
    assert client.post("/scholarships", json={
        **base, "status": "won"}).status_code == 400
    assert client.post("/scholarships", json={
        **base, "amount": -1}).status_code == 400
    assert client.post("/scholarships", json={
        **base, "deadline": "Dec 2026"}).status_code == 400
    assert client.post("/scholarships", json={
        **base, "name": ""}).status_code == 400


def test_status_pipeline_transitions(client):
    s = _add(client).get_json()
    for status in ("applied", "interview", "offer"):
        r = client.patch(f"/scholarships/{s['id']}/status",
                         json={"status": status})
        assert r.status_code == 200
        assert r.get_json()["status"] == status
    bad = client.patch(f"/scholarships/{s['id']}/status",
                       json={"status": "pending"})
    assert bad.status_code == 400


def test_status_update_on_missing_scholarship_404(client):
    assert client.patch("/scholarships/999/status",
                        json={"status": "applied"}).status_code == 404
    assert client.get("/scholarships/999").status_code == 404


def test_summary_counts_by_status(client):
    _add(client, "A", days=10, status="applied")
    _add(client, "B", days=20, status="interview")
    _add(client, "C", days=30, status="offer", amount=500000)
    _add(client, "D", days=40, status="rejected")
    summary = client.get("/summary").get_json()
    assert summary["total"] == 4
    assert summary["counts_by_status"] == {
        "saved": 0, "applied": 1, "interview": 1, "offer": 1, "rejected": 1}
    assert summary["total_offer_value"] == 500000


def test_upcoming_deadlines_sorted_and_windowed(client):
    _add(client, "Soon", days=5, status="applied")
    _add(client, "Later", days=25, status="applied")
    _add(client, "Far", days=90, status="applied")
    upcoming = client.get("/upcoming?days=30").get_json()
    assert [s["name"] for s in upcoming] == ["Soon", "Later"]
    assert client.get("/upcoming?days=-1").status_code == 400
    assert client.get("/upcoming?days=abc").status_code == 400


def test_list_filter_by_status(client):
    _add(client, "A", days=10, status="applied")
    _add(client, "B", days=20, status="saved")
    assert len(client.get("/scholarships?status=applied").get_json()) == 1
    assert client.get("/scholarships?status=bogus").status_code == 400


def test_delete_scholarship(client):
    s = _add(client).get_json()
    assert client.delete(f"/scholarships/{s['id']}").status_code == 200
    assert client.get(f"/scholarships/{s['id']}").status_code == 404
    assert client.delete(f"/scholarships/{s['id']}").status_code == 404
