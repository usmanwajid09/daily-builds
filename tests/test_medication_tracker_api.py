"""Tests for the medication_tracker_api Flask app, using Flask's test client."""
from datetime import date, timedelta

import pytest

from medication_tracker_api.app import create_app

TODAY = date.today().isoformat()
YESTERDAY = (date.today() - timedelta(days=1)).isoformat()


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _add(client, name="Metformin", dosage="500mg", frequency=2,
         times=("08:00", "20:00")):
    return client.post("/medications", json={
        "name": name, "dosage": dosage,
        "frequency_per_day": frequency, "times": list(times)})


def _log(client, med_id, day=TODAY, when="08:00", taken=True):
    return client.post(f"/medications/{med_id}/doses",
                       json={"date": day, "time": when, "taken": taken})


def test_list_medications_starts_empty(client):
    assert client.get("/medications").get_json() == []


def test_add_medication_returns_201(client):
    resp = _add(client)
    assert resp.status_code == 201
    med = resp.get_json()
    assert med["id"] == 1 and med["name"] == "Metformin"
    assert med["frequency_per_day"] == 2
    assert med["times"] == ["08:00", "20:00"]


def test_add_medication_validates_fields(client):
    assert client.post("/medications", json={"dosage": "5mg",
                       "frequency_per_day": 1}).status_code == 400
    assert client.post("/medications", json={"name": "X",
                       "frequency_per_day": 1}).status_code == 400
    assert _add(client, frequency=0).status_code == 400
    assert _add(client, frequency="twice").status_code == 400
    assert _add(client, times=("08:00",)).status_code == 400
    assert _add(client, times=("8am", "20:00")).status_code == 400


def test_add_medication_without_times_is_ok(client):
    resp = client.post("/medications", json={
        "name": "Aspirin", "dosage": "75mg", "frequency_per_day": 1})
    assert resp.status_code == 201
    assert resp.get_json()["times"] == []


def test_get_unknown_medication_is_404(client):
    assert client.get("/medications/99").status_code == 404


def test_update_medication(client):
    _add(client)
    resp = client.put("/medications/1", json={"dosage": "850mg"})
    assert resp.status_code == 200
    assert resp.get_json()["dosage"] == "850mg"
    assert resp.get_json()["name"] == "Metformin"
    assert client.put("/medications/99", json={"dosage": "1mg"}).status_code == 404
    assert client.put("/medications/1",
                      json={"frequency_per_day": 0}).status_code == 400


def test_delete_medication_removes_doses(client):
    _add(client)
    _log(client, 1)
    assert client.delete("/medications/1").status_code == 200
    assert client.get("/medications/1").status_code == 404
    assert client.get("/medications/1/doses").status_code == 404
    assert client.delete("/medications/1").status_code == 404


def test_log_dose_defaults_and_validation(client):
    _add(client)
    resp = client.post("/medications/1/doses", json={})
    assert resp.status_code == 201
    dose = resp.get_json()
    assert dose["date"] == TODAY and dose["taken"] is True
    assert client.post("/medications/1/doses",
                       json={"date": "2026-13-40"}).status_code == 400
    assert client.post("/medications/1/doses",
                       json={"time": "25:00"}).status_code == 400
    assert client.post("/medications/1/doses",
                       json={"taken": "yes"}).status_code == 400
    assert client.post("/medications/99/doses", json={}).status_code == 404


def test_list_doses_with_date_filter(client):
    _add(client)
    _log(client, 1, day=TODAY, when="08:00")
    _log(client, 1, day=YESTERDAY, when="08:00")
    assert len(client.get("/medications/1/doses").get_json()) == 2
    assert len(client.get(f"/medications/1/doses?date={TODAY}").get_json()) == 1
    assert client.get("/medications/1/doses?date=bad").status_code == 400


def test_adherence_full_and_partial(client):
    _add(client)
    _log(client, 1, when="08:00")
    _log(client, 1, when="20:00")
    full = client.get(
        f"/medications/1/adherence?start={TODAY}&end={TODAY}").get_json()
    assert full["expected_doses"] == 2 and full["taken_doses"] == 2
    assert full["missed_doses"] == 0 and full["adherence_percent"] == 100.0
    _add(client, "Vitamin D", "1000 IU", 1, ("09:00",))
    partial = client.get(
        "/medications/2/adherence?start=" + TODAY + "&end=" + TODAY).get_json()
    assert partial["expected_doses"] == 1 and partial["taken_doses"] == 0
    assert partial["adherence_percent"] == 0.0


def test_adherence_rejects_bad_range(client):
    _add(client)
    assert client.get(
        "/medications/1/adherence?start=bad&end=" + TODAY).status_code == 400
    assert client.get(
        "/medications/1/adherence?start=" + TODAY + "&end=" + YESTERDAY
    ).status_code == 400
    assert client.get("/medications/99/adherence").status_code == 404


def test_missed_doses_lists_outstanding(client):
    _add(client)
    _log(client, 1, when="08:00")
    missed = client.get("/missed?days=1").get_json()
    assert len(missed) == 1
    assert missed[0]["medication_name"] == "Metformin"
    assert missed[0]["missed_doses"] == 1 and missed[0]["date"] == TODAY
    _log(client, 1, when="20:00")
    assert client.get("/missed?days=1").get_json() == []
    assert client.get("/missed?days=0").status_code == 400
    assert client.get("/missed?days=abc").status_code == 400


def test_stats_counts(client):
    _add(client)
    _log(client, 1, when="08:00")
    _log(client, 1, when="20:00", taken=False)
    stats = client.get("/stats").get_json()
    assert stats["total_medications"] == 1
    assert stats["total_doses_logged"] == 2
    # 7 days x 2/day = 14 expected, 1 taken
    assert stats["adherence_percent_7d"] == round(100.0 / 14, 1)
