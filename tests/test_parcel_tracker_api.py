"""Tests for the parcel_tracker_api Flask app, using Flask's test client."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from parcel_tracker_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _create(client, recipient="Usman Wajid", destination="Lahore", weight_kg=2.5):
    return client.post("/parcels", json={
        "recipient": recipient, "destination": destination, "weight_kg": weight_kg})


def _event(client, parcel_id, status, location="Lahore"):
    return client.post(f"/parcels/{parcel_id}/events",
                       json={"status": status, "location": location})


def test_create_parcel(client):
    resp = _create(client)
    assert resp.status_code == 201
    parcel = resp.get_json()
    assert parcel["tracking_number"] == "PKG-000001"
    assert parcel["status"] == "created"
    assert parcel["events"] == []


def test_tracking_numbers_increment(client):
    assert _create(client).get_json()["tracking_number"] == "PKG-000001"
    assert _create(client, recipient="Ali").get_json()["tracking_number"] == "PKG-000002"


def test_forward_status_flow(client):
    parcel = _create(client).get_json()
    for status in ("picked_up", "in_transit", "out_for_delivery", "delivered"):
        resp = _event(client, parcel["id"], status)
        assert resp.status_code == 201
        assert resp.get_json()["status"] == status
    assert len(resp.get_json()["events"]) == 4


def test_backward_transition_rejected_409(client):
    parcel = _create(client).get_json()
    _event(client, parcel["id"], "picked_up")
    _event(client, parcel["id"], "in_transit")
    resp = _event(client, parcel["id"], "picked_up")
    assert resp.status_code == 409
    assert "backwards" in resp.get_json()["error"]
    # Parcel status is unchanged after the rejected move.
    assert client.get(f"/parcels/{parcel['id']}").get_json()["status"] == "in_transit"


def test_same_status_event_allowed(client):
    parcel = _create(client).get_json()
    _event(client, parcel["id"], "in_transit", "Lahore Depot")
    resp = _event(client, parcel["id"], "in_transit", "Islamabad Hub")
    assert resp.status_code == 201
    assert len(resp.get_json()["events"]) == 2


def test_get_parcel_with_timeline(client):
    parcel = _create(client).get_json()
    _event(client, parcel["id"], "picked_up", "Vehari Hub")
    _event(client, parcel["id"], "in_transit", "Lahore Depot")
    tracked = client.get(f"/parcels/{parcel['id']}").get_json()
    assert tracked["tracking_number"] == "PKG-000001"
    assert [e["status"] for e in tracked["events"]] == ["picked_up", "in_transit"]
    assert tracked["events"][0]["location"] == "Vehari Hub"


def test_filter_by_status(client):
    p1 = _create(client).get_json()
    _create(client, recipient="Ali")
    _event(client, p1["id"], "picked_up")
    in_transit = client.get("/parcels", query_string={"status": "picked_up"}).get_json()
    assert len(in_transit) == 1
    assert in_transit[0]["id"] == p1["id"]
    created = client.get("/parcels", query_string={"status": "created"}).get_json()
    assert len(created) == 1


def test_unknown_parcel_404(client):
    assert client.get("/parcels/99").status_code == 404
    assert _event(client, 99, "picked_up").status_code == 404


def test_unknown_status_rejected(client):
    parcel = _create(client).get_json()
    assert _event(client, parcel["id"], "lost").status_code == 400
    assert _event(client, parcel["id"], "created").status_code == 400


def test_weight_must_be_positive(client):
    assert _create(client, weight_kg=0).status_code == 400
    assert _create(client, weight_kg=-1).status_code == 400


def test_missing_fields_rejected(client):
    assert client.post("/parcels", json={"recipient": "X"}).status_code == 400
    parcel = _create(client).get_json()
    assert client.post(f"/parcels/{parcel['id']}/events",
                       json={"status": "picked_up"}).status_code == 400
