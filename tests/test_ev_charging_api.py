"""Tests for the ev_charging_api Flask app, using Flask's test client."""
import pytest

from ev_charging_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _make_station(client, rate=0.50):
    resp = client.post(
        "/stations",
        json={"name": "Downtown Fast Charge", "location": "123 Main St", "rate_per_kwh": rate},
    )
    assert resp.status_code == 201
    return resp.get_json()


def _add_connector(client, station_id, conn_type="CCS", power_kw=150):
    resp = client.post(
        f"/stations/{station_id}/connectors",
        json={"type": conn_type, "power_kw": power_kw},
    )
    assert resp.status_code == 201
    return resp.get_json()


def _start_session(client, station_id, connector_id, vehicle_id="EV-1234"):
    return client.post(
        "/sessions",
        json={
            "station_id": station_id,
            "connector_id": connector_id,
            "vehicle_id": vehicle_id,
        },
    )


def test_list_stations_starts_empty(client):
    assert client.get("/stations").get_json() == []
    assert client.get("/sessions").get_json() == []


def test_create_station_returns_201_with_id(client):
    station = _make_station(client)
    assert station["id"] == 1
    assert station["name"] == "Downtown Fast Charge"
    assert station["rate_per_kwh"] == 0.50
    assert station["connectors"] == []


def test_create_station_rejects_bad_rate_and_missing_fields(client):
    assert client.post("/stations", json={"name": "X", "location": "Y", "rate_per_kwh": 0}).status_code == 400
    assert client.post("/stations", json={"name": "X", "location": "Y", "rate_per_kwh": -1}).status_code == 400
    assert client.post("/stations", json={"name": "X", "location": "Y", "rate_per_kwh": "cheap"}).status_code == 400
    resp = client.post("/stations", json={"location": "Y", "rate_per_kwh": 0.5})
    assert resp.status_code == 400
    assert "name" in resp.get_json()["error"]


def test_get_station_and_unknown_station_404(client):
    station = _make_station(client)
    assert client.get(f"/stations/{station['id']}").get_json()["id"] == 1
    resp = client.get("/stations/999")
    assert resp.status_code == 404
    assert "not found" in resp.get_json()["error"]


def test_add_connector_and_validation(client):
    station = _make_station(client)
    connector = _add_connector(client, station["id"], "CHAdeMO", 50)
    assert connector == {"id": 1, "type": "CHAdeMO", "power_kw": 50, "status": "available"}
    assert client.post(f"/stations/{station['id']}/connectors", json={"type": "Type2", "power_kw": 0}).status_code == 400
    assert client.post(f"/stations/{station['id']}/connectors", json={"power_kw": 22}).status_code == 400
    assert client.post("/stations/999/connectors", json={"type": "CCS", "power_kw": 150}).status_code == 404


def test_availability_counts(client):
    station = _make_station(client)
    _add_connector(client, station["id"], "CCS", 150)
    _add_connector(client, station["id"], "Type2", 22)
    resp = client.get(f"/stations/{station['id']}/availability")
    assert resp.status_code == 200
    assert resp.get_json() == {
        "station_id": station["id"],
        "total_connectors": 2,
        "available": 2,
        "in_use": 0,
    }
    assert client.get("/stations/999/availability").status_code == 404


def test_start_session_marks_connector_in_use(client):
    station = _make_station(client)
    connector = _add_connector(client, station["id"])
    resp = _start_session(client, station["id"], connector["id"])
    assert resp.status_code == 201
    session = resp.get_json()
    assert session["status"] == "active"
    assert session["vehicle_id"] == "EV-1234"
    assert session["start_time"] is not None
    assert session["cost"] is None
    station_after = client.get(f"/stations/{station['id']}").get_json()
    assert station_after["connectors"][0]["status"] == "in_use"


def test_start_session_unknown_station_or_connector_404(client):
    station = _make_station(client)
    _add_connector(client, station["id"])
    assert _start_session(client, 999, 1).status_code == 404
    assert _start_session(client, station["id"], 999).status_code == 404


def test_double_start_same_connector_rejected_409(client):
    station = _make_station(client)
    connector = _add_connector(client, station["id"])
    assert _start_session(client, station["id"], connector["id"]).status_code == 201
    resp = _start_session(client, station["id"], connector["id"], "EV-9999")
    assert resp.status_code == 409
    assert "in use" in resp.get_json()["error"]


def test_stop_session_billing_math(client):
    station = _make_station(client, rate=0.50)
    connector = _add_connector(client, station["id"])
    session = _start_session(client, station["id"], connector["id"]).get_json()
    resp = client.post(f"/sessions/{session['id']}/stop", json={"kwh_delivered": 20})
    assert resp.status_code == 200
    stopped = resp.get_json()
    assert stopped["status"] == "completed"
    assert stopped["kwh_delivered"] == 20
    assert stopped["cost"] == 10.00
    assert stopped["end_time"] is not None
    # Connector freed again.
    station_after = client.get(f"/stations/{station['id']}").get_json()
    assert station_after["connectors"][0]["status"] == "available"
    availability = client.get(f"/stations/{station['id']}/availability").get_json()
    assert availability == {"station_id": 1, "total_connectors": 1, "available": 1, "in_use": 0}


def test_stop_session_rounds_cost_to_two_decimals(client):
    station = _make_station(client, rate=0.33)
    connector = _add_connector(client, station["id"])
    session = _start_session(client, station["id"], connector["id"]).get_json()
    stopped = client.post(f"/sessions/{session['id']}/stop", json={"kwh_delivered": 10}).get_json()
    assert stopped["cost"] == 3.30


def test_stop_requires_kwh_and_rejects_second_stop(client):
    station = _make_station(client)
    connector = _add_connector(client, station["id"])
    session = _start_session(client, station["id"], connector["id"]).get_json()
    assert client.post(f"/sessions/{session['id']}/stop", json={}).status_code == 400
    assert client.post(f"/sessions/{session['id']}/stop", json={"kwh_delivered": 0}).status_code == 400
    assert client.post(f"/sessions/{session['id']}/stop", json={"kwh_delivered": -5}).status_code == 400
    assert client.post(f"/sessions/{session['id']}/stop", json={"kwh_delivered": 20}).status_code == 200
    resp = client.post(f"/sessions/{session['id']}/stop", json={"kwh_delivered": 5})
    assert resp.status_code == 400
    assert "already completed" in resp.get_json()["error"]
    assert client.post("/sessions/999/stop", json={"kwh_delivered": 5}).status_code == 404


def test_list_and_get_sessions(client):
    station = _make_station(client)
    connector = _add_connector(client, station["id"])
    session = _start_session(client, station["id"], connector["id"]).get_json()
    listed = client.get("/sessions").get_json()
    assert len(listed) == 1
    assert listed[0]["id"] == session["id"]
    assert client.get(f"/sessions/{session['id']}").get_json()["vehicle_id"] == "EV-1234"
    assert client.get("/sessions/999").status_code == 404
