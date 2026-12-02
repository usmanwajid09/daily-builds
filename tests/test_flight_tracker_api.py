"""Tests for the flight_tracker_api Flask app, using Flask's test client."""
import pytest

from flight_tracker_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _flight(client, number="PK301", airline="PIA", origin="LHE", dest="ISB",
            dep="2026-12-02T09:00", arr="2026-12-02T10:00", status="on_time", delay=0):
    return client.post("/flights", json={
        "flight_number": number, "airline": airline, "origin": origin,
        "destination": dest, "departure": dep, "arrival": arr,
        "status": status, "delay_minutes": delay,
    })


def test_flights_start_empty(client):
    assert client.get("/flights").get_json() == []


def test_create_flight_returns_201(client):
    resp = _flight(client)
    assert resp.status_code == 201
    body = resp.get_json()
    assert body["flight_number"] == "PK301"
    assert body["on_time"] is True
    assert body["status"] == "on_time"


def test_create_flight_rejects_bad_input(client):
    assert _flight(client, dep="not-a-date").status_code == 400
    assert _flight(client, arr="2026-12-02T08:00").status_code == 400  # arrival before departure
    assert _flight(client, status="flying").status_code == 400
    assert _flight(client, delay=-5).status_code == 400
    assert _flight(client, number="").status_code == 400


def test_search_by_route_and_flight_number(client):
    _flight(client, "PK301", "PIA", "LHE", "ISB")
    _flight(client, "PK302", "PIA", "LHE", "KHI", dep="2026-12-02T11:00", arr="2026-12-02T12:45")
    _flight(client, "ER701", "SereneAir", "LHE", "ISB", dep="2026-12-02T14:00", arr="2026-12-02T15:00")
    route = client.get("/flights", query_string={"origin": "LHE", "destination": "ISB"}).get_json()
    assert [f["flight_number"] for f in route] == ["PK301", "ER701"]
    by_number = client.get("/flights", query_string={"flight_number": "pk302"}).get_json()
    assert len(by_number) == 1 and by_number[0]["airline"] == "PIA"
    by_airline = client.get("/flights", query_string={"airline": "SereneAir"}).get_json()
    assert len(by_airline) == 1


def test_search_by_status(client):
    _flight(client, "PK301", status="on_time")
    _flight(client, "PK302", status="delayed", delay=45, dep="2026-12-02T11:00", arr="2026-12-02T12:45")
    delayed = client.get("/flights", query_string={"status": "delayed"}).get_json()
    assert len(delayed) == 1 and delayed[0]["flight_number"] == "PK302"


def test_get_flight_and_404(client):
    flight_id = _flight(client).get_json()["id"]
    assert client.get(f"/flights/{flight_id}").get_json()["flight_number"] == "PK301"
    assert client.get("/flights/999").status_code == 404


def test_update_status_and_delay(client):
    flight_id = _flight(client, status="scheduled").get_json()["id"]
    resp = client.patch(f"/flights/{flight_id}/status", json={"status": "delayed", "delay_minutes": 40})
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "delayed"
    assert resp.get_json()["on_time"] is False
    assert client.patch(f"/flights/{flight_id}/status", json={"status": "flying"}).status_code == 400
    assert client.patch(f"/flights/{flight_id}/status", json={"delay_minutes": -1}).status_code == 400
    assert client.patch("/flights/999/status", json={"status": "delayed"}).status_code == 404


def test_delayed_but_small_delay_still_on_time(client):
    flight_id = _flight(client, status="arrived", delay=10).get_json()["id"]
    assert client.get(f"/flights/{flight_id}").get_json()["on_time"] is True
    late_id = _flight(client, "PK302", status="arrived", delay=45,
                      dep="2026-12-02T11:00", arr="2026-12-02T12:45").get_json()["id"]
    assert client.get(f"/flights/{late_id}").get_json()["on_time"] is False


def test_delete_flight(client):
    flight_id = _flight(client).get_json()["id"]
    assert client.delete(f"/flights/{flight_id}").status_code == 200
    assert client.get(f"/flights/{flight_id}").status_code == 404
    assert client.delete("/flights/999").status_code == 404


def test_airline_stats_on_time_pct(client):
    _flight(client, "PK301", "PIA", "LHE", "ISB", status="on_time")
    _flight(client, "PK302", "PIA", "LHE", "KHI", status="delayed", delay=45,
            dep="2026-12-02T11:00", arr="2026-12-02T12:45")
    _flight(client, "ER701", "SereneAir", "LHE", "ISB", status="arrived", delay=5,
            dep="2026-12-02T14:00", arr="2026-12-02T15:00")
    stats = {row["airline"]: row for row in client.get("/stats/airlines").get_json()}
    assert stats["PIA"] == {"airline": "PIA", "flights": 2, "on_time": 1, "on_time_pct": 50.0}
    assert stats["SereneAir"] == {"airline": "SereneAir", "flights": 1, "on_time": 1, "on_time_pct": 100.0}
