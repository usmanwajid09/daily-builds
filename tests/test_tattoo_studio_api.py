"""Tests for the tattoo_studio_api Flask app, using Flask's test client."""
import pytest

from tattoo_studio_api.tattoo_studio_api import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _artist(client, name="Ayesha Khan", rate=6000):
    resp = client.post("/artists", json={"name": name, "style": "blackwork",
                                         "hourly_rate": rate})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _appt(client, artist_id, start="14:00", duration=2, deposit=0, day="2026-12-15"):
    resp = client.post("/appointments", json={
        "customer_name": "Usman", "artist_id": artist_id, "date": day,
        "start_time": start, "duration_hours": duration, "deposit": deposit})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_create_and_fetch_artist(client):
    artist = _artist(client)
    assert artist == {"id": 1, "name": "Ayesha Khan", "style": "blackwork", "hourly_rate": 6000}
    assert client.get("/artists/1").get_json() == artist
    assert len(client.get("/artists").get_json()) == 1


def test_artist_validation(client):
    for payload in ({"name": " ", "style": "x", "hourly_rate": 1},
                    {"name": "A", "style": "", "hourly_rate": 1},
                    {"name": "A", "style": "x", "hourly_rate": 0},
                    {"name": "A", "style": "x", "hourly_rate": "6000"}):
        assert client.post("/artists", json=payload).status_code == 400
    assert client.post("/artists", json="nope").status_code == 400


def test_duplicate_artist_and_404(client):
    _artist(client)
    assert client.post("/artists", json={"name": "ayesha khan", "style": "colour",
                                         "hourly_rate": 1}).status_code == 409
    assert client.get("/artists/99").status_code == 404
    assert client.get("/appointments/99").status_code == 404


def test_booking_price_and_balance(client):
    appt = _appt(client, _artist(client)["id"], deposit=4000)
    assert appt["total_price"] == 12000
    assert appt["deposit_paid"] == 4000 and appt["balance_due"] == 8000
    assert appt["status"] == "booked"


def test_slot_clash_conflict(client):
    artist = _artist(client)
    _appt(client, artist["id"], start="14:00", duration=2)
    for start, duration in (("15:00", 1), ("13:00", 2), ("14:00", 2)):
        resp = client.post("/appointments", json={
            "customer_name": "B", "artist_id": artist["id"], "date": "2026-12-15",
            "start_time": start, "duration_hours": duration})
        assert resp.status_code == 409, (start, duration)


def test_adjacent_and_other_artist_do_not_clash(client):
    first, second = _artist(client), _artist(client, name="Bilal")
    _appt(client, first["id"], start="14:00", duration=2)
    _appt(client, first["id"], start="16:00", duration=1)   # starts as previous ends
    _appt(client, second["id"], start="14:00", duration=2)  # different artist
    _appt(client, first["id"], start="14:00", duration=2, day="2026-12-16")  # different day
    assert len(client.get("/appointments").get_json()) == 4


def test_appointment_validation(client):
    artist = _artist(client)
    base = {"customer_name": "A", "artist_id": artist["id"], "date": "2026-12-15",
            "start_time": "14:00", "duration_hours": 2}
    for change in ({"customer_name": ""}, {"date": "2026-02-30"}, {"start_time": "24:00"},
                   {"duration_hours": 0}, {"duration_hours": 9}, {"deposit": -1},
                   {"deposit": 99999}, {"start_time": "23:00", "duration_hours": 2}):
        assert client.post("/appointments", json={**base, **change}).status_code == 400, change
    assert client.post("/appointments", json={**base, "artist_id": 99}).status_code == 404


def test_deposit_pays_down_balance(client):
    appt = _appt(client, _artist(client)["id"], deposit=2000)
    updated = client.post(f"/appointments/{appt['id']}/deposit",
                          json={"amount": 3000}).get_json()
    assert updated["deposit_paid"] == 5000 and updated["balance_due"] == 7000
    assert client.post(f"/appointments/{appt['id']}/deposit",
                       json={"amount": 0}).status_code == 400
    assert client.post(f"/appointments/{appt['id']}/deposit",
                       json={"amount": 7001}).status_code == 409
    assert client.post("/appointments/99/deposit", json={"amount": 1}).status_code == 404


def test_complete_requires_full_payment(client):
    appt = _appt(client, _artist(client)["id"], deposit=4000)
    assert client.post(f"/appointments/{appt['id']}/complete").status_code == 409
    client.post(f"/appointments/{appt['id']}/deposit", json={"amount": 8000})
    assert client.post(f"/appointments/{appt['id']}/complete").get_json()["status"] == "completed"
    assert client.post(f"/appointments/{appt['id']}/complete").status_code == 409
    assert client.post(f"/appointments/{appt['id']}/cancel").status_code == 409
    assert client.post(f"/appointments/{appt['id']}/deposit",
                       json={"amount": 1}).status_code == 409


def test_cancel_forfeits_deposit_and_frees_slot(client):
    artist = _artist(client)
    appt = _appt(client, artist["id"], deposit=4000)
    cancelled = client.post(f"/appointments/{appt['id']}/cancel").get_json()
    assert cancelled["status"] == "cancelled" and cancelled["deposit_forfeited"] == 4000
    _appt(client, artist["id"])  # same slot bookable again
    assert client.post(f"/appointments/{appt['id']}/cancel").status_code == 409


def test_list_filters(client):
    first, second = _artist(client), _artist(client, name="Bilal")
    _appt(client, first["id"])
    _appt(client, second["id"])
    assert len(client.get(f"/appointments?artist_id={first['id']}").get_json()) == 1
    assert len(client.get("/appointments?date=2026-12-15").get_json()) == 2
    assert client.get("/appointments?status=booked").get_json()
    assert client.get("/appointments?status=bogus").status_code == 400
    assert client.get("/appointments?artist_id=x").status_code == 400


def test_revenue(client):
    artist = _artist(client)
    done = _appt(client, artist["id"], deposit=12000)
    client.post(f"/appointments/{done['id']}/complete")
    dropped = _appt(client, artist["id"], start="17:00", duration=1, deposit=1000)
    client.post(f"/appointments/{dropped['id']}/cancel")
    assert client.get("/revenue").get_json() == {
        "completed_appointments": 1, "total_revenue": 12000, "deposits_forfeited": 1000}
