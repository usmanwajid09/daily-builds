import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from observatory_api.observatory_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/telescopes", json={"name": "Main Reflector", "aperture_mm": 400,
                                "mount": "equatorial"})
    c.post("/slots", json={"telescope_id": 1, "date": "2026-12-20",
                           "start_hour": 20, "hours": 2, "capacity": 10,
                           "target": "Saturn", "price": 15})
    return c


def reserve(client, **kw):
    payload = {"slot_id": 1, "visitor": "Usman", "people": 3}
    payload.update(kw)
    return client.post("/reservations", json=payload)


def test_telescope_create_and_list(client):
    assert client.get("/telescopes/1").get_json()["aperture_mm"] == 400
    assert len(client.get("/telescopes").get_json()["telescopes"]) == 1


def test_telescope_validation(client):
    assert client.post("/telescopes", json={"name": "",
                                            "aperture_mm": 100}).status_code == 400
    assert client.post("/telescopes", json={"name": "X",
                                            "aperture_mm": 0}).status_code == 400
    assert client.post("/telescopes", json={"name": "X", "aperture_mm": 100,
                                            "mount": "tripod"}).status_code == 400
    assert client.post("/telescopes", json={"name": "main reflector",
                                            "aperture_mm": 100}).status_code == 409
    assert client.get("/telescopes/99").status_code == 404


def test_slot_view_and_spots(client):
    s = client.get("/slots/1").get_json()
    assert s["end_hour"] == 22 and s["spots_left"] == 10 and s["status"] == "scheduled"


def test_slot_clash_409(client):
    clash = client.post("/slots", json={"telescope_id": 1, "date": "2026-12-20",
                                        "start_hour": 21})
    assert clash.status_code == 409
    # Back-to-back, another telescope, and another night are all fine.
    assert client.post("/slots", json={"telescope_id": 1, "date": "2026-12-20",
                                       "start_hour": 22}).status_code == 201
    client.post("/telescopes", json={"name": "Dob", "aperture_mm": 250,
                                     "mount": "dobsonian"})
    assert client.post("/slots", json={"telescope_id": 2, "date": "2026-12-20",
                                       "start_hour": 21}).status_code == 201
    assert client.post("/slots", json={"telescope_id": 1, "date": "2026-12-21",
                                       "start_hour": 21}).status_code == 201


def test_slot_validation(client):
    base = {"telescope_id": 1, "date": "2026-12-21", "start_hour": 20}
    assert client.post("/slots", json={**base, "telescope_id": "x"}).status_code == 400
    assert client.post("/slots", json={**base, "telescope_id": 99}).status_code == 404
    assert client.post("/slots", json={**base, "date": "bad"}).status_code == 400
    assert client.post("/slots", json={**base, "start_hour": 24}).status_code == 400
    assert client.post("/slots", json={**base, "start_hour": 23,
                                       "hours": 2}).status_code == 400
    assert client.post("/slots", json={**base, "capacity": 0}).status_code == 400
    assert client.post("/slots", json={**base, "price": -1}).status_code == 400
    assert client.get("/slots/99").status_code == 404


def test_reservation_pricing_and_spots(client):
    r = reserve(client)
    assert r.status_code == 201 and r.get_json()["total"] == 45.0
    assert client.get("/slots/1").get_json()["spots_left"] == 7


def test_reservation_full_409(client):
    assert reserve(client, people=11).status_code == 409
    assert reserve(client, people=10).status_code == 201
    assert reserve(client, visitor="Ali", people=1).status_code == 409


def test_reservation_duplicate_visitor_409(client):
    reserve(client)
    assert reserve(client, visitor="usman", people=1).status_code == 409
    assert reserve(client, visitor="Ali", people=1).status_code == 201


def test_reservation_validation(client):
    assert reserve(client, slot_id=99).status_code == 404
    assert reserve(client, slot_id="x").status_code == 400
    assert reserve(client, visitor="").status_code == 400
    assert reserve(client, people=0).status_code == 400
    assert client.get("/reservations/99").status_code == 404


def test_reservation_cancel_frees_spots(client):
    reserve(client, people=10)
    assert reserve(client, visitor="Ali", people=1).status_code == 409
    assert client.post("/reservations/1/cancel").status_code == 200
    assert client.post("/reservations/1/cancel").status_code == 409
    assert reserve(client, visitor="Ali", people=1).status_code == 201


def test_weather_cancel_cancels_reservations(client):
    reserve(client)
    r = client.post("/slots/1/weather-cancel", json={"reason": "cloud cover"})
    assert r.status_code == 200
    body = r.get_json()
    assert body["status"] == "cancelled" and body["cancel_reason"] == "cloud cover"
    assert client.get("/reservations/1").get_json()["status"] == "cancelled"
    assert reserve(client, visitor="Ali").status_code == 409
    assert client.post("/slots/1/weather-cancel").status_code == 409
    assert client.post("/slots/99/weather-cancel").status_code == 404
    assert client.get("/revenue").get_json()["total_revenue"] == 0


def test_weather_cancel_frees_telescope_time(client):
    client.post("/slots/1/weather-cancel", json={"reason": "rain"})
    r = client.post("/slots", json={"telescope_id": 1, "date": "2026-12-20",
                                    "start_hour": 20})
    assert r.status_code == 201


def test_list_slots_filters_and_revenue(client):
    client.post("/slots", json={"telescope_id": 1, "date": "2026-12-21",
                                "start_hour": 20})
    assert len(client.get("/slots?date=2026-12-20").get_json()["slots"]) == 1
    assert len(client.get("/slots?telescope_id=1").get_json()["slots"]) == 2
    reserve(client)
    reserve(client, visitor="Ali", people=2)
    rev = client.get("/revenue").get_json()
    assert rev == {"total_revenue": 75.0, "people_booked": 5, "reservations": 2}
