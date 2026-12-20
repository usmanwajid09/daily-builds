import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from photography_studio_api.photography_studio_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/sessions", json={"client": "Usman", "photographer": "Ayesha",
           "shoot_type": "wedding", "location": "outdoor",
           "date": "2026-12-20", "start_hour": 10, "duration_hours": 4,
           "price": 800})
    c.post("/sessions", json={"client": "Ali", "photographer": "Ayesha",
           "shoot_type": "portrait", "location": "studio",
           "date": "2026-12-20", "start_hour": 16, "duration_hours": 1,
           "price": 250})
    return c


def book(c, **kw):
    payload = {"client": "Sara", "photographer": "Bilal",
               "shoot_type": "family", "location": "outdoor",
               "date": "2026-12-21", "start_hour": 9, "duration_hours": 2,
               "price": 300}
    payload.update(kw)
    return c.post("/sessions", json=payload)


def test_create_and_get_session(client):
    s = client.get("/sessions/1").get_json()
    assert s["price"] == 800.0 and s["deposit"] == 200.0
    assert s["balance_due"] == 600.0 and s["status"] == "confirmed"
    assert s["deposit_percent"] == 25.0


def test_session_validation(client):
    for bad in ({"client": ""}, {"photographer": " "},
                {"shoot_type": "passport"}, {"location": "moon"},
                {"date": "21/12/2026"}, {"start_hour": 24},
                {"start_hour": 22, "duration_hours": 3},
                {"duration_hours": 0}, {"price": 0},
                {"deposit_percent": 101}, {"deposit_percent": -5}):
        assert book(client, **bad).status_code == 400, bad
    assert client.get("/sessions/99").status_code == 404


def test_custom_deposit_percent(client):
    s = book(client, price=400, deposit_percent=50).get_json()
    assert s["deposit"] == 200.0 and s["balance_due"] == 200.0
    s2 = book(client, client="Omar", date="2026-12-22",
              deposit_percent=0).get_json()
    assert s2["deposit"] == 0.0 and s2["balance_due"] == 300.0


def test_defaults(client):
    s = client.post("/sessions", json={"client": "Mia",
                    "photographer": "Bilal", "shoot_type": "product",
                    "date": "2026-12-22", "start_hour": 9,
                    "price": 180}).get_json()
    assert s["location"] == "studio" and s["duration_hours"] == 1


def test_photographer_clash_409(client):
    r = book(client, photographer="ayesha", date="2026-12-20", start_hour=12)
    assert r.status_code == 409
    ok = book(client, photographer="Ayesha", date="2026-12-20", start_hour=14,
              duration_hours=1)
    assert ok.status_code == 201


def test_studio_clash_409(client):
    r = book(client, location="studio", date="2026-12-20", start_hour=16,
             duration_hours=1)
    assert r.status_code == 409
    ok = book(client, location="outdoor", date="2026-12-20", start_hour=16,
              duration_hours=1)
    assert ok.status_code == 201


def test_list_sessions_filter(client):
    assert len(client.get("/sessions?photographer=AYESHA")
               .get_json()["sessions"]) == 2
    items = client.get("/sessions?shoot_type=portrait").get_json()["sessions"]
    assert len(items) == 1 and items[0]["client"] == "Ali"
    assert len(client.get("/sessions?location=studio")
               .get_json()["sessions"]) == 1


def test_cancel_frees_photographer(client):
    assert client.post("/sessions/1/cancel").get_json()["status"] == "cancelled"
    r = book(client, photographer="Ayesha", date="2026-12-20", start_hour=10)
    assert r.status_code == 201


def test_cancel_errors(client):
    client.post("/sessions/1/cancel")
    assert client.post("/sessions/1/cancel").status_code == 409
    assert client.post("/sessions/99/cancel").status_code == 404
    client.post("/sessions/2/complete")
    assert client.post("/sessions/2/cancel").status_code == 409


def test_complete_session(client):
    s = client.post("/sessions/1/complete").get_json()
    assert s["status"] == "completed"
    assert client.post("/sessions/1/complete").status_code == 409
    assert client.post("/sessions/99/complete").status_code == 404


def test_complete_cancelled_409(client):
    client.post("/sessions/1/cancel")
    assert client.post("/sessions/1/complete").status_code == 409


def test_revenue(client):
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 1050.0
    assert rev["deposits_collected"] == 262.5
    assert rev["balance_due"] == 787.5
    assert rev["sessions"] == 2 and rev["hours_booked"] == 5
    assert rev["by_shoot_type"] == {"wedding": 800.0, "portrait": 250.0}
    assert rev["by_photographer"] == {"Ayesha": 1050.0}


def test_revenue_completed_balance_settled(client):
    client.post("/sessions/1/complete")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 1050.0 and rev["completed"] == 1
    assert rev["balance_due"] == 187.5


def test_revenue_excludes_cancelled(client):
    client.post("/sessions/1/cancel")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 250.0 and rev["sessions"] == 1
    items = client.get("/sessions?status=cancelled").get_json()["sessions"]
    assert len(items) == 1 and items[0]["client"] == "Usman"
