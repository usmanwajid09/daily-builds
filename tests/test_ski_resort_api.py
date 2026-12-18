import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from ski_resort_api.ski_resort_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/lifts", json={"name": "Summit Gondola", "difficulty": "black", "capacity_per_hour": 2400})
    c.post("/lifts", json={"name": "Nursery Drag", "difficulty": "green", "status": "closed"})
    return c


def buy(client, **kw):
    payload = {"holder": "Usman", "category": "adult", "days": 3, "start_date": "2026-12-24"}
    payload.update(kw)
    return client.post("/passes", json=payload)


def test_create_and_get_lift(client):
    lift = client.get("/lifts/1").get_json()
    assert lift["status"] == "open" and lift["capacity_per_hour"] == 2400


def test_lift_validation(client):
    assert client.post("/lifts", json={"name": ""}).status_code == 400
    assert client.post("/lifts", json={"name": "X", "status": "broken"}).status_code == 400
    assert client.post("/lifts", json={"name": "X", "capacity_per_hour": 0}).status_code == 400
    assert client.post("/lifts", json={"name": "X", "capacity_per_hour": True}).status_code == 400
    assert client.get("/lifts/99").status_code == 404


def test_lift_duplicate_name_409(client):
    assert client.post("/lifts", json={"name": "summit gondola"}).status_code == 409


def test_list_lifts_by_status(client):
    names = [l["name"] for l in client.get("/lifts?status=open").get_json()["lifts"]]
    assert names == ["Summit Gondola"]


def test_set_lift_status(client):
    assert client.post("/lifts/2/status", json={"status": "open"}).get_json()["status"] == "open"
    assert client.post("/lifts/2/status", json={"status": "broken"}).status_code == 400
    assert client.post("/lifts/99/status", json={"status": "open"}).status_code == 404


def test_day_pass_pricing(client):
    p = buy(client, days=1).get_json()
    assert p["daily_rate"] == 60.0 and p["total"] == 60.0 and p["end_date"] == "2026-12-24"


def test_multi_day_discount_pricing(client):
    p = buy(client).get_json()
    assert p["daily_rate"] == 55.0 and p["total"] == 165.0 and p["end_date"] == "2026-12-26"
    p7 = buy(client, holder="Ali", days=7).get_json()
    assert p7["daily_rate"] == 50.0 and p7["total"] == 350.0
    p14 = buy(client, holder="Sara", days=14).get_json()
    assert p14["daily_rate"] == 45.0 and p14["total"] == 630.0


def test_category_pricing(client):
    assert buy(client, category="child", days=1).get_json()["total"] == 36.0
    assert buy(client, category="senior", days=1).get_json()["total"] == 48.0


def test_pass_validation(client):
    assert buy(client, holder="").status_code == 400
    assert buy(client, category="student").status_code == 400
    assert buy(client, days=0).status_code == 400
    assert buy(client, days=15).status_code == 400
    assert buy(client, days=True).status_code == 400
    assert buy(client, start_date="24-12-2026").status_code == 400
    assert client.get("/passes/99").status_code == 404


def test_scan_valid(client):
    buy(client)
    r = client.post("/passes/1/scan", json={"lift_id": 1, "date": "2026-12-26"})
    assert r.status_code == 200 and r.get_json()["valid"] is True and r.get_json()["scans"] == 1


def test_scan_closed_lift_409(client):
    buy(client)
    assert client.post("/passes/1/scan", json={"lift_id": 2, "date": "2026-12-24"}).status_code == 409


def test_scan_outside_validity_409(client):
    buy(client, days=1)
    assert client.post("/passes/1/scan", json={"lift_id": 1, "date": "2026-12-25"}).status_code == 409
    assert client.post("/passes/1/scan", json={"lift_id": 1, "date": "2026-12-23"}).status_code == 409


def test_scan_errors(client):
    buy(client)
    assert client.post("/passes/99/scan", json={"lift_id": 1, "date": "2026-12-24"}).status_code == 404
    assert client.post("/passes/1/scan", json={"lift_id": 99, "date": "2026-12-24"}).status_code == 404
    assert client.post("/passes/1/scan", json={"lift_id": "1", "date": "2026-12-24"}).status_code == 400
    assert client.post("/passes/1/scan", json={"lift_id": 1, "date": "bad"}).status_code == 400


def test_cancelled_pass_scan_409_and_revenue(client):
    buy(client)
    buy(client, holder="Ali", category="child", days=1)
    client.post("/passes/1/scan", json={"lift_id": 1, "date": "2026-12-24"})
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 201.0 and rev["passes_sold"] == 2
    assert rev["pass_days_sold"] == 4 and rev["total_scans"] == 1
    assert rev["by_category"]["adult"] == 165.0 and rev["by_category"]["child"] == 36.0
    client.post("/passes/1/cancel")
    assert client.post("/passes/1/scan", json={"lift_id": 1, "date": "2026-12-24"}).status_code == 409
    assert client.post("/passes/1/cancel").status_code == 409
    assert client.get("/revenue").get_json()["total_revenue"] == 36.0
