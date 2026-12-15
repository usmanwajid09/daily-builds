import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from climbing_gym_api.climbing_gym_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    for name, grade in [("Slab", "V1"), ("Corner", "V3"), ("Dyno", "V5"), ("Pockets", "V3")]:
        c.post("/routes", json={"name": name, "grade": grade})
    c.post("/climbers", json={"name": "Usman"})
    c.post("/climbers", json={"name": "Ali"})
    return c


def test_create_and_list_routes_sorted_by_grade(client):
    routes = client.get("/routes").get_json()["routes"]
    assert [r["grade"] for r in routes] == ["V1", "V3", "V3", "V5"]


def test_filter_routes_by_grade(client):
    routes = client.get("/routes?grade=V3").get_json()["routes"]
    assert len(routes) == 2


def test_route_validation_and_duplicate(client):
    assert client.post("/routes", json={"name": "X", "grade": "5.10"}).status_code == 400
    assert client.post("/routes", json={"name": "X", "grade": "V13"}).status_code == 400
    assert client.post("/routes", json={"name": "Slab", "grade": "V2"}).status_code == 409
    assert client.get("/routes/99").status_code == 404


def test_climber_duplicate_409(client):
    assert client.post("/climbers", json={"name": "usman"}).status_code == 409
    assert client.post("/climbers", json={"name": ""}).status_code == 400


def test_checkin_checkout_flow(client):
    r = client.post("/climbers/1/checkin")
    assert r.get_json()["checked_in"] is True and r.get_json()["visits"] == 1
    assert client.post("/climbers/1/checkin").status_code == 409
    assert client.post("/climbers/1/checkout").get_json()["checked_in"] is False
    assert client.post("/climbers/1/checkout").status_code == 409
    assert client.post("/climbers/99/checkin").status_code == 404


def test_send_requires_checkin(client):
    assert client.post("/sends", json={"climber_id": 1, "route_id": 1}).status_code == 409


def test_log_send_and_flash(client):
    client.post("/climbers/1/checkin")
    r = client.post("/sends", json={"climber_id": 1, "route_id": 1, "attempts": 1})
    assert r.status_code == 201 and r.get_json()["flash"] is True
    assert client.get("/routes/1").get_json()["sends"] == 1


def test_duplicate_send_409(client):
    client.post("/climbers/1/checkin")
    client.post("/sends", json={"climber_id": 1, "route_id": 1})
    assert client.post("/sends", json={"climber_id": 1, "route_id": 1}).status_code == 409


def test_send_validation_and_404s(client):
    client.post("/climbers/1/checkin")
    assert client.post("/sends", json={"climber_id": 99, "route_id": 1}).status_code == 404
    assert client.post("/sends", json={"climber_id": 1, "route_id": 99}).status_code == 404
    assert client.post("/sends", json={"climber_id": 1, "route_id": 1, "attempts": 0}).status_code == 400


def test_summary_hardest_and_pyramid(client):
    client.post("/climbers/1/checkin")
    for route_id, attempts in [(1, 1), (2, 3), (4, 2)]:
        client.post("/sends", json={"climber_id": 1, "route_id": route_id, "attempts": attempts})
    s = client.get("/climbers/1/summary").get_json()
    assert s["total_sends"] == 3 and s["flashes"] == 1
    assert s["hardest_send"] == "V3"
    assert s["grade_pyramid"] == {"V1": 1, "V3": 2}


def test_summary_no_sends_and_404(client):
    s = client.get("/climbers/2/summary").get_json()
    assert s["hardest_send"] is None and s["grade_pyramid"] == {}
    assert client.get("/climbers/99/summary").status_code == 404


def test_leaderboard_by_hardest_then_sends(client):
    client.post("/climbers/1/checkin")
    client.post("/climbers/2/checkin")
    client.post("/sends", json={"climber_id": 1, "route_id": 2})   # V3
    client.post("/sends", json={"climber_id": 1, "route_id": 1})   # V1
    client.post("/sends", json={"climber_id": 2, "route_id": 3})   # V5
    board = client.get("/leaderboard").get_json()["leaderboard"]
    assert board == [{"climber": "Ali", "hardest_send": "V5", "total_sends": 1},
                     {"climber": "Usman", "hardest_send": "V3", "total_sends": 2}]
