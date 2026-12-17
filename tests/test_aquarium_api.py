import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from aquarium_api.aquarium_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/tanks", json={"name": "Shark Tunnel", "exhibit": "ocean",
                           "species": "shark", "volume_litres": 500000,
                           "capacity_fish": 40, "fish_count": 12})
    c.post("/slots", json={"date": "2026-12-20", "start_hour": 10,
                           "hours": 2, "capacity": 10})
    return c


def buy(client, **kw):
    payload = {"slot_id": 1, "visitor": "Usman", "category": "adult", "quantity": 2}
    payload.update(kw)
    return client.post("/tickets", json=payload)


def test_create_tank_and_space_left(client):
    t = client.get("/tanks/1").get_json()
    assert t["fish_count"] == 12 and t["space_left"] == 28


def test_tank_validation(client):
    assert client.post("/tanks", json={"name": "", "volume_litres": 10,
                                       "capacity_fish": 5}).status_code == 400
    assert client.post("/tanks", json={"name": "X", "volume_litres": -1,
                                       "capacity_fish": 5}).status_code == 400
    assert client.post("/tanks", json={"name": "X", "volume_litres": 10,
                                       "capacity_fish": 0}).status_code == 400
    assert client.get("/tanks/99").status_code == 404


def test_tank_duplicate_name_409(client):
    r = client.post("/tanks", json={"name": "shark tunnel", "volume_litres": 10,
                                    "capacity_fish": 5})
    assert r.status_code == 409


def test_tank_over_capacity_on_create_409(client):
    r = client.post("/tanks", json={"name": "Tiny", "volume_litres": 10,
                                    "capacity_fish": 2, "fish_count": 3})
    assert r.status_code == 409


def test_add_and_remove_fish(client):
    assert client.post("/tanks/1/add-fish", json={"count": 3}).get_json()["fish_count"] == 15
    assert client.post("/tanks/1/add-fish", json={"count": 100}).status_code == 409
    assert client.post("/tanks/1/add-fish", json={"count": 0}).status_code == 400
    assert client.post("/tanks/1/remove-fish", json={"count": 5}).get_json()["fish_count"] == 10
    assert client.post("/tanks/1/remove-fish", json={"count": 99}).status_code == 409
    assert client.post("/tanks/99/add-fish", json={"count": 1}).status_code == 404


def test_list_tanks_filter(client):
    client.post("/tanks", json={"name": "Reef", "exhibit": "reef",
                                "volume_litres": 100, "capacity_fish": 50})
    assert len(client.get("/tanks").get_json()["tanks"]) == 2
    reef = client.get("/tanks?exhibit=reef").get_json()["tanks"]
    assert len(reef) == 1 and reef[0]["name"] == "Reef"


def test_slot_overlap_409(client):
    clash = client.post("/slots", json={"date": "2026-12-20", "start_hour": 11,
                                        "capacity": 10})
    assert clash.status_code == 409
    ok = client.post("/slots", json={"date": "2026-12-20", "start_hour": 12,
                                     "capacity": 10})
    assert ok.status_code == 201


def test_slot_validation(client):
    assert client.post("/slots", json={"date": "bad", "start_hour": 10,
                                       "capacity": 10}).status_code == 400
    assert client.post("/slots", json={"date": "2026-12-21", "start_hour": 10,
                                       "capacity": 0}).status_code == 400
    assert client.post("/slots", json={"date": "2026-12-21", "start_hour": 23,
                                       "hours": 2, "capacity": 10}).status_code == 400
    assert client.get("/slots/99").status_code == 404


def test_ticket_pricing_by_category(client):
    assert buy(client).get_json()["total"] == 40.0
    assert buy(client, category="child", quantity=3).get_json()["total"] == 30.0
    assert buy(client, category="senior", quantity=1).get_json()["total"] == 15.0
    assert client.get("/slots/1").get_json()["spots_left"] == 4


def test_ticket_oversell_409(client):
    assert buy(client, quantity=11).status_code == 409
    assert buy(client, quantity=10).status_code == 201
    assert buy(client, quantity=1).status_code == 409


def test_ticket_validation(client):
    assert buy(client, slot_id=99).status_code == 404
    assert buy(client, slot_id="x").status_code == 400
    assert buy(client, visitor="").status_code == 400
    assert buy(client, category="vip").status_code == 400
    assert buy(client, quantity=0).status_code == 400
    assert client.get("/tickets/99").status_code == 404


def test_ticket_cancel_frees_spots(client):
    buy(client, quantity=10)
    assert buy(client, quantity=1).status_code == 409
    assert client.post("/tickets/1/cancel").status_code == 200
    assert client.post("/tickets/1/cancel").status_code == 409
    assert buy(client, quantity=1).status_code == 201


def test_slot_cancel_cancels_tickets(client):
    buy(client)
    assert client.post("/slots/1/cancel").status_code == 200
    assert client.get("/tickets/1").get_json()["status"] == "cancelled"
    assert buy(client).status_code == 409
    assert client.post("/slots/1/cancel").status_code == 409
    assert client.get("/revenue").get_json()["total_revenue"] == 0


def test_revenue_breakdown(client):
    buy(client)
    buy(client, category="child", quantity=3)
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 70.0 and rev["tickets_sold"] == 5
    assert rev["by_category"] == {"adult": 40.0, "child": 30.0, "senior": 0}
