import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from zoo_api.zoo_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/enclosures", json={"name": "Big Cat House", "habitat": "savanna",
                                "capacity_animals": 2})
    c.post("/animals", json={"name": "Simba", "species": "lion",
                             "enclosure_id": 1, "diet": "carnivore",
                             "age_years": 5})
    return c


def test_enclosure_view_counts(client):
    e = client.get("/enclosures/1").get_json()
    assert e["animal_count"] == 1 and e["space_left"] == 1


def test_enclosure_validation(client):
    assert client.post("/enclosures", json={"name": "",
                                            "capacity_animals": 2}).status_code == 400
    assert client.post("/enclosures", json={"name": "X",
                                            "capacity_animals": 0}).status_code == 400
    assert client.post("/enclosures", json={"name": "big cat house",
                                            "capacity_animals": 2}).status_code == 409
    assert client.get("/enclosures/99").status_code == 404


def test_animal_validation(client):
    base = {"name": "Nala", "species": "lion", "enclosure_id": 1}
    assert client.post("/animals", json={**base, "name": ""}).status_code == 400
    assert client.post("/animals", json={**base, "species": ""}).status_code == 400
    assert client.post("/animals", json={**base, "enclosure_id": "x"}).status_code == 400
    assert client.post("/animals", json={**base, "enclosure_id": 99}).status_code == 404
    assert client.post("/animals", json={**base, "diet": "vegan"}).status_code == 400
    assert client.post("/animals", json={**base, "age_years": -1}).status_code == 400
    assert client.get("/animals/99").status_code == 404


def test_animal_duplicate_409(client):
    r = client.post("/animals", json={"name": "simba", "species": "Lion",
                                      "enclosure_id": 1})
    assert r.status_code == 409


def test_enclosure_full_409(client):
    assert client.post("/animals", json={"name": "Nala", "species": "lion",
                                         "enclosure_id": 1}).status_code == 201
    r = client.post("/animals", json={"name": "Scar", "species": "lion",
                                      "enclosure_id": 1})
    assert r.status_code == 409


def test_list_animals_filters(client):
    client.post("/enclosures", json={"name": "Bird House", "capacity_animals": 10})
    client.post("/animals", json={"name": "Zazu", "species": "hornbill",
                                  "enclosure_id": 2, "diet": "omnivore"})
    assert len(client.get("/animals").get_json()["animals"]) == 2
    lions = client.get("/animals?species=LION").get_json()["animals"]
    assert len(lions) == 1 and lions[0]["name"] == "Simba"
    assert len(client.get("/animals?enclosure_id=2").get_json()["animals"]) == 1


def feed(client, **kw):
    payload = {"animal_id": 1, "date": "2026-12-20", "time_hour": 9,
               "food": "beef", "amount_kg": 7}
    payload.update(kw)
    return client.post("/feedings", json=payload)


def test_feeding_schedule_and_complete(client):
    assert feed(client).status_code == 201
    assert feed(client, time_hour=15, food="chicken").status_code == 201
    items = client.get("/feedings?animal_id=1").get_json()["feedings"]
    assert [f["time_hour"] for f in items] == [9, 15]
    assert client.post("/feedings/1/complete").get_json()["status"] == "completed"
    assert client.post("/feedings/1/complete").status_code == 409
    assert client.post("/feedings/99/complete").status_code == 404


def test_feeding_clash_409(client):
    feed(client)
    assert feed(client, food="chicken").status_code == 409
    assert feed(client, date="2026-12-21").status_code == 201


def test_feeding_validation(client):
    assert feed(client, animal_id=99).status_code == 404
    assert feed(client, animal_id="x").status_code == 400
    assert feed(client, date="bad").status_code == 400
    assert feed(client, time_hour=24).status_code == 400
    assert feed(client, food="").status_code == 400
    assert feed(client, amount_kg=0).status_code == 400


def test_ticket_pricing_by_category(client):
    def buy(**kw):
        payload = {"visitor": "Usman", "date": "2026-12-20"}
        payload.update(kw)
        return client.post("/tickets", json=payload)
    assert buy(category="adult", quantity=2).get_json()["total"] == 36.0
    assert buy(category="child", quantity=2).get_json()["total"] == 18.0
    assert buy(category="senior").get_json()["total"] == 13.0
    assert buy(category="family").get_json()["total"] == 45.0


def test_ticket_validation(client):
    base = {"visitor": "Usman", "date": "2026-12-20"}
    assert client.post("/tickets", json={**base, "visitor": ""}).status_code == 400
    assert client.post("/tickets", json={**base, "date": "bad"}).status_code == 400
    assert client.post("/tickets", json={**base, "category": "vip"}).status_code == 400
    assert client.post("/tickets", json={**base, "quantity": 0}).status_code == 400
    assert client.get("/tickets/99").status_code == 404


def test_ticket_cancel_and_revenue(client):
    client.post("/tickets", json={"visitor": "Usman", "date": "2026-12-20",
                                  "category": "family"})
    client.post("/tickets", json={"visitor": "Ali", "date": "2026-12-20",
                                  "category": "child", "quantity": 2})
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 63.0 and rev["tickets_sold"] == 3
    assert rev["by_category"]["family"] == 45.0
    assert client.post("/tickets/1/cancel").status_code == 200
    assert client.post("/tickets/1/cancel").status_code == 409
    assert client.get("/revenue").get_json()["total_revenue"] == 18.0
    assert len(client.get("/tickets?date=2026-12-20").get_json()["tickets"]) == 2
