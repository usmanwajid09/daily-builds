import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from botanical_garden_api.botanical_garden_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/collections", json={"name": "Rose Garden", "zone": "outdoor",
                                 "capacity_plants": 100})
    c.post("/tours", json={"title": "Rose Walk", "guide": "Ayesha",
                           "date": "2026-12-20", "start_hour": 10,
                           "duration_hours": 2, "capacity": 10, "price": 8})
    return c


def book(client, **kw):
    payload = {"tour_id": 1, "visitor": "Usman", "spots": 3}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_collection_and_plant_counts(client):
    r = client.post("/plants", json={"species": "Rosa damascena",
                                     "collection_id": 1, "count": 40})
    assert r.status_code == 201
    c = client.get("/collections/1").get_json()
    assert c["plant_count"] == 40 and c["space_left"] == 60


def test_collection_validation(client):
    assert client.post("/collections", json={"name": "",
                                              "capacity_plants": 10}).status_code == 400
    assert client.post("/collections", json={"name": "X",
                                              "capacity_plants": 0}).status_code == 400
    assert client.post("/collections", json={"name": "rose garden",
                                              "capacity_plants": 10}).status_code == 409
    assert client.get("/collections/99").status_code == 404


def test_plant_validation_and_capacity(client):
    base = {"species": "Rosa", "collection_id": 1, "count": 5}
    assert client.post("/plants", json={**base, "species": ""}).status_code == 400
    assert client.post("/plants", json={**base, "collection_id": "x"}).status_code == 400
    assert client.post("/plants", json={**base, "collection_id": 99}).status_code == 404
    assert client.post("/plants", json={**base, "count": 0}).status_code == 400
    assert client.post("/plants", json={**base, "count": 101}).status_code == 409
    assert client.post("/plants", json={**base, "count": 100}).status_code == 201
    assert client.get("/plants/99").status_code == 404


def test_list_plants_and_collections_filter(client):
    client.post("/collections", json={"name": "Fern House", "zone": "greenhouse",
                                      "capacity_plants": 50})
    client.post("/plants", json={"species": "Nephrolepis", "collection_id": 2,
                                 "count": 10})
    assert len(client.get("/plants?collection_id=2").get_json()["plants"]) == 1
    outdoor = client.get("/collections?zone=outdoor").get_json()["collections"]
    assert len(outdoor) == 1 and outdoor[0]["name"] == "Rose Garden"


def test_tour_guide_clash_409(client):
    clash = client.post("/tours", json={"title": "Clash", "guide": "ayesha",
                                        "date": "2026-12-20", "start_hour": 11,
                                        "capacity": 10})
    assert clash.status_code == 409
    # A different guide at the same time, and Ayesha back-to-back, are fine.
    other = client.post("/tours", json={"title": "Fern Walk", "guide": "Bilal",
                                        "date": "2026-12-20", "start_hour": 11,
                                        "capacity": 10})
    assert other.status_code == 201
    after = client.post("/tours", json={"title": "Afternoon", "guide": "Ayesha",
                                        "date": "2026-12-20", "start_hour": 12,
                                        "capacity": 10})
    assert after.status_code == 201


def test_tour_validation(client):
    base = {"title": "X", "guide": "G", "date": "2026-12-21",
            "start_hour": 10, "capacity": 10}
    assert client.post("/tours", json={**base, "title": ""}).status_code == 400
    assert client.post("/tours", json={**base, "guide": ""}).status_code == 400
    assert client.post("/tours", json={**base, "date": "bad"}).status_code == 400
    assert client.post("/tours", json={**base, "start_hour": 24}).status_code == 400
    assert client.post("/tours", json={**base, "capacity": 0}).status_code == 400
    assert client.post("/tours", json={**base, "start_hour": 23,
                                       "duration_hours": 2}).status_code == 400
    assert client.post("/tours", json={**base, "price": -1}).status_code == 400
    assert client.get("/tours/99").status_code == 404


def test_booking_pricing_and_spots_left(client):
    r = book(client)
    assert r.status_code == 201 and r.get_json()["total"] == 24.0
    assert client.get("/tours/1").get_json()["spots_left"] == 7


def test_booking_full_409(client):
    assert book(client, spots=11).status_code == 409
    assert book(client, spots=10).status_code == 201
    assert book(client, spots=1).status_code == 409


def test_booking_validation(client):
    assert book(client, tour_id=99).status_code == 404
    assert book(client, tour_id="x").status_code == 400
    assert book(client, visitor="").status_code == 400
    assert book(client, spots=0).status_code == 400
    assert client.get("/bookings/99").status_code == 404


def test_booking_cancel_frees_spots(client):
    book(client, spots=10)
    assert book(client, spots=1).status_code == 409
    assert client.post("/bookings/1/cancel").status_code == 200
    assert client.post("/bookings/1/cancel").status_code == 409
    assert book(client, spots=1).status_code == 201


def test_tour_cancel_cancels_bookings(client):
    book(client)
    assert client.post("/tours/1/cancel").status_code == 200
    assert client.get("/bookings/1").get_json()["status"] == "cancelled"
    assert book(client).status_code == 409
    assert client.post("/tours/1/cancel").status_code == 409
    assert client.get("/revenue").get_json()["total_revenue"] == 0


def test_list_tours_by_date_and_revenue(client):
    client.post("/tours", json={"title": "Tomorrow", "guide": "Bilal",
                                "date": "2026-12-21", "start_hour": 10,
                                "capacity": 10})
    assert len(client.get("/tours?date=2026-12-20").get_json()["tours"]) == 1
    book(client)
    book(client, spots=2)
    rev = client.get("/revenue").get_json()
    assert rev == {"total_revenue": 40.0, "spots_sold": 5, "bookings": 2}
