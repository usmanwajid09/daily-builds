import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from farm_stay_api.farm_stay_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/cottages", json={"name": "Orchard Cottage", "farm": "Sunny Acres",
           "capacity": 4, "bedrooms": 2, "price_per_night": 120,
           "pets_allowed": True})
    c.post("/cottages", json={"name": "Barn Loft", "farm": "Sunny Acres",
           "capacity": 2, "bedrooms": 1, "price_per_night": 90})
    return c


def book(client, **kw):
    payload = {"cottage_id": 1, "guest": "Usman", "check_in": "2026-12-24",
               "check_out": "2026-12-27", "guests": 2, "breakfast": True}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_and_get_cottage(client):
    c = client.get("/cottages/1").get_json()
    assert c["capacity"] == 4 and c["pets_allowed"] is True
    assert c["confirmed_bookings"] == 0 and c["nights_booked"] == 0
    assert client.get("/cottages/2").get_json()["pets_allowed"] is False


def test_cottage_validation(client):
    base = {"name": "New", "farm": "Hill Farm", "capacity": 3,
            "price_per_night": 80}
    for bad in ({"name": ""}, {"farm": " "}, {"capacity": 0},
                {"capacity": True}, {"capacity": 21}, {"bedrooms": 0},
                {"price_per_night": 0}, {"price_per_night": -5},
                {"pets_allowed": "yes"}):
        assert client.post("/cottages", json={**base, **bad}).status_code == 400, bad
    assert client.get("/cottages/99").status_code == 404


def test_duplicate_cottage_409(client):
    r = client.post("/cottages", json={"name": "orchard cottage",
                    "farm": "Sunny Acres", "capacity": 2,
                    "price_per_night": 100})
    assert r.status_code == 409
    ok = {"name": "Orchard Cottage", "farm": "Other Farm", "capacity": 2,
          "price_per_night": 100}
    assert client.post("/cottages", json=ok).status_code == 201


def test_list_cottages_filter(client):
    names = [c["name"] for c in
             client.get("/cottages?pets_allowed=true").get_json()["cottages"]]
    assert names == ["Orchard Cottage"]
    assert len(client.get("/cottages?min_capacity=3").get_json()["cottages"]) == 1
    assert client.get("/cottages?pets_allowed=maybe").status_code == 400
    prices = [c["price_per_night"] for c in
              client.get("/cottages").get_json()["cottages"]]
    assert prices == sorted(prices)


def test_booking_total_with_breakfast(client):
    b = book(client).get_json()
    assert b["nights"] == 3 and b["lodging_cost"] == 360.0
    assert b["breakfast_cost"] == 60.0 and b["total"] == 420.0
    assert b["status"] == "confirmed"


def test_booking_without_breakfast(client):
    b = book(client, cottage_id=2, guest="Ali", check_out="2026-12-26",
             breakfast=False).get_json()
    assert b["nights"] == 2 and b["breakfast_cost"] == 0.0
    assert b["total"] == 180.0


def test_booking_validation(client):
    assert book(client, guest="").status_code == 400
    assert book(client, cottage_id="1").status_code == 400
    assert book(client, cottage_id=99).status_code == 404
    assert book(client, check_in="24/12/2026").status_code == 400
    assert book(client, check_out="2026-12-24").status_code == 400
    assert book(client, check_out="2027-02-01").status_code == 400
    assert book(client, guests=0).status_code == 400
    assert book(client, guests=5).status_code == 400
    assert book(client, breakfast="yes").status_code == 400


def test_pet_rule(client):
    assert book(client, cottage_id=2, brings_pet=True).status_code == 400
    assert book(client, brings_pet=True).status_code == 201


def test_overlap_409_and_back_to_back_ok(client):
    book(client)
    assert book(client, guest="Sara", check_in="2026-12-25",
                check_out="2026-12-26").status_code == 409
    assert book(client, guest="Sara", check_in="2026-12-27",
                check_out="2026-12-29").status_code == 201
    assert book(client, cottage_id=2, guest="Sara").status_code == 201


def test_cancel_frees_dates(client):
    book(client)
    assert client.post("/bookings/1/cancel").get_json()["status"] == "cancelled"
    assert book(client, guest="Ali").status_code == 201


def test_cancel_errors(client):
    book(client)
    client.post("/bookings/1/cancel")
    assert client.post("/bookings/1/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404
    assert client.get("/bookings/99").status_code == 404


def test_cottage_view_counts(client):
    book(client)
    c = client.get("/cottages/1").get_json()
    assert c["confirmed_bookings"] == 1 and c["nights_booked"] == 3


def test_revenue(client):
    book(client)
    book(client, cottage_id=2, guest="Ali", check_out="2026-12-26",
         breakfast=False)
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 600.0 and rev["lodging_revenue"] == 540.0
    assert rev["breakfast_revenue"] == 60.0 and rev["nights_sold"] == 5
    assert rev["by_cottage"] == {"1": 420.0, "2": 180.0}
    assert rev["by_farm"] == {"Sunny Acres": 600.0}


def test_revenue_excludes_cancelled_and_list_filter(client):
    book(client)
    book(client, cottage_id=2, guest="Ali", check_out="2026-12-26",
         breakfast=False)
    client.post("/bookings/1/cancel")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 180.0 and rev["bookings"] == 1
    items = client.get("/bookings?status=cancelled").get_json()["bookings"]
    assert len(items) == 1 and items[0]["guest"] == "Usman"
