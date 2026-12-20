import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from cooking_class_api.cooking_class_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/classes", json={"title": "Handmade Pasta", "chef": "Giulia",
           "cuisine": "Italian", "date": "2026-12-20", "start_hour": 11,
           "duration_hours": 3, "stations": 10, "price": 70,
           "ingredient_cost_per_seat": 18})
    c.post("/classes", json={"title": "Sushi Basics", "chef": "Kenji",
           "cuisine": "Japanese", "date": "2026-12-20", "start_hour": 17,
           "duration_hours": 2, "stations": 8, "price": 85,
           "ingredient_cost_per_seat": 30})
    return c


def book(client, **kw):
    payload = {"class_id": 1, "customer": "Usman", "seats": 2,
               "dietary": "vegetarian"}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_and_get_class(client):
    c = client.get("/classes/1").get_json()
    assert c["stations"] == 10 and c["seats_left"] == 10
    assert c["ingredient_cost_per_seat"] == 18.0 and c["level"] == "beginner"


def test_class_validation(client):
    base = {"title": "X", "chef": "Jo", "cuisine": "Thai",
            "date": "2026-12-21", "start_hour": 10, "duration_hours": 2,
            "stations": 6, "price": 50}
    for bad in ({"title": ""}, {"chef": ""}, {"cuisine": " "},
                {"date": "21/12/2026"}, {"stations": 0}, {"stations": True},
                {"price": 0}, {"level": "masterchef"},
                {"ingredient_cost_per_seat": -1},
                {"ingredient_cost_per_seat": 50},
                {"start_hour": 22, "duration_hours": 2}):
        assert client.post("/classes", json={**base, **bad}).status_code == 400, bad
    assert client.get("/classes/99").status_code == 404


def test_kitchen_clash_409(client):
    r = client.post("/classes", json={"title": "Clash", "chef": "Omar",
                    "cuisine": "Thai", "date": "2026-12-20", "start_hour": 13,
                    "duration_hours": 2, "stations": 6, "price": 50})
    assert r.status_code == 409
    ok = {"title": "Afternoon Tea", "chef": "Omar", "cuisine": "Thai",
          "date": "2026-12-20", "start_hour": 14, "duration_hours": 2,
          "stations": 6, "price": 50}
    assert client.post("/classes", json=ok).status_code == 201


def test_list_classes_filter(client):
    titles = [c["title"] for c in
              client.get("/classes?cuisine=japanese").get_json()["classes"]]
    assert titles == ["Sushi Basics"]
    assert len(client.get("/classes?date=2026-12-20").get_json()["classes"]) == 2


def test_booking_total_and_cost(client):
    b = book(client).get_json()
    assert b["total"] == 140.0 and b["ingredient_cost"] == 36.0
    assert b["dietary"] == "vegetarian" and b["status"] == "confirmed"


def test_booking_validation(client):
    assert book(client, customer="").status_code == 400
    assert book(client, seats=0).status_code == 400
    assert book(client, class_id="1").status_code == 400
    assert book(client, class_id=99).status_code == 404
    assert book(client, dietary="keto").status_code == 400


def test_booking_over_capacity_409(client):
    assert book(client, seats=11).status_code == 409
    book(client, seats=10)
    assert book(client, customer="Ali", seats=1).status_code == 409


def test_duplicate_booking_409(client):
    book(client)
    assert book(client, customer="usman", seats=1).status_code == 409
    assert book(client, class_id=2, seats=1).status_code == 201


def test_cancel_frees_stations(client):
    book(client, seats=10)
    assert client.post("/bookings/1/cancel").get_json()["status"] == "cancelled"
    assert book(client, customer="Ali", seats=10).status_code == 201


def test_cancel_errors(client):
    book(client)
    client.post("/bookings/1/cancel")
    assert client.post("/bookings/1/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404
    assert client.get("/bookings/99").status_code == 404


def test_class_view_counts(client):
    book(client)
    c = client.get("/classes/1").get_json()
    assert c["seats_taken"] == 2 and c["seats_left"] == 8


def test_revenue_and_profit(client):
    book(client)
    book(client, class_id=2, customer="Ali", seats=1, dietary="none")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 225.0 and rev["ingredient_cost"] == 66.0
    assert rev["gross_profit"] == 159.0 and rev["seats_sold"] == 3
    assert rev["by_class"] == {"1": 140.0, "2": 85.0}
    assert rev["by_cuisine"] == {"Italian": 140.0, "Japanese": 85.0}


def test_revenue_excludes_cancelled(client):
    book(client)
    client.post("/bookings/1/cancel")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 0 and rev["gross_profit"] == 0


def test_bookings_list_filter(client):
    book(client)
    book(client, class_id=2, customer="Ali", seats=1)
    items = client.get("/bookings?class_id=2").get_json()["bookings"]
    assert len(items) == 1 and items[0]["customer"] == "Ali"
