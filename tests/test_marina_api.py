import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from marina_api.marina_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/berths", json={"code": "A12", "max_length_m": 12, "price_per_night": 40})
    c.post("/berths", json={"code": "B03", "max_length_m": 8, "price_per_night": 25})
    return c


def book(client, **kw):
    payload = {"berth_id": 1, "boat_name": "Sea Lark", "boat_length_m": 10.5,
               "check_in": "2026-12-24", "check_out": "2026-12-28"}
    payload.update(kw)
    return client.post("/bookings", json=payload)


def test_create_and_get_berth(client):
    b = client.get("/berths/1").get_json()
    assert b["max_length_m"] == 12.0 and b["price_per_night"] == 40.0 and b["active_bookings"] == 0


def test_berth_validation(client):
    assert client.post("/berths", json={"code": "", "max_length_m": 10, "price_per_night": 30}).status_code == 400
    assert client.post("/berths", json={"code": "X1", "max_length_m": 2, "price_per_night": 30}).status_code == 400
    assert client.post("/berths", json={"code": "X1", "max_length_m": 10, "price_per_night": 0}).status_code == 400
    assert client.post("/berths", json={"code": "X1", "max_length_m": True, "price_per_night": 30}).status_code == 400
    assert client.get("/berths/99").status_code == 404


def test_berth_duplicate_code_409(client):
    assert client.post("/berths", json={"code": "a12", "max_length_m": 10, "price_per_night": 30}).status_code == 409


def test_list_berths_filter(client):
    codes = [b["code"] for b in client.get("/berths?min_length_m=10").get_json()["berths"]]
    assert codes == ["A12"]


def test_booking_fee_by_nights(client):
    b = book(client).get_json()
    assert b["nights"] == 4 and b["total"] == 160.0 and b["status"] == "confirmed"


def test_boat_too_long_400(client):
    assert book(client, berth_id=2, boat_length_m=15).status_code == 400
    assert book(client, boat_length_m=12.1).status_code == 400
    assert book(client, boat_length_m=12).status_code == 201


def test_booking_validation(client):
    assert book(client, boat_name="").status_code == 400
    assert book(client, boat_length_m=-1).status_code == 400
    assert book(client, check_in="2026/12/24").status_code == 400
    assert book(client, check_out="2026-12-24").status_code == 400
    assert book(client, berth_id="1").status_code == 400
    assert book(client, berth_id=99).status_code == 404


def test_booking_overlap_409(client):
    book(client)
    assert book(client, boat_name="Wave", check_in="2026-12-27", check_out="2026-12-29").status_code == 409
    assert book(client, boat_name="Wave", check_in="2026-12-22", check_out="2026-12-25").status_code == 409


def test_back_to_back_and_other_berth_ok(client):
    book(client)
    assert book(client, boat_name="Wave", check_in="2026-12-28", check_out="2026-12-30").status_code == 201
    assert book(client, berth_id=2, boat_name="Puffin", boat_length_m=6).status_code == 201


def test_cancel_frees_berth(client):
    book(client)
    assert client.post("/bookings/1/cancel").get_json()["status"] == "cancelled"
    assert book(client, boat_name="Wave").status_code == 201


def test_cancel_errors(client):
    book(client)
    client.post("/bookings/1/cancel")
    assert client.post("/bookings/1/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404
    assert client.get("/bookings/99").status_code == 404


def test_berth_view_counts(client):
    book(client)
    b = client.get("/berths/1").get_json()
    assert b["active_bookings"] == 1 and b["nights_booked"] == 4


def test_revenue(client):
    book(client)
    book(client, berth_id=2, boat_name="Puffin", boat_length_m=6, check_out="2026-12-26")
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 210.0 and rev["nights_sold"] == 6 and rev["bookings"] == 2
    assert rev["by_berth"] == {"1": 160.0, "2": 50.0}


def test_revenue_excludes_cancelled(client):
    book(client)
    client.post("/bookings/1/cancel")
    assert client.get("/revenue").get_json()["total_revenue"] == 0
