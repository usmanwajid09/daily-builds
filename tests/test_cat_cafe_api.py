"""Tests for cat_cafe_api (slot capacity, adoptions, revenue)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from cat_cafe_api.cat_cafe_api import create_app


@pytest.fixture()
def client():
    return create_app(capacity_per_slot=6).test_client()


def add_cat(client, **over):
    body = {"name": "Mochi", "age_years": 2, "adoption_fee": 90}
    body.update(over)
    return client.post("/cats", json=body)


def book(client, **over):
    body = {"visitor_name": "Ayesha", "date": "2026-12-27",
            "slot": "12:00", "party_size": 2}
    body.update(over)
    return client.post("/visits", json=body)


def apply(client, cat_id, **over):
    body = {"cat_id": cat_id, "applicant_name": "Ayesha",
            "email": "ayesha@example.com"}
    body.update(over)
    return client.post("/adoption-applications", json=body)


def test_create_and_get_cat(client):
    r = add_cat(client, breed="British Shorthair")
    assert r.status_code == 201
    cat = r.get_json()
    assert cat["status"] == "resident" and cat["available_for_adoption"]
    assert client.get("/cats/1").get_json() == cat
    assert len(client.get("/cats").get_json()["cats"]) == 1


def test_cat_defaults_and_duplicate_409(client):
    r = client.post("/cats", json={"name": "Pudding", "age_years": 1})
    assert r.get_json()["adoption_fee"] == 75.0
    assert add_cat(client, name="pudding").status_code == 409


def test_invalid_cat_400(client):
    for over in ({"name": " "}, {"age_years": -1}, {"age_years": "2"},
                 {"adoption_fee": -5}, {"breed": 3},
                 {"available_for_adoption": "yes"}):
        assert add_cat(client, **over).status_code == 400, over


def test_unknown_ids_and_route_404(client):
    assert client.get("/cats/99").status_code == 404
    assert client.get("/visits/99").status_code == 404
    assert client.get("/adoption-applications/99").status_code == 404
    assert apply(client, 99).status_code == 404
    assert client.get("/dogs").status_code == 404


def test_book_visit_price(client):
    r = book(client, party_size=3)
    assert r.status_code == 201
    visit = r.get_json()
    assert visit["price"] == 36.0 and visit["status"] == "confirmed"
    assert client.get(f"/visits/{visit['id']}").get_json() == visit


def test_slot_capacity_409(client):
    assert book(client, party_size=4).status_code == 201
    r = book(client, visitor_name="Bilal", party_size=3)  # 4+3 > 6
    assert r.status_code == 409
    assert "2 seats left" in r.get_json()["error"]
    assert book(client, visitor_name="Bilal", party_size=2).status_code == 201
    # Other slots / days have their own capacity.
    assert book(client, slot="14:00", party_size=6).status_code == 201
    assert book(client, date="2026-12-28", party_size=6).status_code == 201


def test_invalid_visit_400(client):
    for over in ({"visitor_name": ""}, {"date": "27-12-2026"},
                 {"date": "2026-02-30"}, {"slot": "11:00"},
                 {"slot": "noon"}, {"party_size": 0},
                 {"party_size": 2.5}, {"party_size": True}):
        assert book(client, **over).status_code == 400, over


def test_cancel_visit_frees_seats(client):
    vid = book(client, party_size=6).get_json()["id"]
    assert book(client, party_size=1).status_code == 409
    assert client.post(f"/visits/{vid}/cancel").get_json()["status"] \
        == "cancelled"
    assert client.post(f"/visits/{vid}/cancel").status_code == 409
    assert client.post("/visits/99/cancel").status_code == 404
    assert book(client, party_size=6).status_code == 201


def test_adoption_happy_path(client):
    cat_id = add_cat(client).get_json()["id"]
    r = apply(client, cat_id)
    assert r.status_code == 201
    application = r.get_json()
    assert application["status"] == "pending"
    assert application["adoption_fee"] == 90.0
    approved = client.post(
        f"/adoption-applications/{application['id']}/approve")
    assert approved.get_json()["status"] == "approved"
    assert client.get(f"/cats/{cat_id}").get_json()["status"] == "adopted"
    # Deciding again, or applying for an adopted cat, is a conflict.
    assert client.post(
        f"/adoption-applications/{application['id']}/approve"
    ).status_code == 409
    assert apply(client, cat_id, applicant_name="Bilal",
                 email="bilal@example.com").status_code == 409


def test_second_pending_application_409_then_reject_frees(client):
    cat_id = add_cat(client).get_json()["id"]
    first = apply(client, cat_id).get_json()
    assert apply(client, cat_id, applicant_name="Bilal",
                 email="bilal@example.com").status_code == 409
    rejected = client.post(f"/adoption-applications/{first['id']}/reject")
    assert rejected.get_json()["status"] == "rejected"
    assert client.get(f"/cats/{cat_id}").get_json()["status"] == "resident"
    assert apply(client, cat_id, applicant_name="Bilal",
                 email="bilal@example.com").status_code == 201
    assert len(client.get("/adoption-applications")
               .get_json()["adoption_applications"]) == 2


def test_permanent_resident_not_adoptable_409(client):
    cat_id = add_cat(client, name="Chairman Meow",
                     available_for_adoption=False).get_json()["id"]
    r = apply(client, cat_id)
    assert r.status_code == 409
    assert "permanent resident" in r.get_json()["error"]


def test_invalid_application_400(client):
    cat_id = add_cat(client).get_json()["id"]
    for over in ({"applicant_name": " "}, {"email": "not-an-email"},
                 {"email": "a@b"}, {"email": None}):
        assert apply(client, cat_id, **over).status_code == 400, over
    assert client.post("/adoption-applications",
                       json={"applicant_name": "X",
                             "email": "x@example.com"}).status_code == 400
    assert client.post("/adoption-applications/99/approve").status_code == 404


def test_summary_revenue(client):
    cat_id = add_cat(client).get_json()["id"]
    add_cat(client, name="Pudding")
    book(client, party_size=4)                       # 48
    cancelled = book(client, slot="14:00", party_size=2).get_json()
    client.post(f"/visits/{cancelled['id']}/cancel")  # excluded
    application = apply(client, cat_id).get_json()
    summary = client.get("/summary").get_json()
    assert summary["pending_applications"] == 1
    assert summary["revenue"] == 48.0                # fee not yet earned
    client.post(f"/adoption-applications/{application['id']}/approve")
    summary = client.get("/summary").get_json()
    assert summary == {"cats": 2, "adopted_cats": 1, "visits": 1,
                       "cancelled_visits": 1, "guests": 4,
                       "pending_applications": 0, "visit_revenue": 48.0,
                       "adoption_revenue": 90.0, "revenue": 138.0}


def test_create_app_argument_validation():
    for kwargs in ({"capacity_per_slot": 0}, {"capacity_per_slot": 2.5},
                   {"capacity_per_slot": True},
                   {"visit_price_per_person": 0},
                   {"visit_price_per_person": "free"}):
        with pytest.raises(ValueError):
            create_app(**kwargs)
    # Custom price flows into bookings.
    custom = create_app(visit_price_per_person=5).test_client()
    assert book(custom, party_size=2).get_json()["price"] == 10.0
