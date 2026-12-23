"""Tests for snooker_api."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from snooker_api.snooker_api import create_app


def booking_payload(**kw):
    payload = {"table_id": 1, "players": ["Usman", "Hamza"],
               "date": "2026-12-22", "start_hour": 19, "duration_hours": 3,
               "cue_rentals": 2}
    payload.update(kw)
    return payload


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/tables", json={"name": "Table 1", "price_per_hour": 12})
    c.post("/tables", json={"name": "Table 2", "price_per_hour": 10})
    return c


def test_create_and_get_table(client):
    t = client.get("/tables/1").get_json()
    assert t["name"] == "Table 1" and t["bookings"] == 0
    assert len(client.get("/tables").get_json()["tables"]) == 2


def test_table_validation(client):
    assert client.post("/tables", json={"name": "",
                                        "price_per_hour": 10}).status_code == 400
    assert client.post("/tables", json={"name": "X",
                                        "price_per_hour": -5}).status_code == 400
    assert client.post("/tables", json={"name": "X",
                                        "price_per_hour": True}).status_code == 400


def test_duplicate_table_409(client):
    r = client.post("/tables", json={"name": "table 1", "price_per_hour": 10})
    assert r.status_code == 409


def test_unknown_ids_404(client):
    assert client.get("/tables/99").status_code == 404
    assert client.post("/bookings", json=booking_payload(table_id=99)).status_code == 404
    assert client.post("/bookings", json=booking_payload(table_id="1")).status_code == 400
    assert client.get("/bookings/99").status_code == 404
    assert client.post("/bookings/99/frames", json={"scores": {}}).status_code == 404


def test_booking_total(client):
    b = client.post("/bookings", json=booking_payload()).get_json()
    assert b["total"] == 12 * 3 + 2 * 4
    assert b["frames"] == [] and b["frame_wins"] == {"Usman": 0, "Hamza": 0}
    assert client.get("/tables/1").get_json()["bookings"] == 1


def test_booking_validation(client):
    assert client.post("/bookings",
                       json=booking_payload(players=["Solo"])).status_code == 400
    assert client.post("/bookings", json=booking_payload(
        players=["A", "a"])).status_code == 400
    assert client.post("/bookings", json=booking_payload(
        players=["A", "B", "C", "D", "E"])).status_code == 400
    assert client.post("/bookings",
                       json=booking_payload(date="2026-02-30")).status_code == 400
    assert client.post("/bookings",
                       json=booking_payload(duration_hours=7)).status_code == 400
    assert client.post("/bookings", json=booking_payload(
        start_hour=21, duration_hours=3)).status_code == 400
    assert client.post("/bookings",
                       json=booking_payload(cue_rentals=3)).status_code == 400


def test_overlap_clash_409(client):
    client.post("/bookings", json=booking_payload())
    r = client.post("/bookings", json=booking_payload(
        players=["Late", "Comers"], start_hour=20, duration_hours=1,
        cue_rentals=0))
    assert r.status_code == 409
    # Adjacent slot and the other table are fine.
    assert client.post("/bookings", json=booking_payload(
        start_hour=22, duration_hours=1)).status_code == 201
    assert client.post("/bookings", json=booking_payload(
        table_id=2)).status_code == 201


def test_cue_stock_limit(client):
    for i in range(3, 7):
        client.post("/tables", json={"name": f"Table {i}", "price_per_hour": 10})
    for tid in range(1, 5):
        r = client.post("/bookings", json=booking_payload(
            table_id=tid, players=["A", "B", "C", "D"], cue_rentals=4))
        assert r.status_code == 201
    r = client.post("/bookings", json=booking_payload(
        table_id=5, players=["E", "F"], cue_rentals=1))
    assert r.status_code == 409


def test_record_frames_and_wins(client):
    client.post("/bookings", json=booking_payload())
    f1 = client.post("/bookings/1/frames", json={
        "scores": {"Usman": 85, "Hamza": 40},
        "breaks": [{"player": "Usman", "points": 62}]}).get_json()
    assert f1["number"] == 1 and f1["winner"] == "Usman"
    assert f1["highest_break"] == 62
    f2 = client.post("/bookings/1/frames", json={
        "scores": {"Usman": 30, "Hamza": 147},
        "breaks": [{"player": "Hamza", "points": 147}]}).get_json()
    assert f2["winner"] == "Hamza" and f2["highest_break"] == 147
    assert f2["frame_wins"] == {"Usman": 1, "Hamza": 1}
    frames = client.get("/bookings/1/frames").get_json()
    assert len(frames["frames"]) == 2
    assert client.get("/bookings/1").get_json()["frame_wins"]["Hamza"] == 1


def test_tied_frame_no_winner(client):
    client.post("/bookings", json=booking_payload())
    f = client.post("/bookings/1/frames", json={
        "scores": {"Usman": 50, "Hamza": 50}}).get_json()
    assert f["winner"] is None and f["highest_break"] is None
    assert f["frame_wins"] == {"Usman": 0, "Hamza": 0}


def test_frame_validation(client):
    client.post("/bookings", json=booking_payload())
    assert client.post("/bookings/1/frames", json={
        "scores": {"Usman": 50}}).status_code == 400
    assert client.post("/bookings/1/frames", json={
        "scores": {"Usman": 50, "Stranger": 10}}).status_code == 400
    assert client.post("/bookings/1/frames", json={
        "scores": {"Usman": -1, "Hamza": 10}}).status_code == 400
    assert client.post("/bookings/1/frames", json={
        "scores": {"Usman": True, "Hamza": 10}}).status_code == 400
    assert client.post("/bookings/1/frames", json={
        "scores": {"Usman": 201, "Hamza": 10}}).status_code == 400


def test_break_validation(client):
    client.post("/bookings", json=booking_payload())
    scores = {"Usman": 160, "Hamza": 10}
    assert client.post("/bookings/1/frames", json={
        "scores": scores,
        "breaks": [{"player": "Usman", "points": 148}]}).status_code == 400
    assert client.post("/bookings/1/frames", json={
        "scores": scores,
        "breaks": [{"player": "Usman", "points": 0}]}).status_code == 400
    assert client.post("/bookings/1/frames", json={
        "scores": {"Usman": 60, "Hamza": 10},
        "breaks": [{"player": "Usman", "points": 62}]}).status_code == 400
    assert client.post("/bookings/1/frames", json={
        "scores": scores,
        "breaks": [{"player": "Stranger", "points": 50}]}).status_code == 400
    # A maximum 147 break is accepted.
    assert client.post("/bookings/1/frames", json={
        "scores": scores,
        "breaks": [{"player": "Usman", "points": 147}]}).status_code == 201


def test_cancel_frees_table_and_blocks_frames(client):
    b = client.post("/bookings", json=booking_payload()).get_json()
    assert client.post(f"/bookings/{b['id']}/cancel").status_code == 200
    assert client.post(f"/bookings/{b['id']}/frames", json={
        "scores": {"Usman": 10, "Hamza": 5}}).status_code == 409
    assert client.post("/bookings", json=booking_payload()).status_code == 201
    assert client.post(f"/bookings/{b['id']}/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404


def test_list_filter(client):
    client.post("/bookings", json=booking_payload())
    client.post("/bookings", json=booking_payload(
        table_id=2, players=["Ali", "Sara"], date="2026-12-23",
        cue_rentals=1))
    assert len(client.get("/bookings?table_id=1").get_json()["bookings"]) == 1
    assert len(client.get("/bookings?date=2026-12-23").get_json()["bookings"]) == 1


def test_revenue(client):
    client.post("/bookings", json=booking_payload())
    client.post("/bookings/1/frames", json={
        "scores": {"Usman": 85, "Hamza": 40}})
    b2 = client.post("/bookings", json=booking_payload(
        table_id=2, players=["Ali", "Sara"], duration_hours=2,
        cue_rentals=1)).get_json()
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 44 + 24
    assert rev["rental_revenue"] == 8 + 4
    assert rev["frames_played"] == 1
    assert rev["by_table"] == {"1": 44, "2": 24}
    client.post(f"/bookings/{b2['id']}/cancel")
    assert client.get("/summary").get_json()["total_revenue"] == 44
