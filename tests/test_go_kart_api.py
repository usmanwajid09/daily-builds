import os,sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from go_kart_api.go_kart_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/karts", json={"number": 1})
    c.post("/karts", json={"number": 2})
    return c


def book(client, **kw):
    payload = {"kart_id": 1, "driver": "Usman", "date": "2026-12-20",
               "start_hour": 18, "hours": 1}
    payload.update(kw)
    return client.post("/sessions", json=payload)


def test_create_and_list_karts(client):
    r = client.get("/karts")
    assert r.status_code == 200 and len(r.get_json()["karts"]) == 2


def test_duplicate_kart_number_409(client):
    assert client.post("/karts", json={"number": 1}).status_code == 409


def test_invalid_kart_400(client):
    assert client.post("/karts", json={"number": 0}).status_code == 400
    assert client.post("/karts", json={}).status_code == 400


def test_get_missing_kart_404(client):
    assert client.get("/karts/99").status_code == 404


def test_book_session_pricing(client):
    r = book(client, hours=2)
    assert r.status_code == 201 and r.get_json()["total"] == 50.0
    assert r.get_json()["end_hour"] == 20


def test_slot_conflict_409(client):
    book(client)
    assert book(client, driver="Ali").status_code == 409
    assert book(client, kart_id=2, driver="Ali").status_code == 201
    assert book(client, start_hour=19, driver="Ali").status_code == 201


def test_maintenance_kart_409(client):
    client.post("/karts/1/status", json={"status": "maintenance"})
    assert book(client).status_code == 409
    assert client.post("/karts/1/status", json={"status": "broken"}).status_code == 400


def test_session_validation(client):
    assert book(client, kart_id=99).status_code == 404
    assert book(client, driver=" ").status_code == 400
    assert book(client, date="20-12-2026").status_code == 400
    assert book(client, start_hour=23, hours=2).status_code == 400
    assert book(client, hours=4).status_code == 400


def test_record_laps_and_fastest(client):
    book(client)
    for t in (42.5, 41.2, 43.0):
        assert client.post("/sessions/1/laps",
                           json={"lap_time_seconds": t}).status_code == 201
    data = client.get("/sessions/1/laps").get_json()
    assert data["lap_count"] == 3 and data["fastest_lap_seconds"] == 41.2


def test_lap_validation(client):
    book(client)
    assert client.post("/sessions/1/laps",
                       json={"lap_time_seconds": -1}).status_code == 400
    assert client.post("/sessions/99/laps",
                       json={"lap_time_seconds": 40}).status_code == 404
    assert client.get("/sessions/99/laps").status_code == 404


def test_leaderboard_best_per_driver(client):
    book(client)
    client.post("/sessions/1/laps", json={"lap_time_seconds": 42.5})
    client.post("/sessions/1/laps", json={"lap_time_seconds": 41.2})
    book(client, kart_id=2, driver="Sara")
    client.post("/sessions/2/laps", json={"lap_time_seconds": 40.8})
    board = client.get("/leaderboard").get_json()["leaderboard"]
    assert [e["driver"] for e in board] == ["Sara", "Usman"]
    assert board[1]["fastest_lap_seconds"] == 41.2


def test_cancel_frees_slot_and_blocks_laps(client):
    book(client)
    assert client.post("/sessions/1/cancel").status_code == 200
    assert client.post("/sessions/1/cancel").status_code == 409
    assert book(client, driver="Ali").status_code == 201
    assert client.post("/sessions/1/laps",
                       json={"lap_time_seconds": 40}).status_code == 409


def test_revenue_excludes_cancelled(client):
    book(client, hours=2)
    book(client, kart_id=2, driver="Sara")
    client.post("/sessions/2/cancel")
    data = client.get("/revenue").get_json()
    assert data["sessions"] == 1 and data["total_revenue"] == 50.0
