import pytest

from parking_garage_api.parking_garage_api import create_app


@pytest.fixture()
def client():
    return create_app().test_client()


def enter(client, plate="LEA-101", spot="standard",
          entry="2026-12-27T09:00:00"):
    return client.post("/tickets/entry",
                       json={"plate": plate, "spot_type": spot,
                             "entry_time": entry})


def test_health_and_rates(client):
    assert client.get("/health").get_json()["status"] == "ok"
    rates = client.get("/rates").get_json()["spot_types"]
    assert rates["ev"]["hourly_rate"] == 4.5


def test_entry_creates_active_ticket(client):
    t = enter(client).get_json()
    assert t["status"] == "active" and t["plate"] == "LEA-101"


def test_hourly_billing_rounds_up(client):
    t = enter(client).get_json()
    done = client.post(f"/tickets/{t['id']}/exit",
                       json={"exit_time": "2026-12-27T12:30:00"}).get_json()
    assert done["hours_billed"] == 4 and done["charge"] == 12.0


def test_daily_cap_applies(client):
    t = enter(client, spot="ev", entry="2026-12-27T08:00:00").get_json()
    done = client.post(f"/tickets/{t['id']}/exit",
                       json={"exit_time": "2026-12-27T18:00:00"}).get_json()
    assert done["hours_billed"] == 10 and done["charge"] == 36.0  # not 45


def test_multi_day_billing(client):
    t = enter(client, spot="accessible",
              entry="2026-12-26T09:00:00").get_json()
    done = client.post(f"/tickets/{t['id']}/exit",
                       json={"exit_time": "2026-12-27T11:00:00"}).get_json()
    assert done["hours_billed"] == 26 and done["charge"] == 20.0  # 16 + 2*2


def test_duplicate_plate_conflict(client):
    enter(client)
    assert enter(client).status_code == 409


def test_full_section_conflict(client):
    for i in range(3):
        assert enter(client, plate=f"ACC-{i}", spot="accessible").status_code == 201
    assert enter(client, plate="ACC-9", spot="accessible").status_code == 409
    # other sections still open
    assert enter(client, plate="LEA-9").status_code == 201


def test_invalid_spot_type(client):
    assert enter(client, spot="vip").status_code == 400


def test_missing_plate(client):
    assert client.post("/tickets/entry", json={}).status_code == 400


def test_exit_before_entry_rejected(client):
    t = enter(client).get_json()
    r = client.post(f"/tickets/{t['id']}/exit",
                    json={"exit_time": "2026-12-27T08:00:00"})
    assert r.status_code == 400


def test_double_exit_conflict_and_unknown_404(client):
    t = enter(client).get_json()
    client.post(f"/tickets/{t['id']}/exit",
                json={"exit_time": "2026-12-27T10:00:00"})
    assert client.post(f"/tickets/{t['id']}/exit", json={}).status_code == 409
    assert client.get("/tickets/999").status_code == 404


def test_occupancy(client):
    enter(client)
    enter(client, plate="EV-1", spot="ev")
    occ = client.get("/occupancy").get_json()
    assert occ["total_occupied"] == 2 and occ["total_capacity"] == 28
    assert occ["occupancy"]["ev"]["available"] == 4


def test_summary_revenue(client):
    t = enter(client).get_json()
    client.post(f"/tickets/{t['id']}/exit",
                json={"exit_time": "2026-12-27T11:00:00"})
    enter(client, plate="LEA-202")
    s = client.get("/summary").get_json()
    assert s["closed"] == 1 and s["active"] == 1 and s["revenue"] == 6.0
