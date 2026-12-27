import pytest

from storage_unit_api.storage_unit_api import create_app


@pytest.fixture()
def client():
    return create_app().test_client()


def add(client, code="A1", size="medium"):
    return client.post("/units", json={"code": code, "size": size})


def test_health_and_sizes(client):
    assert client.get("/health").get_json()["status"] == "ok"
    assert client.get("/sizes").get_json()["sizes"]["xl"]["monthly_price"] == 260.0


def test_add_unit(client):
    u = add(client).get_json()
    assert u["status"] == "available" and u["monthly_price"] == 110.0


def test_duplicate_code_conflict(client):
    add(client)
    assert add(client).status_code == 409


def test_invalid_size_rejected(client):
    assert add(client, size="huge").status_code == 400


def test_rent_unit(client):
    u = add(client).get_json()
    r = client.post(f"/units/{u['id']}/rent",
                    json={"tenant": "Ayesha", "months": 3,
                          "start_date": "2026-12-01"}).get_json()
    assert r["status"] == "rented" and r["total_due"] == 330.0
    assert r["paid_through"] == "2027-03-01"  # +90 days


def test_long_term_discount(client):
    u = add(client).get_json()
    r = client.post(f"/units/{u['id']}/rent",
                    json={"tenant": "Bilal", "months": 6,
                          "start_date": "2026-12-01"}).get_json()
    assert r["discount"] == 66.0 and r["total_due"] == 594.0


def test_rent_occupied_conflict(client):
    u = add(client).get_json()
    client.post(f"/units/{u['id']}/rent", json={"tenant": "Ayesha", "months": 1})
    r = client.post(f"/units/{u['id']}/rent", json={"tenant": "Bilal", "months": 1})
    assert r.status_code == 409


def test_rent_validation(client):
    u = add(client).get_json()
    assert client.post(f"/units/{u['id']}/rent",
                       json={"tenant": "", "months": 1}).status_code == 400
    assert client.post(f"/units/{u['id']}/rent",
                       json={"tenant": "A", "months": 0}).status_code == 400


def test_unknown_unit_404(client):
    assert client.get("/units/999").status_code == 404
    assert client.post("/units/999/rent",
                       json={"tenant": "A", "months": 1}).status_code == 404


def test_release_and_rerent(client):
    u = add(client).get_json()
    assert client.post(f"/units/{u['id']}/release").status_code == 409
    client.post(f"/units/{u['id']}/rent", json={"tenant": "Ayesha", "months": 1})
    assert client.post(f"/units/{u['id']}/release").get_json()["status"] == "available"
    assert client.post(f"/units/{u['id']}/rent",
                       json={"tenant": "Bilal", "months": 2}).status_code == 200


def test_overdue_flag(client):
    u = add(client).get_json()
    client.post(f"/units/{u['id']}/rent",
                json={"tenant": "Ayesha", "months": 1, "start_date": "2026-11-01"})
    assert client.get(f"/units/{u['id']}?as_of=2026-11-15").get_json()["overdue"] is False
    assert client.get(f"/units/{u['id']}?as_of=2026-12-27").get_json()["overdue"] is True
    overdue = client.get("/units?overdue=true&as_of=2026-12-27").get_json()["units"]
    assert len(overdue) == 1


def test_summary_occupancy_and_revenue(client):
    a = add(client, "A1", "small").get_json()
    b = add(client, "B1", "large").get_json()
    add(client, "C1", "xl")
    client.post(f"/units/{a['id']}/rent", json={"tenant": "A", "months": 2})
    client.post(f"/units/{b['id']}/rent", json={"tenant": "B", "months": 1})
    s = client.get("/summary").get_json()
    assert s["rented"] == 2 and s["occupancy_percent"] == 66.7
    assert s["monthly_revenue"] == 240.0  # 60 + 180
    assert s["total_collected"] == 300.0  # 120 + 180
