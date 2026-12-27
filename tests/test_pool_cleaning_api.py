import pytest

from pool_cleaning_api.pool_cleaning_api import create_app


@pytest.fixture()
def client():
    return create_app().test_client()


def visit(client, **over):
    payload = {"customer": "Ayesha", "pool_size": "medium",
               "addons": ["chlorine"], "frequency": "weekly",
               "date": "2026-12-28"}
    payload.update(over)
    return client.post("/visits", json=payload)


def test_health_and_pricing(client):
    assert client.get("/health").get_json()["status"] == "ok"
    assert client.get("/pricing").get_json()["pool_tiers"]["large"] == 150.0


def test_weekly_discount_pricing(client):
    v = visit(client).get_json()  # (110+25) * 0.8
    assert v["subtotal"] == 135.0 and v["discount"] == 27.0
    assert v["price"] == 108.0


def test_biweekly_and_one_time(client):
    assert visit(client, frequency="biweekly").get_json()["price"] == 121.5
    assert visit(client, frequency="one_time").get_json()["price"] == 135.0


def test_addons_sum(client):
    v = visit(client, pool_size="large",
              addons=["filter_clean", "algaecide"],
              frequency="one_time").get_json()
    assert v["price"] == 205.0


def test_invalid_pool_size(client):
    assert visit(client, pool_size="olympic").status_code == 400


def test_invalid_or_duplicate_addon(client):
    assert visit(client, addons=["bleach"]).status_code == 400
    assert visit(client, addons=["chlorine", "chlorine"]).status_code == 400


def test_invalid_frequency(client):
    assert visit(client, frequency="daily").status_code == 400


def test_unknown_visit_404(client):
    assert client.get("/visits/999").status_code == 404


def test_daily_cap_at_booking(client):
    tech = client.post("/technicians",
                       json={"name": "Sam", "daily_cap": 1}).get_json()
    assert visit(client, technician_id=tech["id"]).status_code == 201
    assert visit(client, customer="Bilal",
                 technician_id=tech["id"]).status_code == 409
    # next day is fine
    assert visit(client, customer="Bilal", date="2026-12-29",
                 technician_id=tech["id"]).status_code == 201


def test_assign_enforces_cap(client):
    tech = client.post("/technicians",
                       json={"name": "Sam", "daily_cap": 1}).get_json()
    visit(client, technician_id=tech["id"])
    v2 = visit(client, customer="Bilal").get_json()
    assert client.post(f"/visits/{v2['id']}/assign",
                       json={"technician_id": tech["id"]}).status_code == 409


def test_assign_unknown_technician_404(client):
    v = visit(client).get_json()
    assert client.post(f"/visits/{v['id']}/assign",
                       json={"technician_id": 999}).status_code == 404


def test_complete_and_cancel_states(client):
    v = visit(client).get_json()
    assert client.post(f"/visits/{v['id']}/complete").get_json()["status"] == "completed"
    assert client.post(f"/visits/{v['id']}/cancel").status_code == 409


def test_summary(client):
    v1 = visit(client).get_json()
    visit(client, customer="Bilal", frequency="one_time")
    client.post(f"/visits/{v1['id']}/complete")
    s = client.get("/summary").get_json()
    assert s["completed"] == 1 and s["revenue"] == 108.0
    assert s["booked_value"] == 135.0 and s["recurring_customers"] == 1
