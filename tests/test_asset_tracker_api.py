"""Tests for the asset tracker API."""
import pytest

from asset_tracker_api.app import create_app

AS_OF = "2026-12-01"


@pytest.fixture()
def client():
    return create_app().test_client()


def _asset(client, name="MacBook Pro 14", category="laptop", value=450000,
           bought="2024-12-01", life=5, person="Usman"):
    resp = client.post("/assets", json={
        "name": name, "category": category, "purchase_value": value,
        "purchase_date": bought, "useful_life_years": life,
        "assigned_to": person})
    assert resp.status_code == 201
    return resp.get_json()


def test_create_asset(client):
    asset = _asset(client)
    assert asset["name"] == "MacBook Pro 14"
    assert asset["category"] == "laptop"
    assert asset["assigned_to"] == "Usman"
    # 2 years of a 5-year life on Rs 450,000 -> Rs 270,000 left
    fetched = client.get(f"/assets/{asset['id']}",
                         query_string={"as_of": AS_OF}).get_json()
    assert fetched["current_value"] == 270000.0


def test_depreciation_floors_at_zero(client):
    _asset(client, value=100000, bought="2010-01-01", life=5)
    fetched = client.get("/assets/1", query_string={"as_of": AS_OF}).get_json()
    assert fetched["current_value"] == 0.0


def test_create_asset_validation(client):
    resp = client.post("/assets", json={
        "name": "X", "category": "rocket", "purchase_value": 100,
        "purchase_date": "2024-01-01", "useful_life_years": 5})
    assert resp.status_code == 400
    resp = client.post("/assets", json={
        "name": "X", "category": "laptop", "purchase_value": -5,
        "purchase_date": "2024-01-01", "useful_life_years": 5})
    assert resp.status_code == 400
    resp = client.post("/assets", json={
        "name": "X", "category": "laptop", "purchase_value": 100,
        "purchase_date": "2027-01-01", "useful_life_years": 5})
    assert resp.status_code == 400
    resp = client.post("/assets", json={
        "name": "X", "category": "laptop", "purchase_value": 100,
        "purchase_date": "not-a-date", "useful_life_years": 5})
    assert resp.status_code == 400
    resp = client.post("/assets", json={
        "name": " ", "category": "laptop", "purchase_value": 100,
        "purchase_date": "2024-01-01", "useful_life_years": 5})
    assert resp.status_code == 400


def test_assign_and_unassign(client):
    _asset(client, person=None)
    assigned = client.post("/assets/1/assign",
                           json={"assigned_to": "Hamza"}).get_json()
    assert assigned["assigned_to"] == "Hamza"
    resp = client.post("/assets/1/assign", json={"assigned_to": " "})
    assert resp.status_code == 400
    unassigned = client.post("/assets/1/unassign").get_json()
    assert unassigned["assigned_to"] is None
    assert client.post("/assets/99/assign",
                       json={"assigned_to": "X"}).status_code == 404


def test_list_filters(client):
    _asset(client, name="Laptop A", person="Usman")
    _asset(client, name="Chair", category="furniture", value=60000,
           bought="2025-12-01", life=10, person="Hamza")
    assert len(client.get("/assets").get_json()) == 2
    mine = client.get("/assets", query_string={"assigned_to": "Usman"}).get_json()
    assert len(mine) == 1 and mine[0]["name"] == "Laptop A"
    furn = client.get("/assets", query_string={"category": "furniture"}).get_json()
    assert len(furn) == 1 and furn[0]["name"] == "Chair"


def test_portfolio_totals(client):
    _asset(client)  # Rs 450,000 -> Rs 270,000 at 2026-12-01
    _asset(client, name="Chair", category="furniture", value=60000,
           bought="2025-12-01", life=10, person=None)  # Rs 54,000
    portfolio = client.get("/portfolio",
                           query_string={"as_of": AS_OF}).get_json()
    assert portfolio["asset_count"] == 2
    assert portfolio["total_purchase_value"] == 510000
    assert portfolio["total_current_value"] == 324000.0
    assert portfolio["total_depreciation"] == 186000.0
    assert portfolio["by_category"]["laptop"]["current_value"] == 270000.0
    assert portfolio["by_person"]["Usman"]["count"] == 1
    assert portfolio["by_person"]["unassigned"]["count"] == 1


def test_delete_asset(client):
    _asset(client)
    assert client.delete("/assets/1").status_code == 200
    assert client.get("/assets/1").status_code == 404
    assert client.delete("/assets/1").status_code == 404


def test_get_asset_404(client):
    assert client.get("/assets/99").status_code == 404
