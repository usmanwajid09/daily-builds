"""Tests for the visitor_log_api Flask app, using Flask's test client."""
from datetime import date

import pytest

from visitor_log_api.app import create_app

TODAY = date.today().isoformat()


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _check_in(client, name="Ayesha Khan", purpose="Interview",
              host="Usman Wajid", company="NovaStack"):
    return client.post("/visitors", json={
        "name": name, "purpose": purpose, "host": host, "company": company})


def test_list_visitors_starts_empty(client):
    assert client.get("/visitors").get_json() == []
    assert client.get("/visitors/on-site").get_json() == []


def test_check_in_returns_201_with_fields(client):
    resp = _check_in(client)
    assert resp.status_code == 201
    visit = resp.get_json()
    assert visit["id"] == 1 and visit["name"] == "Ayesha Khan"
    assert visit["status"] == "on_site"
    assert visit["check_in"].startswith(TODAY)
    assert visit["check_out"] is None and visit["duration_minutes"] is None


def test_check_in_requires_name_purpose_host(client):
    assert client.post("/visitors", json={
        "purpose": "x", "host": "y"}).status_code == 400
    assert client.post("/visitors", json={
        "name": "x", "host": "y"}).status_code == 400
    assert client.post("/visitors", json={
        "name": "x", "purpose": "y"}).status_code == 400
    assert client.post("/visitors", json={
        "name": " ", "purpose": "y", "host": "z"}).status_code == 400


def test_check_in_without_company_is_ok(client):
    resp = client.post("/visitors", json={
        "name": "Walk-in", "purpose": "Enquiry", "host": "Reception"})
    assert resp.status_code == 201
    assert resp.get_json()["company"] == ""


def test_get_unknown_visit_is_404(client):
    assert client.get("/visitors/99").status_code == 404


def test_check_out_sets_time_status_duration(client):
    _check_in(client)
    resp = client.post("/visitors/1/check-out")
    assert resp.status_code == 200
    visit = resp.get_json()
    assert visit["status"] == "checked_out"
    assert visit["check_out"] is not None
    assert visit["duration_minutes"] == 0
    assert visit["check_out"] >= visit["check_in"]


def test_check_out_twice_is_409(client):
    _check_in(client)
    client.post("/visitors/1/check-out")
    resp = client.post("/visitors/1/check-out")
    assert resp.status_code == 409


def test_check_out_unknown_is_404(client):
    assert client.post("/visitors/42/check-out").status_code == 404


def test_on_site_list_excludes_checked_out(client):
    _check_in(client, name="A")
    _check_in(client, name="B")
    _check_in(client, name="C")
    client.post("/visitors/2/check-out")
    on_site = client.get("/visitors/on-site").get_json()
    assert [v["name"] for v in on_site] == ["A", "C"]


def test_list_status_filter(client):
    _check_in(client, name="A")
    _check_in(client, name="B")
    client.post("/visitors/1/check-out")
    assert len(client.get("/visitors?status=on_site").get_json()) == 1
    assert len(client.get("/visitors?status=checked_out").get_json()) == 1
    assert client.get("/visitors?status=bogus").status_code == 400


def test_list_host_filter(client):
    _check_in(client, name="A", host="Usman Wajid")
    _check_in(client, name="B", host="Reception")
    result = client.get("/visitors?host=usman wajid").get_json()
    assert len(result) == 1 and result[0]["name"] == "A"


def test_list_date_filter_matches_check_in_day(client):
    _check_in(client)
    assert len(client.get(f"/visitors?date={TODAY}").get_json()) == 1
    assert client.get("/visitors?date=2000-01-01").get_json() == []


def test_delete_visit(client):
    _check_in(client)
    assert client.delete("/visitors/1").status_code == 200
    assert client.get("/visitors/1").status_code == 404
    assert client.delete("/visitors/1").status_code == 404


def test_stats_counts(client):
    _check_in(client, name="A")
    _check_in(client, name="B")
    _check_in(client, name="C")
    client.post("/visitors/3/check-out")
    stats = client.get("/stats").get_json()
    assert stats == {"total_visits": 3, "currently_on_site": 2,
                     "checked_out": 1}
