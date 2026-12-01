"""Tests for the lost & found API."""
import pytest

from lost_found_api.app import create_app


@pytest.fixture()
def client():
    return create_app().test_client()


def _lost(client, name="Black leather wallet",
          description="black leather wallet with student card and cash",
          location="FAST Lahore cafeteria", person="Usman"):
    resp = client.post("/reports/lost", json={
        "name": name, "description": description, "location": location,
        "person": person, "date": "2026-11-30"})
    assert resp.status_code == 201
    return resp.get_json()


def _found(client, name="Black leather wallet",
           description="black wallet with cards inside",
           location="FAST Lahore cafeteria", person="Ayesha"):
    resp = client.post("/reports/found", json={
        "name": name, "description": description, "location": location,
        "person": person, "date": "2026-12-01"})
    assert resp.status_code == 201
    return resp.get_json()


def test_report_lost_and_found(client):
    lost = _lost(client)
    assert lost["kind"] == "lost" and lost["status"] == "open"
    found = _found(client)
    assert found["kind"] == "found" and found["status"] == "available"


def test_report_validation(client):
    resp = client.post("/reports/lost", json={
        "name": " ", "description": "x", "location": "Lahore",
        "person": "Usman", "date": "2026-11-30"})
    assert resp.status_code == 400
    resp = client.post("/reports/found", json={
        "name": "X", "description": "x", "location": " ",
        "person": "Ayesha", "date": "2026-12-01"})
    assert resp.status_code == 400
    resp = client.post("/reports/lost", json={
        "name": "X", "description": "x", "location": "Lahore",
        "person": "Usman", "date": "2027-01-01"})
    assert resp.status_code == 400


def test_match_scores_keywords_and_location(client):
    lost = _lost(client)
    best = _found(client)  # same keywords + same location
    _found(client, name="Blue water bottle",
           description="blue steel water bottle",
           location="FAST Lahore library", person="Bilal")
    matches = client.get(f"/matches/{lost['id']}").get_json()
    assert matches["match_count"] == 1
    assert matches["matches"][0]["found_report"]["id"] == best["id"]
    # 3 shared keywords (black, leather, wallet) + 3 location bonus
    assert matches["matches"][0]["score"] == 6
    assert matches["matches"][0]["shared_keywords"] == [
        "black", "leather", "wallet"]


def test_match_location_only_scores(client):
    lost = _lost(client)
    _found(client, name="Umbrella", description="red umbrella",
           location="FAST Lahore cafeteria", person="Bilal")
    matches = client.get(f"/matches/{lost['id']}").get_json()
    assert matches["match_count"] == 1
    assert matches["matches"][0]["score"] == 3  # location bonus only


def test_match_on_found_report_400(client):
    found = _found(client)
    assert client.get(f"/matches/{found['id']}").status_code == 400
    assert client.get("/matches/99").status_code == 404


def test_claim_workflow_approve(client):
    lost = _lost(client)
    found = _found(client)
    claim = client.post("/claims", json={
        "lost_report_id": lost["id"], "found_report_id": found["id"],
        "claimer": "Usman"})
    assert claim.status_code == 201
    claim = claim.get_json()
    assert claim["status"] == "pending" and claim["score"] == 6
    assert client.get(f"/reports/{lost['id']}").get_json()["status"] == "matched"
    assert client.get(f"/reports/{found['id']}").get_json()["status"] == "claimed"
    approved = client.post(f"/claims/{claim['id']}/approve").get_json()
    assert approved["status"] == "approved"
    assert client.get(f"/reports/{lost['id']}").get_json()["status"] == "resolved"
    assert client.get(f"/reports/{found['id']}").get_json()["status"] == "returned"
    assert client.post(f"/claims/{claim['id']}/approve").status_code == 409


def test_claim_reject_reopens_reports(client):
    lost = _lost(client)
    found = _found(client)
    claim = client.post("/claims", json={
        "lost_report_id": lost["id"], "found_report_id": found["id"],
        "claimer": "Usman"}).get_json()
    rejected = client.post(f"/claims/{claim['id']}/reject").get_json()
    assert rejected["status"] == "rejected"
    assert client.get(f"/reports/{lost['id']}").get_json()["status"] == "open"
    assert client.get(f"/reports/{found['id']}").get_json()["status"] == "available"


def test_claim_no_match_409(client):
    lost = _lost(client)
    found = _found(client, name="Umbrella", description="red umbrella",
                   location="Gulberg park", person="Bilal")
    resp = client.post("/claims", json={
        "lost_report_id": lost["id"], "found_report_id": found["id"],
        "claimer": "Usman"})
    assert resp.status_code == 409


def test_claim_twice_409(client):
    lost = _lost(client)
    found = _found(client)
    client.post("/claims", json={
        "lost_report_id": lost["id"], "found_report_id": found["id"],
        "claimer": "Usman"})
    resp = client.post("/claims", json={
        "lost_report_id": lost["id"], "found_report_id": found["id"],
        "claimer": "Usman"})
    assert resp.status_code == 409


def test_list_filters_and_stats(client):
    _lost(client)
    _found(client)
    _found(client, name="Umbrella", description="red umbrella",
           location="Gulberg park", person="Bilal")
    assert len(client.get("/reports",
                          query_string={"kind": "lost"}).get_json()) == 1
    assert len(client.get("/reports",
                          query_string={"status": "available"}).get_json()) == 2
    assert len(client.get("/reports", query_string={
        "location": "FAST Lahore cafeteria"}).get_json()) == 2
    assert client.get("/reports", query_string={"kind": "stolen"}).status_code == 400
    stats = client.get("/stats").get_json()
    assert stats["lost_reports"] == 1 and stats["found_reports"] == 2
    assert stats["available_found"] == 2 and stats["returned"] == 0


def test_delete_report(client):
    lost = _lost(client)
    assert client.delete(f"/reports/{lost['id']}").status_code == 200
    assert client.get(f"/reports/{lost['id']}").status_code == 404
    assert client.delete("/reports/99").status_code == 404
