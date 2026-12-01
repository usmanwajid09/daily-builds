"""Tests for the freelance gig board API."""
import pytest

from freelance_gig_api.app import create_app


@pytest.fixture()
def client():
    return create_app().test_client()


def _gig(client, title="Build a restaurant booking website", budget=120000,
         client_name="NovaStack"):
    resp = client.post("/gigs", json={
        "title": title, "description": "Booking site", "budget": budget,
        "client": client_name})
    assert resp.status_code == 201
    return resp.get_json()


def _bid(client, gig_id, freelancer="Usman Wajid", amount=95000,
         proposal="MERN stack, 2 weeks"):
    resp = client.post(f"/gigs/{gig_id}/bids", json={
        "freelancer": freelancer, "amount": amount, "proposal": proposal})
    assert resp.status_code == 201
    return resp.get_json()


def test_create_gig(client):
    gig = _gig(client)
    assert gig["status"] == "open"
    assert gig["bid_count"] == 0 and gig["lowest_bid"] is None


def test_create_gig_validation(client):
    resp = client.post("/gigs", json={
        "title": " ", "description": "x", "budget": 100, "client": "C"})
    assert resp.status_code == 400
    resp = client.post("/gigs", json={
        "title": "X", "description": "x", "budget": 0, "client": "C"})
    assert resp.status_code == 400
    resp = client.post("/gigs", json={
        "title": "X", "description": "x", "budget": 100, "client": " "})
    assert resp.status_code == 400


def test_submit_bids_sorted_by_amount(client):
    gig = _gig(client)
    _bid(client, gig["id"], "Usman Wajid", 95000)
    _bid(client, gig["id"], "Bilal Ahmed", 80000)
    fetched = client.get(f"/gigs/{gig['id']}").get_json()
    assert fetched["bid_count"] == 2
    assert fetched["lowest_bid"] == 80000
    assert [b["freelancer"] for b in fetched["bids"]] == [
        "Bilal Ahmed", "Usman Wajid"]


def test_duplicate_bid_409(client):
    gig = _gig(client)
    _bid(client, gig["id"])
    resp = client.post(f"/gigs/{gig['id']}/bids", json={
        "freelancer": "usman wajid", "amount": 90000, "proposal": "again"})
    assert resp.status_code == 409
    resp = client.post("/gigs/99/bids", json={
        "freelancer": "X", "amount": 1, "proposal": "y"})
    assert resp.status_code == 404
    resp = client.post(f"/gigs/{gig['id']}/bids", json={
        "freelancer": "X", "amount": -5, "proposal": "y"})
    assert resp.status_code == 400


def test_award_closes_gig_and_rejects_others(client):
    gig = _gig(client)
    b1 = _bid(client, gig["id"], "Usman Wajid", 95000)
    b2 = _bid(client, gig["id"], "Bilal Ahmed", 80000)
    awarded = client.post(f"/gigs/{gig['id']}/award",
                          json={"bid_id": b2["id"]}).get_json()
    assert awarded["status"] == "awarded"
    assert awarded["awarded_bid_id"] == b2["id"]
    by_id = {b["id"]: b for b in awarded["bids"]}
    assert by_id[b2["id"]]["status"] == "accepted"
    assert by_id[b1["id"]]["status"] == "rejected"
    # No more bids once awarded
    resp = client.post(f"/gigs/{gig['id']}/bids", json={
        "freelancer": "Sara", "amount": 70000, "proposal": "late"})
    assert resp.status_code == 409
    # Cannot award twice
    resp = client.post(f"/gigs/{gig['id']}/award", json={"bid_id": b1["id"]})
    assert resp.status_code == 409


def test_award_wrong_bid_404(client):
    gig = _gig(client)
    other = _gig(client, title="Second gig")
    bid = _bid(client, other["id"], "Sara", 50000)
    resp = client.post(f"/gigs/{gig['id']}/award", json={"bid_id": bid["id"]})
    assert resp.status_code == 404
    resp = client.post(f"/gigs/{gig['id']}/award", json={"bid_id": 99})
    assert resp.status_code == 404


def test_freelancer_earnings(client):
    gig1 = _gig(client)
    gig2 = _gig(client, title="Build a dashboard", budget=80000)
    b1 = _bid(client, gig1["id"], "Bilal Ahmed", 80000)
    _bid(client, gig1["id"], "Usman Wajid", 95000)
    b2 = _bid(client, gig2["id"], "Bilal Ahmed", 60000)
    client.post(f"/gigs/{gig1['id']}/award", json={"bid_id": b1["id"]})
    client.post(f"/gigs/{gig2['id']}/award", json={"bid_id": b2["id"]})
    earnings = client.get("/freelancers/Bilal Ahmed/earnings").get_json()
    assert earnings["awarded_gigs"] == 2
    assert earnings["total_earnings"] == 140000
    earnings = client.get("/freelancers/Usman Wajid/earnings").get_json()
    assert earnings["awarded_gigs"] == 0
    assert earnings["total_earnings"] == 0
    bids = client.get("/freelancers/Bilal Ahmed/bids").get_json()
    assert bids["bid_count"] == 2


def test_cancel_gig_rejects_pending_bids(client):
    gig = _gig(client)
    _bid(client, gig["id"], "Usman Wajid", 95000)
    cancelled = client.post(f"/gigs/{gig['id']}/cancel").get_json()
    assert cancelled["status"] == "cancelled"
    assert cancelled["bids"][0]["status"] == "rejected"
    assert client.post(f"/gigs/{gig['id']}/cancel").status_code == 409
    resp = client.post(f"/gigs/{gig['id']}/bids", json={
        "freelancer": "Sara", "amount": 1, "proposal": "x"})
    assert resp.status_code == 409


def test_list_filters_and_stats(client):
    _gig(client)
    _gig(client, title="Second gig", client_name="Acme")
    assert len(client.get("/gigs").get_json()) == 2
    assert len(client.get("/gigs",
                          query_string={"client": "acme"}).get_json()) == 1
    assert client.get("/gigs",
                      query_string={"status": "bogus"}).status_code == 400
    stats = client.get("/stats").get_json()
    assert stats["gig_count"] == 2 and stats["open_gigs"] == 2
    assert stats["total_awarded_value"] == 0
