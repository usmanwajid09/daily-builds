"""Tests for the crowdfunding_api Flask app, using Flask's test client."""
import time
from datetime import datetime, timedelta, timezone

import pytest

from crowdfunding_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _future(seconds=3600):
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


def _campaign(client, title="Community Garden", **extra):
    payload = {"title": title, "goal": 1000, "deadline": _future()}
    payload.update(extra)
    return client.post("/campaigns", json=payload)


def _pledge(client, campaign_id, backer="Ayesha", amount=100):
    return client.post(
        f"/campaigns/{campaign_id}/pledges",
        json={"backer": backer, "amount": amount},
    )


def test_list_starts_empty(client):
    assert client.get("/campaigns").get_json() == []


def test_create_campaign_returns_201(client):
    resp = _campaign(
        client, "Solar Lanterns", description="Lights for the village",
        goal=500, deadline=_future(7200),
    )
    assert resp.status_code == 201
    body = resp.get_json()
    assert body["id"] == 1
    assert body["title"] == "Solar Lanterns"
    assert body["description"] == "Lights for the village"
    assert body["goal"] == 500
    assert body["raised"] == 0
    assert body["status"] == "active"
    assert body["percent_funded"] == 0.0


def test_create_defaults(client):
    campaign = _campaign(client, "Bare").get_json()
    assert campaign["description"] == ""
    assert campaign["raised"] == 0
    assert campaign["status"] == "active"


def test_create_validation_errors(client):
    assert _campaign(client, "").status_code == 400
    assert _campaign(client, "   ").status_code == 400
    assert _campaign(client, 42).status_code == 400
    assert _campaign(client, "T", goal=0).status_code == 400
    assert _campaign(client, "T", goal=-50).status_code == 400
    assert _campaign(client, "T", goal="100").status_code == 400
    assert _campaign(client, "T", goal=True).status_code == 400
    assert _campaign(client, "T", description=7).status_code == 400
    assert _campaign(client, "T", deadline="not a date").status_code == 400
    assert _campaign(client, "T", deadline=12345).status_code == 400
    assert _campaign(client, "T", deadline=_future(-60)).status_code == 400
    assert client.post("/campaigns", json={"goal": 10}).status_code == 400
    assert client.post("/campaigns", data="not json").status_code == 400


def test_get_campaign_and_404(client):
    cid = _campaign(client, "Hello").get_json()["id"]
    assert client.get(f"/campaigns/{cid}").get_json()["title"] == "Hello"
    resp = client.get("/campaigns/999")
    assert resp.status_code == 404
    assert "error" in resp.get_json()


def test_list_status_filter(client):
    _campaign(client, "Active One")
    funded = _campaign(client, "Soon Funded", goal=100).get_json()
    _pledge(client, funded["id"], amount=100)
    assert _pledge(client, funded["id"], amount=10).status_code == 409

    all_campaigns = client.get("/campaigns").get_json()
    assert len(all_campaigns) == 2
    active = client.get(
        "/campaigns", query_string={"status": "active"}
    ).get_json()
    assert [c["title"] for c in active] == ["Active One"]
    funded_list = client.get(
        "/campaigns", query_string={"status": "funded"}
    ).get_json()
    assert [c["title"] for c in funded_list] == ["Soon Funded"]
    assert client.get(
        "/campaigns", query_string={"status": "expired"}
    ).get_json() == []
    resp = client.get("/campaigns", query_string={"status": "bogus"})
    assert resp.status_code == 400


def test_pledge_updates_raised_and_percent(client):
    cid = _campaign(client, "Garden", goal=400).get_json()["id"]
    resp = _pledge(client, cid, backer="Ayesha", amount=100)
    assert resp.status_code == 201
    pledge = resp.get_json()
    assert pledge["id"] == 1
    assert pledge["backer"] == "Ayesha"
    assert pledge["amount"] == 100
    assert "pledged_at" in pledge
    campaign = client.get(f"/campaigns/{cid}").get_json()
    assert campaign["raised"] == 100
    assert campaign["percent_funded"] == 25.0
    assert campaign["status"] == "active"


def test_percent_funded_rounded(client):
    cid = _campaign(client, "Thirds", goal=3).get_json()["id"]
    _pledge(client, cid, amount=1)
    assert client.get(f"/campaigns/{cid}").get_json()["percent_funded"] == 33.33


def test_pledge_reaching_goal_funds_campaign(client):
    cid = _campaign(client, "Exact", goal=250).get_json()["id"]
    _pledge(client, cid, amount=100)
    _pledge(client, cid, backer="Bilal", amount=150)
    campaign = client.get(f"/campaigns/{cid}").get_json()
    assert campaign["raised"] == 250
    assert campaign["percent_funded"] == 100.0
    assert campaign["status"] == "funded"


def test_over_pledge_rejected(client):
    cid = _campaign(client, "Small", goal=100).get_json()["id"]
    _pledge(client, cid, amount=60)
    resp = _pledge(client, cid, backer="Bilal", amount=50)
    assert resp.status_code == 400
    assert resp.get_json()["error"] == (
        "pledge exceeds remaining amount; 40 remaining"
    )
    # The failed pledge changed nothing.
    assert client.get(f"/campaigns/{cid}").get_json()["raised"] == 60


def test_pledge_to_funded_campaign_rejected(client):
    cid = _campaign(client, "Done", goal=50).get_json()["id"]
    _pledge(client, cid, amount=50)
    resp = _pledge(client, cid, backer="Late", amount=5)
    assert resp.status_code == 409
    assert resp.get_json()["error"] == "campaign is already funded"


def test_pledge_after_deadline_rejected_and_status_expired(client):
    cid = _campaign(client, "Flash", goal=100, deadline=_future(1)).get_json()["id"]
    time.sleep(1.2)
    campaign = client.get(f"/campaigns/{cid}").get_json()
    assert campaign["status"] == "expired"
    resp = _pledge(client, cid, backer="Dana", amount=10)
    assert resp.status_code == 409
    assert resp.get_json()["error"] == "campaign deadline has passed"
    # The stored status was flipped by the rejected pledge attempt.
    assert client.get(f"/campaigns/{cid}").get_json()["status"] == "expired"
    assert client.get(
        "/campaigns", query_string={"status": "expired"}
    ).get_json()[0]["id"] == cid


def test_funded_campaign_stays_funded_after_deadline(client):
    cid = _campaign(client, "Quick Win", goal=10, deadline=_future(1)).get_json()["id"]
    _pledge(client, cid, amount=10)
    time.sleep(1.2)
    assert client.get(f"/campaigns/{cid}").get_json()["status"] == "funded"


def test_pledge_validation_errors(client):
    cid = _campaign(client, "Garden").get_json()["id"]
    assert _pledge(client, cid, backer="", amount=10).status_code == 400
    assert _pledge(client, cid, backer="   ", amount=10).status_code == 400
    assert _pledge(client, cid, backer=7, amount=10).status_code == 400
    assert _pledge(client, cid, amount=0).status_code == 400
    assert _pledge(client, cid, amount=-5).status_code == 400
    assert _pledge(client, cid, amount="10").status_code == 400
    assert _pledge(client, cid, amount=True).status_code == 400
    assert client.post(
        f"/campaigns/{cid}/pledges", json={"amount": 10}
    ).status_code == 400
    assert client.post(
        f"/campaigns/{cid}/pledges", data="not json"
    ).status_code == 400
    resp = client.post("/campaigns/999/pledges",
                       json={"backer": "X", "amount": 10})
    assert resp.status_code == 404


def test_list_pledges_newest_first(client):
    cid = _campaign(client, "Garden").get_json()["id"]
    _pledge(client, cid, backer="First", amount=10)
    _pledge(client, cid, backer="Second", amount=20)
    _pledge(client, cid, backer="Third", amount=30)
    pledges = client.get(f"/campaigns/{cid}/pledges").get_json()
    assert [p["backer"] for p in pledges] == ["Third", "Second", "First"]
    assert [p["amount"] for p in pledges] == [30, 20, 10]


def test_list_pledges_empty_and_unknown_campaign(client):
    cid = _campaign(client, "Garden").get_json()["id"]
    assert client.get(f"/campaigns/{cid}/pledges").get_json() == []
    assert client.get("/campaigns/999/pledges").status_code == 404


def test_unknown_route_returns_json_404(client):
    resp = client.get("/nope")
    assert resp.status_code == 404
    assert "error" in resp.get_json()
