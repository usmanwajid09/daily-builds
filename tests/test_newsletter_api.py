"""Tests for the newsletter_api Flask app, using Flask's test client."""
import pytest

from newsletter_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _subscribe(client, email="usman@example.com", name="Usman"):
    return client.post("/subscribers", json={"email": email, "name": name})


def _campaign(client, subject="Update", body="Hello!"):
    return client.post("/campaigns", json={"subject": subject, "body": body})


def test_list_subscribers_starts_empty(client):
    assert client.get("/subscribers").get_json() == []


def test_subscribe_returns_201_with_fields(client):
    resp = _subscribe(client)
    assert resp.status_code == 201
    sub = resp.get_json()
    assert sub["id"] == 1 and sub["email"] == "usman@example.com"
    assert sub["status"] == "subscribed" and sub["name"] == "Usman"


def test_subscribe_missing_email_is_400(client):
    resp = client.post("/subscribers", json={"name": "No Email"})
    assert resp.status_code == 400
    assert "email" in resp.get_json()["error"]


def test_subscribe_invalid_email_is_400(client):
    for bad in ("plain-text", "a@b", "a b@c.com", "@example.com"):
        assert _subscribe(client, email=bad).status_code == 400


def test_subscribe_duplicate_email_is_409(client):
    _subscribe(client)
    resp = _subscribe(client, name="Someone Else")
    assert resp.status_code == 409


def test_get_unknown_subscriber_is_404(client):
    assert client.get("/subscribers/99").status_code == 404


def test_unsubscribe_and_resubscribe(client):
    _subscribe(client)
    unsub = client.post("/subscribers/1/unsubscribe")
    assert unsub.status_code == 200
    assert unsub.get_json()["status"] == "unsubscribed"
    assert client.post("/subscribers/1/unsubscribe").status_code == 409
    resub = client.post("/subscribers/1/resubscribe")
    assert resub.status_code == 200
    assert resub.get_json()["status"] == "subscribed"
    assert client.post("/subscribers/1/resubscribe").status_code == 409


def test_resubscribe_via_post_reactivates(client):
    _subscribe(client)
    client.post("/subscribers/1/unsubscribe")
    resp = _subscribe(client)
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "subscribed"
    assert client.get("/stats").get_json()["total_subscribers"] == 1


def test_unsubscribe_unknown_is_404(client):
    assert client.post("/subscribers/42/unsubscribe").status_code == 404


def test_delete_subscriber(client):
    _subscribe(client)
    assert client.delete("/subscribers/1").status_code == 200
    assert client.get("/subscribers/1").status_code == 404
    assert client.delete("/subscribers/1").status_code == 404


def test_list_subscribers_status_filter(client):
    _subscribe(client, "a@example.com")
    _subscribe(client, "b@example.com")
    client.post("/subscribers/2/unsubscribe")
    assert len(client.get("/subscribers?status=subscribed").get_json()) == 1
    assert len(client.get("/subscribers?status=unsubscribed").get_json()) == 1
    assert client.get("/subscribers?status=bogus").status_code == 400


def test_create_campaign_requires_subject_and_body(client):
    assert client.post("/campaigns", json={"body": "x"}).status_code == 400
    assert client.post("/campaigns", json={"subject": "x"}).status_code == 400
    resp = _campaign(client)
    assert resp.status_code == 201
    assert resp.get_json()["sent"] is False


def test_send_goes_only_to_subscribed(client):
    _subscribe(client, "a@example.com")
    _subscribe(client, "b@example.com")
    _subscribe(client, "c@example.com")
    client.post("/subscribers/3/unsubscribe")
    _campaign(client)
    sent = client.post("/campaigns/1/send")
    assert sent.status_code == 200
    assert sent.get_json()["sent_count"] == 2
    assert client.post("/campaigns/1/send").status_code == 409


def test_send_unknown_campaign_is_404(client):
    assert client.post("/campaigns/7/send").status_code == 404


def test_open_tracking_and_open_rate(client):
    _subscribe(client, "a@example.com")
    _subscribe(client, "b@example.com")
    _campaign(client)
    assert client.post("/campaigns/1/open",
                       json={"subscriber_id": 1}).status_code == 400
    client.post("/campaigns/1/send")
    opened = client.post("/campaigns/1/open", json={"subscriber_id": 1})
    assert opened.status_code == 200
    assert opened.get_json()["opens"] == 1
    assert client.post("/campaigns/1/open",
                       json={"subscriber_id": 1}).status_code == 409
    client.post("/campaigns/1/open", json={"subscriber_id": 2})
    stats = client.get("/campaigns/1/stats").get_json()
    assert stats["sent_count"] == 2 and stats["opens"] == 2
    assert stats["open_rate"] == 1.0


def test_open_unknown_subscriber_is_404(client):
    _subscribe(client, "a@example.com")
    _campaign(client)
    client.post("/campaigns/1/send")
    assert client.post("/campaigns/1/open",
                       json={"subscriber_id": 99}).status_code == 404


def test_stats_counts(client):
    _subscribe(client, "a@example.com")
    _subscribe(client, "b@example.com")
    client.post("/subscribers/2/unsubscribe")
    _campaign(client)
    client.post("/campaigns/1/send")
    stats = client.get("/stats").get_json()
    assert stats == {"total_subscribers": 2, "subscribed": 1,
                     "unsubscribed": 1, "total_campaigns": 1,
                     "sent_campaigns": 1}
