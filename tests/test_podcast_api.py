"""Tests for the podcast_api Flask app, using Flask's test client."""
import pytest

from podcast_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _show(client, title="Code & Coffee", host="Usman"):
    return client.post("/shows", json={"title": title, "host": host})


def _episode(client, show_id, title="Ep 1", duration=30):
    return client.post(
        f"/shows/{show_id}/episodes", json={"title": title, "duration_min": duration}
    )


def test_shows_start_empty(client):
    assert client.get("/shows").get_json() == []


def test_create_show_returns_201(client):
    resp = _show(client)
    assert resp.status_code == 201
    body = resp.get_json()
    assert body["title"] == "Code & Coffee"
    assert body["subscribed"] is False
    assert body["episode_count"] == 0
    assert body["progress_pct"] == 0.0


def test_create_show_rejects_missing_fields(client):
    assert client.post("/shows", json={"title": "X"}).status_code == 400
    assert client.post("/shows", json={"host": "X"}).status_code == 400
    assert client.post("/shows", json={"title": " ", "host": "X"}).status_code == 400


def test_add_episodes_and_show_detail(client):
    show_id = _show(client).get_json()["id"]
    assert _episode(client, show_id, "Ep 1", 30).status_code == 201
    assert _episode(client, show_id, "Ep 2", 45).status_code == 201
    detail = client.get(f"/shows/{show_id}").get_json()
    assert detail["episode_count"] == 2
    assert len(detail["episodes"]) == 2
    assert detail["episodes"][0]["title"] == "Ep 1"


def test_add_episode_rejects_bad_input(client):
    show_id = _show(client).get_json()["id"]
    assert _episode(client, show_id, duration=0).status_code == 400
    assert _episode(client, show_id, duration=-5).status_code == 400
    assert _episode(client, 999).status_code == 404
    assert client.get("/shows/999").status_code == 404


def test_subscribe_unsubscribe_flow(client):
    show_id = _show(client).get_json()["id"]
    resp = client.post(f"/shows/{show_id}/subscribe")
    assert resp.status_code == 200
    assert resp.get_json()["subscribed"] is True
    assert client.post(f"/shows/{show_id}/subscribe").status_code == 409
    resp = client.post(f"/shows/{show_id}/unsubscribe")
    assert resp.get_json()["subscribed"] is False
    assert client.post(f"/shows/{show_id}/unsubscribe").status_code == 409
    assert client.post("/shows/999/subscribe").status_code == 404


def test_mark_episode_played_and_progress(client):
    show_id = _show(client).get_json()["id"]
    first = _episode(client, show_id, "Ep 1").get_json()["id"]
    second = _episode(client, show_id, "Ep 2").get_json()["id"]
    resp = client.post(f"/episodes/{first}/played")
    assert resp.status_code == 200
    assert resp.get_json()["played"] is True
    assert client.post(f"/episodes/{first}/played").status_code == 409
    assert client.post("/episodes/999/played").status_code == 404
    show = client.get(f"/shows/{show_id}").get_json()
    assert show["played_count"] == 1
    assert show["progress_pct"] == 50.0


def test_queue_only_unplayed_of_subscribed_shows(client):
    first = _show(client, "A Show", "Host A").get_json()["id"]
    second = _show(client, "B Show", "Host B").get_json()["id"]
    ep_a = _episode(client, first, "A1").get_json()["id"]
    _episode(client, first, "A2")
    _episode(client, second, "B1")
    client.post(f"/shows/{first}/subscribe")
    client.post(f"/episodes/{ep_a}/played")
    queue = client.get("/queue").get_json()
    assert [q["title"] for q in queue] == ["A2"]
    client.post(f"/shows/{second}/subscribe")
    queue = client.get("/queue").get_json()
    assert [q["title"] for q in queue] == ["A2", "B1"]


def test_queue_empty_when_nothing_subscribed(client):
    show_id = _show(client).get_json()["id"]
    _episode(client, show_id, "Ep 1")
    assert client.get("/queue").get_json() == []
