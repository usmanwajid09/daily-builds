"""Tests for the vocabulary_api Flask app, using Flask's test client."""
from datetime import date, timedelta

import pytest

from vocabulary_api.app import create_app

TODAY = date.today().isoformat()
TOMORROW = (date.today() + timedelta(days=1)).isoformat()


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _add(client, word="serendipity", translation="a pleasant surprise",
         language="en", example=""):
    return client.post("/words", json={
        "word": word, "translation": translation,
        "language": language, "example": example})


def test_list_words_starts_empty(client):
    assert client.get("/words").get_json() == []


def test_add_word_returns_201_with_sm2_defaults(client):
    resp = _add(client)
    assert resp.status_code == 201
    word = resp.get_json()
    assert word["id"] == 1 and word["word"] == "serendipity"
    assert word["repetitions"] == 0 and word["interval_days"] == 0
    assert word["ease_factor"] == 2.5 and word["next_review"] == TODAY
    assert word["reviews"] == 0


def test_add_word_requires_word_and_translation(client):
    assert client.post("/words", json={"translation": "x"}).status_code == 400
    assert client.post("/words", json={"word": "x"}).status_code == 400
    assert client.post("/words", json={"word": " ", "translation": "x"}).status_code == 400


def test_add_duplicate_word_same_language_is_409(client):
    _add(client)
    assert _add(client).status_code == 409
    assert _add(client, word="Serendipity").status_code == 409
    assert _add(client, language="fr").status_code == 201


def test_get_unknown_word_is_404(client):
    assert client.get("/words/99").status_code == 404


def test_update_word(client):
    _add(client)
    resp = client.put("/words/1", json={"translation": "lucky chance"})
    assert resp.status_code == 200
    assert resp.get_json()["translation"] == "lucky chance"
    assert client.put("/words/99", json={"translation": "x"}).status_code == 404
    assert client.put("/words/1", json={"translation": ""}).status_code == 400


def test_delete_word(client):
    _add(client)
    assert client.delete("/words/1").status_code == 200
    assert client.get("/words/1").status_code == 404
    assert client.delete("/words/1").status_code == 404


def test_review_first_success_sets_one_day_interval(client):
    _add(client)
    resp = client.post("/words/1/review", json={"quality": 5})
    assert resp.status_code == 200
    word = resp.get_json()
    assert word["repetitions"] == 1 and word["interval_days"] == 1
    assert word["next_review"] == TOMORROW and word["reviews"] == 1


def test_review_second_success_sets_six_day_interval(client):
    _add(client)
    client.post("/words/1/review", json={"quality": 5})
    word = client.post("/words/1/review", json={"quality": 4}).get_json()
    assert word["repetitions"] == 2 and word["interval_days"] == 6
    assert word["next_review"] == (
        date.today() + timedelta(days=6)).isoformat()


def test_review_third_success_grows_by_ease_factor(client):
    _add(client)
    client.post("/words/1/review", json={"quality": 5})
    client.post("/words/1/review", json={"quality": 5})
    word = client.post("/words/1/review", json={"quality": 5}).get_json()
    assert word["repetitions"] == 3
    assert word["interval_days"] == round(6 * 2.6)


def test_review_failure_resets_repetitions_and_interval(client):
    _add(client)
    client.post("/words/1/review", json={"quality": 5})
    client.post("/words/1/review", json={"quality": 5})
    word = client.post("/words/1/review", json={"quality": 1}).get_json()
    assert word["repetitions"] == 0 and word["interval_days"] == 1
    assert word["next_review"] == TOMORROW


def test_review_validates_quality(client):
    _add(client)
    for bad in (None, -1, 6, "good", 4.5):
        assert client.post("/words/1/review",
                           json={"quality": bad}).status_code == 400
    assert client.post("/words/99/review", json={"quality": 5}).status_code == 404


def test_due_words_excludes_reviewed_ahead(client):
    _add(client, "alpha", "a")
    _add(client, "beta", "b")
    client.post("/words/1/review", json={"quality": 5})
    due = client.get("/words/due").get_json()
    assert [w["word"] for w in due] == ["beta"]
    assert len(client.get("/words?due=true").get_json()) == 1


def test_list_words_language_filter(client):
    _add(client, "hola", "hello", language="es")
    _add(client, "hello", "hola", language="en")
    assert len(client.get("/words?language=es").get_json()) == 1
    assert len(client.get("/words").get_json()) == 2


def test_stats_counts(client):
    _add(client, "alpha", "a")
    _add(client, "beta", "b")
    _add(client, "gamma", "g")
    for _ in range(3):
        client.post("/words/1/review", json={"quality": 5})
    stats = client.get("/stats").get_json()
    assert stats["total_words"] == 3
    assert stats["due_words"] == 2
    assert stats["reviewed_words"] == 1
    assert stats["mastered_words"] == 1
