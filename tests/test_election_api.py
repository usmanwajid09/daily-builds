"""Tests for the election_api Flask app, using Flask's test client."""
import pytest

from election_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _make_election(client, title="Club President", description=None):
    body = {"title": title}
    if description is not None:
        body["description"] = description
    resp = client.post("/elections", json=body)
    assert resp.status_code == 201
    return resp.get_json()


def _add_candidate(client, election_id, name):
    resp = client.post(
        f"/elections/{election_id}/candidates", json={"name": name}
    )
    assert resp.status_code == 201
    return resp.get_json()


def _vote(client, election_id, voter_id, ranking):
    return client.post(
        f"/elections/{election_id}/votes",
        json={"voter_id": voter_id, "ranking": ranking},
    )


def _election_with_candidates(client, names=("Ayesha", "Bilal", "Chen")):
    election = _make_election(client)
    ids = {
        name: _add_candidate(client, election["id"], name)["id"]
        for name in names
    }
    return election["id"], ids


def test_create_and_list_elections(client):
    assert client.get("/elections").get_json() == []
    created = _make_election(client, description="Annual vote")
    assert created["id"] == 1
    assert created["title"] == "Club President"
    assert created["description"] == "Annual vote"
    assert created["candidates"] == []
    listed = client.get("/elections").get_json()
    assert len(listed) == 1
    assert listed[0]["title"] == "Club President"


def test_get_election_and_missing_election_404(client):
    created = _make_election(client)
    assert client.get(f"/elections/{created['id']}").get_json()["id"] == 1
    resp = client.get("/elections/999")
    assert resp.status_code == 404
    assert "not found" in resp.get_json()["error"]


def test_create_election_rejects_missing_and_blank_title(client):
    assert client.post("/elections", json={}).status_code == 400
    resp = client.post("/elections", json={"title": "   "})
    assert resp.status_code == 400
    assert "title" in resp.get_json()["error"]


def test_add_and_list_candidates(client):
    election_id, ids = _election_with_candidates(client, ("Ayesha", "Bilal"))
    listed = client.get(f"/elections/{election_id}/candidates").get_json()
    assert [c["name"] for c in listed] == ["Ayesha", "Bilal"]
    assert listed[0]["id"] == ids["Ayesha"]


def test_add_candidate_validation_and_missing_election(client):
    resp = client.post("/elections/999/candidates", json={"name": "X"})
    assert resp.status_code == 404
    election_id, _ = _election_with_candidates(client, ("Ayesha",))
    resp = client.post(
        f"/elections/{election_id}/candidates", json={"name": "  "}
    )
    assert resp.status_code == 400
    assert "name" in resp.get_json()["error"]


def test_vote_and_duplicate_voter_409(client):
    election_id, ids = _election_with_candidates(client, ("Ayesha", "Bilal"))
    resp = _vote(client, election_id, "v1", [ids["Ayesha"], ids["Bilal"]])
    assert resp.status_code == 201
    assert resp.get_json()["voter_id"] == "v1"
    dup = _vote(client, election_id, "v1", [ids["Bilal"]])
    assert dup.status_code == 409
    assert "already voted" in dup.get_json()["error"]


def test_vote_validation_errors(client):
    election_id, ids = _election_with_candidates(client, ("Ayesha", "Bilal"))
    assert _vote(client, election_id, "v1", []).status_code == 400
    assert _vote(client, election_id, "v1", "not-a-list").status_code == 400
    dup_ids = _vote(
        client, election_id, "v1", [ids["Ayesha"], ids["Ayesha"]]
    )
    assert dup_ids.status_code == 400
    assert "duplicate" in dup_ids.get_json()["error"]
    unknown = _vote(client, election_id, "v1", [ids["Ayesha"], 999])
    assert unknown.status_code == 400
    assert "unknown candidate" in unknown.get_json()["error"]
    blank_voter = _vote(client, election_id, "   ", [ids["Ayesha"]])
    assert blank_voter.status_code == 400
    # A rejected ballot must not block a later valid one from that voter.
    assert _vote(client, election_id, "v1", [ids["Bilal"]]).status_code == 201


def test_vote_on_missing_election_404(client):
    resp = _vote(client, 999, "v1", [1])
    assert resp.status_code == 404


def test_results_first_round_majority(client):
    election_id, ids = _election_with_candidates(client, ("Mango", "Apple"))
    for i, name in enumerate(["Mango", "Mango", "Mango", "Apple", "Apple"]):
        assert _vote(client, election_id, f"s{i}", [ids[name]]).status_code == 201
    results = client.get(f"/elections/{election_id}/results").get_json()
    assert results["total_ballots"] == 5
    assert len(results["rounds"]) == 1
    assert results["rounds"][0]["eliminated"] is None
    assert results["winner"]["name"] == "Mango"


def test_results_two_round_elimination(client):
    election_id, ids = _election_with_candidates(client)
    ballots = [
        ("v1", ["Ayesha", "Bilal", "Chen"]),
        ("v2", ["Ayesha", "Bilal", "Chen"]),
        ("v3", ["Ayesha", "Chen", "Bilal"]),
        ("v4", ["Ayesha", "Chen", "Bilal"]),
        ("v5", ["Bilal", "Ayesha", "Chen"]),
        ("v6", ["Bilal", "Chen", "Ayesha"]),
        ("v7", ["Bilal", "Chen", "Ayesha"]),
        ("v8", ["Chen", "Bilal", "Ayesha"]),
        ("v9", ["Chen", "Ayesha", "Bilal"]),
    ]
    for voter_id, names in ballots:
        assert _vote(
            client, election_id, voter_id, [ids[n] for n in names]
        ).status_code == 201
    results = client.get(f"/elections/{election_id}/results").get_json()
    assert results["total_ballots"] == 9
    assert len(results["rounds"]) == 2
    round1 = {c["name"]: c["votes"] for c in results["rounds"][0]["counts"]}
    assert round1 == {"Ayesha": 4, "Bilal": 3, "Chen": 2}
    assert results["rounds"][0]["eliminated"]["name"] == "Chen"
    round2 = {c["name"]: c["votes"] for c in results["rounds"][1]["counts"]}
    assert round2 == {"Ayesha": 5, "Bilal": 4}
    assert results["winner"]["name"] == "Ayesha"


def test_results_tie_break_eliminates_lowest_id_first(client):
    # Ayesha and Bilal tie at 2 votes each, Chen leads with 3; the tie
    # is broken by eliminating the lowest candidate id (Ayesha).
    election_id, ids = _election_with_candidates(client)
    ballots = [
        ("v1", ["Ayesha", "Chen"]),
        ("v2", ["Ayesha", "Chen"]),
        ("v3", ["Bilal", "Chen"]),
        ("v4", ["Bilal", "Chen"]),
        ("v5", ["Chen", "Bilal"]),
        ("v6", ["Chen", "Bilal"]),
        ("v7", ["Chen", "Ayesha"]),
    ]
    for voter_id, names in ballots:
        assert _vote(
            client, election_id, voter_id, [ids[n] for n in names]
        ).status_code == 201
    results = client.get(f"/elections/{election_id}/results").get_json()
    assert results["rounds"][0]["eliminated"]["name"] == "Ayesha"
    assert results["winner"]["name"] == "Chen"


def test_results_no_ballots_has_no_winner(client):
    election_id, _ = _election_with_candidates(client, ("Ayesha", "Bilal"))
    results = client.get(f"/elections/{election_id}/results").get_json()
    assert results["total_ballots"] == 0
    assert results["rounds"] == []
    assert results["winner"] is None


def test_results_missing_election_404(client):
    assert client.get("/elections/999/results").status_code == 404
