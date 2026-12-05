"""Election API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /elections`` — create an election
  (``{"title": str, "description": str?}``)
- ``GET /elections`` — list all elections
- ``GET /elections/<id>`` — fetch one election
- ``POST /elections/<id>/candidates`` — add a candidate
  (``{"name": str}``)
- ``GET /elections/<id>/candidates`` — list an election's candidates
- ``POST /elections/<id>/votes`` — cast a ranked ballot
  (``{"voter_id": str, "ranking": [candidate_id, ...]}``)
- ``GET /elections/<id>/results`` — ranked-choice (instant-runoff)
  tally: round-by-round counts, eliminations, and the winner

Ranked-choice tally rule (deterministic): in each round, count every
ballot's highest-ranked candidate who is still standing. A candidate
with more than 50% of the valid ballots wins immediately. Otherwise
the candidate with the fewest votes is eliminated; ties are broken by
eliminating the lowest candidate id first. If only one candidate
remains, that candidate wins. Ballots whose ranked candidates are all
eliminated are exhausted and count for nobody in later rounds.
"""
from flask import Flask, jsonify, request


def create_app():
    """Return a Flask app with a fresh, empty in-memory election store."""
    app = Flask(__name__)
    app.config["ELECTIONS"] = {}
    app.config["NEXT_ELECTION_ID"] = 1
    app.config["NEXT_CANDIDATE_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    def _get_election(election_id):
        election = app.config["ELECTIONS"].get(election_id)
        if election is None:
            return None, _error(f"election {election_id} not found", 404)
        return election, None

    def _public_election(election):
        return {
            "id": election["id"],
            "title": election["title"],
            "description": election["description"],
            "candidates": list(election["candidates"]),
            "total_ballots": len(election["ballots"]),
        }

    def _tally(election):
        """Run instant-runoff counting; return the results payload."""
        ballots = election["ballots"]
        candidates = {c["id"]: c for c in election["candidates"]}
        total_ballots = len(ballots)
        if not candidates or total_ballots == 0:
            return {
                "election_id": election["id"],
                "total_ballots": total_ballots,
                "rounds": [],
                "winner": None,
            }
        active = set(candidates)
        rounds = []
        winner = None
        round_no = 1
        while active:
            counts = {cid: 0 for cid in active}
            for ballot in ballots:
                for cid in ballot["ranking"]:
                    if cid in active:
                        counts[cid] += 1
                        break
            round_result = {
                "round": round_no,
                "counts": [
                    {
                        "candidate_id": cid,
                        "name": candidates[cid]["name"],
                        "votes": counts[cid],
                    }
                    for cid in sorted(counts)
                ],
                "eliminated": None,
            }
            # Majority of all valid ballots wins the round outright.
            for cid in sorted(counts):
                if counts[cid] > total_ballots / 2:
                    winner = dict(candidates[cid])
                    rounds.append(round_result)
                    return {
                        "election_id": election["id"],
                        "total_ballots": total_ballots,
                        "rounds": rounds,
                        "winner": winner,
                    }
            if len(active) == 1:
                winner = dict(candidates[next(iter(active))])
                rounds.append(round_result)
                break
            # Eliminate fewest votes; ties broken by lowest id first.
            eliminated = sorted(counts, key=lambda cid: (counts[cid], cid))[0]
            round_result["eliminated"] = {
                "candidate_id": eliminated,
                "name": candidates[eliminated]["name"],
                "votes": counts[eliminated],
            }
            rounds.append(round_result)
            active.discard(eliminated)
            round_no += 1
        return {
            "election_id": election["id"],
            "total_ballots": total_ballots,
            "rounds": rounds,
            "winner": winner,
        }

    @app.post("/elections")
    def create_election():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        title = data.get("title")
        if not isinstance(title, str) or not title.strip():
            return _error("title is required and must be a non-empty string", 400)
        description = data.get("description", "")
        if description is None:
            description = ""
        if not isinstance(description, str):
            return _error("description must be a string", 400)
        election_id = app.config["NEXT_ELECTION_ID"]
        app.config["NEXT_ELECTION_ID"] += 1
        election = {
            "id": election_id,
            "title": title.strip(),
            "description": description,
            "candidates": [],
            "ballots": [],
        }
        app.config["ELECTIONS"][election_id] = election
        return jsonify(_public_election(election)), 201

    @app.get("/elections")
    def list_elections():
        elections = sorted(
            app.config["ELECTIONS"].values(), key=lambda e: e["id"]
        )
        return jsonify([_public_election(e) for e in elections])

    @app.get("/elections/<int:election_id>")
    def get_election(election_id):
        election, err = _get_election(election_id)
        if err is not None:
            return err
        return jsonify(_public_election(election))

    @app.post("/elections/<int:election_id>/candidates")
    def add_candidate(election_id):
        election, err = _get_election(election_id)
        if err is not None:
            return err
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        candidate_id = app.config["NEXT_CANDIDATE_ID"]
        app.config["NEXT_CANDIDATE_ID"] += 1
        candidate = {"id": candidate_id, "name": name.strip()}
        election["candidates"].append(candidate)
        return jsonify(candidate), 201

    @app.get("/elections/<int:election_id>/candidates")
    def list_candidates(election_id):
        election, err = _get_election(election_id)
        if err is not None:
            return err
        return jsonify(sorted(election["candidates"], key=lambda c: c["id"]))

    @app.post("/elections/<int:election_id>/votes")
    def cast_vote(election_id):
        election, err = _get_election(election_id)
        if err is not None:
            return err
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        voter_id = data.get("voter_id")
        if not isinstance(voter_id, str) or not voter_id.strip():
            return _error("voter_id is required and must be a non-empty string", 400)
        ranking = data.get("ranking")
        if not isinstance(ranking, list) or not ranking:
            return _error("ranking must be a non-empty list of candidate ids", 400)
        if any(not isinstance(cid, int) or isinstance(cid, bool) for cid in ranking):
            return _error("ranking must contain only candidate ids (integers)", 400)
        if len(set(ranking)) != len(ranking):
            return _error("ranking must not contain duplicate candidate ids", 400)
        known = {c["id"] for c in election["candidates"]}
        unknown = [cid for cid in ranking if cid not in known]
        if unknown:
            return _error(
                f"ranking contains unknown candidate id(s) for this election: {unknown}",
                400,
            )
        voter_id = voter_id.strip()
        if any(b["voter_id"] == voter_id for b in election["ballots"]):
            return _error(
                f"voter {voter_id} has already voted in election {election_id}",
                409,
            )
        ballot = {"voter_id": voter_id, "ranking": list(ranking)}
        election["ballots"].append(ballot)
        return jsonify(ballot), 201

    @app.get("/elections/<int:election_id>/results")
    def get_results(election_id):
        election, err = _get_election(election_id)
        if err is not None:
            return err
        return jsonify(_tally(election))

    @app.errorhandler(404)
    def handle_404(exc):
        return _error("route not found", 404)

    return app
