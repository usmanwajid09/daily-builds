"""Chess club API (Flask, in-memory) with Elo rating updates (K=32).

Endpoints: POST/GET /members, GET /members/<id>, POST/GET /matches
(?member_id=), GET /leaderboard. Match result is "white", "draw" or "black".
"""
from flask import Flask, jsonify, request

K_FACTOR = 32
RESULTS = {"white": 1.0, "draw": 0.5, "black": 0.0}


def expected_score(rating, opponent):
    return 1 / (1 + 10 ** ((opponent - rating) / 400))


def create_app():
    app = Flask(__name__)
    app.config.update(MEMBERS={}, MATCHES={}, NEXT_MEMBER_ID=1, NEXT_MATCH_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def get_member(member_id):
        member = app.config["MEMBERS"].get(member_id)
        return (member, None) if member else (None, err(f"member {member_id} not found", 404))

    @app.post("/members")
    def create_member():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required and must be a non-empty string", 400)
        name = name.strip()
        if any(m["name"].lower() == name.lower() for m in app.config["MEMBERS"].values()):
            return err(f"member '{name}' already exists", 409)
        rating = data.get("rating", 1200)
        if not isinstance(rating, (int, float)) or isinstance(rating, bool) or not 100 <= rating <= 3000:
            return err("rating must be a number between 100 and 3000", 400)
        member_id = app.config["NEXT_MEMBER_ID"]
        app.config["NEXT_MEMBER_ID"] += 1
        member = {"id": member_id, "name": name, "rating": round(float(rating), 1),
                  "wins": 0, "draws": 0, "losses": 0, "games": 0}
        app.config["MEMBERS"][member_id] = member
        return jsonify(dict(member)), 201

    @app.get("/members")
    def list_members():
        return jsonify([dict(m) for m in sorted(app.config["MEMBERS"].values(),
                                                key=lambda m: m["id"])])

    @app.get("/members/<int:member_id>")
    def fetch_member(member_id):
        member, failure = get_member(member_id)
        return failure or jsonify(dict(member))

    @app.post("/matches")
    def record_match():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        white_id, black_id = data.get("white_id"), data.get("black_id")
        for field, value in (("white_id", white_id), ("black_id", black_id)):
            if not isinstance(value, int) or isinstance(value, bool):
                return err(f"{field} is required and must be an integer", 400)
        if white_id == black_id:
            return err("white_id and black_id must be different members", 400)
        result = data.get("result")
        if result not in RESULTS:
            return err(f"result must be one of {sorted(RESULTS)}", 400)
        white, failure = get_member(white_id)
        if failure:
            return failure
        black, failure = get_member(black_id)
        if failure:
            return failure
        score = RESULTS[result]
        white_before, black_before = white["rating"], black["rating"]
        white["rating"] = round(white_before + K_FACTOR * (score - expected_score(white_before, black_before)), 1)
        black["rating"] = round(black_before + K_FACTOR * ((1 - score) - expected_score(black_before, white_before)), 1)
        for member, member_score in ((white, score), (black, 1 - score)):
            member["games"] += 1
            if member_score == 0.5:
                member["draws"] += 1
            elif member_score == 1.0:
                member["wins"] += 1
            else:
                member["losses"] += 1
        match_id = app.config["NEXT_MATCH_ID"]
        app.config["NEXT_MATCH_ID"] += 1
        match = {"id": match_id, "white_id": white_id, "black_id": black_id, "result": result,
                 "white_rating_before": white_before, "white_rating_after": white["rating"],
                 "black_rating_before": black_before, "black_rating_after": black["rating"]}
        app.config["MATCHES"][match_id] = match
        return jsonify(dict(match)), 201

    @app.get("/matches")
    def list_matches():
        matches = sorted(app.config["MATCHES"].values(), key=lambda m: m["id"])
        raw = request.args.get("member_id")
        if raw is not None:
            try:
                member_id = int(raw)
            except ValueError:
                return err("member_id must be an integer", 400)
            matches = [m for m in matches if member_id in (m["white_id"], m["black_id"])]
        return jsonify([dict(m) for m in matches])

    @app.get("/leaderboard")
    def leaderboard():
        ranked = sorted(app.config["MEMBERS"].values(),
                        key=lambda m: (-m["rating"], -m["wins"], m["name"]))
        return jsonify([{"rank": i + 1, **dict(m)} for i, m in enumerate(ranked)])

    return app
