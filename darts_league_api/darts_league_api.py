"""Darts league API: registered players, match results, computed standings."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
POINTS_PER_WIN = 2
MAX_LEGS, MAX_CHECKOUT = 10, 170


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _valid_date(v):
    if not isinstance(v, str) or not DATE_RE.match(v):
        return False
    try:
        date.fromisoformat(v)
        return True
    except ValueError:
        return False


def create_app():
    app = Flask(__name__)
    players, matches = {}, {}
    counters = {"player": 0, "match": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def stats(pid):
        s = {"played": 0, "wins": 0, "losses": 0, "legs_for": 0,
             "legs_against": 0, "one_eighties": 0, "best_checkout": None}
        for m in matches.values():
            if m["player_a"] == pid:
                won, lf, la = m["legs_a"] > m["legs_b"], m["legs_a"], m["legs_b"]
                s["one_eighties"] += m["one_eighties_a"]
                checkout = m["checkout_a"]
            elif m["player_b"] == pid:
                won, lf, la = m["legs_b"] > m["legs_a"], m["legs_b"], m["legs_a"]
                s["one_eighties"] += m["one_eighties_b"]
                checkout = m["checkout_b"]
            else:
                continue
            s["played"] += 1
            s["wins" if won else "losses"] += 1
            s["legs_for"] += lf
            s["legs_against"] += la
            if checkout is not None and (s["best_checkout"] is None
                                         or checkout > s["best_checkout"]):
                s["best_checkout"] = checkout
        s["leg_diff"] = s["legs_for"] - s["legs_against"]
        s["points"] = s["wins"] * POINTS_PER_WIN
        return s

    def view(p):
        return {**p, **stats(p["id"])}

    def standings():
        rows = [view(p) for p in players.values()]
        rows.sort(key=lambda r: (-r["points"], -r["leg_diff"], -r["legs_for"],
                                 -r["one_eighties"], r["name"].lower()))
        for i, row in enumerate(rows, 1):
            row["position"] = i
        return rows

    @app.post("/players")
    def create_player():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("name"), str) or not data["name"].strip():
            return err("name is required", 400)
        nickname = data.get("nickname")
        if nickname is not None and (not isinstance(nickname, str)
                                     or not nickname.strip()):
            return err("nickname must be a non-empty string", 400)
        if any(p["name"].lower() == data["name"].strip().lower()
               for p in players.values()):
            return err("player already registered", 409)
        counters["player"] += 1
        p = {"id": counters["player"], "name": data["name"].strip(),
             "nickname": nickname.strip() if nickname else None}
        players[p["id"]] = p
        return jsonify(view(p)), 201

    @app.get("/players")
    def list_players():
        return jsonify({"players": [view(p) for p in players.values()]})

    @app.get("/players/<int:player_id>")
    def get_player(player_id):
        p = players.get(player_id)
        return jsonify(view(p)) if p else err("player not found", 404)

    @app.post("/matches")
    def create_match():
        data = request.get_json(silent=True) or {}
        for field in ("player_a", "player_b"):
            if not _is_int(data.get(field)):
                return err(f"{field} must be an integer player id", 400)
            if data[field] not in players:
                return err(f"{field} not found", 404)
        if data["player_a"] == data["player_b"]:
            return err("a player cannot play themselves", 400)
        if not _valid_date(data.get("date")):
            return err("date must be YYYY-MM-DD", 400)
        legs = {}
        for field in ("legs_a", "legs_b"):
            if not _is_int(data.get(field)) or not 0 <= data[field] <= MAX_LEGS:
                return err(f"{field} must be 0-{MAX_LEGS}", 400)
            legs[field] = data[field]
        if legs["legs_a"] == legs["legs_b"]:
            return err("a match cannot be drawn: legs must differ", 400)
        counts = {}
        for field in ("one_eighties_a", "one_eighties_b"):
            value = data.get(field, 0)
            if not _is_int(value) or not 0 <= value <= 20:
                return err(f"{field} must be 0-20", 400)
            counts[field] = value
        checkouts = {}
        for field in ("checkout_a", "checkout_b"):
            value = data.get(field)
            if value is not None and (not _is_int(value)
                                      or not 2 <= value <= MAX_CHECKOUT):
                return err(f"{field} must be 2-{MAX_CHECKOUT}", 400)
            checkouts[field] = value
        pair = {data["player_a"], data["player_b"]}
        if any({m["player_a"], m["player_b"]} == pair and m["date"] == data["date"]
               for m in matches.values()):
            return err("these players already played each other that day", 409)
        counters["match"] += 1
        m = {"id": counters["match"], "player_a": data["player_a"],
             "player_b": data["player_b"], "date": data["date"],
             **legs, **counts, **checkouts,
             "winner": (data["player_a"] if legs["legs_a"] > legs["legs_b"]
                        else data["player_b"])}
        matches[m["id"]] = m
        return jsonify(m), 201

    @app.get("/matches")
    def list_matches():
        items = list(matches.values())
        pid = request.args.get("player_id", type=int)
        if pid is not None:
            items = [m for m in items if pid in (m["player_a"], m["player_b"])]
        if request.args.get("date"):
            items = [m for m in items if m["date"] == request.args["date"]]
        items.sort(key=lambda m: (m["date"], m["id"]))
        return jsonify({"matches": items})

    @app.get("/matches/<int:match_id>")
    def get_match(match_id):
        m = matches.get(match_id)
        return jsonify(m) if m else err("match not found", 404)

    @app.get("/standings")
    def get_standings():
        return jsonify({"standings": standings()})

    @app.get("/leaderboard")
    def leaderboard():
        return jsonify({"leaderboard": standings()})

    @app.get("/summary")
    def summary():
        rows = standings()
        return jsonify({
            "players": len(players), "matches": len(matches),
            "legs_played": sum(m["legs_a"] + m["legs_b"] for m in matches.values()),
            "one_eighties": sum(m["one_eighties_a"] + m["one_eighties_b"]
                                for m in matches.values()),
            "leader": rows[0]["name"] if rows and rows[0]["played"] else None})

    return app
