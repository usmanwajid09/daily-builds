"""Laser tag API: arenas, games, players, scores, team totals."""
import re

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PRICE_PER_PLAYER = 12.00
TEAMS = ("red", "blue")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def create_app():
    app = Flask(__name__)
    arenas, games = {}, {}
    counters = {"arena": 0, "game": 0, "player": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def game_view(game):
        players = list(game["players"].values())
        return {"id": game["id"], "arena_id": game["arena_id"],
                "date": game["date"], "start_hour": game["start_hour"],
                "end_hour": game["end_hour"], "status": game["status"],
                "player_count": len(players),
                "capacity": arenas[game["arena_id"]]["capacity"],
                "players": players}

    @app.post("/arenas")
    def create_arena():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required", 400)
        capacity = data.get("capacity")
        if not _is_int(capacity) or not 2 <= capacity <= 40:
            return err("capacity must be 2-40", 400)
        if any(a["name"].lower() == name.strip().lower() for a in arenas.values()):
            return err("arena name already exists", 409)
        counters["arena"] += 1
        arena = {"id": counters["arena"], "name": name.strip(),
                 "capacity": capacity}
        arenas[arena["id"]] = arena
        return jsonify(arena), 201

    @app.get("/arenas")
    def list_arenas():
        return jsonify({"arenas": list(arenas.values())})

    @app.get("/arenas/<int:arena_id>")
    def get_arena(arena_id):
        arena = arenas.get(arena_id)
        if not arena:
            return err("arena not found", 404)
        return jsonify(arena)

    @app.post("/games")
    def create_game():
        data = request.get_json(silent=True) or {}
        arena_id = data.get("arena_id")
        if not _is_int(arena_id):
            return err("arena_id must be an integer", 400)
        if arena_id not in arenas:
            return err("arena not found", 404)
        date = data.get("date")
        if not isinstance(date, str) or not DATE_RE.match(date):
            return err("date must be YYYY-MM-DD", 400)
        start_hour, hours = data.get("start_hour"), data.get("hours", 1)
        if not _is_int(start_hour) or not 0 <= start_hour <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(hours) or not 1 <= hours <= 3:
            return err("hours must be 1-3", 400)
        if start_hour + hours > 24:
            return err("game runs past closing (midnight)", 400)
        end_hour = start_hour + hours
        for g in games.values():
            if (g["arena_id"] == arena_id and g["date"] == date
                    and g["status"] != "cancelled"
                    and start_hour < g["end_hour"] and g["start_hour"] < end_hour):
                return err("arena already booked for that time slot", 409)
        counters["game"] += 1
        game = {"id": counters["game"], "arena_id": arena_id, "date": date,
                "start_hour": start_hour, "end_hour": end_hour,
                "status": "scheduled", "players": {}}
        games[game["id"]] = game
        return jsonify(game_view(game)), 201

    @app.get("/games")
    def list_games():
        items = list(games.values())
        date = request.args.get("date")
        if date:
            items = [g for g in items if g["date"] == date]
        return jsonify({"games": [game_view(g) for g in items]})

    @app.get("/games/<int:game_id>")
    def get_game(game_id):
        game = games.get(game_id)
        if not game:
            return err("game not found", 404)
        return jsonify(game_view(game))

    @app.post("/games/<int:game_id>/players")
    def add_player(game_id):
        game = games.get(game_id)
        if not game:
            return err("game not found", 404)
        if game["status"] != "scheduled":
            return err("cannot add players to a finished/cancelled game", 409)
        data = request.get_json(silent=True) or {}
        name, team = data.get("name"), data.get("team")
        if not isinstance(name, str) or not name.strip():
            return err("name is required", 400)
        if team not in TEAMS:
            return err("team must be 'red' or 'blue'", 400)
        if any(p["name"].lower() == name.strip().lower()
               for p in game["players"].values()):
            return err("player already in this game", 409)
        if len(game["players"]) >= arenas[game["arena_id"]]["capacity"]:
            return err("game is at arena capacity", 409)
        counters["player"] += 1
        player = {"id": counters["player"], "name": name.strip(),
                  "team": team, "score": 0, "hits": 0}
        game["players"][player["id"]] = player
        return jsonify(player), 201

    @app.post("/games/<int:game_id>/players/<int:player_id>/score")
    def add_score(game_id, player_id):
        game = games.get(game_id)
        if not game:
            return err("game not found", 404)
        player = game["players"].get(player_id)
        if not player:
            return err("player not found in this game", 404)
        if game["status"] != "scheduled":
            return err("cannot score in a finished/cancelled game", 409)
        points = (request.get_json(silent=True) or {}).get("points")
        if not _is_int(points) or not 1 <= points <= 1000:
            return err("points must be an integer 1-1000", 400)
        player["score"] += points
        player["hits"] += 1
        return jsonify(player)

    @app.get("/games/<int:game_id>/scoreboard")
    def scoreboard(game_id):
        game = games.get(game_id)
        if not game:
            return err("game not found", 404)
        players = sorted(game["players"].values(),
                           key=lambda p: -p["score"])
        team_totals = {t: sum(p["score"] for p in players if p["team"] == t)
                       for t in TEAMS}
        if team_totals["red"] == team_totals["blue"]:
            winner = "draw" if players else None
        else:
            winner = max(team_totals, key=team_totals.get)
        return jsonify({"game_id": game_id, "status": game["status"],
                        "team_totals": team_totals, "winner": winner,
                        "players": players})

    @app.post("/games/<int:game_id>/finish")
    def finish_game(game_id):
        game = games.get(game_id)
        if not game:
            return err("game not found", 404)
        if game["status"] != "scheduled":
            return err("game is not in progress", 409)
        if len(game["players"]) < 2:
            return err("need at least 2 players to finish a game", 409)
        game["status"] = "finished"
        return jsonify(game_view(game))

    @app.post("/games/<int:game_id>/cancel")
    def cancel_game(game_id):
        game = games.get(game_id)
        if not game:
            return err("game not found", 404)
        if game["status"] != "scheduled":
            return err("game is not scheduled", 409)
        game["status"] = "cancelled"
        return jsonify(game_view(game))

    @app.get("/revenue")
    def revenue():
        active = [g for g in games.values() if g["status"] != "cancelled"]
        players = sum(len(g["players"]) for g in active)
        return jsonify({"games": len(active), "players": players,
                        "total_revenue": round(players * PRICE_PER_PLAYER, 2)})

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
