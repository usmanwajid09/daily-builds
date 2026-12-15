"""Arcade API: game machines, token purchases, play sessions, high scores."""
from flask import Flask, jsonify, request

TOKEN_PRICE = 0.25


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def create_app():
    app = Flask(__name__)
    machines, players, sessions, purchases = {}, {}, [], []
    counters = {"machine": 0, "player": 0, "session": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    @app.post("/machines")
    def create_machine():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required", 400)
        token_cost = data.get("token_cost", 1)
        if not _is_int(token_cost) or token_cost < 1:
            return err("token_cost must be a positive integer", 400)
        if any(m["name"].lower() == name.strip().lower() for m in machines.values()):
            return err("machine name already exists", 409)
        counters["machine"] += 1
        machine = {"id": counters["machine"], "name": name.strip(),
                   "genre": data.get("genre", "general"), "token_cost": token_cost,
                   "plays": 0, "high_score": None}
        machines[machine["id"]] = machine
        return jsonify(machine), 201

    @app.get("/machines")
    def list_machines():
        return jsonify({"machines": list(machines.values())})

    @app.get("/machines/<int:machine_id>")
    def get_machine(machine_id):
        machine = machines.get(machine_id)
        if not machine:
            return err("machine not found", 404)
        return jsonify(machine)

    @app.post("/players")
    def create_player():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required", 400)
        if any(p["name"].lower() == name.strip().lower() for p in players.values()):
            return err("player name already exists", 409)
        counters["player"] += 1
        player = {"id": counters["player"], "name": name.strip(), "tokens": 0}
        players[player["id"]] = player
        return jsonify(player), 201

    @app.get("/players/<int:player_id>")
    def get_player(player_id):
        player = players.get(player_id)
        if not player:
            return err("player not found", 404)
        return jsonify(player)

    @app.post("/token-purchases")
    def buy_tokens():
        data = request.get_json(silent=True) or {}
        player_id, tokens = data.get("player_id"), data.get("tokens")
        if not _is_int(player_id) or not _is_int(tokens):
            return err("player_id and tokens must be integers", 400)
        if player_id not in players:
            return err("player not found", 404)
        if tokens < 1:
            return err("tokens must be positive", 400)
        players[player_id]["tokens"] += tokens
        purchase = {"player_id": player_id, "tokens": tokens,
                    "total_cost": round(tokens * TOKEN_PRICE, 2),
                    "balance": players[player_id]["tokens"]}
        purchases.append(purchase)
        return jsonify(purchase), 201

    @app.post("/play-sessions")
    def play():
        data = request.get_json(silent=True) or {}
        player_id, machine_id, score = data.get("player_id"), data.get("machine_id"), data.get("score", 0)
        if not _is_int(player_id) or not _is_int(machine_id):
            return err("player_id and machine_id must be integers", 400)
        if player_id not in players:
            return err("player not found", 404)
        if machine_id not in machines:
            return err("machine not found", 404)
        if not _is_int(score) or score < 0:
            return err("score must be a non-negative integer", 400)
        player, machine = players[player_id], machines[machine_id]
        if player["tokens"] < machine["token_cost"]:
            return err("insufficient tokens", 409)
        player["tokens"] -= machine["token_cost"]
        machine["plays"] += 1
        is_high = machine["high_score"] is None or score > machine["high_score"]["score"]
        if is_high:
            machine["high_score"] = {"player": player["name"], "score": score}
        counters["session"] += 1
        session = {"id": counters["session"], "player_id": player_id,
                   "player": player["name"], "machine_id": machine_id,
                   "machine": machine["name"], "tokens_spent": machine["token_cost"],
                   "score": score, "new_high_score": is_high,
                   "tokens_remaining": player["tokens"]}
        sessions.append(session)
        return jsonify(session), 201

    @app.get("/leaderboard")
    def leaderboard():
        items = sessions
        machine_id = request.args.get("machine_id", type=int)
        if machine_id is not None:
            if machine_id not in machines:
                return err("machine not found", 404)
            items = [s for s in sessions if s["machine_id"] == machine_id]
        ranked = sorted(items, key=lambda s: -s["score"])[:10]
        return jsonify({"leaderboard": [
            {"player": s["player"], "machine": s["machine"], "score": s["score"]}
            for s in ranked]})

    @app.get("/revenue")
    def revenue():
        return jsonify({"token_purchases": len(purchases),
                        "tokens_sold": sum(p["tokens"] for p in purchases),
                        "total_revenue": round(sum(p["total_cost"] for p in purchases), 2),
                        "play_sessions": len(sessions)})

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
