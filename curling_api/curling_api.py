"""Curling club API: sheets, four-player team games, rental stock, revenue."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
STONE_STOCK, BROOM_STOCK = 32, 16
STONE_PRICE, BROOM_PRICE = 2.0, 3.0


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _valid_date(v):
    if not isinstance(v, str) or not DATE_RE.match(v):
        return False
    try:
        date.fromisoformat(v)
        return True
    except ValueError:
        return False


def _team(v):
    return (isinstance(v, list) and len(v) == 4
            and all(isinstance(p, str) and p.strip() for p in v)
            and len({p.strip().lower() for p in v}) == 4)


def create_app():
    app = Flask(__name__)
    sheets, games = {}, {}
    counters = {"sheet": 0, "game": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def overlaps(a_date, a_start, a_dur, b):
        return (a_date == b["date"] and a_start < b["start_hour"] + b["duration_hours"]
                and b["start_hour"] < a_start + a_dur)

    def view(s):
        return {**s, "games": sum(1 for g in games.values()
                                  if g["sheet_id"] == s["id"] and g["status"] == "confirmed")}

    @app.post("/sheets")
    def create_sheet():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("name"), str) or not data["name"].strip():
            return err("name is required", 400)
        price = data.get("price_per_hour")
        if not _is_num(price) or price <= 0:
            return err("price_per_hour must be positive", 400)
        if any(s["name"].lower() == data["name"].strip().lower() for s in sheets.values()):
            return err("sheet already exists", 409)
        counters["sheet"] += 1
        s = {"id": counters["sheet"], "name": data["name"].strip(),
             "price_per_hour": round(float(price), 2)}
        sheets[s["id"]] = s
        return jsonify(view(s)), 201

    @app.get("/sheets")
    def list_sheets():
        return jsonify({"sheets": [view(s) for s in sheets.values()]})

    @app.get("/sheets/<int:sheet_id>")
    def get_sheet(sheet_id):
        s = sheets.get(sheet_id)
        return jsonify(view(s)) if s else err("sheet not found", 404)

    @app.post("/games")
    def create_game():
        data = request.get_json(silent=True) or {}
        sid = data.get("sheet_id")
        if not _is_int(sid):
            return err("sheet_id must be an integer", 400)
        sheet = sheets.get(sid)
        if not sheet:
            return err("sheet not found", 404)
        for field in ("team_a", "team_b"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required", 400)
        if data["team_a"].strip().lower() == data["team_b"].strip().lower():
            return err("teams must be different", 400)
        for field in ("players_a", "players_b"):
            if not _team(data.get(field)):
                return err(f"{field} must be 4 distinct player names", 400)
        players = [p.strip().lower() for p in data["players_a"] + data["players_b"]]
        if len(set(players)) != 8:
            return err("a player cannot play for both teams", 400)
        if not _valid_date(data.get("date")):
            return err("date must be YYYY-MM-DD", 400)
        start, dur = data.get("start_hour"), data.get("duration_hours")
        if not _is_int(start) or not 0 <= start <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(dur) or not 1 <= dur <= 4:
            return err("duration_hours must be 1-4", 400)
        if start + dur > 23:
            return err("game must finish by 23:00", 400)
        ends = data.get("ends", 8)
        if not _is_int(ends) or not 1 <= ends <= 10:
            return err("ends must be 1-10", 400)
        stones, brooms = data.get("stone_rentals", 0), data.get("broom_rentals", 0)
        if not _is_int(stones) or not 0 <= stones <= 16:
            return err("stone_rentals must be 0-16", 400)
        if not _is_int(brooms) or not 0 <= brooms <= 8:
            return err("broom_rentals must be 0-8", 400)
        conf = [g for g in games.values() if g["status"] == "confirmed"]
        if any(g["sheet_id"] == sid and overlaps(data["date"], start, dur, g) for g in conf):
            return err("sheet already in use then", 409)
        busy = [g for g in conf if overlaps(data["date"], start, dur, g)]
        if sum(g["stone_rentals"] for g in busy) + stones > STONE_STOCK:
            return err("not enough stones in stock then", 409)
        if sum(g["broom_rentals"] for g in busy) + brooms > BROOM_STOCK:
            return err("not enough brooms in stock then", 409)
        counters["game"] += 1
        total = sheet["price_per_hour"] * dur + stones * STONE_PRICE + brooms * BROOM_PRICE
        g = {"id": counters["game"], "sheet_id": sid,
             "team_a": data["team_a"].strip(), "team_b": data["team_b"].strip(),
             "players_a": [p.strip() for p in data["players_a"]],
             "players_b": [p.strip() for p in data["players_b"]],
             "date": data["date"], "start_hour": start, "duration_hours": dur,
             "ends": ends, "stone_rentals": stones, "broom_rentals": brooms,
             "total": round(total, 2), "status": "confirmed"}
        games[g["id"]] = g
        return jsonify(g), 201

    @app.get("/games")
    def list_games():
        items = list(games.values())
        sid = request.args.get("sheet_id", type=int)
        if sid is not None:
            items = [g for g in items if g["sheet_id"] == sid]
        if request.args.get("date"):
            items = [g for g in items if g["date"] == request.args["date"]]
        items.sort(key=lambda g: (g["date"], g["start_hour"]))
        return jsonify({"games": items})

    @app.get("/games/<int:game_id>")
    def get_game(game_id):
        g = games.get(game_id)
        return jsonify(g) if g else err("game not found", 404)

    @app.post("/games/<int:game_id>/cancel")
    def cancel_game(game_id):
        g = games.get(game_id)
        if not g:
            return err("game not found", 404)
        if g["status"] == "cancelled":
            return err("game already cancelled", 409)
        g["status"] = "cancelled"
        return jsonify(g)

    def summary():
        conf = [g for g in games.values() if g["status"] == "confirmed"]
        return {"total_revenue": round(sum(g["total"] for g in conf), 2),
                "games": len(conf), "sheets": len(sheets),
                "rental_revenue": round(sum(g["stone_rentals"] * STONE_PRICE
                                            + g["broom_rentals"] * BROOM_PRICE for g in conf), 2),
                "by_sheet": {str(s["id"]): round(sum(g["total"] for g in conf
                                                     if g["sheet_id"] == s["id"]), 2)
                             for s in sheets.values()}}

    @app.get("/revenue")
    def revenue():
        return jsonify(summary())

    @app.get("/summary")
    def summary_route():
        return jsonify(summary())

    return app
