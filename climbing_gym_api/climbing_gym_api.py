"""Climbing gym API: boulder routes (V-grades), check-ins, sends, pyramids."""
import re
from collections import Counter

from flask import Flask, jsonify, request

GRADE_RE = re.compile(r"^V(\d{1,2})$")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _grade_value(grade):
    m = GRADE_RE.match(grade) if isinstance(grade, str) else None
    if not m or int(m.group(1)) > 12:
        return None
    return int(m.group(1))


def create_app():
    app = Flask(__name__)
    routes, climbers, sends = {}, {}, []
    counters = {"route": 0, "climber": 0, "send": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    @app.post("/routes")
    def create_route():
        data = request.get_json(silent=True) or {}
        name, grade = data.get("name"), data.get("grade")
        if not isinstance(name, str) or not name.strip():
            return err("name is required", 400)
        value = _grade_value(grade)
        if value is None:
            return err("grade must be V0-V12", 400)
        if any(r["name"].lower() == name.strip().lower() for r in routes.values()):
            return err("route name already exists", 409)
        counters["route"] += 1
        route = {"id": counters["route"], "name": name.strip(), "grade": f"V{value}",
                 "grade_value": value, "wall": data.get("wall", "main"), "sends": 0}
        routes[route["id"]] = route
        return jsonify(route), 201

    @app.get("/routes")
    def list_routes():
        items = list(routes.values())
        grade = request.args.get("grade")
        if grade:
            items = [r for r in items if r["grade"] == grade.upper()]
        return jsonify({"routes": sorted(items, key=lambda r: r["grade_value"])})

    @app.get("/routes/<int:route_id>")
    def get_route(route_id):
        route = routes.get(route_id)
        if not route:
            return err("route not found", 404)
        return jsonify(route)

    @app.post("/climbers")
    def create_climber():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required", 400)
        if any(c["name"].lower() == name.strip().lower() for c in climbers.values()):
            return err("climber name already exists", 409)
        counters["climber"] += 1
        climber = {"id": counters["climber"], "name": name.strip(),
                   "checked_in": False, "visits": 0}
        climbers[climber["id"]] = climber
        return jsonify(climber), 201

    @app.post("/climbers/<int:climber_id>/checkin")
    def checkin(climber_id):
        climber = climbers.get(climber_id)
        if not climber:
            return err("climber not found", 404)
        if climber["checked_in"]:
            return err("climber already checked in", 409)
        climber["checked_in"] = True
        climber["visits"] += 1
        return jsonify(climber)

    @app.post("/climbers/<int:climber_id>/checkout")
    def checkout(climber_id):
        climber = climbers.get(climber_id)
        if not climber:
            return err("climber not found", 404)
        if not climber["checked_in"]:
            return err("climber is not checked in", 409)
        climber["checked_in"] = False
        return jsonify(climber)

    @app.post("/sends")
    def log_send():
        data = request.get_json(silent=True) or {}
        climber_id, route_id = data.get("climber_id"), data.get("route_id")
        attempts = data.get("attempts", 1)
        if not _is_int(climber_id) or not _is_int(route_id):
            return err("climber_id and route_id must be integers", 400)
        if climber_id not in climbers:
            return err("climber not found", 404)
        if route_id not in routes:
            return err("route not found", 404)
        if not _is_int(attempts) or attempts < 1:
            return err("attempts must be a positive integer", 400)
        if not climbers[climber_id]["checked_in"]:
            return err("climber must check in before logging sends", 409)
        if any(s["climber_id"] == climber_id and s["route_id"] == route_id for s in sends):
            return err("send already logged for that route", 409)
        counters["send"] += 1
        route = routes[route_id]
        route["sends"] += 1
        send = {"id": counters["send"], "climber_id": climber_id, "route_id": route_id,
                "route": route["name"], "grade": route["grade"],
                "attempts": attempts, "flash": attempts == 1}
        sends.append(send)
        return jsonify(send), 201

    @app.get("/climbers/<int:climber_id>/summary")
    def summary(climber_id):
        climber = climbers.get(climber_id)
        if not climber:
            return err("climber not found", 404)
        mine = [s for s in sends if s["climber_id"] == climber_id]
        pyramid = Counter(s["grade"] for s in mine)
        hardest = max((routes[s["route_id"]]["grade_value"] for s in mine), default=None)
        return jsonify({
            "climber": climber["name"], "visits": climber["visits"],
            "checked_in": climber["checked_in"], "total_sends": len(mine),
            "flashes": sum(1 for s in mine if s["flash"]),
            "hardest_send": f"V{hardest}" if hardest is not None else None,
            "grade_pyramid": {g: pyramid[g] for g in sorted(pyramid, key=lambda g: int(g[1:]))},
        })

    @app.get("/leaderboard")
    def leaderboard():
        rows = []
        for climber in climbers.values():
            mine = [s for s in sends if s["climber_id"] == climber["id"]]
            if not mine:
                continue
            hardest = max(routes[s["route_id"]]["grade_value"] for s in mine)
            rows.append({"climber": climber["name"], "hardest_send": f"V{hardest}",
                         "total_sends": len(mine), "_hardest": hardest})
        rows.sort(key=lambda r: (-r["_hardest"], -r["total_sends"]))
        for r in rows:
            del r["_hardest"]
        return jsonify({"leaderboard": rows})

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
