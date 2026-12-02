"""Savings goals API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /goals`` — create a goal
  (``{"name": str, "target": number, "deadline": "YYYY-MM-DD"}``)
- ``GET /goals`` — list goals sorted by deadline, with progress %
  and an on-track flag
- ``GET /goals/<id>`` — one goal
- ``POST /goals/<id>/deposit`` — add money (``{"amount": number}``)
- ``POST /goals/<id>/withdraw`` — take money out (``{"amount": number}``)
- ``DELETE /goals/<id>`` — remove a goal
- ``GET /goals/summary`` — totals across all goals

A goal is on track when the fraction saved is at least the fraction
of the saving period that has elapsed (from creation to deadline).
"""
from datetime import date

from flask import Flask, jsonify, request


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_date(text):
    try:
        return date.fromisoformat(text)
    except (ValueError, TypeError):
        return None


def create_app():
    """Return a Flask app with a fresh, empty in-memory goal store."""
    app = Flask(__name__)
    app.config["GOALS"] = {}  # id -> goal dict (includes private date fields)
    app.config["NEXT_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    def _view(goal):
        today = date.today()
        created = goal["_created"]
        deadline = goal["_deadline"]
        total_days = max((deadline - created).days, 0)
        elapsed_days = max((today - created).days, 0)
        elapsed_frac = elapsed_days / total_days if total_days else 1.0
        elapsed_frac = min(max(elapsed_frac, 0.0), 1.0)
        progress = round(goal["saved"] / goal["target"] * 100, 1)
        on_track = goal["saved"] >= goal["target"] or progress / 100 >= elapsed_frac
        return {
            "id": goal["id"],
            "name": goal["name"],
            "target": goal["target"],
            "saved": round(goal["saved"], 2),
            "remaining": round(goal["target"] - goal["saved"], 2),
            "deadline": goal["deadline"],
            "progress_pct": progress,
            "on_track": on_track,
            "complete": goal["saved"] >= goal["target"],
        }

    @app.post("/goals")
    def create_goal():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        name = data.get("name")
        target = data.get("target")
        deadline = _parse_date(data.get("deadline"))
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        if not _is_number(target) or target <= 0:
            return _error("target is required and must be a positive number", 400)
        if deadline is None:
            return _error("deadline is required and must be a YYYY-MM-DD date", 400)
        if deadline < date.today():
            return _error("deadline must not be in the past", 400)
        goal_id = app.config["NEXT_ID"]
        app.config["NEXT_ID"] += 1
        goal = {
            "id": goal_id,
            "name": name.strip(),
            "target": target,
            "saved": 0.0,
            "deadline": data["deadline"],
            "_created": date.today(),
            "_deadline": deadline,
        }
        app.config["GOALS"][goal_id] = goal
        return jsonify(_view(goal)), 201

    @app.get("/goals")
    def list_goals():
        goals = sorted(app.config["GOALS"].values(), key=lambda g: g["_deadline"])
        return jsonify([_view(g) for g in goals])

    @app.get("/goals/summary")
    def goals_summary():
        goals = list(app.config["GOALS"].values())
        total_target = round(sum(g["target"] for g in goals), 2)
        total_saved = round(sum(g["saved"] for g in goals), 2)
        views = [_view(g) for g in goals]
        overall = round(total_saved / total_target * 100, 1) if total_target else 0.0
        return jsonify({
            "total_goals": len(goals),
            "total_target": total_target,
            "total_saved": total_saved,
            "overall_progress_pct": overall,
            "goals_on_track": sum(1 for v in views if v["on_track"]),
            "goals_complete": sum(1 for v in views if v["complete"]),
        })

    @app.get("/goals/<int:goal_id>")
    def get_goal(goal_id):
        goal = app.config["GOALS"].get(goal_id)
        if goal is None:
            return _error(f"goal {goal_id} not found", 404)
        return jsonify(_view(goal))

    def _move_money(goal_id, amount, direction):
        goal = app.config["GOALS"].get(goal_id)
        if goal is None:
            return _error(f"goal {goal_id} not found", 404)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        amount = data.get("amount")
        if not _is_number(amount) or amount <= 0:
            return _error("amount is required and must be a positive number", 400)
        if direction == "withdraw" and amount > goal["saved"]:
            return _error(
                f"cannot withdraw {amount}: only {goal['saved']:.2f} saved", 400
            )
        goal["saved"] = round(
            goal["saved"] + amount if direction == "deposit" else goal["saved"] - amount,
            2,
        )
        return jsonify(_view(goal))

    @app.post("/goals/<int:goal_id>/deposit")
    def deposit(goal_id):
        return _move_money(goal_id, None, "deposit")

    @app.post("/goals/<int:goal_id>/withdraw")
    def withdraw(goal_id):
        return _move_money(goal_id, None, "withdraw")

    @app.delete("/goals/<int:goal_id>")
    def delete_goal(goal_id):
        if goal_id not in app.config["GOALS"]:
            return _error(f"goal {goal_id} not found", 404)
        del app.config["GOALS"][goal_id]
        return jsonify({"deleted": goal_id})

    return app
