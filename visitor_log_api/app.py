"""Flask visitor log API.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /visitors`` — check a visitor in (``{"name": str,
  "purpose": str, "host": str, "company": str?}``). The visit starts
  ``on_site`` with ``check_in`` set to the current time.
- ``GET /visitors`` — list visits; ``?status=on_site|checked_out``,
  ``?host=`` and ``?date=YYYY-MM-DD`` filters
- ``GET /visitors/on-site`` — visitors currently on site
- ``GET /visitors/<id>`` — fetch one visit
- ``POST /visitors/<id>/check-out`` — check a visitor out (409 if
  already checked out); sets ``check_out`` and ``duration_minutes``
- ``DELETE /visitors/<id>`` — delete a visit record
- ``GET /stats`` — total visits, currently on site, checked out

A visit is ``{"id": int, "name": str, "purpose": str, "host": str,
"company": str, "check_in": str, "check_out": str | null,
"status": "on_site" | "checked_out", "duration_minutes": int | null}``.
Timestamps are ISO 8601 local times.
"""
from datetime import datetime

from flask import Flask, jsonify, request


def create_app():
    """Return a Flask app with a fresh, empty in-memory visitor store."""
    app = Flask(__name__)
    state = {"visits": {}, "next_id": 1}

    def error(message, code):
        return jsonify({"error": message}), code

    @app.route("/visitors", methods=["POST"])
    def check_in():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("JSON body required", 400)
        name = data.get("name")
        purpose = data.get("purpose")
        host = data.get("host")
        company = data.get("company", "")
        if not isinstance(name, str) or not name.strip():
            return error("name is required and must be a non-empty string", 400)
        if not isinstance(purpose, str) or not purpose.strip():
            return error("purpose is required and must be a non-empty string", 400)
        if not isinstance(host, str) or not host.strip():
            return error("host is required and must be a non-empty string", 400)
        if not isinstance(company, str):
            return error("company must be a string", 400)
        visit = {
            "id": state["next_id"],
            "name": name.strip(),
            "purpose": purpose.strip(),
            "host": host.strip(),
            "company": company,
            "check_in": datetime.now().isoformat(timespec="seconds"),
            "check_out": None,
            "status": "on_site",
            "duration_minutes": None,
        }
        state["visits"][visit["id"]] = visit
        state["next_id"] += 1
        return jsonify(visit), 201

    @app.route("/visitors", methods=["GET"])
    def list_visits():
        visits = list(state["visits"].values())
        status = request.args.get("status")
        if status:
            if status not in ("on_site", "checked_out"):
                return error("status must be 'on_site' or 'checked_out'", 400)
            visits = [v for v in visits if v["status"] == status]
        host = request.args.get("host")
        if host:
            visits = [v for v in visits if v["host"].lower() == host.lower()]
        day = request.args.get("date")
        if day:
            visits = [v for v in visits if v["check_in"].startswith(day)]
        return jsonify(visits)

    @app.route("/visitors/on-site", methods=["GET"])
    def on_site():
        return jsonify([v for v in state["visits"].values()
                        if v["status"] == "on_site"])

    @app.route("/visitors/<int:visit_id>", methods=["GET"])
    def get_visit(visit_id):
        visit = state["visits"].get(visit_id)
        if visit is None:
            return error(f"visit {visit_id} not found", 404)
        return jsonify(visit)

    @app.route("/visitors/<int:visit_id>/check-out", methods=["POST"])
    def check_out(visit_id):
        visit = state["visits"].get(visit_id)
        if visit is None:
            return error(f"visit {visit_id} not found", 404)
        if visit["status"] == "checked_out":
            return error(f"visit {visit_id} is already checked out", 409)
        now = datetime.now()
        check_in = datetime.fromisoformat(visit["check_in"])
        visit["check_out"] = now.isoformat(timespec="seconds")
        visit["status"] = "checked_out"
        visit["duration_minutes"] = int((now - check_in).total_seconds() // 60)
        return jsonify(visit)

    @app.route("/visitors/<int:visit_id>", methods=["DELETE"])
    def delete_visit(visit_id):
        if visit_id not in state["visits"]:
            return error(f"visit {visit_id} not found", 404)
        del state["visits"][visit_id]
        return jsonify({"deleted": visit_id})

    @app.route("/stats", methods=["GET"])
    def stats():
        visits = list(state["visits"].values())
        return jsonify({
            "total_visits": len(visits),
            "currently_on_site": sum(1 for v in visits if v["status"] == "on_site"),
            "checked_out": sum(1 for v in visits if v["status"] == "checked_out"),
        })

    return app
