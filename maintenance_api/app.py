"""Flask maintenance request API.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /requests`` — create a request (``{"title": str,
  "description": str?, "category": "plumbing" | "electrical" |
  "hvac" | "carpentry" | "cleaning" | "other", "priority": "low" |
  "medium" | "high" | "urgent", "due_date": "YYYY-MM-DD"?}``). New
  requests start ``open`` with no assignee.
- ``GET /requests`` — list requests; ``?status=``, ``?category=``,
  ``?priority=`` and ``?assignee=`` filters
- ``GET /requests/overdue`` — requests past their due date that are
  not resolved yet
- ``GET /requests/<id>`` — fetch one request
- ``PUT /requests/<id>`` — update title / description / category /
  priority / due_date
- ``POST /requests/<id>/assign`` — assign to someone
  (``{"assignee": str}``); an open request moves to ``in_progress``
- ``POST /requests/<id>/status`` — move the status (``{"status": str}``).
  Allowed transitions: open -> in_progress | resolved,
  in_progress -> resolved | open; resolved is terminal. Anything else
  is a 400.
- ``DELETE /requests/<id>`` — delete a request
- ``GET /stats`` — counts by status plus the overdue count

A request is ``{"id": int, "title": str, "description": str,
"category": str, "priority": str, "status": "open" | "in_progress" |
"resolved", "assignee": str | null, "due_date": str | null}``.
"""
from datetime import date, datetime

from flask import Flask, jsonify, request

CATEGORIES = ("plumbing", "electrical", "hvac", "carpentry", "cleaning", "other")
PRIORITIES = ("low", "medium", "high", "urgent")
STATUSES = ("open", "in_progress", "resolved")
TRANSITIONS = {
    "open": ("in_progress", "resolved"),
    "in_progress": ("resolved", "open"),
    "resolved": (),
}


def create_app():
    """Return a Flask app with a fresh, empty in-memory request store."""
    app = Flask(__name__)
    state = {"requests": {}, "next_id": 1}

    def error(message, code):
        return jsonify({"error": message}), code

    def _parse_due(value):
        if value is None:
            return None, None
        try:
            return datetime.strptime(value, "%Y-%m-%d").date().isoformat(), None
        except (TypeError, ValueError):
            return None, "due_date must be a valid YYYY-MM-DD date"

    def _validate(data, existing=None):
        title = data.get("title", existing["title"] if existing else None)
        description = data.get("description",
                               existing["description"] if existing else "")
        category = data.get("category",
                            existing["category"] if existing else None)
        priority = data.get("priority",
                            existing["priority"] if existing else None)
        due_raw = data.get("due_date",
                           existing["due_date"] if existing else None)
        if not isinstance(title, str) or not title.strip():
            return None, "title is required and must be a non-empty string"
        if not isinstance(description, str):
            return None, "description must be a string"
        if category not in CATEGORIES:
            return None, f"category must be one of {', '.join(CATEGORIES)}"
        if priority not in PRIORITIES:
            return None, f"priority must be one of {', '.join(PRIORITIES)}"
        due_date, problem = _parse_due(due_raw)
        if problem:
            return None, problem
        return {"title": title.strip(), "description": description,
                "category": category, "priority": priority,
                "due_date": due_date}, None

    def _is_overdue(req):
        return (req["due_date"] is not None
                and req["due_date"] < date.today().isoformat()
                and req["status"] != "resolved")

    @app.route("/requests", methods=["POST"])
    def create_request():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("JSON body required", 400)
        payload, problem = _validate(data)
        if problem:
            return error(problem, 400)
        req = {"id": state["next_id"], **payload,
               "status": "open", "assignee": None}
        state["requests"][req["id"]] = req
        state["next_id"] += 1
        return jsonify(req), 201

    @app.route("/requests", methods=["GET"])
    def list_requests():
        reqs = list(state["requests"].values())
        for field in ("status", "category", "priority", "assignee"):
            value = request.args.get(field)
            if value:
                if field == "status" and value not in STATUSES:
                    return error(
                        f"status must be one of {', '.join(STATUSES)}", 400)
                reqs = [r for r in reqs if r[field] == value]
        return jsonify(reqs)

    @app.route("/requests/overdue", methods=["GET"])
    def overdue_requests():
        return jsonify([r for r in state["requests"].values() if _is_overdue(r)])

    @app.route("/requests/<int:req_id>", methods=["GET"])
    def get_request(req_id):
        req = state["requests"].get(req_id)
        if req is None:
            return error(f"request {req_id} not found", 404)
        return jsonify(req)

    @app.route("/requests/<int:req_id>", methods=["PUT"])
    def update_request(req_id):
        req = state["requests"].get(req_id)
        if req is None:
            return error(f"request {req_id} not found", 404)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("JSON body required", 400)
        payload, problem = _validate(data, existing=req)
        if problem:
            return error(problem, 400)
        req.update(payload)
        return jsonify(req)

    @app.route("/requests/<int:req_id>/assign", methods=["POST"])
    def assign_request(req_id):
        req = state["requests"].get(req_id)
        if req is None:
            return error(f"request {req_id} not found", 404)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("JSON body required", 400)
        assignee = data.get("assignee")
        if not isinstance(assignee, str) or not assignee.strip():
            return error("assignee is required and must be a non-empty string", 400)
        req["assignee"] = assignee.strip()
        if req["status"] == "open":
            req["status"] = "in_progress"
        return jsonify(req)

    @app.route("/requests/<int:req_id>/status", methods=["POST"])
    def change_status(req_id):
        req = state["requests"].get(req_id)
        if req is None:
            return error(f"request {req_id} not found", 404)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("JSON body required", 400)
        new_status = data.get("status")
        if new_status not in STATUSES:
            return error(f"status must be one of {', '.join(STATUSES)}", 400)
        if new_status == req["status"]:
            return error(f"request {req_id} is already {new_status}", 409)
        if new_status not in TRANSITIONS[req["status"]]:
            return error(
                f"cannot move request {req_id} from {req['status']} "
                f"to {new_status}", 400)
        req["status"] = new_status
        return jsonify(req)

    @app.route("/requests/<int:req_id>", methods=["DELETE"])
    def delete_request(req_id):
        if req_id not in state["requests"]:
            return error(f"request {req_id} not found", 404)
        del state["requests"][req_id]
        return jsonify({"deleted": req_id})

    @app.route("/stats", methods=["GET"])
    def stats():
        reqs = list(state["requests"].values())
        return jsonify({
            "total_requests": len(reqs),
            "open": sum(1 for r in reqs if r["status"] == "open"),
            "in_progress": sum(1 for r in reqs if r["status"] == "in_progress"),
            "resolved": sum(1 for r in reqs if r["status"] == "resolved"),
            "overdue": sum(1 for r in reqs if _is_overdue(r)),
        })

    return app
