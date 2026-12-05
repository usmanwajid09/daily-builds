"""REST complaint API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``GET /complaints`` — list complaints, filter with ``?status=`` and
  ``?category=``
- ``POST /complaints`` — file a complaint
- ``GET /complaints/summary`` — counts per category and per status,
  plus total and total breached
- ``GET /complaints/<id>`` — fetch one complaint
- ``PATCH /complaints/<id>`` — move a complaint to the next status
- ``DELETE /complaints/<id>`` — delete a complaint

Status workflow (forward only)::

    open -> in_progress -> resolved -> closed

Invalid transitions return ``400``. SLA hours by priority: urgent 4h,
high 24h, medium 72h, low 120h. A complaint is ``sla_breached`` when it
is still unresolved (``open`` or ``in_progress``) and older than its
SLA. For testability, ``created_at`` may be supplied as an ISO 8601
timestamp on creation (default: now, UTC).
"""
from datetime import datetime, timezone

from flask import Flask, jsonify, request

CATEGORIES = ("billing", "service", "product", "delivery", "other")
PRIORITIES = ("low", "medium", "high", "urgent")
STATUSES = ("open", "in_progress", "resolved", "closed")
SLA_HOURS = {"urgent": 4, "high": 24, "medium": 72, "low": 120}
# Only forward transitions are allowed.
NEXT_STATUS = {
    "open": "in_progress",
    "in_progress": "resolved",
    "resolved": "closed",
}


def _parse_created_at(value):
    """Parse an ISO 8601 timestamp into an aware UTC datetime.

    Returns ``None`` when the value does not parse.
    """
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def create_app():
    """Return a Flask app with a fresh, empty in-memory complaint store."""
    app = Flask(__name__)
    app.config["COMPLAINTS"] = {}
    app.config["NEXT_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    def _sla_breached(complaint):
        """True when still unresolved and older than its SLA."""
        if complaint["status"] not in ("open", "in_progress"):
            return False
        created = _parse_created_at(complaint["created_at"])
        age_hours = (datetime.now(timezone.utc) - created).total_seconds() / 3600
        return age_hours > complaint["sla_hours"]

    def _public(complaint):
        """Complaint dict as returned to clients (with SLA fields)."""
        return {
            "id": complaint["id"],
            "title": complaint["title"],
            "description": complaint["description"],
            "category": complaint["category"],
            "priority": complaint["priority"],
            "status": complaint["status"],
            "created_at": complaint["created_at"],
            "sla_hours": complaint["sla_hours"],
            "sla_breached": _sla_breached(complaint),
        }

    def _get_complaint(complaint_id):
        complaint = app.config["COMPLAINTS"].get(complaint_id)
        if complaint is None:
            return None, _error(f"complaint {complaint_id} not found", 404)
        return complaint, None

    @app.get("/complaints")
    def list_complaints():
        status = request.args.get("status")
        category = request.args.get("category")
        if status is not None and status not in STATUSES:
            return _error(
                f"unknown status {status!r}; must be one of {', '.join(STATUSES)}",
                400,
            )
        if category is not None and category not in CATEGORIES:
            return _error(
                f"unknown category {category!r}; "
                f"must be one of {', '.join(CATEGORIES)}",
                400,
            )
        complaints = sorted(
            app.config["COMPLAINTS"].values(), key=lambda c: c["id"]
        )
        if status is not None:
            complaints = [c for c in complaints if c["status"] == status]
        if category is not None:
            complaints = [c for c in complaints if c["category"] == category]
        return jsonify([_public(c) for c in complaints])

    @app.post("/complaints")
    def create_complaint():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        title = data.get("title")
        if not isinstance(title, str) or not title.strip():
            return _error("title is required and must be a non-empty string", 400)
        description = data.get("description", "")
        if not isinstance(description, str):
            return _error("description must be a string", 400)
        category = data.get("category")
        if category not in CATEGORIES:
            return _error(
                f"category is required and must be one of "
                f"{', '.join(CATEGORIES)}",
                400,
            )
        priority = data.get("priority")
        if priority not in PRIORITIES:
            return _error(
                f"priority is required and must be one of "
                f"{', '.join(PRIORITIES)}",
                400,
            )
        created_at = datetime.now(timezone.utc)
        if "created_at" in data and data["created_at"] is not None:
            parsed = _parse_created_at(data["created_at"])
            if parsed is None:
                return _error(
                    "created_at must be a valid ISO 8601 timestamp", 400
                )
            created_at = parsed
        complaint_id = app.config["NEXT_ID"]
        app.config["NEXT_ID"] += 1
        complaint = {
            "id": complaint_id,
            "title": title.strip(),
            "description": description.strip(),
            "category": category,
            "priority": priority,
            "status": "open",
            "created_at": created_at.isoformat().replace("+00:00", "Z"),
            "sla_hours": SLA_HOURS[priority],
        }
        app.config["COMPLAINTS"][complaint_id] = complaint
        return jsonify(_public(complaint)), 201

    # Registered before /complaints/<int:id> so Flask matches it first.
    @app.get("/complaints/summary")
    def complaint_summary():
        complaints = list(app.config["COMPLAINTS"].values())
        by_category = {c: 0 for c in CATEGORIES}
        by_status = {s: 0 for s in STATUSES}
        breached = 0
        for complaint in complaints:
            by_category[complaint["category"]] += 1
            by_status[complaint["status"]] += 1
            if _sla_breached(complaint):
                breached += 1
        return jsonify(
            {
                "total": len(complaints),
                "by_category": by_category,
                "by_status": by_status,
                "total_breached": breached,
            }
        )

    @app.get("/complaints/<int:complaint_id>")
    def get_complaint(complaint_id):
        complaint, err = _get_complaint(complaint_id)
        if err is not None:
            return err
        return jsonify(_public(complaint))

    @app.patch("/complaints/<int:complaint_id>")
    def update_complaint_status(complaint_id):
        complaint, err = _get_complaint(complaint_id)
        if err is not None:
            return err
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        if "status" not in data:
            return _error("nothing to update: provide status", 400)
        new_status = data["status"]
        if new_status not in STATUSES:
            return _error(
                f"unknown status {new_status!r}; must be one of "
                f"{', '.join(STATUSES)}",
                400,
            )
        if new_status == complaint["status"]:
            return _error(
                f"complaint is already {new_status}; only forward "
                f"transitions are allowed",
                400,
            )
        if NEXT_STATUS.get(complaint["status"]) != new_status:
            return _error(
                f"invalid status transition: {complaint['status']} -> "
                f"{new_status}; only forward transitions are allowed "
                f"(open -> in_progress -> resolved -> closed)",
                400,
            )
        complaint["status"] = new_status
        return jsonify(_public(complaint))

    @app.delete("/complaints/<int:complaint_id>")
    def delete_complaint(complaint_id):
        _complaint, err = _get_complaint(complaint_id)
        if err is not None:
            return err
        del app.config["COMPLAINTS"][complaint_id]
        return jsonify({"deleted": complaint_id})

    @app.errorhandler(404)
    def handle_404(exc):
        return _error("route not found", 404)

    return app
