"""Flask waitlist API.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /waitlists`` — create a waitlist (``{"name": str,
  "capacity": int >= 1}``)
- ``GET /waitlists`` — list waitlists
- ``GET /waitlists/<id>`` — fetch one waitlist with its entries in order
- ``POST /waitlists/<id>/join`` — join the waitlist (``{"name": str,
  "email": str, "priority": "vip" | "standard"?}``)
- ``POST /waitlists/<id>/promote`` — promote the top waiting entry
  (position 1) when a spot opens
- ``DELETE /waitlists/<id>/entries/<entry_id>`` — remove an entry
  (leave the waitlist)
- ``GET /waitlists/<id>/entries`` — list waiting entries in order

Ordering: VIP entries come before standard entries; within the same
priority, first-come-first-served (``joined_at`` order). ``position``
is 1-based in that order. A waitlist holds at most ``capacity``
waiting entries; joining a full waitlist returns ``409``.

An entry is ``{"id": int, "name": str, "email": str,
"priority": "vip" | "standard", "position": int | None,
"joined_at": str, "status": "waiting" | "promoted" | "removed"}``.
``position`` is ``None`` once an entry is promoted or removed, since
it no longer holds a place in line. A waitlist is ``{"id": int,
"name": str, "capacity": int, "entries": [entry, ...]}``.
"""
from datetime import datetime, timezone

from flask import Flask, jsonify, request

PRIORITIES = ("vip", "standard")


def create_app():
    """Return a Flask app with a fresh, empty in-memory waitlist store."""
    app = Flask(__name__)
    app.config["WAITLISTS"] = {}
    app.config["NEXT_WAITLIST_ID"] = 1
    app.config["NEXT_ENTRY_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    def _get_waitlist(waitlist_id):
        waitlist = app.config["WAITLISTS"].get(waitlist_id)
        if waitlist is None:
            return None, _error(f"waitlist {waitlist_id} not found", 404)
        return waitlist, None

    def _waiting_entries(waitlist):
        return [e for e in waitlist["entries"] if e["status"] == "waiting"]

    def _renumber(waitlist):
        """Re-sort waiting entries (VIP first, then joined_at) and
        re-number their 1-based positions; promoted/removed entries
        hold no position."""
        waiting = _waiting_entries(waitlist)
        waiting.sort(key=lambda e: (0 if e["priority"] == "vip" else 1,
                                    e["joined_at"], e["id"]))
        for i, entry in enumerate(waiting, start=1):
            entry["position"] = i
        for entry in waitlist["entries"]:
            if entry["status"] != "waiting":
                entry["position"] = None
        # Keep the stored list in display order: waiting first
        # (in position order), then promoted/removed by joined_at.
        waitlist["entries"].sort(
            key=lambda e: (
                0 if e["status"] == "waiting" else 1,
                e["position"] if e["position"] is not None else 0,
                e["joined_at"],
                e["id"],
            )
        )

    def _new_entry(waitlist, name, email, priority):
        entry_id = app.config["NEXT_ENTRY_ID"]
        app.config["NEXT_ENTRY_ID"] += 1
        return {
            "id": entry_id,
            "name": name.strip(),
            "email": email.strip(),
            "priority": priority,
            "position": None,
            "joined_at": datetime.now(timezone.utc).isoformat(),
            "status": "waiting",
        }

    @app.post("/waitlists")
    def create_waitlist():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        capacity = data.get("capacity")
        if (
            not isinstance(capacity, int)
            or isinstance(capacity, bool)
            or capacity < 1
        ):
            return _error("capacity is required and must be an integer >= 1", 400)
        waitlist_id = app.config["NEXT_WAITLIST_ID"]
        app.config["NEXT_WAITLIST_ID"] += 1
        waitlist = {
            "id": waitlist_id,
            "name": name.strip(),
            "capacity": capacity,
            "entries": [],
        }
        app.config["WAITLISTS"][waitlist_id] = waitlist
        return jsonify(waitlist), 201

    @app.get("/waitlists")
    def list_waitlists():
        waitlists = sorted(
            app.config["WAITLISTS"].values(), key=lambda w: w["id"]
        )
        return jsonify(waitlists)

    @app.get("/waitlists/<int:waitlist_id>")
    def get_waitlist(waitlist_id):
        waitlist, err = _get_waitlist(waitlist_id)
        if err is not None:
            return err
        return jsonify(waitlist)

    @app.post("/waitlists/<int:waitlist_id>/join")
    def join_waitlist(waitlist_id):
        waitlist, err = _get_waitlist(waitlist_id)
        if err is not None:
            return err
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        email = data.get("email")
        if not isinstance(email, str) or "@" not in email:
            return _error("email is required and must contain '@'", 400)
        priority = data.get("priority", "standard")
        if priority not in PRIORITIES:
            return _error(
                f"priority must be one of {', '.join(PRIORITIES)}", 400
            )
        waiting = _waiting_entries(waitlist)
        if any(e["email"] == email.strip() for e in waiting):
            return _error(
                f"{email.strip()} is already on this waitlist", 409
            )
        if len(waiting) >= waitlist["capacity"]:
            return _error(
                f"waitlist '{waitlist['name']}' is full "
                f"(capacity {waitlist['capacity']})",
                409,
            )
        entry = _new_entry(waitlist, name, email, priority)
        waitlist["entries"].append(entry)
        _renumber(waitlist)
        return jsonify(entry), 201

    @app.post("/waitlists/<int:waitlist_id>/promote")
    def promote_entry(waitlist_id):
        waitlist, err = _get_waitlist(waitlist_id)
        if err is not None:
            return err
        waiting = _waiting_entries(waitlist)
        if not waiting:
            return _error("no waiting entries to promote", 409)
        top = min(waiting, key=lambda e: e["position"])
        top["status"] = "promoted"
        _renumber(waitlist)
        return jsonify(top)

    @app.delete("/waitlists/<int:waitlist_id>/entries/<int:entry_id>")
    def remove_entry(waitlist_id, entry_id):
        waitlist, err = _get_waitlist(waitlist_id)
        if err is not None:
            return err
        entry = next(
            (e for e in waitlist["entries"] if e["id"] == entry_id), None
        )
        if entry is None:
            return _error(f"entry {entry_id} not found", 404)
        if entry["status"] != "waiting":
            return _error(
                f"entry {entry_id} is already {entry['status']}", 409
            )
        entry["status"] = "removed"
        _renumber(waitlist)
        return jsonify(entry)

    @app.get("/waitlists/<int:waitlist_id>/entries")
    def list_entries(waitlist_id):
        waitlist, err = _get_waitlist(waitlist_id)
        if err is not None:
            return err
        return jsonify(_waiting_entries(waitlist))

    @app.errorhandler(404)
    def handle_404(exc):
        return _error("route not found", 404)

    return app
