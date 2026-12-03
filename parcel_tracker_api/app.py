"""Parcel tracking API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /parcels`` — create a parcel (``{"recipient", "destination",
  "weight_kg"}``); a tracking number is assigned automatically.
- ``POST /parcels/<id>/events`` — add a tracking event (``{"status",
  "location"}``). Statuses move forward only:
  ``created -> picked_up -> in_transit -> out_for_delivery -> delivered``.
- ``GET /parcels/<id>`` — one parcel with its event timeline.
- ``GET /parcels`` — list parcels, optionally filtered by ``?status=``.
"""
from flask import Flask, jsonify, request

STATUSES = ["created", "picked_up", "in_transit", "out_for_delivery", "delivered"]
EVENT_STATUSES = STATUSES[1:]


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def create_app():
    """Return a Flask app with a fresh, empty in-memory parcel store."""
    app = Flask(__name__)
    app.config["PARCELS"] = {}  # id -> parcel dict
    app.config["NEXT_PARCEL_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    @app.post("/parcels")
    def create_parcel():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        recipient = data.get("recipient")
        destination = data.get("destination")
        weight_kg = data.get("weight_kg")
        if not isinstance(recipient, str) or not recipient.strip():
            return _error("recipient is required and must be a non-empty string", 400)
        if not isinstance(destination, str) or not destination.strip():
            return _error("destination is required and must be a non-empty string", 400)
        if not _is_number(weight_kg) or weight_kg <= 0:
            return _error("weight_kg is required and must be greater than 0", 400)
        parcel_id = app.config["NEXT_PARCEL_ID"]
        parcel = {
            "id": parcel_id,
            "tracking_number": f"PKG-{parcel_id:06d}",
            "recipient": recipient.strip(),
            "destination": destination.strip(),
            "weight_kg": weight_kg,
            "status": "created",
            "events": [],
        }
        app.config["PARCELS"][parcel_id] = parcel
        app.config["NEXT_PARCEL_ID"] += 1
        return jsonify(parcel), 201

    @app.get("/parcels")
    def list_parcels():
        parcels = list(app.config["PARCELS"].values())
        status = request.args.get("status")
        if status:
            if status not in STATUSES:
                return _error(
                    f"Unknown status: expected one of {', '.join(STATUSES)}", 400
                )
            parcels = [p for p in parcels if p["status"] == status]
        return jsonify(parcels)

    @app.get("/parcels/<int:parcel_id>")
    def get_parcel(parcel_id):
        parcel = app.config["PARCELS"].get(parcel_id)
        if parcel is None:
            return _error(f"No parcel with id {parcel_id}", 404)
        return jsonify(parcel)

    @app.post("/parcels/<int:parcel_id>/events")
    def add_event(parcel_id):
        parcel = app.config["PARCELS"].get(parcel_id)
        if parcel is None:
            return _error(f"No parcel with id {parcel_id}", 404)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        status = data.get("status")
        location = data.get("location")
        if status not in EVENT_STATUSES:
            return _error(
                "status must be one of " + ", ".join(EVENT_STATUSES), 400
            )
        if not isinstance(location, str) or not location.strip():
            return _error("location is required and must be a non-empty string", 400)
        current_index = STATUSES.index(parcel["status"])
        new_index = STATUSES.index(status)
        if new_index < current_index:
            return _error(
                f"Cannot move parcel backwards from {parcel['status']} to {status}",
                409,
            )
        event = {"status": status, "location": location.strip()}
        parcel["events"].append(event)
        parcel["status"] = status
        return jsonify(parcel), 201

    return app
