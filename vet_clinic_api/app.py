"""Vet clinic API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /owners`` — add an owner (``{"name": str, "phone": str}``)
- ``GET /owners`` — list owners
- ``GET /owners/<id>`` — one owner with their pets
- ``POST /pets`` — add a pet
  (``{"owner_id": int, "name": str, "species": str, "age": int}``)
- ``GET /pets`` — list pets
- ``GET /pets/<id>`` — one pet
- ``POST /appointments`` — book an appointment
  (``{"pet_id": int, "vet": str, "date": "YYYY-MM-DD",
  "start_time": "HH:MM", "duration_min": int?}`` — default 30)
  A vet cannot be double-booked: overlapping appointments for the
  same vet on the same date return 409.
- ``GET /appointments?date=&vet=`` — list appointments, optionally filtered
- ``PATCH /appointments/<id>/status`` — scheduled -> completed/cancelled
- ``POST /appointments/<id>/notes`` — add a visit note (``{"note": str}``)
- ``GET /pets/<id>/visits`` — visit history for one pet, newest first
"""
from datetime import date, datetime, time, timedelta

from flask import Flask, jsonify, request


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_date(text):
    try:
        return date.fromisoformat(text)
    except (ValueError, TypeError):
        return None


def _parse_time(text):
    try:
        return datetime.strptime(text, "%H:%M").time()
    except (ValueError, TypeError):
        return None


def _minutes(t):
    return t.hour * 60 + t.minute


def create_app():
    """Return a Flask app with a fresh, empty in-memory clinic store."""
    app = Flask(__name__)
    app.config["OWNERS"] = {}  # id -> {"id", "name", "phone"}
    app.config["PETS"] = {}  # id -> {"id", "owner_id", "name", "species", "age"}
    app.config["APPOINTMENTS"] = {}  # id -> appointment dict
    app.config["NEXT_OWNER_ID"] = 1
    app.config["NEXT_PET_ID"] = 1
    app.config["NEXT_APPT_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    def _appt_view(appt):
        pet = app.config["PETS"].get(appt["pet_id"], {})
        return {
            "id": appt["id"],
            "pet_id": appt["pet_id"],
            "pet_name": pet.get("name"),
            "vet": appt["vet"],
            "date": appt["date"],
            "start_time": appt["start_time"],
            "duration_min": appt["duration_min"],
            "status": appt["status"],
            "notes": list(appt["notes"]),
        }

    @app.post("/owners")
    def create_owner():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        name = data.get("name")
        phone = data.get("phone")
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        if not isinstance(phone, str) or not phone.strip():
            return _error("phone is required and must be a non-empty string", 400)
        owner_id = app.config["NEXT_OWNER_ID"]
        app.config["NEXT_OWNER_ID"] += 1
        owner = {"id": owner_id, "name": name.strip(), "phone": phone.strip()}
        app.config["OWNERS"][owner_id] = owner
        return jsonify(owner), 201

    @app.get("/owners")
    def list_owners():
        return jsonify(list(app.config["OWNERS"].values()))

    @app.get("/owners/<int:owner_id>")
    def get_owner(owner_id):
        owner = app.config["OWNERS"].get(owner_id)
        if owner is None:
            return _error(f"owner {owner_id} not found", 404)
        view = dict(owner)
        view["pets"] = [p for p in app.config["PETS"].values() if p["owner_id"] == owner_id]
        return jsonify(view)

    @app.post("/pets")
    def create_pet():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        if data.get("owner_id") not in app.config["OWNERS"]:
            return _error(f"owner {data.get('owner_id')} not found", 404)
        name = data.get("name")
        species = data.get("species")
        age = data.get("age")
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        if not isinstance(species, str) or not species.strip():
            return _error("species is required and must be a non-empty string", 400)
        if not isinstance(age, int) or isinstance(age, bool) or age < 0:
            return _error("age is required and must be a non-negative integer", 400)
        pet_id = app.config["NEXT_PET_ID"]
        app.config["NEXT_PET_ID"] += 1
        pet = {
            "id": pet_id,
            "owner_id": data["owner_id"],
            "name": name.strip(),
            "species": species.strip(),
            "age": age,
        }
        app.config["PETS"][pet_id] = pet
        return jsonify(pet), 201

    @app.get("/pets")
    def list_pets():
        return jsonify(list(app.config["PETS"].values()))

    @app.get("/pets/<int:pet_id>")
    def get_pet(pet_id):
        pet = app.config["PETS"].get(pet_id)
        if pet is None:
            return _error(f"pet {pet_id} not found", 404)
        return jsonify(pet)

    @app.post("/appointments")
    def book_appointment():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        if data.get("pet_id") not in app.config["PETS"]:
            return _error(f"pet {data.get('pet_id')} not found", 404)
        vet = data.get("vet")
        if not isinstance(vet, str) or not vet.strip():
            return _error("vet is required and must be a non-empty string", 400)
        appt_date = _parse_date(data.get("date"))
        if appt_date is None:
            return _error("date is required and must be a YYYY-MM-DD date", 400)
        start = _parse_time(data.get("start_time"))
        if start is None:
            return _error("start_time is required and must be a HH:MM time", 400)
        duration = data.get("duration_min", 30)
        if not isinstance(duration, int) or isinstance(duration, bool) or duration <= 0:
            return _error("duration_min must be a positive integer", 400)
        new_start = _minutes(start)
        new_end = new_start + duration
        for other in app.config["APPOINTMENTS"].values():
            if (
                other["vet"] == vet.strip()
                and other["date"] == data["date"]
                and other["status"] != "cancelled"
            ):
                other_start = _minutes(_parse_time(other["start_time"]))
                other_end = other_start + other["duration_min"]
                if new_start < other_end and other_start < new_end:
                    return _error(
                        f"vet {vet.strip()!r} is already booked on {data['date']} "
                        f"from {other['start_time']} for {other['duration_min']} minutes",
                        409,
                    )
        appt_id = app.config["NEXT_APPT_ID"]
        app.config["NEXT_APPT_ID"] += 1
        appt = {
            "id": appt_id,
            "pet_id": data["pet_id"],
            "vet": vet.strip(),
            "date": data["date"],
            "start_time": data["start_time"],
            "duration_min": duration,
            "status": "scheduled",
            "notes": [],
        }
        app.config["APPOINTMENTS"][appt_id] = appt
        return jsonify(_appt_view(appt)), 201

    @app.get("/appointments")
    def list_appointments():
        appts = list(app.config["APPOINTMENTS"].values())
        if request.args.get("date"):
            appts = [a for a in appts if a["date"] == request.args["date"]]
        if request.args.get("vet"):
            appts = [a for a in appts if a["vet"] == request.args["vet"]]
        appts.sort(key=lambda a: (a["date"], a["start_time"]))
        return jsonify([_appt_view(a) for a in appts])

    @app.patch("/appointments/<int:appt_id>/status")
    def update_appt_status(appt_id):
        appt = app.config["APPOINTMENTS"].get(appt_id)
        if appt is None:
            return _error(f"appointment {appt_id} not found", 404)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        new_status = data.get("status")
        if new_status not in ("completed", "cancelled"):
            return _error("status must be 'completed' or 'cancelled'", 400)
        if appt["status"] != "scheduled":
            return _error(f"appointment is already {appt['status']}", 400)
        appt["status"] = new_status
        return jsonify(_appt_view(appt))

    @app.post("/appointments/<int:appt_id>/notes")
    def add_note(appt_id):
        appt = app.config["APPOINTMENTS"].get(appt_id)
        if appt is None:
            return _error(f"appointment {appt_id} not found", 404)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        note = data.get("note")
        if not isinstance(note, str) or not note.strip():
            return _error("note is required and must be a non-empty string", 400)
        appt["notes"].append(note.strip())
        return jsonify(_appt_view(appt))

    @app.get("/pets/<int:pet_id>/visits")
    def visit_history(pet_id):
        if pet_id not in app.config["PETS"]:
            return _error(f"pet {pet_id} not found", 404)
        visits = [a for a in app.config["APPOINTMENTS"].values() if a["pet_id"] == pet_id]
        visits.sort(key=lambda a: (a["date"], a["start_time"]), reverse=True)
        return jsonify([_appt_view(a) for a in visits])

    return app
