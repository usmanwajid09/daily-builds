"""Physiotherapy API (Flask, in-memory): therapists and appointments.

Endpoints: POST/GET /therapists, GET /therapists/<id>,
POST/GET /appointments (?therapist_id=&date=&status=),
GET /appointments/<id>, POST /appointments/<id>/cancel|complete,
GET /patients. A therapist (or patient) cannot have two overlapping
scheduled appointments on the same date.
"""
from datetime import datetime

from flask import Flask, jsonify, request


def _parse_date(value):
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None


def _parse_time(value):
    try:
        parsed = datetime.strptime(value, "%H:%M")
    except (TypeError, ValueError):
        return None
    return parsed.hour * 60 + parsed.minute


def create_app():
    app = Flask(__name__)
    app.config.update(THERAPISTS={}, APPOINTMENTS={},
                      NEXT_THERAPIST_ID=1, NEXT_APPOINTMENT_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def get_therapist(tid):
        item = app.config["THERAPISTS"].get(tid)
        return (item, None) if item else (None, err(f"therapist {tid} not found", 404))

    def get_appointment(aid):
        item = app.config["APPOINTMENTS"].get(aid)
        return (item, None) if item else (None, err(f"appointment {aid} not found", 404))

    @app.post("/therapists")
    def create_therapist():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required and must be a non-empty string", 400)
        name = name.strip()
        specialty = data.get("specialty", "general")
        if not isinstance(specialty, str) or not specialty.strip():
            return err("specialty must be a non-empty string", 400)
        if any(t["name"].lower() == name.lower() for t in app.config["THERAPISTS"].values()):
            return err(f"therapist '{name}' already exists", 409)
        tid = app.config["NEXT_THERAPIST_ID"]
        app.config["NEXT_THERAPIST_ID"] += 1
        therapist = {"id": tid, "name": name, "specialty": specialty.strip()}
        app.config["THERAPISTS"][tid] = therapist
        return jsonify(dict(therapist)), 201

    @app.get("/therapists")
    def list_therapists():
        return jsonify([dict(t) for t in sorted(app.config["THERAPISTS"].values(),
                                                key=lambda t: t["id"])])

    @app.get("/therapists/<int:therapist_id>")
    def fetch_therapist(therapist_id):
        therapist, failure = get_therapist(therapist_id)
        return failure or jsonify(dict(therapist))

    @app.post("/appointments")
    def create_appointment():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        patient = data.get("patient_name")
        if not isinstance(patient, str) or not patient.strip():
            return err("patient_name is required and must be a non-empty string", 400)
        patient = patient.strip()
        therapist_id = data.get("therapist_id")
        if not isinstance(therapist_id, int) or isinstance(therapist_id, bool):
            return err("therapist_id is required and must be an integer", 400)
        date = data.get("date")
        if _parse_date(date) is None:
            return err("date is required and must be YYYY-MM-DD", 400)
        start = _parse_time(data.get("time"))
        if start is None:
            return err("time is required and must be HH:MM (24-hour)", 400)
        duration = data.get("duration_minutes", 45)
        if not isinstance(duration, int) or isinstance(duration, bool) or not 15 <= duration <= 120:
            return err("duration_minutes must be an integer between 15 and 120", 400)
        if start + duration > 24 * 60:
            return err("appointment must end before midnight", 400)
        reason = data.get("reason", "")
        if not isinstance(reason, str):
            return err("reason must be a string", 400)
        _, failure = get_therapist(therapist_id)
        if failure:
            return failure
        end = start + duration
        for other in app.config["APPOINTMENTS"].values():
            if other["status"] != "scheduled" or other["date"] != date:
                continue
            o_start = _parse_time(other["time"])
            o_end = o_start + other["duration_minutes"]
            if start < o_end and o_start < end:
                if other["therapist_id"] == therapist_id:
                    return err("therapist already has an appointment overlapping this slot", 409)
                if other["patient_name"].lower() == patient.lower():
                    return err("patient already has an appointment overlapping this slot", 409)
        aid = app.config["NEXT_APPOINTMENT_ID"]
        app.config["NEXT_APPOINTMENT_ID"] += 1
        appt = {"id": aid, "patient_name": patient, "therapist_id": therapist_id,
                "date": date, "time": data["time"], "duration_minutes": duration,
                "reason": reason.strip(), "status": "scheduled"}
        app.config["APPOINTMENTS"][aid] = appt
        return jsonify(dict(appt)), 201

    @app.get("/appointments")
    def list_appointments():
        items = sorted(app.config["APPOINTMENTS"].values(), key=lambda a: a["id"])
        raw = request.args.get("therapist_id")
        if raw is not None:
            try:
                tid = int(raw)
            except ValueError:
                return err("therapist_id must be an integer", 400)
            items = [a for a in items if a["therapist_id"] == tid]
        for field in ("date", "status"):
            value = request.args.get(field)
            if value is not None:
                if field == "status" and value not in ("scheduled", "cancelled", "completed"):
                    return err("status must be scheduled, cancelled or completed", 400)
                items = [a for a in items if a[field] == value]
        return jsonify([dict(a) for a in items])

    @app.get("/appointments/<int:appointment_id>")
    def fetch_appointment(appointment_id):
        appt, failure = get_appointment(appointment_id)
        return failure or jsonify(dict(appt))

    def _transition(appointment_id, new_status):
        appt, failure = get_appointment(appointment_id)
        if failure:
            return failure
        if appt["status"] != "scheduled":
            return err(f"cannot mark a {appt['status']} appointment as {new_status}", 409)
        appt["status"] = new_status
        return jsonify(dict(appt))

    @app.post("/appointments/<int:appointment_id>/cancel")
    def cancel_appointment(appointment_id):
        return _transition(appointment_id, "cancelled")

    @app.post("/appointments/<int:appointment_id>/complete")
    def complete_appointment(appointment_id):
        return _transition(appointment_id, "completed")

    @app.get("/patients")
    def list_patients():
        patients = {}
        for appt in app.config["APPOINTMENTS"].values():
            entry = patients.setdefault(appt["patient_name"],
                                        {"patient_name": appt["patient_name"], "total": 0,
                                         "scheduled": 0, "completed": 0, "cancelled": 0})
            entry["total"] += 1
            entry[appt["status"]] += 1
        return jsonify([patients[name] for name in sorted(patients, key=str.lower)])

    return app
