"""Optician API (Flask, in-memory): eye-test appointments.

Endpoints: POST/GET /optometrists, GET /optometrists/<id>,
POST/GET /appointments (?date=&optometrist_id=&status=),
GET /appointments/<id>, POST /appointments/<id>/cancel|complete.
An optometrist cannot have two overlapping scheduled appointments
on the same date; cancelling frees the slot.
"""
from datetime import datetime

from flask import Flask, jsonify, request

TEST_FEES = {"routine": 40.0, "contact_lens": 55.0,
             "diabetic": 65.0, "child": 30.0}
STATUSES = ("scheduled", "cancelled", "completed")


def fee_for(test_type):
    """Return the fee for an eye-test type, or None if unknown."""
    return TEST_FEES.get(test_type)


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


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def create_app():
    app = Flask(__name__)
    app.config.update(OPTOMETRISTS={}, APPOINTMENTS={},
                      NEXT_OPTOMETRIST_ID=1, NEXT_APPOINTMENT_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def get_optometrist(oid):
        item = app.config["OPTOMETRISTS"].get(oid)
        return (item, None) if item else (None, err(f"optometrist {oid} not found", 404))

    def get_appointment(aid):
        item = app.config["APPOINTMENTS"].get(aid)
        return (item, None) if item else (None, err(f"appointment {aid} not found", 404))

    @app.post("/optometrists")
    def create_optometrist():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required and must be a non-empty string", 400)
        name = name.strip()
        if any(o["name"].lower() == name.lower()
               for o in app.config["OPTOMETRISTS"].values()):
            return err(f"optometrist '{name}' already exists", 409)
        oid = app.config["NEXT_OPTOMETRIST_ID"]
        app.config["NEXT_OPTOMETRIST_ID"] += 1
        optometrist = {"id": oid, "name": name}
        app.config["OPTOMETRISTS"][oid] = optometrist
        return jsonify(dict(optometrist)), 201

    @app.get("/optometrists")
    def list_optometrists():
        return jsonify([dict(o) for o in sorted(
            app.config["OPTOMETRISTS"].values(), key=lambda o: o["id"])])

    @app.get("/optometrists/<int:optometrist_id>")
    def fetch_optometrist(optometrist_id):
        optometrist, failure = get_optometrist(optometrist_id)
        return failure or jsonify(dict(optometrist))

    @app.post("/appointments")
    def create_appointment():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        patient = data.get("patient_name")
        if not isinstance(patient, str) or not patient.strip():
            return err("patient_name is required and must be a non-empty string", 400)
        test_type = data.get("test_type", "routine")
        if test_type not in TEST_FEES:
            return err(f"test_type must be one of {sorted(TEST_FEES)}", 400)
        optometrist_id = data.get("optometrist_id")
        if not _is_int(optometrist_id):
            return err("optometrist_id is required and must be an integer", 400)
        date = data.get("date")
        if _parse_date(date) is None:
            return err("date is required and must be YYYY-MM-DD", 400)
        start = _parse_time(data.get("time"))
        if start is None:
            return err("time is required and must be HH:MM (24-hour)", 400)
        duration = data.get("duration_minutes", 30)
        if not _is_int(duration) or not 15 <= duration <= 120:
            return err("duration_minutes must be an integer between 15 and 120", 400)
        if start + duration > 24 * 60:
            return err("appointment must end before midnight", 400)
        _, failure = get_optometrist(optometrist_id)
        if failure:
            return failure
        end = start + duration
        for other in app.config["APPOINTMENTS"].values():
            if (other["optometrist_id"] == optometrist_id
                    and other["date"] == date and other["status"] == "scheduled"):
                o_start = _parse_time(other["time"])
                if start < o_start + other["duration_minutes"] and o_start < end:
                    return err("optometrist already has an appointment "
                               "overlapping this slot", 409)
        aid = app.config["NEXT_APPOINTMENT_ID"]
        app.config["NEXT_APPOINTMENT_ID"] += 1
        appt = {"id": aid, "patient_name": patient.strip(),
                "optometrist_id": optometrist_id, "date": date,
                "time": data["time"], "duration_minutes": duration,
                "test_type": test_type, "fee": fee_for(test_type),
                "status": "scheduled"}
        app.config["APPOINTMENTS"][aid] = appt
        return jsonify(dict(appt)), 201

    @app.get("/appointments")
    def list_appointments():
        items = sorted(app.config["APPOINTMENTS"].values(),
                       key=lambda a: (a["date"], a["time"], a["id"]))
        raw = request.args.get("optometrist_id")
        if raw is not None:
            try:
                oid = int(raw)
            except ValueError:
                return err("optometrist_id must be an integer", 400)
            items = [a for a in items if a["optometrist_id"] == oid]
        date = request.args.get("date")
        if date is not None:
            if _parse_date(date) is None:
                return err("date must be YYYY-MM-DD", 400)
            items = [a for a in items if a["date"] == date]
        status = request.args.get("status")
        if status is not None:
            if status not in STATUSES:
                return err(f"status must be one of {list(STATUSES)}", 400)
            items = [a for a in items if a["status"] == status]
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
            return err(f"cannot mark a {appt['status']} appointment "
                       f"as {new_status}", 409)
        appt["status"] = new_status
        return jsonify(dict(appt))

    @app.post("/appointments/<int:appointment_id>/cancel")
    def cancel_appointment(appointment_id):
        return _transition(appointment_id, "cancelled")

    @app.post("/appointments/<int:appointment_id>/complete")
    def complete_appointment(appointment_id):
        return _transition(appointment_id, "completed")

    return app
