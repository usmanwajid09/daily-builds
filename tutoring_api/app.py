"""REST tutoring API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /tutors`` — create a tutor
- ``GET /tutors`` — list all tutors, optionally ``?subject=X``
- ``GET /tutors/<id>`` — fetch one tutor
- ``GET /tutors/<id>/earnings`` — earnings from completed sessions
- ``POST /sessions`` — book a tutoring session
- ``GET /sessions`` — list sessions, optionally ``?tutor_id=<id>``
- ``GET /sessions/<id>`` — fetch one session
- ``POST /sessions/<id>/complete`` — mark a session completed
- ``POST /sessions/<id>/cancel`` — cancel a session
- ``POST /sessions/<id>/rate`` — rate a completed session (1..5)
"""
import re
from datetime import datetime

from flask import Flask, jsonify, request

_TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def create_app():
    """Return a Flask app with a fresh, empty in-memory tutoring store."""
    app = Flask(__name__)
    app.config["TUTORS"] = {}
    app.config["SESSIONS"] = {}
    app.config["NEXT_TUTOR_ID"] = 1
    app.config["NEXT_SESSION_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    def _valid_date(value):
        """Return True when value is a real YYYY-MM-DD date string."""
        if not isinstance(value, str):
            return False
        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError:
            return False
        return True

    def _valid_time(value):
        """Return True when value is a real HH:MM (24-hour) time string."""
        return isinstance(value, str) and _TIME_RE.match(value) is not None

    def _minutes(time_str):
        """Minutes since midnight for an HH:MM string."""
        hours, minutes = time_str.split(":")
        return int(hours) * 60 + int(minutes)

    def _get_tutor(tutor_id):
        tutor = app.config["TUTORS"].get(tutor_id)
        if tutor is None:
            return None, _error(f"tutor {tutor_id} not found", 404)
        return tutor, None

    def _get_session(session_id):
        session = app.config["SESSIONS"].get(session_id)
        if session is None:
            return None, _error(f"session {session_id} not found", 404)
        return session, None

    def _tutor_view(tutor):
        return {
            "id": tutor["id"],
            "name": tutor["name"],
            "subjects": list(tutor["subjects"]),
            "hourly_rate": tutor["hourly_rate"],
            "average_rating": tutor["average_rating"],
            "ratings_count": tutor["ratings_count"],
        }

    def _session_view(session):
        return dict(session)

    def _refresh_tutor_rating(tutor_id):
        """Recompute a tutor's average rating from rated, completed sessions."""
        ratings = [
            s["rating"]
            for s in app.config["SESSIONS"].values()
            if s["tutor_id"] == tutor_id
            and s["status"] == "completed"
            and s["rating"] is not None
        ]
        tutor = app.config["TUTORS"][tutor_id]
        tutor["ratings_count"] = len(ratings)
        tutor["average_rating"] = (
            round(sum(ratings) / len(ratings), 2) if ratings else None
        )

    # ---- Tutors ---------------------------------------------------

    @app.post("/tutors")
    def create_tutor():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return _error(
                "name is required and must be a non-empty string", 400
            )
        subjects = data.get("subjects")
        if (
            not isinstance(subjects, list)
            or not subjects
            or any(
                not isinstance(s, str) or not s.strip() for s in subjects
            )
        ):
            return _error(
                "subjects is required and must be a non-empty list of "
                "non-empty strings",
                400,
            )
        rate = data.get("hourly_rate")
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            return _error("hourly_rate is required and must be a number", 400)
        if rate <= 0:
            return _error("hourly_rate must be a positive number", 400)
        tutor_id = app.config["NEXT_TUTOR_ID"]
        app.config["NEXT_TUTOR_ID"] += 1
        tutor = {
            "id": tutor_id,
            "name": name.strip(),
            "subjects": [s.strip() for s in subjects],
            "hourly_rate": rate,
            "average_rating": None,
            "ratings_count": 0,
        }
        app.config["TUTORS"][tutor_id] = tutor
        return jsonify(_tutor_view(tutor)), 201

    @app.get("/tutors")
    def list_tutors():
        subject = request.args.get("subject")
        tutors = sorted(app.config["TUTORS"].values(), key=lambda t: t["id"])
        if subject is not None:
            wanted = subject.strip().lower()
            tutors = [
                t
                for t in tutors
                if any(s.lower() == wanted for s in t["subjects"])
            ]
        return jsonify([_tutor_view(t) for t in tutors])

    @app.get("/tutors/<int:tutor_id>")
    def get_tutor(tutor_id):
        tutor, err = _get_tutor(tutor_id)
        if err is not None:
            return err
        return jsonify(_tutor_view(tutor))

    @app.get("/tutors/<int:tutor_id>/earnings")
    def tutor_earnings(tutor_id):
        tutor, err = _get_tutor(tutor_id)
        if err is not None:
            return err
        completed = [
            s
            for s in app.config["SESSIONS"].values()
            if s["tutor_id"] == tutor_id and s["status"] == "completed"
        ]
        return jsonify(
            {
                "tutor_id": tutor_id,
                "completed_sessions": len(completed),
                "total_earnings": round(sum(s["cost"] for s in completed), 2),
            }
        )

    # ---- Sessions -------------------------------------------------

    @app.post("/sessions")
    def create_session():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        tutor_id = data.get("tutor_id")
        if isinstance(tutor_id, bool) or not isinstance(tutor_id, int):
            return _error("tutor_id is required and must be an integer", 400)
        tutor, err = _get_tutor(tutor_id)
        if err is not None:
            return err
        student = data.get("student_name")
        if not isinstance(student, str) or not student.strip():
            return _error(
                "student_name is required and must be a non-empty string", 400
            )
        subject = data.get("subject")
        if not isinstance(subject, str) or not subject.strip():
            return _error(
                "subject is required and must be a non-empty string", 400
            )
        subject = subject.strip()
        if not _valid_date(data.get("date")):
            return _error("date must be a valid date in YYYY-MM-DD format", 400)
        if not _valid_time(data.get("start_time")):
            return _error(
                "start_time must be a valid time in HH:MM format", 400
            )
        duration = data.get("duration_minutes")
        if isinstance(duration, bool) or not isinstance(duration, int):
            return _error(
                "duration_minutes is required and must be an integer", 400
            )
        if duration <= 0:
            return _error("duration_minutes must be a positive integer", 400)
        if not any(s.lower() == subject.lower() for s in tutor["subjects"]):
            return _error(
                f"tutor {tutor_id} does not teach {subject}", 400
            )
        start = _minutes(data["start_time"])
        end = start + duration
        for other in app.config["SESSIONS"].values():
            if (
                other["tutor_id"] == tutor_id
                and other["date"] == data["date"]
                and other["status"] != "cancelled"
            ):
                other_start = _minutes(other["start_time"])
                other_end = other_start + other["duration_minutes"]
                if start < other_end and other_start < end:
                    return _error(
                        "session overlaps an existing session for this "
                        f"tutor on {data['date']}",
                        409,
                    )
        session_id = app.config["NEXT_SESSION_ID"]
        app.config["NEXT_SESSION_ID"] += 1
        session = {
            "id": session_id,
            "tutor_id": tutor_id,
            "student_name": student.strip(),
            "subject": subject,
            "date": data["date"],
            "start_time": data["start_time"],
            "duration_minutes": duration,
            "status": "scheduled",
            "cost": round(tutor["hourly_rate"] * duration / 60, 2),
            "rating": None,
            "comment": None,
        }
        app.config["SESSIONS"][session_id] = session
        return jsonify(_session_view(session)), 201

    @app.get("/sessions")
    def list_sessions():
        tutor_id = request.args.get("tutor_id")
        sessions = sorted(
            app.config["SESSIONS"].values(), key=lambda s: s["id"]
        )
        if tutor_id is not None:
            try:
                tutor_id_int = int(tutor_id)
            except ValueError:
                return _error("tutor_id must be an integer", 400)
            sessions = [s for s in sessions if s["tutor_id"] == tutor_id_int]
        return jsonify([_session_view(s) for s in sessions])

    @app.get("/sessions/<int:session_id>")
    def get_session(session_id):
        session, err = _get_session(session_id)
        if err is not None:
            return err
        return jsonify(_session_view(session))

    @app.post("/sessions/<int:session_id>/complete")
    def complete_session(session_id):
        session, err = _get_session(session_id)
        if err is not None:
            return err
        if session["status"] != "scheduled":
            return _error(
                f"session {session_id} is {session['status']} and cannot "
                "be completed",
                409,
            )
        session["status"] = "completed"
        return jsonify(_session_view(session))

    @app.post("/sessions/<int:session_id>/cancel")
    def cancel_session(session_id):
        session, err = _get_session(session_id)
        if err is not None:
            return err
        if session["status"] != "scheduled":
            return _error(
                f"session {session_id} is {session['status']} and cannot "
                "be cancelled",
                409,
            )
        session["status"] = "cancelled"
        return jsonify(_session_view(session))

    @app.post("/sessions/<int:session_id>/rate")
    def rate_session(session_id):
        session, err = _get_session(session_id)
        if err is not None:
            return err
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        rating = data.get("rating")
        if isinstance(rating, bool) or not isinstance(rating, int):
            return _error("rating is required and must be an integer", 400)
        if rating < 1 or rating > 5:
            return _error("rating must be between 1 and 5", 400)
        comment = data.get("comment")
        if comment is not None and not isinstance(comment, str):
            return _error("comment must be a string", 400)
        if session["status"] != "completed":
            return _error(
                f"session {session_id} is {session['status']}; only "
                "completed sessions can be rated",
                409,
            )
        session["rating"] = rating
        session["comment"] = comment
        _refresh_tutor_rating(session["tutor_id"])
        return jsonify(_session_view(session))

    @app.errorhandler(404)
    def handle_404(exc):
        return _error("route not found", 404)

    return app
