"""Grade / GPA calculator API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /courses`` — add a course (``{"name", "credits", "grade"}``)
  where ``grade`` is a letter (A, B, C, D, F) or a percentage (0-100).
- ``GET /gpa`` — weighted GPA on the 4.0 scale, total credits, and the
  per-course grade points.
"""
from flask import Flask, jsonify, request

LETTER_POINTS = {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0, "F": 0.0}


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _grade_to_points(grade):
    """Return (points, letter) for a letter grade or percentage, or None."""
    if isinstance(grade, str):
        letter = grade.strip().upper()
        if letter in LETTER_POINTS:
            return LETTER_POINTS[letter], letter
        return None
    if _is_number(grade):
        if grade < 0 or grade > 100:
            return None
        if grade >= 90:
            letter = "A"
        elif grade >= 80:
            letter = "B"
        elif grade >= 70:
            letter = "C"
        elif grade >= 60:
            letter = "D"
        else:
            letter = "F"
        return LETTER_POINTS[letter], letter
    return None


def create_app():
    """Return a Flask app with a fresh, empty in-memory course store."""
    app = Flask(__name__)
    app.config["COURSES"] = []  # list of {"name", "credits", "grade", "points"}

    def _error(message, status):
        return jsonify({"error": message}), status

    @app.post("/courses")
    def add_course():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        name = data.get("name")
        credits = data.get("credits")
        grade = data.get("grade")
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        if not _is_number(credits) or credits <= 0:
            return _error("credits is required and must be a number greater than 0", 400)
        if grade is None:
            return _error("grade is required (letter A-F or percentage 0-100)", 400)
        converted = _grade_to_points(grade)
        if converted is None:
            return _error(
                "grade must be a letter A-F or a percentage between 0 and 100", 400
            )
        points, letter = converted
        course = {
            "name": name.strip(),
            "credits": credits,
            "grade": letter,
            "points": points,
        }
        app.config["COURSES"].append(course)
        return jsonify(course), 201

    @app.get("/gpa")
    def get_gpa():
        courses = app.config["COURSES"]
        total_credits = sum(c["credits"] for c in courses)
        if total_credits == 0:
            gpa = 0.0
        else:
            gpa = round(
                sum(c["points"] * c["credits"] for c in courses) / total_credits, 2
            )
        return jsonify({
            "gpa": gpa,
            "total_credits": total_credits,
            "courses": courses,
        })

    return app
