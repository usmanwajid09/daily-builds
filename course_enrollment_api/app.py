"""Course enrollment API: courses with capacity, enroll / waitlist, drop
promotes the first waitlisted student, per-student schedules.

In-memory Flask REST API. All state lives in the app instance created by
``create_app()``, so every test gets a fresh set of courses and students.
"""
from flask import Flask, jsonify, request


def _error(message, status):
    return jsonify({"error": message}), status


def _public_course(course, students):
    enrolled = [students[sid] for sid in course["enrolled_ids"]]
    waitlisted = [students[sid] for sid in course["waitlist_ids"]]
    return {
        "id": course["id"],
        "code": course["code"],
        "title": course["title"],
        "capacity": course["capacity"],
        "enrolled_count": len(enrolled),
        "waitlist_count": len(waitlisted),
        "seats_left": course["capacity"] - len(enrolled),
        "enrolled": [{"id": s["id"], "name": s["name"], "email": s["email"]}
                     for s in enrolled],
        "waitlist": [{"id": s["id"], "name": s["name"], "email": s["email"]}
                    for s in waitlisted],
    }


def _public_student(student):
    return {"id": student["id"], "name": student["name"],
            "email": student["email"]}


def create_app():
    app = Flask(__name__)
    app.config["courses"] = {}
    app.config["students"] = {}
    app.config["next_id"] = {"course": 1, "student": 1}

    def _next(kind):
        nid = app.config["next_id"][kind]
        app.config["next_id"][kind] += 1
        return nid

    def _course_or_404(course_id):
        course = app.config["courses"].get(course_id)
        if course is None:
            return None, _error(f"course {course_id} not found", 404)
        return course, None

    def _student_or_404(student_id):
        student = app.config["students"].get(student_id)
        if student is None:
            return None, _error(f"student {student_id} not found", 404)
        return student, None

    @app.route("/courses", methods=["POST"])
    def create_course():
        data = request.get_json(silent=True) or {}
        code = data.get("code")
        title = data.get("title")
        capacity = data.get("capacity")
        if not isinstance(code, str) or not code.strip():
            return _error("code is required and must be a non-empty string", 400)
        if not isinstance(title, str) or not title.strip():
            return _error("title is required and must be a non-empty string", 400)
        if not isinstance(capacity, int) or isinstance(capacity, bool) \
                or capacity < 1:
            return _error("capacity must be a positive integer", 400)
        code = code.strip().upper()
        if any(c["code"] == code for c in app.config["courses"].values()):
            return _error(f"course code {code} already exists", 409)
        cid = _next("course")
        course = {"id": cid, "code": code, "title": title.strip(),
                  "capacity": capacity, "enrolled_ids": [],
                  "waitlist_ids": []}
        app.config["courses"][cid] = course
        return jsonify(_public_course(course, app.config["students"])), 201

    @app.route("/courses", methods=["GET"])
    def list_courses():
        return jsonify([_public_course(c, app.config["students"])
                        for c in app.config["courses"].values()])

    @app.route("/courses/<int:course_id>", methods=["GET"])
    def get_course(course_id):
        course, err = _course_or_404(course_id)
        if err:
            return err
        return jsonify(_public_course(course, app.config["students"]))

    @app.route("/courses/<int:course_id>", methods=["DELETE"])
    def delete_course(course_id):
        if course_id not in app.config["courses"]:
            return _error(f"course {course_id} not found", 404)
        del app.config["courses"][course_id]
        return jsonify({"message": f"course {course_id} deleted"})

    @app.route("/students", methods=["POST"])
    def create_student():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        email = data.get("email")
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        if not isinstance(email, str) or "@" not in email \
                or not email.strip():
            return _error("email is required and must contain '@'", 400)
        email = email.strip().lower()
        if any(s["email"] == email for s in app.config["students"].values()):
            return _error(f"student with email {email} already exists", 409)
        sid = _next("student")
        student = {"id": sid, "name": name.strip(), "email": email}
        app.config["students"][sid] = student
        return jsonify(_public_student(student)), 201

    @app.route("/students", methods=["GET"])
    def list_students():
        return jsonify([_public_student(s)
                        for s in app.config["students"].values()])

    @app.route("/students/<int:student_id>", methods=["GET"])
    def get_student(student_id):
        student, err = _student_or_404(student_id)
        if err:
            return err
        return jsonify(_public_student(student))

    @app.route("/courses/<int:course_id>/enroll", methods=["POST"])
    def enroll(course_id):
        course, err = _course_or_404(course_id)
        if err:
            return err
        data = request.get_json(silent=True) or {}
        student_id = data.get("student_id")
        if not isinstance(student_id, int) or isinstance(student_id, bool):
            return _error("student_id is required and must be an integer", 400)
        student, err = _student_or_404(student_id)
        if err:
            return err
        if student_id in course["enrolled_ids"]:
            return _error(f"student {student_id} is already enrolled in "
                          f"course {course_id}", 409)
        if student_id in course["waitlist_ids"]:
            return _error(f"student {student_id} is already waitlisted for "
                          f"course {course_id}", 409)
        if len(course["enrolled_ids"]) < course["capacity"]:
            course["enrolled_ids"].append(student_id)
            status = "enrolled"
        else:
            course["waitlist_ids"].append(student_id)
            status = "waitlisted"
        return jsonify({"course_id": course_id, "student_id": student_id,
                        "status": status,
                        "position": (len(course["waitlist_ids"])
                                     if status == "waitlisted" else None),
                        "course": _public_course(course,
                                                 app.config["students"])}), 201

    @app.route("/courses/<int:course_id>/drop", methods=["POST"])
    def drop(course_id):
        course, err = _course_or_404(course_id)
        if err:
            return err
        data = request.get_json(silent=True) or {}
        student_id = data.get("student_id")
        if not isinstance(student_id, int) or isinstance(student_id, bool):
            return _error("student_id is required and must be an integer", 400)
        student, err = _student_or_404(student_id)
        if err:
            return err
        promoted = None
        if student_id in course["enrolled_ids"]:
            course["enrolled_ids"].remove(student_id)
            if course["waitlist_ids"]:
                promoted = course["waitlist_ids"].pop(0)
                course["enrolled_ids"].append(promoted)
        elif student_id in course["waitlist_ids"]:
            course["waitlist_ids"].remove(student_id)
        else:
            return _error(f"student {student_id} is neither enrolled nor "
                          f"waitlisted in course {course_id}", 404)
        return jsonify({"course_id": course_id, "student_id": student_id,
                        "dropped": True,
                        "promoted_student_id": promoted,
                        "course": _public_course(course,
                                                 app.config["students"])})

    @app.route("/students/<int:student_id>/schedule", methods=["GET"])
    def schedule(student_id):
        student, err = _student_or_404(student_id)
        if err:
            return err
        enrolled = []
        waitlisted = []
        for course in app.config["courses"].values():
            summary = {"id": course["id"], "code": course["code"],
                       "title": course["title"]}
            if student_id in course["enrolled_ids"]:
                enrolled.append(summary)
            elif student_id in course["waitlist_ids"]:
                summary["waitlist_position"] = \
                    course["waitlist_ids"].index(student_id) + 1
                waitlisted.append(summary)
        return jsonify({"student": _public_student(student),
                        "enrolled": enrolled, "waitlisted": waitlisted,
                        "enrolled_count": len(enrolled),
                        "waitlisted_count": len(waitlisted)})

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
