"""Study group API: groups, members, and scheduled study sessions.

In-memory Flask REST API. All state lives in the app instance created by
``create_app()``, so every test gets a fresh set of groups.
"""

from datetime import datetime

from flask import Flask, jsonify, request

DATE_FMT = "%Y-%m-%d"
TIME_FMT = "%H:%M"


def _error(message, status):
    return jsonify({"error": message}), status


def _valid_date(value):
    try:
        datetime.strptime(value, DATE_FMT)
        return True
    except (TypeError, ValueError):
        return False


def _valid_time(value):
    try:
        datetime.strptime(value, TIME_FMT)
        return True
    except (TypeError, ValueError):
        return False


def create_app():
    app = Flask(__name__)
    app.config["groups"] = {}
    app.config["next_id"] = {"group": 1, "member": 1, "session": 1}

    def next_id(kind):
        nid = app.config["next_id"][kind]
        app.config["next_id"][kind] += 1
        return nid

    @app.route("/groups", methods=["POST"])
    def create_group():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        subject = data.get("subject")
        max_members = data.get("max_members", 10)
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        if not isinstance(subject, str) or not subject.strip():
            return _error("subject is required and must be a non-empty string", 400)
        if not isinstance(max_members, int) or isinstance(max_members, bool) \
                or max_members < 1:
            return _error("max_members must be a positive integer", 400)
        gid = next_id("group")
        group = {"id": gid, "name": name.strip(), "subject": subject.strip(),
                 "max_members": max_members, "members": {}, "sessions": {}}
        app.config["groups"][gid] = group
        return jsonify({"id": gid, "name": group["name"],
                        "subject": group["subject"],
                        "max_members": max_members, "member_count": 0}), 201

    @app.route("/groups", methods=["GET"])
    def list_groups():
        subject = request.args.get("subject")
        groups = list(app.config["groups"].values())
        if subject:
            groups = [g for g in groups
                      if g["subject"].lower() == subject.lower()]
        return jsonify([{"id": g["id"], "name": g["name"], "subject": g["subject"],
                         "max_members": g["max_members"],
                         "member_count": len(g["members"]),
                         "session_count": len(g["sessions"])} for g in groups])

    @app.route("/groups/<int:group_id>", methods=["GET"])
    def get_group(group_id):
        group = app.config["groups"].get(group_id)
        if group is None:
            return _error(f"group {group_id} not found", 404)
        return jsonify({"id": group["id"], "name": group["name"],
                        "subject": group["subject"],
                        "max_members": group["max_members"],
                        "members": list(group["members"].values()),
                        "sessions": list(group["sessions"].values())})

    @app.route("/groups/<int:group_id>", methods=["DELETE"])
    def delete_group(group_id):
        if group_id not in app.config["groups"]:
            return _error(f"group {group_id} not found", 404)
        del app.config["groups"][group_id]
        return jsonify({"message": f"group {group_id} deleted"})

    @app.route("/groups/<int:group_id>/members", methods=["POST"])
    def join_group(group_id):
        group = app.config["groups"].get(group_id)
        if group is None:
            return _error(f"group {group_id} not found", 404)
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        email = data.get("email")
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        if not isinstance(email, str) or "@" not in email or "." not in email:
            return _error("email is required and must be a valid email address", 400)
        email = email.strip().lower()
        if any(m["email"] == email for m in group["members"].values()):
            return _error(f"{email} is already a member of group {group_id}", 409)
        if len(group["members"]) >= group["max_members"]:
            return _error(f"group {group_id} is full "
                           f"({group['max_members']} members max)", 409)
        mid = next_id("member")
        member = {"id": mid, "name": name.strip(), "email": email}
        group["members"][mid] = member
        return jsonify(member), 201

    @app.route("/groups/<int:group_id>/members/<int:member_id>",
               methods=["DELETE"])
    def leave_group(group_id, member_id):
        group = app.config["groups"].get(group_id)
        if group is None:
            return _error(f"group {group_id} not found", 404)
        if member_id not in group["members"]:
            return _error(f"member {member_id} not found in group {group_id}", 404)
        del group["members"][member_id]
        return jsonify({"message": f"member {member_id} left group {group_id}"})

    @app.route("/groups/<int:group_id>/sessions", methods=["POST"])
    def schedule_session(group_id):
        group = app.config["groups"].get(group_id)
        if group is None:
            return _error(f"group {group_id} not found", 404)
        data = request.get_json(silent=True) or {}
        topic = data.get("topic")
        date = data.get("date")
        start_time = data.get("start_time")
        duration = data.get("duration_minutes", 60)
        if not isinstance(topic, str) or not topic.strip():
            return _error("topic is required and must be a non-empty string", 400)
        if not _valid_date(date):
            return _error("date is required (YYYY-MM-DD)", 400)
        if not _valid_time(start_time):
            return _error("start_time is required (HH:MM, 24-hour)", 400)
        if not isinstance(duration, int) or isinstance(duration, bool) \
                or duration <= 0:
            return _error("duration_minutes must be a positive integer", 400)
        for s in group["sessions"].values():
            if s["date"] == date and s["start_time"] == start_time:
                return _error(f"a session is already scheduled at "
                              f"{start_time} on {date}", 409)
        sid = next_id("session")
        session = {"id": sid, "topic": topic.strip(), "date": date,
                   "start_time": start_time, "duration_minutes": duration}
        group["sessions"][sid] = session
        return jsonify(session), 201

    @app.route("/groups/<int:group_id>/sessions", methods=["GET"])
    def list_sessions(group_id):
        group = app.config["groups"].get(group_id)
        if group is None:
            return _error(f"group {group_id} not found", 404)
        sessions = sorted(group["sessions"].values(),
                          key=lambda s: (s["date"], s["start_time"]))
        return jsonify(sessions)

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
