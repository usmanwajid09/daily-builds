"""Childcare API (Flask, in-memory): enrolment with waitlists.

Children aged 0-5 are placed in an age-group room (infant 0-1,
toddler 2-3, preschool 4-5), each with its own capacity. When a
room is full the child is waitlisted; withdrawing an enrolled
child promotes the longest-waiting child in that room.

Endpoints: POST/GET /children (?status=&age_group=),
GET /children/<id>, POST /children/<id>/withdraw, GET /roster,
GET /waitlist, GET /summary.
"""
from flask import Flask, jsonify, request

AGE_GROUPS = {"infant": (0, 1), "toddler": (2, 3), "preschool": (4, 5)}
DEFAULT_CAPACITIES = {"infant": 4, "toddler": 6, "preschool": 8}
STATUSES = ("enrolled", "waitlisted", "withdrawn")


def age_group_for(age):
    """Return the age-group room for an age in years, or None."""
    if not isinstance(age, int) or isinstance(age, bool):
        return None
    for group, (low, high) in AGE_GROUPS.items():
        if low <= age <= high:
            return group
    return None


def create_app(capacities=None):
    caps = dict(DEFAULT_CAPACITIES)
    if capacities is not None:
        if not isinstance(capacities, dict):
            raise ValueError("capacities must be a dict of age group to capacity")
        for group, capacity in capacities.items():
            if group not in AGE_GROUPS:
                raise ValueError(f"unknown age group '{group}'")
            if (not isinstance(capacity, int) or isinstance(capacity, bool)
                    or capacity < 0):
                raise ValueError("capacities must be non-negative integers")
            caps[group] = capacity

    app = Flask(__name__)
    app.config.update(CHILDREN={}, NEXT_CHILD_ID=1, CAPACITIES=caps)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def get_child(cid):
        item = app.config["CHILDREN"].get(cid)
        return (item, None) if item else (None, err(f"child {cid} not found", 404))

    def enrolled_count(group):
        return sum(1 for c in app.config["CHILDREN"].values()
                   if c["age_group"] == group and c["status"] == "enrolled")

    @app.post("/children")
    def register_child():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        for field in ("name", "guardian_name"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required and must be a "
                           "non-empty string", 400)
        age = data.get("age")
        group = age_group_for(age)
        if group is None:
            return err("age is required and must be an integer "
                       "between 0 and 5", 400)
        name = data["name"].strip()
        guardian = data["guardian_name"].strip()
        if any(c["name"].lower() == name.lower()
               and c["guardian_name"].lower() == guardian.lower()
               and c["status"] != "withdrawn"
               for c in app.config["CHILDREN"].values()):
            return err(f"'{name}' is already registered", 409)
        cid = app.config["NEXT_CHILD_ID"]
        app.config["NEXT_CHILD_ID"] += 1
        status = ("enrolled" if enrolled_count(group) < caps[group]
                  else "waitlisted")
        child = {"id": cid, "name": name, "age": age, "age_group": group,
                 "guardian_name": guardian, "status": status}
        app.config["CHILDREN"][cid] = child
        return jsonify(dict(child)), 201

    @app.get("/children")
    def list_children():
        items = sorted(app.config["CHILDREN"].values(), key=lambda c: c["id"])
        status = request.args.get("status")
        if status is not None:
            if status not in STATUSES:
                return err(f"status must be one of {list(STATUSES)}", 400)
            items = [c for c in items if c["status"] == status]
        group = request.args.get("age_group")
        if group is not None:
            if group not in AGE_GROUPS:
                return err(f"age_group must be one of {sorted(AGE_GROUPS)}", 400)
            items = [c for c in items if c["age_group"] == group]
        return jsonify([dict(c) for c in items])

    @app.get("/children/<int:child_id>")
    def fetch_child(child_id):
        child, failure = get_child(child_id)
        return failure or jsonify(dict(child))

    @app.post("/children/<int:child_id>/withdraw")
    def withdraw_child(child_id):
        child, failure = get_child(child_id)
        if failure:
            return failure
        if child["status"] == "withdrawn":
            return err("child has already been withdrawn", 409)
        was_enrolled = child["status"] == "enrolled"
        child["status"] = "withdrawn"
        promoted = None
        if was_enrolled:
            waiting = [c for c in sorted(app.config["CHILDREN"].values(),
                                         key=lambda c: c["id"])
                       if c["age_group"] == child["age_group"]
                       and c["status"] == "waitlisted"]
            if waiting:
                promoted = waiting[0]
                promoted["status"] = "enrolled"
        return jsonify({**child,
                        "promoted": dict(promoted) if promoted else None})

    @app.get("/roster")
    def roster():
        children = sorted(app.config["CHILDREN"].values(),
                          key=lambda c: c["id"])
        return jsonify({group: [dict(c) for c in children
                                if c["age_group"] == group
                                and c["status"] == "enrolled"]
                        for group in AGE_GROUPS})

    @app.get("/waitlist")
    def waitlist():
        return jsonify([dict(c) for c in sorted(
            app.config["CHILDREN"].values(), key=lambda c: c["id"])
            if c["status"] == "waitlisted"])

    @app.get("/summary")
    def summary():
        children = list(app.config["CHILDREN"].values())
        return jsonify({
            "capacities": dict(caps),
            "enrolled": {group: enrolled_count(group) for group in AGE_GROUPS},
            "waitlisted": {group: sum(
                1 for c in children if c["age_group"] == group
                and c["status"] == "waitlisted") for group in AGE_GROUPS},
            "total_enrolled": sum(1 for c in children
                                  if c["status"] == "enrolled"),
            "total_waitlisted": sum(1 for c in children
                                    if c["status"] == "waitlisted"),
        })

    return app
