"""Gym classes API (Flask, in-memory) with capacity and a waitlist.

Booking a full class waitlists the member; cancelling a booked spot
promotes the first waitlisted member. Endpoints: POST/GET /classes
(?instructor=&day=), GET /classes/<id>, POST /classes/<id>/book,
POST /classes/<id>/cancel, GET /classes/<id>/roster.
"""
from flask import Flask, jsonify, request

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def create_app():
    app = Flask(__name__)
    app.config.update(CLASSES={}, NEXT_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def public(cls):
        return {"id": cls["id"], "name": cls["name"], "instructor": cls["instructor"],
                "day": cls["day"], "time": cls["time"], "capacity": cls["capacity"],
                "booked": list(cls["booked"]), "waitlist": list(cls["waitlist"]),
                "spots_left": cls["capacity"] - len(cls["booked"])}

    def get_class(class_id):
        cls = app.config["CLASSES"].get(class_id)
        return (cls, None) if cls else (None, err(f"class {class_id} not found", 404))

    def member_name(data):
        if data is None:
            return None, err("request body must be a JSON object", 400)
        name = data.get("member_name")
        if not isinstance(name, str) or not name.strip():
            return None, err("member_name is required and must be a non-empty string", 400)
        return name.strip(), None

    @app.post("/classes")
    def create_class():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        for field in ("name", "instructor", "time"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required and must be a non-empty string", 400)
        day = str(data.get("day", "")).lower()
        if day not in DAYS:
            return err(f"day must be one of {DAYS}", 400)
        capacity = data.get("capacity")
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
            return err("capacity is required and must be a positive integer", 400)
        class_id = app.config["NEXT_ID"]
        app.config["NEXT_ID"] += 1
        cls = {"id": class_id, "name": data["name"].strip(),
               "instructor": data["instructor"].strip(), "day": day,
               "time": data["time"].strip(), "capacity": capacity,
               "booked": [], "waitlist": []}
        app.config["CLASSES"][class_id] = cls
        return jsonify(public(cls)), 201

    @app.get("/classes")
    def list_classes():
        classes = sorted(app.config["CLASSES"].values(), key=lambda c: c["id"])
        day = request.args.get("day")
        if day is not None:
            if day.lower() not in DAYS:
                return err(f"day must be one of {DAYS}", 400)
            classes = [c for c in classes if c["day"] == day.lower()]
        instructor = request.args.get("instructor")
        if instructor:
            classes = [c for c in classes if instructor.lower() in c["instructor"].lower()]
        return jsonify([public(c) for c in classes])

    @app.get("/classes/<int:class_id>")
    def fetch_class(class_id):
        cls, failure = get_class(class_id)
        return failure or jsonify(public(cls))

    @app.post("/classes/<int:class_id>/book")
    def book(class_id):
        cls, failure = get_class(class_id)
        if failure:
            return failure
        name, failure = member_name(body())
        if failure:
            return failure
        if any(name.lower() == m.lower() for m in cls["booked"] + cls["waitlist"]):
            return err(f"{name} is already booked or waitlisted for this class", 409)
        if len(cls["booked"]) < cls["capacity"]:
            cls["booked"].append(name)
            return jsonify({"member_name": name, "status": "booked",
                            "spots_left": cls["capacity"] - len(cls["booked"])}), 201
        cls["waitlist"].append(name)
        return jsonify({"member_name": name, "status": "waitlisted",
                        "waitlist_position": len(cls["waitlist"])}), 201

    @app.post("/classes/<int:class_id>/cancel")
    def cancel(class_id):
        cls, failure = get_class(class_id)
        if failure:
            return failure
        name, failure = member_name(body())
        if failure:
            return failure
        promoted = None
        for lst in (cls["booked"], cls["waitlist"]):
            match = next((m for m in lst if m.lower() == name.lower()), None)
            if match:
                was_booked = lst is cls["booked"]
                lst.remove(match)
                if was_booked and cls["waitlist"]:
                    promoted = cls["waitlist"].pop(0)
                    cls["booked"].append(promoted)
                return jsonify({"member_name": match, "status": "cancelled",
                                "promoted": promoted})
        return err(f"{name} has no booking for this class", 404)

    @app.get("/classes/<int:class_id>/roster")
    def roster(class_id):
        cls, failure = get_class(class_id)
        if failure:
            return failure
        return jsonify({"class_id": cls["id"], "name": cls["name"],
                        "booked": list(cls["booked"]), "waitlist": list(cls["waitlist"]),
                        "spots_left": cls["capacity"] - len(cls["booked"])})

    return app
