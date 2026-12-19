"""Surf school API: daylight lessons, minimum age, wetsuit hire, revenue."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
LEVELS = {"beginner", "intermediate", "advanced"}
WETSUIT_PRICE = 8.0


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _valid_date(v):
    if not isinstance(v, str) or not DATE_RE.match(v):
        return False
    try:
        date.fromisoformat(v)
        return True
    except ValueError:
        return False


def create_app():
    app = Flask(__name__)
    lessons, bookings = {}, {}
    counters = {"lesson": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def taken(lid):
        return sum(b["seats"] for b in bookings.values()
                   if b["lesson_id"] == lid and b["status"] == "confirmed")

    def view(lesson):
        t = taken(lesson["id"])
        return {**lesson, "seats_taken": t, "seats_left": lesson["capacity"] - t}

    @app.post("/lessons")
    def create_lesson():
        data = request.get_json(silent=True) or {}
        for field in ("title", "instructor"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required", 400)
        if not _valid_date(data.get("date")):
            return err("date must be YYYY-MM-DD", 400)
        start, dur = data.get("start_hour"), data.get("duration_hours")
        if not _is_int(start) or not _is_int(dur) or not 1 <= dur <= 6:
            return err("start_hour and duration_hours (1-6) are required", 400)
        if start < 6 or start + dur > 19:
            return err("lessons run in daylight, 06:00-19:00", 400)
        capacity = data.get("capacity")
        if not _is_int(capacity) or not 1 <= capacity <= 20:
            return err("capacity must be 1-20", 400)
        price = data.get("price")
        if not _is_num(price) or price <= 0:
            return err("price must be positive", 400)
        level = data.get("level", "beginner")
        if level not in LEVELS:
            return err("level must be beginner, intermediate or advanced", 400)
        min_age = data.get("min_age", 8)
        if not _is_int(min_age) or not 4 <= min_age <= 18:
            return err("min_age must be 4-18", 400)
        for lesson in lessons.values():
            if (lesson["instructor"].lower() == data["instructor"].strip().lower()
                    and lesson["date"] == data["date"]
                    and start < lesson["start_hour"] + lesson["duration_hours"]
                    and lesson["start_hour"] < start + dur):
                return err("instructor already teaching then", 409)
        counters["lesson"] += 1
        lesson = {"id": counters["lesson"], "title": data["title"].strip(),
                  "instructor": data["instructor"].strip(), "date": data["date"],
                  "start_hour": start, "duration_hours": dur,
                  "capacity": capacity, "price": round(float(price), 2),
                  "level": level, "min_age": min_age,
                  "board_included": bool(data.get("board_included", True))}
        lessons[lesson["id"]] = lesson
        return jsonify(view(lesson)), 201

    @app.get("/lessons")
    def list_lessons():
        items = list(lessons.values())
        for key in ("instructor", "date", "level"):
            val = request.args.get(key)
            if val is not None:
                items = [x for x in items if str(x[key]).lower() == val.lower()]
        items.sort(key=lambda x: (x["date"], x["start_hour"]))
        return jsonify({"lessons": [view(x) for x in items]})

    @app.get("/lessons/<int:lesson_id>")
    def get_lesson(lesson_id):
        lesson = lessons.get(lesson_id)
        return jsonify(view(lesson)) if lesson else err("lesson not found", 404)

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        lid = data.get("lesson_id")
        if not _is_int(lid):
            return err("lesson_id must be an integer", 400)
        lesson = lessons.get(lid)
        if not lesson:
            return err("lesson not found", 404)
        customer = data.get("customer")
        if not isinstance(customer, str) or not customer.strip():
            return err("customer is required", 400)
        seats = data.get("seats", 1)
        if not _is_int(seats) or seats < 1:
            return err("seats must be a positive integer", 400)
        youngest = data.get("youngest_age")
        if not _is_int(youngest) or youngest < 0:
            return err("youngest_age is required", 400)
        if youngest < lesson["min_age"]:
            return err(f"youngest student must be at least {lesson['min_age']}", 400)
        wetsuits = data.get("wetsuit_count", 0)
        if not _is_int(wetsuits) or not 0 <= wetsuits <= seats:
            return err("wetsuit_count must be between 0 and seats", 400)
        if any(b["lesson_id"] == lid and b["status"] == "confirmed"
               and b["customer"].lower() == customer.strip().lower()
               for b in bookings.values()):
            return err("customer already booked on this lesson", 409)
        if seats > lesson["capacity"] - taken(lid):
            return err("lesson is full", 409)
        counters["booking"] += 1
        b = {"id": counters["booking"], "lesson_id": lid,
             "customer": customer.strip(), "seats": seats,
             "youngest_age": youngest, "wetsuit_count": wetsuits,
             "total": round(lesson["price"] * seats + WETSUIT_PRICE * wetsuits, 2),
             "status": "confirmed"}
        bookings[b["id"]] = b
        return jsonify(b), 201

    @app.get("/bookings")
    def list_bookings():
        items = list(bookings.values())
        lid = request.args.get("lesson_id", type=int)
        if lid is not None:
            items = [b for b in items if b["lesson_id"] == lid]
        return jsonify({"bookings": items})

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        b = bookings.get(booking_id)
        return jsonify(b) if b else err("booking not found", 404)

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        b = bookings.get(booking_id)
        if not b:
            return err("booking not found", 404)
        if b["status"] == "cancelled":
            return err("booking already cancelled", 409)
        b["status"] = "cancelled"
        return jsonify(b)

    @app.get("/revenue")
    def revenue():
        conf = [b for b in bookings.values() if b["status"] == "confirmed"]
        return jsonify({
            "total_revenue": round(sum(b["total"] for b in conf), 2),
            "bookings": len(conf),
            "students": sum(b["seats"] for b in conf),
            "wetsuit_rentals": sum(b["wetsuit_count"] for b in conf),
            "by_lesson": {str(x["id"]): round(sum(
                b["total"] for b in conf if b["lesson_id"] == x["id"]), 2)
                for x in lessons.values()}})

    return app
