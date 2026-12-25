"""Diving school API: courses, guided dives, gear rental, bookings (Flask).

Courses and guided dives each carry a maximum depth, a price, a
capacity and a minimum certification.  A booking is only accepted
when the diver's certification both meets that minimum *and* legally
covers the depth (an Open Water diver is limited to 18 m even on a
dive whose minimum certification is lower).  Gear (BCDs, regulators,
wetsuits...) is rented from a finite stock: a booking that asks for
more than is on the shelf is rejected with 409 and nothing is
decremented, because every check runs before any stock moves.
Cancelling a booking returns its gear.

Certification ladder (level, depth limit in metres):
``none`` (discover scuba, 12), ``open_water`` (18), ``advanced``
(30), ``rescue`` (40), ``divemaster`` (40), ``instructor`` (40).
No recreational activity may exceed 40 m.

Errors are JSON ``{"error": ...}``: 400 for malformed input, 404 for
unknown ids/routes, 409 for conflicts (duplicate names, full
activity, insufficient certification/depth rating, gear shortage,
double booking, double cancellation).
"""

import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MAX_DEPTH_M = 40.0
CERTIFICATIONS = {          # name -> (level, max depth in metres)
    "none": (0, 12.0),
    "open_water": (1, 18.0),
    "advanced": (2, 30.0),
    "rescue": (3, 40.0),
    "divemaster": (4, 40.0),
    "instructor": (5, 40.0),
}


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
    courses, dives, gear, bookings = {}, {}, {}, {}
    counters = {"course": 0, "dive": 0, "gear": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    @app.errorhandler(404)
    def not_found(_):
        return err("not found", 404)

    # -- shared activity (course / dive) validation ------------------
    def validate_activity(data, name_field, store, needs_date):
        """Return (fields, error_response); exactly one is not None."""
        name = data.get(name_field)
        if not isinstance(name, str) or not name.strip():
            return None, err(f"{name_field} is required", 400)
        depth = data.get("max_depth_m")
        if not _is_num(depth) or not 0 < depth <= MAX_DEPTH_M:
            return None, err(
                f"max_depth_m must be in (0, {MAX_DEPTH_M:g}]", 400)
        price = data.get("price")
        if not _is_num(price) or price <= 0:
            return None, err("price must be positive", 400)
        capacity = data.get("capacity", 8)
        if not _is_int(capacity) or capacity <= 0:
            return None, err("capacity must be a positive integer", 400)
        required = data.get("required_certification", "none")
        if required not in CERTIFICATIONS:
            return None, err(
                f"required_certification must be one of "
                f"{sorted(CERTIFICATIONS)}", 400)
        dive_date = data.get("date")
        if needs_date and not _valid_date(dive_date):
            return None, err("date must be YYYY-MM-DD", 400)
        if any(item[name_field].lower() == name.strip().lower()
               for item in store.values()):
            return None, err(f"{name_field} already exists", 409)
        fields = {name_field: name.strip(), "max_depth_m": float(depth),
                  "price": round(float(price), 2), "capacity": capacity,
                  "required_certification": required}
        if needs_date:
            fields["date"] = dive_date
        return fields, None

    def booked_count(kind, activity_id):
        return sum(1 for b in bookings.values()
                   if b["status"] == "confirmed"
                   and b[kind] == activity_id)

    def with_availability(kind, item):
        taken = booked_count(kind, item["id"])
        return {**item, "booked": taken,
                "spots_left": item["capacity"] - taken}

    # -- courses ------------------------------------------------------
    @app.post("/courses")
    def create_course():
        data = request.get_json(silent=True) or {}
        fields, error = validate_activity(data, "name", courses, False)
        if error:
            return error
        counters["course"] += 1
        course = {"id": counters["course"], **fields}
        courses[course["id"]] = course
        return jsonify(with_availability("course_id", course)), 201

    @app.get("/courses")
    def list_courses():
        return jsonify({"courses": [with_availability("course_id", c)
                                     for c in courses.values()]})

    @app.get("/courses/<int:course_id>")
    def get_course(course_id):
        if course_id not in courses:
            return err("course not found", 404)
        return jsonify(with_availability("course_id", courses[course_id]))

    # -- guided dives -------------------------------------------------
    @app.post("/dives")
    def create_dive():
        data = request.get_json(silent=True) or {}
        fields, error = validate_activity(data, "site", dives, True)
        if error:
            return error
        counters["dive"] += 1
        dive = {"id": counters["dive"], **fields}
        dives[dive["id"]] = dive
        return jsonify(with_availability("dive_id", dive)), 201

    @app.get("/dives")
    def list_dives():
        return jsonify({"dives": [with_availability("dive_id", d)
                                   for d in dives.values()]})

    @app.get("/dives/<int:dive_id>")
    def get_dive(dive_id):
        if dive_id not in dives:
            return err("dive not found", 404)
        return jsonify(with_availability("dive_id", dives[dive_id]))

    # -- gear ---------------------------------------------------------
    @app.post("/gear")
    def create_gear():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("name"), str) or not data["name"].strip():
            return err("name is required", 400)
        price = data.get("rental_price")
        if not _is_num(price) or price <= 0:
            return err("rental_price must be positive", 400)
        stock = data.get("stock", 0)
        if not _is_int(stock) or stock < 0:
            return err("stock must be a non-negative integer", 400)
        if any(g["name"].lower() == data["name"].strip().lower()
               for g in gear.values()):
            return err("gear already exists", 409)
        counters["gear"] += 1
        item = {"id": counters["gear"], "name": data["name"].strip(),
                "rental_price": round(float(price), 2), "stock": stock}
        gear[item["id"]] = item
        return jsonify(item), 201

    @app.get("/gear")
    def list_gear():
        return jsonify({"gear": list(gear.values())})

    @app.get("/gear/<int:gear_id>")
    def get_gear(gear_id):
        if gear_id not in gear:
            return err("gear not found", 404)
        return jsonify(gear[gear_id])

    # -- bookings -----------------------------------------------------
    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("customer"), str) \
                or not data["customer"].strip():
            return err("customer is required", 400)
        customer = data["customer"].strip()
        certification = data.get("certification", "none")
        if certification not in CERTIFICATIONS:
            return err(f"certification must be one of "
                       f"{sorted(CERTIFICATIONS)}", 400)
        course_id, dive_id = data.get("course_id"), data.get("dive_id")
        if (course_id is None) == (dive_id is None):
            return err("give exactly one of course_id or dive_id", 400)
        if course_id is not None:
            if not _is_int(course_id):
                return err("course_id must be an integer", 400)
            if course_id not in courses:
                return err("course not found", 404)
            activity, kind = courses[course_id], "course_id"
        else:
            if not _is_int(dive_id):
                return err("dive_id must be an integer", 400)
            if dive_id not in dives:
                return err("dive not found", 404)
            activity, kind = dives[dive_id], "dive_id"

        level, depth_limit = CERTIFICATIONS[certification]
        required_level = CERTIFICATIONS[activity["required_certification"]][0]
        if level < required_level:
            return err(
                f"{certification} divers cannot book this: it requires "
                f"{activity['required_certification']} or higher", 409)
        if activity["max_depth_m"] > depth_limit:
            return err(
                f"{certification} certification is limited to "
                f"{depth_limit:g} m but this goes to "
                f"{activity['max_depth_m']:g} m", 409)
        if any(b["status"] == "confirmed"
               and b["customer"].lower() == customer.lower()
               and b[kind] == activity["id"] for b in bookings.values()):
            return err("customer already booked on this activity", 409)
        if booked_count(kind, activity["id"]) >= activity["capacity"]:
            return err("activity is fully booked", 409)

        wanted = {}
        gear_items = data.get("gear", [])
        if not isinstance(gear_items, list):
            return err("gear must be a list", 400)
        for entry in gear_items:
            if not isinstance(entry, dict) or not _is_int(entry.get("gear_id")):
                return err("each gear entry needs a gear_id", 400)
            quantity = entry.get("quantity", 1)
            if not _is_int(quantity) or quantity <= 0:
                return err("quantity must be a positive integer", 400)
            if entry["gear_id"] not in gear:
                return err("gear not found", 404)
            wanted[entry["gear_id"]] = wanted.get(entry["gear_id"], 0) + quantity
        for gear_id, quantity in wanted.items():
            if quantity > gear[gear_id]["stock"]:
                return err(
                    f"not enough {gear[gear_id]['name']} in stock: "
                    f"{gear[gear_id]['stock']} left", 409)

        # All checks passed: now move stock and record the booking.
        lines, gear_total = [], 0.0
        for gear_id, quantity in wanted.items():
            item = gear[gear_id]
            item["stock"] -= quantity
            line_total = round(item["rental_price"] * quantity, 2)
            gear_total += line_total
            lines.append({"gear_id": gear_id, "name": item["name"],
                          "quantity": quantity,
                          "rental_price": item["rental_price"],
                          "line_total": line_total})
        counters["booking"] += 1
        booking = {
            "id": counters["booking"], "customer": customer,
            "certification": certification,
            "course_id": course_id, "dive_id": dive_id,
            "gear": lines,
            "activity_price": activity["price"],
            "gear_total": round(gear_total, 2),
            "total": round(activity["price"] + gear_total, 2),
            "status": "confirmed",
        }
        bookings[booking["id"]] = booking
        return jsonify(booking), 201

    @app.get("/bookings")
    def list_bookings():
        return jsonify({"bookings": list(bookings.values())})

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        if booking_id not in bookings:
            return err("booking not found", 404)
        return jsonify(bookings[booking_id])

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        if booking_id not in bookings:
            return err("booking not found", 404)
        booking = bookings[booking_id]
        if booking["status"] == "cancelled":
            return err("booking already cancelled", 409)
        for line in booking["gear"]:
            gear[line["gear_id"]]["stock"] += line["quantity"]
        booking["status"] = "cancelled"
        return jsonify(booking)

    @app.get("/summary")
    def summary():
        confirmed = [b for b in bookings.values()
                     if b["status"] == "confirmed"]
        return jsonify({
            "courses": len(courses),
            "dives": len(dives),
            "bookings": len(confirmed),
            "cancelled_bookings": len(bookings) - len(confirmed),
            "gear_items_rented": sum(line["quantity"] for b in confirmed
                                     for line in b["gear"]),
            "gear_in_stock": sum(g["stock"] for g in gear.values()),
            "revenue": round(sum(b["total"] for b in confirmed), 2),
            "activity_revenue": round(
                sum(b["activity_price"] for b in confirmed), 2),
            "gear_revenue": round(sum(b["gear_total"] for b in confirmed), 2),
        })

    return app
