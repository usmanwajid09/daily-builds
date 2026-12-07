"""REST hostel API built with Flask.

In-memory store, fresh for each app instance. Endpoints:
- POST/GET /rooms, GET /rooms/<id>,
  GET /rooms/<id>/availability?check_in=&check_out=
- POST/GET /bookings, GET /bookings/<id>
- POST /bookings/<id>/check-in, /check-out, /cancel
- GET /occupancy?date=YYYY-MM-DD
A bed cannot be double-booked for overlapping dates (409). Stays are
half-open [check_in, check_out), so checkout day can be re-booked.
"""
from datetime import datetime

from flask import Flask, jsonify, request


def create_app():
    app = Flask(__name__)
    app.config.update(ROOMS={}, BOOKINGS={}, NEXT_ROOM_ID=1, NEXT_BOOKING_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def parse_date(v):
        if not isinstance(v, str):
            return None
        try:
            return datetime.strptime(v, "%Y-%m-%d").date()
        except ValueError:
            return None

    def lookup(store, key, label):
        obj = app.config[store].get(key)
        return (obj, None) if obj else (None, err(f"{label} {key} not found", 404))

    def room_view(room):
        return {**room, "beds": [{"bed_number": n} for n in range(1, room["bed_count"] + 1)]}

    def overlaps(booking, check_in, check_out):
        return (booking["status"] in ("booked", "checked_in")
                and parse_date(booking["check_in"]) < check_out
                and check_in < parse_date(booking["check_out"]))

    @app.post("/rooms")
    def create_room():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        number = data.get("room_number")
        if not isinstance(number, str) or not number.strip():
            return err("room_number is required and must be a non-empty string", 400)
        number = number.strip()
        if any(r["room_number"].lower() == number.lower() for r in app.config["ROOMS"].values()):
            return err(f"room '{number}' already exists", 409)
        beds = data.get("beds")
        if not isinstance(beds, int) or isinstance(beds, bool) or beds <= 0:
            return err("beds is required and must be a positive integer", 400)
        price = data.get("price_per_night")
        if not isinstance(price, (int, float)) or isinstance(price, bool) or price <= 0:
            return err("price_per_night is required and must be a positive number", 400)
        rid = app.config["NEXT_ROOM_ID"]
        app.config["NEXT_ROOM_ID"] += 1
        room = {"id": rid, "room_number": number, "bed_count": beds,
                "price_per_night": price}
        app.config["ROOMS"][rid] = room
        return jsonify(room_view(room)), 201

    @app.get("/rooms")
    def list_rooms():
        return jsonify([room_view(r) for r in
                        sorted(app.config["ROOMS"].values(), key=lambda x: x["id"])])

    @app.get("/rooms/<int:room_id>")
    def fetch_room(room_id):
        room, e = lookup("ROOMS", room_id, "room")
        return e if e else jsonify(room_view(room))

    @app.get("/rooms/<int:room_id>/availability")
    def availability(room_id):
        room, e = lookup("ROOMS", room_id, "room")
        if e:
            return e
        check_in = parse_date(request.args.get("check_in"))
        check_out = parse_date(request.args.get("check_out"))
        if check_in is None or check_out is None:
            return err("check_in and check_out query parameters are required (YYYY-MM-DD)", 400)
        if check_out <= check_in:
            return err("check_out must be after check_in", 400)
        taken = {b["bed_number"] for b in app.config["BOOKINGS"].values()
                 if b["room_id"] == room_id and overlaps(b, check_in, check_out)}
        free = [n for n in range(1, room["bed_count"] + 1) if n not in taken]
        return jsonify({"room_id": room_id, "check_in": str(check_in),
                        "check_out": str(check_out), "available_beds": free})

    @app.post("/bookings")
    def create_booking():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        guest = data.get("guest_name")
        if not isinstance(guest, str) or not guest.strip():
            return err("guest_name is required and must be a non-empty string", 400)
        room_id = data.get("room_id")
        if not isinstance(room_id, int) or isinstance(room_id, bool):
            return err("room_id is required and must be an integer", 400)
        room, e = lookup("ROOMS", room_id, "room")
        if e:
            return e
        bed = data.get("bed_number")
        if not isinstance(bed, int) or isinstance(bed, bool) or not 1 <= bed <= room["bed_count"]:
            return err(f"bed_number must be an integer between 1 and {room['bed_count']}", 400)
        check_in, check_out = parse_date(data.get("check_in")), parse_date(data.get("check_out"))
        if check_in is None or check_out is None:
            return err("check_in and check_out are required (YYYY-MM-DD)", 400)
        if check_out <= check_in:
            return err("check_out must be after check_in", 400)
        for booking in app.config["BOOKINGS"].values():
            if booking["room_id"] == room_id and booking["bed_number"] == bed \
                    and overlaps(booking, check_in, check_out):
                return err("bed is already booked for overlapping dates", 409)
        nights = (check_out - check_in).days
        bid = app.config["NEXT_BOOKING_ID"]
        app.config["NEXT_BOOKING_ID"] += 1
        booking = {"id": bid, "guest_name": guest.strip(), "room_id": room_id,
                   "bed_number": bed, "check_in": str(check_in),
                   "check_out": str(check_out), "nights": nights,
                   "total_price": float(round(nights * room["price_per_night"], 2)),
                   "status": "booked"}
        app.config["BOOKINGS"][bid] = booking
        return jsonify(booking), 201

    @app.get("/bookings")
    def list_bookings():
        bookings = sorted(app.config["BOOKINGS"].values(), key=lambda x: x["id"])
        raw = request.args.get("room_id")
        if raw is not None:
            try:
                bookings = [b for b in bookings if b["room_id"] == int(raw)]
            except ValueError:
                return err("room_id must be an integer", 400)
        status = request.args.get("status")
        if status is not None:
            if status not in ("booked", "checked_in", "checked_out", "cancelled"):
                return err("status must be booked, checked_in, checked_out or cancelled", 400)
            bookings = [b for b in bookings if b["status"] == status]
        return jsonify(bookings)

    @app.get("/bookings/<int:booking_id>")
    def fetch_booking(booking_id):
        booking, e = lookup("BOOKINGS", booking_id, "booking")
        return e if e else jsonify(booking)

    def transition(booking_id, allowed, target):
        booking, e = lookup("BOOKINGS", booking_id, "booking")
        if e:
            return e
        if booking["status"] != allowed:
            return err(f"booking in status '{booking['status']}' cannot move to '{target}'", 409)
        booking["status"] = target
        return jsonify(booking)

    @app.post("/bookings/<int:booking_id>/check-in")
    def check_in(booking_id):
        return transition(booking_id, "booked", "checked_in")

    @app.post("/bookings/<int:booking_id>/check-out")
    def check_out(booking_id):
        return transition(booking_id, "checked_in", "checked_out")

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel(booking_id):
        return transition(booking_id, "booked", "cancelled")

    @app.get("/occupancy")
    def occupancy():
        day = parse_date(request.args.get("date"))
        if day is None:
            return err("date query parameter is required (YYYY-MM-DD)", 400)
        total = sum(r["bed_count"] for r in app.config["ROOMS"].values())
        occupied = sum(1 for b in app.config["BOOKINGS"].values()
                       if b["status"] in ("booked", "checked_in")
                       and parse_date(b["check_in"]) <= day < parse_date(b["check_out"]))
        return jsonify({"date": str(day), "total_beds": total,
                        "occupied_beds": occupied, "available_beds": total - occupied,
                        "occupancy_percent": round(occupied / total * 100, 1) if total else 0.0})

    return app
