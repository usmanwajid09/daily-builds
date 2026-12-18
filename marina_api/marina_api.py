"""Marina API: berths with boat-length limits, mooring bookings, fees."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _parse_date(v):
    if not isinstance(v, str) or not DATE_RE.match(v):
        return None
    try:
        return date.fromisoformat(v)
    except ValueError:
        return None


def create_app():
    app = Flask(__name__)
    berths, bookings = {}, {}
    counters = {"berth": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def berth_view(b):
        active = [x for x in bookings.values()
                  if x["berth_id"] == b["id"] and x["status"] == "confirmed"]
        return {**b, "active_bookings": len(active),
                "nights_booked": sum(x["nights"] for x in active)}

    @app.post("/berths")
    def create_berth():
        data = request.get_json(silent=True) or {}
        code = data.get("code")
        if not isinstance(code, str) or not code.strip():
            return err("code is required", 400)
        if any(b["code"].lower() == code.strip().lower() for b in berths.values()):
            return err("a berth with that code already exists", 409)
        max_len = data.get("max_length_m")
        if not _is_num(max_len) or not 3 <= max_len <= 100:
            return err("max_length_m must be 3-100", 400)
        price = data.get("price_per_night")
        if not _is_num(price) or price <= 0:
            return err("price_per_night must be positive", 400)
        counters["berth"] += 1
        berth = {"id": counters["berth"], "code": code.strip(),
                 "max_length_m": float(max_len),
                 "price_per_night": round(float(price), 2),
                 "pontoon": data.get("pontoon", "A")}
        berths[berth["id"]] = berth
        return jsonify(berth_view(berth)), 201

    @app.get("/berths")
    def list_berths():
        items = list(berths.values())
        min_len = request.args.get("min_length_m", type=float)
        if min_len is not None:
            items = [b for b in items if b["max_length_m"] >= min_len]
        return jsonify({"berths": [berth_view(b) for b in items]})

    @app.get("/berths/<int:berth_id>")
    def get_berth(berth_id):
        berth = berths.get(berth_id)
        if not berth:
            return err("berth not found", 404)
        return jsonify(berth_view(berth))

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        berth_id = data.get("berth_id")
        if not _is_int(berth_id):
            return err("berth_id must be an integer", 400)
        berth = berths.get(berth_id)
        if not berth:
            return err("berth not found", 404)
        boat = data.get("boat_name")
        if not isinstance(boat, str) or not boat.strip():
            return err("boat_name is required", 400)
        length = data.get("boat_length_m")
        if not _is_num(length) or length <= 0:
            return err("boat_length_m must be positive", 400)
        if length > berth["max_length_m"]:
            return err("boat is too long for this berth", 400)
        check_in, check_out = _parse_date(data.get("check_in")), _parse_date(data.get("check_out"))
        if check_in is None or check_out is None:
            return err("check_in and check_out must be YYYY-MM-DD", 400)
        nights = (check_out - check_in).days
        if nights < 1:
            return err("check_out must be after check_in", 400)
        if nights > 365:
            return err("bookings are limited to 365 nights", 400)
        for b in bookings.values():
            if (b["berth_id"] == berth_id and b["status"] == "confirmed"
                    and data["check_in"] < b["check_out"]
                    and b["check_in"] < data["check_out"]):
                return err("berth is already booked for part of that range", 409)
        counters["booking"] += 1
        booking = {"id": counters["booking"], "berth_id": berth_id,
                   "boat_name": boat.strip(), "boat_length_m": float(length),
                   "owner": data.get("owner", ""), "check_in": data["check_in"],
                   "check_out": data["check_out"], "nights": nights,
                   "total": round(berth["price_per_night"] * nights, 2),
                   "status": "confirmed"}
        bookings[booking["id"]] = booking
        return jsonify(booking), 201

    @app.get("/bookings")
    def list_bookings():
        items = list(bookings.values())
        berth_id = request.args.get("berth_id", type=int)
        if berth_id is not None:
            items = [b for b in items if b["berth_id"] == berth_id]
        items.sort(key=lambda b: (b["check_in"], b["berth_id"]))
        return jsonify({"bookings": items})

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        booking = bookings.get(booking_id)
        if not booking:
            return err("booking not found", 404)
        return jsonify(booking)

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        booking = bookings.get(booking_id)
        if not booking:
            return err("booking not found", 404)
        if booking["status"] == "cancelled":
            return err("booking already cancelled", 409)
        booking["status"] = "cancelled"
        return jsonify(booking)

    @app.get("/revenue")
    def revenue():
        confirmed = [b for b in bookings.values() if b["status"] == "confirmed"]
        by_berth = {str(b["id"]): round(sum(x["total"] for x in confirmed
                                            if x["berth_id"] == b["id"]), 2)
                    for b in berths.values()}
        return jsonify({"total_revenue": round(sum(b["total"] for b in confirmed), 2),
                        "bookings": len(confirmed),
                        "nights_sold": sum(b["nights"] for b in confirmed),
                        "by_berth": by_berth})

    return app
