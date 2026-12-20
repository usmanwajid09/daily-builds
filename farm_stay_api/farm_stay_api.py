"""Farm stay API: cottages booked by the night, no double-booking."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
BREAKFAST_PER_GUEST_NIGHT = 10.0
MAX_NIGHTS = 30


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
    cottages, bookings = {}, {}
    counters = {"cottage": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def view(c):
        conf = [b for b in bookings.values()
                if b["cottage_id"] == c["id"] and b["status"] == "confirmed"]
        return {**c, "confirmed_bookings": len(conf),
                "nights_booked": sum(b["nights"] for b in conf)}

    @app.post("/cottages")
    def create_cottage():
        data = request.get_json(silent=True) or {}
        for field in ("name", "farm"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required", 400)
        capacity = data.get("capacity")
        if not _is_int(capacity) or not 1 <= capacity <= 20:
            return err("capacity must be 1-20", 400)
        bedrooms = data.get("bedrooms", 1)
        if not _is_int(bedrooms) or not 1 <= bedrooms <= 10:
            return err("bedrooms must be 1-10", 400)
        price = data.get("price_per_night")
        if not _is_num(price) or price <= 0:
            return err("price_per_night must be positive", 400)
        pets = data.get("pets_allowed", False)
        if not isinstance(pets, bool):
            return err("pets_allowed must be a boolean", 400)
        if any(c["name"].lower() == data["name"].strip().lower()
               and c["farm"].lower() == data["farm"].strip().lower()
               for c in cottages.values()):
            return err("cottage already exists on this farm", 409)
        counters["cottage"] += 1
        c = {"id": counters["cottage"], "name": data["name"].strip(),
             "farm": data["farm"].strip(), "capacity": capacity,
             "bedrooms": bedrooms, "price_per_night": round(float(price), 2),
             "pets_allowed": pets}
        cottages[c["id"]] = c
        return jsonify(view(c)), 201

    @app.get("/cottages")
    def list_cottages():
        items = list(cottages.values())
        farm = request.args.get("farm")
        if farm is not None:
            items = [c for c in items if c["farm"].lower() == farm.lower()]
        pets = request.args.get("pets_allowed")
        if pets is not None:
            if pets.lower() not in ("true", "false"):
                return err("pets_allowed must be true or false", 400)
            items = [c for c in items if c["pets_allowed"] == (pets.lower() == "true")]
        min_cap = request.args.get("min_capacity", type=int)
        if min_cap is not None:
            items = [c for c in items if c["capacity"] >= min_cap]
        items.sort(key=lambda c: c["price_per_night"])
        return jsonify({"cottages": [view(c) for c in items]})

    @app.get("/cottages/<int:cottage_id>")
    def get_cottage(cottage_id):
        c = cottages.get(cottage_id)
        return jsonify(view(c)) if c else err("cottage not found", 404)

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        cid = data.get("cottage_id")
        if not _is_int(cid):
            return err("cottage_id must be an integer", 400)
        c = cottages.get(cid)
        if not c:
            return err("cottage not found", 404)
        guest = data.get("guest")
        if not isinstance(guest, str) or not guest.strip():
            return err("guest is required", 400)
        check_in, check_out = _parse_date(data.get("check_in")), _parse_date(data.get("check_out"))
        if check_in is None or check_out is None:
            return err("check_in and check_out must be YYYY-MM-DD", 400)
        nights = (check_out - check_in).days
        if nights < 1:
            return err("check_out must be after check_in", 400)
        if nights > MAX_NIGHTS:
            return err(f"stays are limited to {MAX_NIGHTS} nights", 400)
        guests = data.get("guests", 1)
        if not _is_int(guests) or guests < 1:
            return err("guests must be a positive integer", 400)
        if guests > c["capacity"]:
            return err("guests exceed cottage capacity", 400)
        breakfast = data.get("breakfast", False)
        if not isinstance(breakfast, bool):
            return err("breakfast must be a boolean", 400)
        brings_pet = data.get("brings_pet", False)
        if not isinstance(brings_pet, bool):
            return err("brings_pet must be a boolean", 400)
        if brings_pet and not c["pets_allowed"]:
            return err("pets are not allowed in this cottage", 400)
        for b in bookings.values():
            if (b["cottage_id"] == cid and b["status"] == "confirmed"
                    and data["check_in"] < b["check_out"]
                    and b["check_in"] < data["check_out"]):
                return err("cottage already booked for those dates", 409)
        lodging = round(c["price_per_night"] * nights, 2)
        breakfast_cost = round(BREAKFAST_PER_GUEST_NIGHT * guests * nights, 2) if breakfast else 0.0
        counters["booking"] += 1
        b = {"id": counters["booking"], "cottage_id": cid,
             "guest": guest.strip(), "check_in": data["check_in"],
             "check_out": data["check_out"], "nights": nights, "guests": guests,
             "breakfast": breakfast, "brings_pet": brings_pet,
             "lodging_cost": lodging, "breakfast_cost": breakfast_cost,
             "total": round(lodging + breakfast_cost, 2), "status": "confirmed"}
        bookings[b["id"]] = b
        return jsonify(b), 201

    @app.get("/bookings")
    def list_bookings():
        items = list(bookings.values())
        cid = request.args.get("cottage_id", type=int)
        if cid is not None:
            items = [b for b in items if b["cottage_id"] == cid]
        status = request.args.get("status")
        if status is not None:
            items = [b for b in items if b["status"] == status.lower()]
        items.sort(key=lambda b: b["check_in"])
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
        by_cottage, by_farm = {}, {}
        for b in conf:
            by_cottage[str(b["cottage_id"])] = round(
                by_cottage.get(str(b["cottage_id"]), 0) + b["total"], 2)
            farm = cottages[b["cottage_id"]]["farm"]
            by_farm[farm] = round(by_farm.get(farm, 0) + b["total"], 2)
        return jsonify({
            "total_revenue": round(sum(b["total"] for b in conf), 2),
            "lodging_revenue": round(sum(b["lodging_cost"] for b in conf), 2),
            "breakfast_revenue": round(sum(b["breakfast_cost"] for b in conf), 2),
            "bookings": len(conf),
            "nights_sold": sum(b["nights"] for b in conf),
            "by_cottage": by_cottage, "by_farm": by_farm})

    return app
