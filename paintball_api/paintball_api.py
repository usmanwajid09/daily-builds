"""Paintball API: fields, bookings, equipment rental pricing, capacity."""
import re

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
EQUIPMENT_RENTAL_PRICE = 15.00  # marker + mask + suit, per player
PAINTBALL_PACK_PRICE = 10.00    # per pack of 500


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def create_app():
    app = Flask(__name__)
    fields, bookings = {}, {}
    counters = {"field": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    @app.post("/fields")
    def create_field():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required", 400)
        capacity = data.get("capacity")
        if not _is_int(capacity) or not 2 <= capacity <= 60:
            return err("capacity must be 2-60", 400)
        price = data.get("price_per_hour", 40.00)
        if not _is_num(price) or price <= 0:
            return err("price_per_hour must be positive", 400)
        if any(f["name"].lower() == name.strip().lower() for f in fields.values()):
            return err("field name already exists", 409)
        counters["field"] += 1
        field = {"id": counters["field"], "name": name.strip(),
                 "capacity": capacity, "price_per_hour": round(float(price), 2)}
        fields[field["id"]] = field
        return jsonify(field), 201

    @app.get("/fields")
    def list_fields():
        return jsonify({"fields": list(fields.values())})

    @app.get("/fields/<int:field_id>")
    def get_field(field_id):
        field = fields.get(field_id)
        if not field:
            return err("field not found", 404)
        return jsonify(field)

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        field_id = data.get("field_id")
        if not _is_int(field_id):
            return err("field_id must be an integer", 400)
        field = fields.get(field_id)
        if not field:
            return err("field not found", 404)
        customer = data.get("customer")
        if not isinstance(customer, str) or not customer.strip():
            return err("customer is required", 400)
        date = data.get("date")
        if not isinstance(date, str) or not DATE_RE.match(date):
            return err("date must be YYYY-MM-DD", 400)
        start_hour, hours, players = (data.get("start_hour"), data.get("hours", 1),
                                      data.get("players"))
        if not _is_int(start_hour) or not 0 <= start_hour <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(hours) or not 1 <= hours <= 6:
            return err("hours must be 1-6", 400)
        if start_hour + hours > 24:
            return err("booking runs past closing (midnight)", 400)
        if not _is_int(players) or players < 1:
            return err("players must be a positive integer", 400)
        if players > field["capacity"]:
            return err("players exceed field capacity", 409)
        rentals = data.get("equipment_rentals", players)
        if not _is_int(rentals) or not 0 <= rentals <= players:
            return err("equipment_rentals must be 0..players", 400)
        packs = data.get("paintball_packs", 0)
        if not _is_int(packs) or not 0 <= packs <= 100:
            return err("paintball_packs must be 0-100", 400)
        end_hour = start_hour + hours
        for b in bookings.values():
            if (b["field_id"] == field_id and b["date"] == date
                    and b["status"] == "confirmed"
                    and start_hour < b["end_hour"] and b["start_hour"] < end_hour):
                return err("field already booked for that time slot", 409)
        field_cost = round(hours * field["price_per_hour"], 2)
        equipment_cost = round(rentals * EQUIPMENT_RENTAL_PRICE, 2)
        paintball_cost = round(packs * PAINTBALL_PACK_PRICE, 2)
        counters["booking"] += 1
        booking = {"id": counters["booking"], "field_id": field_id,
                   "customer": customer.strip(), "date": date,
                   "start_hour": start_hour, "end_hour": end_hour,
                   "hours": hours, "players": players,
                   "equipment_rentals": rentals, "paintball_packs": packs,
                   "field_cost": field_cost, "equipment_cost": equipment_cost,
                   "paintball_cost": paintball_cost,
                   "total": round(field_cost + equipment_cost + paintball_cost, 2),
                   "status": "confirmed"}
        bookings[booking["id"]] = booking
        return jsonify(booking), 201

    @app.get("/bookings")
    def list_bookings():
        items = list(bookings.values())
        date = request.args.get("date")
        if date:
            items = [b for b in items if b["date"] == date]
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
        active = [b for b in bookings.values() if b["status"] == "confirmed"]
        return jsonify({
            "bookings": len(active),
            "field_revenue": round(sum(b["field_cost"] for b in active), 2),
            "equipment_revenue": round(sum(b["equipment_cost"] for b in active), 2),
            "paintball_revenue": round(sum(b["paintball_cost"] for b in active), 2),
            "total_revenue": round(sum(b["total"] for b in active), 2),
        })

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
