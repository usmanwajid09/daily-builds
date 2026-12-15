"""Trampoline park API: capacity-limited jump slots, grip socks, parties."""
import re

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

PRICE_PER_JUMPER = 12.00
GRIP_SOCK_PRICE = 2.50
PARTY_MIN_JUMPERS = 10
PARTY_DISCOUNT = 0.15  # 15% off jump tickets for party bookings


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def create_app():
    app = Flask(__name__)
    slots, bookings = {}, {}
    counters = {"slot": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def booked(slot_id):
        return sum(b["jumpers"] for b in bookings.values()
                   if b["slot_id"] == slot_id and b["status"] == "confirmed")

    def slot_view(slot):
        taken = booked(slot["id"])
        return {**slot, "booked": taken, "remaining": slot["capacity"] - taken}

    @app.post("/slots")
    def create_slot():
        data = request.get_json(silent=True) or {}
        date, start_hour, capacity = data.get("date"), data.get("start_hour"), data.get("capacity")
        if not isinstance(date, str) or not DATE_RE.match(date):
            return err("date must be YYYY-MM-DD", 400)
        if not _is_int(start_hour) or not 0 <= start_hour <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(capacity) or capacity < 1:
            return err("capacity must be a positive integer", 400)
        if any(s["date"] == date and s["start_hour"] == start_hour for s in slots.values()):
            return err("slot already exists for that date and hour", 409)
        counters["slot"] += 1
        slot = {"id": counters["slot"], "date": date, "start_hour": start_hour,
                "capacity": capacity}
        slots[slot["id"]] = slot
        return jsonify(slot_view(slot)), 201

    @app.get("/slots")
    def list_slots():
        items = [slot_view(s) for s in slots.values()]
        date = request.args.get("date")
        if date:
            items = [s for s in items if s["date"] == date]
        return jsonify({"slots": items})

    @app.get("/slots/<int:slot_id>")
    def get_slot(slot_id):
        slot = slots.get(slot_id)
        if not slot:
            return err("slot not found", 404)
        return jsonify(slot_view(slot))

    def make_booking(data, is_party):
        slot_id, customer, jumpers = data.get("slot_id"), data.get("customer"), data.get("jumpers")
        if not _is_int(slot_id):
            return err("slot_id must be an integer", 400)
        if slot_id not in slots:
            return err("slot not found", 404)
        if not isinstance(customer, str) or not customer.strip():
            return err("customer is required", 400)
        if not _is_int(jumpers) or jumpers < 1:
            return err("jumpers must be a positive integer", 400)
        if is_party and jumpers < PARTY_MIN_JUMPERS:
            return err(f"party bookings need at least {PARTY_MIN_JUMPERS} jumpers", 400)
        grip_socks = data.get("grip_socks", jumpers)
        if not _is_int(grip_socks) or not 0 <= grip_socks <= jumpers:
            return err("grip_socks must be 0..jumpers", 400)
        remaining = slots[slot_id]["capacity"] - booked(slot_id)
        if jumpers > remaining:
            return err(f"slot full: only {remaining} places remaining", 409)
        ticket_cost = jumpers * PRICE_PER_JUMPER
        discount = round(ticket_cost * PARTY_DISCOUNT, 2) if is_party else 0.0
        sock_cost = round(grip_socks * GRIP_SOCK_PRICE, 2)
        counters["booking"] += 1
        booking = {"id": counters["booking"], "slot_id": slot_id,
                   "customer": customer.strip(), "jumpers": jumpers,
                   "grip_socks": grip_socks, "is_party": is_party,
                   "ticket_cost": round(ticket_cost, 2), "discount": discount,
                   "sock_cost": sock_cost,
                   "total": round(ticket_cost - discount + sock_cost, 2),
                   "status": "confirmed"}
        bookings[booking["id"]] = booking
        return jsonify(booking), 201

    @app.post("/bookings")
    def create_booking():
        return make_booking(request.get_json(silent=True) or {}, is_party=False)

    @app.post("/party-bookings")
    def create_party_booking():
        return make_booking(request.get_json(silent=True) or {}, is_party=True)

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
            "party_bookings": sum(1 for b in active if b["is_party"]),
            "jumpers": sum(b["jumpers"] for b in active),
            "sock_revenue": round(sum(b["sock_cost"] for b in active), 2),
            "discounts_given": round(sum(b["discount"] for b in active), 2),
            "total_revenue": round(sum(b["total"] for b in active), 2),
        })

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
