"""Tea house API: tea menu, table bookings, and per-booking bills.

Tables are booked for a date and time slot; a second active booking for
the same table/date/slot clashes with 409. Teas ordered against a booking
accumulate into its bill total.
"""
import re
from datetime import date

from flask import Flask, jsonify, request

_SLOT = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _err(message, status=400):
    return jsonify({"error": message}), status


def create_app():
    """Create a Flask app with a fresh in-memory store."""
    app = Flask(__name__)
    teas, tables, bookings = {}, {}, {}
    counters = {"tea": 0, "table": 0, "booking": 0}

    @app.post("/teas")
    def create_tea():
        """Add a tea to the menu: {name, price, kind?}."""
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _err("JSON object body required")
        name, price = data.get("name"), data.get("price")
        if not isinstance(name, str) or not name.strip():
            return _err("name must be a non-empty string")
        if not _is_number(price) or price <= 0:
            return _err("price must be a positive number")
        kind = data.get("kind", "black")
        if not isinstance(kind, str) or not kind.strip():
            return _err("kind must be a non-empty string")
        if any(t["name"].lower() == name.strip().lower() for t in teas.values()):
            return _err(f"tea '{name.strip()}' already on the menu", 409)
        counters["tea"] += 1
        tea = {"id": counters["tea"], "name": name.strip(), "kind": kind.strip(),
               "price": round(float(price), 2)}
        teas[tea["id"]] = tea
        return jsonify(tea), 201

    @app.get("/teas")
    def list_teas():
        """List the tea menu."""
        return jsonify(list(teas.values()))

    @app.get("/teas/<int:tea_id>")
    def get_tea(tea_id):
        """Fetch one tea by id."""
        if tea_id not in teas:
            return _err("tea not found", 404)
        return jsonify(teas[tea_id])

    @app.post("/tables")
    def create_table():
        """Add a table: {number, seats}."""
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _err("JSON object body required")
        number, seats = data.get("number"), data.get("seats")
        if not _is_int(number) or number <= 0:
            return _err("number must be a positive integer")
        if not _is_int(seats) or seats <= 0:
            return _err("seats must be a positive integer")
        if any(t["number"] == number for t in tables.values()):
            return _err(f"table {number} already exists", 409)
        counters["table"] += 1
        table = {"id": counters["table"], "number": number, "seats": seats}
        tables[table["id"]] = table
        return jsonify(table), 201

    @app.get("/tables")
    def list_tables():
        """List all tables."""
        return jsonify(list(tables.values()))

    def _public(booking):
        return {**booking, "bill_total": round(
            sum(line["line_total"] for line in booking["orders"]), 2)}

    @app.post("/bookings")
    def create_booking():
        """Book a table: {table_id, customer_name, date, time_slot, party_size}."""
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _err("JSON object body required")
        table_id, customer = data.get("table_id"), data.get("customer_name")
        day, slot, party = data.get("date"), data.get("time_slot"), data.get("party_size")
        if not _is_int(table_id):
            return _err("table_id must be an integer")
        if table_id not in tables:
            return _err("table not found", 404)
        if not isinstance(customer, str) or not customer.strip():
            return _err("customer_name must be a non-empty string")
        try:
            date.fromisoformat(day)
        except (TypeError, ValueError):
            return _err("date must be YYYY-MM-DD")
        if not isinstance(slot, str) or not _SLOT.match(slot):
            return _err("time_slot must be HH:MM (24h)")
        if not _is_int(party) or party <= 0:
            return _err("party_size must be a positive integer")
        if party > tables[table_id]["seats"]:
            return _err(f"table seats {tables[table_id]['seats']}, party of {party} too large")
        clash = any(b["table_id"] == table_id and b["date"] == day
                    and b["time_slot"] == slot and b["status"] == "booked"
                    for b in bookings.values())
        if clash:
            return _err("table already booked for that date and time slot", 409)
        counters["booking"] += 1
        booking = {"id": counters["booking"], "table_id": table_id,
                   "customer_name": customer.strip(), "date": day, "time_slot": slot,
                   "party_size": party, "status": "booked", "orders": []}
        bookings[booking["id"]] = booking
        return jsonify(_public(booking)), 201

    @app.get("/bookings")
    def list_bookings():
        """List all bookings with bill totals."""
        return jsonify([_public(b) for b in bookings.values()])

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        """Fetch one booking by id."""
        if booking_id not in bookings:
            return _err("booking not found", 404)
        return jsonify(_public(bookings[booking_id]))

    @app.post("/bookings/<int:booking_id>/orders")
    def add_order(booking_id):
        """Order teas against a booking: {items: [{tea_id, quantity}]}."""
        if booking_id not in bookings:
            return _err("booking not found", 404)
        booking = bookings[booking_id]
        if booking["status"] != "booked":
            return _err(f"booking is {booking['status']}, cannot add orders", 409)
        data = request.get_json(silent=True)
        items = data.get("items") if isinstance(data, dict) else None
        if not isinstance(items, list) or not items:
            return _err("items must be a non-empty list")
        lines = []
        for item in items:
            if not isinstance(item, dict):
                return _err("each item must be an object")
            tea_id, qty = item.get("tea_id"), item.get("quantity")
            if not _is_int(tea_id):
                return _err("tea_id must be an integer")
            if tea_id not in teas:
                return _err(f"tea {tea_id} not found", 404)
            if not _is_int(qty) or qty <= 0:
                return _err("quantity must be a positive integer")
            tea = teas[tea_id]
            lines.append({"tea_id": tea_id, "name": tea["name"], "quantity": qty,
                          "unit_price": tea["price"],
                          "line_total": round(tea["price"] * qty, 2)})
        booking["orders"].extend(lines)
        return jsonify(_public(booking)), 201

    @app.get("/bookings/<int:booking_id>/bill")
    def bill(booking_id):
        """Itemised bill for a booking."""
        if booking_id not in bookings:
            return _err("booking not found", 404)
        booking = bookings[booking_id]
        return jsonify({"booking_id": booking_id, "customer_name": booking["customer_name"],
                        "status": booking["status"], "lines": booking["orders"],
                        "total": _public(booking)["bill_total"]})

    def _transition(booking_id, target):
        if booking_id not in bookings:
            return _err("booking not found", 404)
        booking = bookings[booking_id]
        if booking["status"] != "booked":
            return _err(f"booking is already {booking['status']}", 409)
        booking["status"] = target
        return jsonify(_public(booking))

    @app.post("/bookings/<int:booking_id>/complete")
    def complete_booking(booking_id):
        """Complete a booking (guests done, bill settled)."""
        return _transition(booking_id, "completed")

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        """Cancel a booking, freeing its time slot."""
        return _transition(booking_id, "cancelled")

    return app
