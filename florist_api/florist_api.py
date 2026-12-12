"""Florist API: bouquet stock, delivery slots and orders.

In-memory store, fresh on every app start. Placing an order checks and
decrements bouquet stock and reserves a delivery-slot place atomically,
so the shop can never oversell bouquets or overbook a delivery run.
Cancelling an order restores both.
"""
import re
from datetime import date

from flask import Flask, jsonify, request

STATUSES = ["pending", "arranging", "out_for_delivery", "delivered"]
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def _err(message, status=400):
    return jsonify({"error": message}), status


def _body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _valid_date(value):
    if not isinstance(value, str) or not _DATE.match(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def create_app():
    app = Flask(__name__)
    bouquets, slots, orders = {}, {}, {}
    counters = {"bouquet": 0, "slot": 0, "order": 0}

    def slot_booked(slot_id):
        return sum(1 for o in orders.values()
                   if o["delivery_slot_id"] == slot_id and o["status"] != "cancelled")

    def slot_view(slot):
        booked = slot_booked(slot["id"])
        return {**slot, "booked": booked, "places_left": slot["capacity"] - booked}

    @app.post("/bouquets")
    def create_bouquet():
        data = _body()
        if data is None:
            return _err("JSON object body required")
        name, price, stock = data.get("name"), data.get("price"), data.get("stock", 0)
        if not isinstance(name, str) or not name.strip():
            return _err("name must be a non-empty string")
        if not _is_number(price) or price <= 0:
            return _err("price must be a number > 0")
        if not _is_int(stock) or stock < 0:
            return _err("stock must be an integer >= 0")
        if any(b["name"].lower() == name.strip().lower() for b in bouquets.values()):
            return _err("bouquet name already exists", 409)
        counters["bouquet"] += 1
        bouquet = {"id": counters["bouquet"], "name": name.strip(),
                   "price": price, "stock": stock}
        bouquets[bouquet["id"]] = bouquet
        return jsonify(bouquet), 201

    @app.get("/bouquets")
    def list_bouquets():
        return jsonify(list(bouquets.values()))

    @app.get("/bouquets/<int:bouquet_id>")
    def get_bouquet(bouquet_id):
        bouquet = bouquets.get(bouquet_id)
        return jsonify(bouquet) if bouquet else _err("bouquet not found", 404)

    @app.post("/bouquets/<int:bouquet_id>/restock")
    def restock(bouquet_id):
        bouquet = bouquets.get(bouquet_id)
        if not bouquet:
            return _err("bouquet not found", 404)
        data = _body() or {}
        quantity = data.get("quantity")
        if not _is_int(quantity) or quantity <= 0:
            return _err("quantity must be an integer > 0")
        bouquet["stock"] += quantity
        return jsonify(bouquet)

    @app.post("/delivery-slots")
    def create_slot():
        data = _body()
        if data is None:
            return _err("JSON object body required")
        day, time, capacity = data.get("date"), data.get("time"), data.get("capacity")
        if not _valid_date(day):
            return _err("date must be a valid YYYY-MM-DD date")
        if not isinstance(time, str) or not _TIME.match(time):
            return _err("time must be HH:MM (24-hour)")
        if not _is_int(capacity) or capacity <= 0:
            return _err("capacity must be an integer > 0")
        if any(s["date"] == day and s["time"] == time for s in slots.values()):
            return _err("delivery slot already exists for that date and time", 409)
        counters["slot"] += 1
        slot = {"id": counters["slot"], "date": day, "time": time, "capacity": capacity}
        slots[slot["id"]] = slot
        return jsonify(slot_view(slot)), 201

    @app.get("/delivery-slots")
    def list_slots():
        return jsonify([slot_view(s) for s in slots.values()])

    @app.get("/delivery-slots/<int:slot_id>")
    def get_slot(slot_id):
        slot = slots.get(slot_id)
        return jsonify(slot_view(slot)) if slot else _err("delivery slot not found", 404)

    @app.post("/orders")
    def create_order():
        data = _body()
        if data is None:
            return _err("JSON object body required")
        customer = data.get("customer_name")
        bouquet_id, quantity = data.get("bouquet_id"), data.get("quantity", 1)
        slot_id = data.get("delivery_slot_id")
        if not isinstance(customer, str) or not customer.strip():
            return _err("customer_name must be a non-empty string")
        if not _is_int(bouquet_id):
            return _err("bouquet_id must be an integer")
        if not _is_int(quantity) or quantity <= 0:
            return _err("quantity must be an integer > 0")
        bouquet = bouquets.get(bouquet_id)
        if not bouquet:
            return _err("bouquet not found", 404)
        slot = None
        if slot_id is not None:
            if not _is_int(slot_id):
                return _err("delivery_slot_id must be an integer")
            slot = slots.get(slot_id)
            if not slot:
                return _err("delivery slot not found", 404)
        if quantity > bouquet["stock"]:
            return _err(f"insufficient stock: only {bouquet['stock']} left", 409)
        if slot and slot_booked(slot_id) >= slot["capacity"]:
            return _err("delivery slot is full", 409)
        bouquet["stock"] -= quantity
        counters["order"] += 1
        order = {"id": counters["order"], "customer_name": customer.strip(),
                 "bouquet_id": bouquet_id, "quantity": quantity,
                 "delivery_slot_id": slot_id,
                 "total": round(bouquet["price"] * quantity, 2), "status": "pending"}
        orders[order["id"]] = order
        return jsonify(order), 201

    @app.get("/orders")
    def list_orders():
        status = request.args.get("status")
        if status is not None and status not in STATUSES + ["cancelled"]:
            return _err(f"status must be one of {STATUSES + ['cancelled']}")
        return jsonify([o for o in orders.values()
                        if status is None or o["status"] == status])

    @app.get("/orders/<int:order_id>")
    def get_order(order_id):
        order = orders.get(order_id)
        return jsonify(order) if order else _err("order not found", 404)

    @app.post("/orders/<int:order_id>/advance")
    def advance(order_id):
        order = orders.get(order_id)
        if not order:
            return _err("order not found", 404)
        if order["status"] not in STATUSES[:-1]:
            return _err(f"cannot advance a {order['status']} order", 409)
        order["status"] = STATUSES[STATUSES.index(order["status"]) + 1]
        return jsonify(order)

    @app.post("/orders/<int:order_id>/cancel")
    def cancel(order_id):
        order = orders.get(order_id)
        if not order:
            return _err("order not found", 404)
        if order["status"] not in ("pending", "arranging"):
            return _err(f"cannot cancel a {order['status']} order", 409)
        bouquets[order["bouquet_id"]]["stock"] += order["quantity"]
        order["status"] = "cancelled"
        return jsonify(order)

    @app.get("/revenue")
    def revenue():
        delivered = [o for o in orders.values() if o["status"] == "delivered"]
        return jsonify({"delivered_orders": len(delivered),
                        "total_revenue": round(sum(o["total"] for o in delivered), 2)})

    return app
