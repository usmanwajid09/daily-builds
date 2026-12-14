"""Donut shop API: batch stock, dozen pricing, and pre-orders.

Donuts are stocked in batches. Every full dozen of one type is charged as
10 donuts (dozen discount). Pre-orders reserve stock for a pickup date and
slot; each slot accepts at most SLOT_CAPACITY donuts in total (409 beyond).
"""
import re
from datetime import date

from flask import Flask, jsonify, request

SLOT_CAPACITY = 60
_SLOT = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _err(message, status=400):
    return jsonify({"error": message}), status


def _line_price(price, quantity):
    """Charge 10x price per full dozen, full price for the remainder."""
    dozens, remainder = divmod(quantity, 12)
    return round(price * (dozens * 10 + remainder), 2)


def create_app():
    """Create a Flask app with a fresh in-memory store."""
    app = Flask(__name__)
    donuts, orders, preorders = {}, {}, {}
    counters = {"donut": 0, "order": 0, "preorder": 0}

    @app.post("/donuts")
    def create_donut():
        """Add a donut type: {name, price, stock} (stock defaults 0)."""
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _err("JSON object body required")
        name, price, stock = data.get("name"), data.get("price"), data.get("stock", 0)
        if not isinstance(name, str) or not name.strip():
            return _err("name must be a non-empty string")
        if not _is_number(price) or price <= 0:
            return _err("price must be a positive number")
        if not _is_int(stock) or stock < 0:
            return _err("stock must be a non-negative integer")
        if any(d["name"].lower() == name.strip().lower() for d in donuts.values()):
            return _err(f"donut '{name.strip()}' already exists", 409)
        counters["donut"] += 1
        donut = {"id": counters["donut"], "name": name.strip(),
                 "price": round(float(price), 2), "stock": stock}
        donuts[donut["id"]] = donut
        return jsonify(donut), 201

    @app.get("/donuts")
    def list_donuts():
        """List donut types with batch stock."""
        return jsonify(list(donuts.values()))

    @app.get("/donuts/<int:donut_id>")
    def get_donut(donut_id):
        """Fetch one donut type by id."""
        if donut_id not in donuts:
            return _err("donut not found", 404)
        return jsonify(donuts[donut_id])

    @app.post("/donuts/<int:donut_id>/restock")
    def restock(donut_id):
        """Add a fresh batch to stock: {quantity}."""
        if donut_id not in donuts:
            return _err("donut not found", 404)
        data = request.get_json(silent=True)
        qty = data.get("quantity") if isinstance(data, dict) else None
        if not _is_int(qty) or qty <= 0:
            return _err("quantity must be a positive integer")
        donuts[donut_id]["stock"] += qty
        return jsonify(donuts[donut_id])

    def _validate_items(items):
        """Return (wanted dict, error response); wanted maps id -> qty."""
        if not isinstance(items, list) or not items:
            return None, _err("items must be a non-empty list")
        wanted = {}
        for item in items:
            if not isinstance(item, dict):
                return None, _err("each item must be an object")
            donut_id, qty = item.get("donut_id"), item.get("quantity")
            if not _is_int(donut_id):
                return None, _err("donut_id must be an integer")
            if donut_id not in donuts:
                return None, _err(f"donut {donut_id} not found", 404)
            if not _is_int(qty) or qty <= 0:
                return None, _err("quantity must be a positive integer")
            wanted[donut_id] = wanted.get(donut_id, 0) + qty
        for donut_id, qty in wanted.items():
            if qty > donuts[donut_id]["stock"]:
                return None, _err(f"only {donuts[donut_id]['stock']} "
                                  f"'{donuts[donut_id]['name']}' in stock", 409)
        return wanted, None

    def _reserve(wanted):
        """Decrement stock and build priced lines with dozen discount."""
        lines, total, discount = [], 0.0, 0.0
        for donut_id, qty in wanted.items():
            donut = donuts[donut_id]
            donut["stock"] -= qty
            line_total = _line_price(donut["price"], qty)
            discount += donut["price"] * qty - line_total
            total += line_total
            lines.append({"donut_id": donut_id, "name": donut["name"], "quantity": qty,
                          "unit_price": donut["price"], "line_total": line_total})
        return lines, round(total, 2), round(discount, 2)

    def _release(lines):
        for line in lines:
            donuts[line["donut_id"]]["stock"] += line["quantity"]

    @app.post("/orders")
    def create_order():
        """Walk-in order: {customer_name, items: [{donut_id, quantity}]}."""
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _err("JSON object body required")
        customer = data.get("customer_name")
        if not isinstance(customer, str) or not customer.strip():
            return _err("customer_name must be a non-empty string")
        wanted, error = _validate_items(data.get("items"))
        if error:
            return error
        lines, total, discount = _reserve(wanted)
        counters["order"] += 1
        order = {"id": counters["order"], "customer_name": customer.strip(),
                 "items": lines, "dozen_discount": discount, "total": total,
                 "status": "completed"}
        orders[order["id"]] = order
        return jsonify(order), 201

    @app.get("/orders")
    def list_orders():
        """List walk-in orders."""
        return jsonify(list(orders.values()))

    @app.post("/preorders")
    def create_preorder():
        """Pre-order for pickup: {customer_name, pickup_date, pickup_slot, items}.

        Reserves stock immediately; a pickup slot holds at most
        SLOT_CAPACITY donuts across active pre-orders.
        """
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _err("JSON object body required")
        customer = data.get("customer_name")
        day, slot = data.get("pickup_date"), data.get("pickup_slot")
        if not isinstance(customer, str) or not customer.strip():
            return _err("customer_name must be a non-empty string")
        try:
            date.fromisoformat(day)
        except (TypeError, ValueError):
            return _err("pickup_date must be YYYY-MM-DD")
        if not isinstance(slot, str) or not _SLOT.match(slot):
            return _err("pickup_slot must be HH:MM (24h)")
        wanted, error = _validate_items(data.get("items"))
        if error:
            return error
        booked = sum(line["quantity"] for p in preorders.values()
                     if p["pickup_date"] == day and p["pickup_slot"] == slot
                     and p["status"] == "pending" for line in p["items"])
        if booked + sum(wanted.values()) > SLOT_CAPACITY:
            return _err(f"pickup slot {slot} on {day} has room for "
                        f"{SLOT_CAPACITY - booked} more donuts", 409)
        lines, total, discount = _reserve(wanted)
        counters["preorder"] += 1
        preorder = {"id": counters["preorder"], "customer_name": customer.strip(),
                    "pickup_date": day, "pickup_slot": slot, "items": lines,
                    "dozen_discount": discount, "total": total, "status": "pending"}
        preorders[preorder["id"]] = preorder
        return jsonify(preorder), 201

    @app.get("/preorders")
    def list_preorders():
        """List pre-orders."""
        return jsonify(list(preorders.values()))

    @app.get("/preorders/<int:preorder_id>")
    def get_preorder(preorder_id):
        """Fetch one pre-order by id."""
        if preorder_id not in preorders:
            return _err("preorder not found", 404)
        return jsonify(preorders[preorder_id])

    def _transition(preorder_id, target):
        if preorder_id not in preorders:
            return _err("preorder not found", 404)
        preorder = preorders[preorder_id]
        if preorder["status"] != "pending":
            return _err(f"preorder is already {preorder['status']}", 409)
        if target == "cancelled":
            _release(preorder["items"])
        preorder["status"] = target
        return jsonify(preorder)

    @app.post("/preorders/<int:preorder_id>/complete")
    def complete_preorder(preorder_id):
        """Mark a pre-order picked up."""
        return _transition(preorder_id, "completed")

    @app.post("/preorders/<int:preorder_id>/cancel")
    def cancel_preorder(preorder_id):
        """Cancel a pre-order, releasing stock and slot capacity."""
        return _transition(preorder_id, "cancelled")

    @app.get("/summary")
    def summary():
        """Revenue and donuts sold across orders and active pre-orders."""
        active = list(orders.values()) + [p for p in preorders.values()
                                           if p["status"] != "cancelled"]
        return jsonify({
            "orders": len(orders),
            "pending_preorders": sum(1 for p in preorders.values() if p["status"] == "pending"),
            "donuts_sold": sum(line["quantity"] for o in active for line in o["items"]),
            "dozen_discount_given": round(sum(o["dozen_discount"] for o in active), 2),
            "revenue": round(sum(o["total"] for o in active), 2),
        })

    return app
