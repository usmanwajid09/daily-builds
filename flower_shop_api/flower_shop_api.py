"""Flower shop API: bouquet stock, orders, delivery-fee threshold."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
OCCASIONS = {"birthday", "anniversary", "wedding", "sympathy",
             "thank_you", "just_because"}
FREE_DELIVERY_OVER = 75.0
DELIVERY_FEE = 6.0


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
    bouquets, orders = {}, {}
    counters = {"bouquet": 0, "order": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    @app.post("/bouquets")
    def create_bouquet():
        data = request.get_json(silent=True) or {}
        for field in ("name", "flower"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required", 400)
        stems = data.get("stems")
        if not _is_int(stems) or not 1 <= stems <= 100:
            return err("stems must be 1-100", 400)
        price = data.get("price")
        if not _is_num(price) or price <= 0:
            return err("price must be positive", 400)
        stock = data.get("stock", 0)
        if not _is_int(stock) or stock < 0:
            return err("stock cannot be negative", 400)
        if any(b["name"].lower() == data["name"].strip().lower()
               for b in bouquets.values()):
            return err("bouquet name already exists", 409)
        counters["bouquet"] += 1
        b = {"id": counters["bouquet"], "name": data["name"].strip(),
             "flower": data["flower"].strip(), "stems": stems,
             "price": round(float(price), 2), "stock": stock}
        bouquets[b["id"]] = b
        return jsonify(b), 201

    @app.get("/bouquets")
    def list_bouquets():
        items = list(bouquets.values())
        flower = request.args.get("flower")
        if flower is not None:
            items = [b for b in items if b["flower"].lower() == flower.lower()]
        if request.args.get("in_stock") == "true":
            items = [b for b in items if b["stock"] > 0]
        max_price = request.args.get("max_price", type=float)
        if max_price is not None:
            items = [b for b in items if b["price"] <= max_price]
        items.sort(key=lambda b: b["price"])
        return jsonify({"bouquets": items})

    @app.get("/bouquets/<int:bouquet_id>")
    def get_bouquet(bouquet_id):
        b = bouquets.get(bouquet_id)
        return jsonify(b) if b else err("bouquet not found", 404)

    @app.post("/bouquets/<int:bouquet_id>/restock")
    def restock(bouquet_id):
        b = bouquets.get(bouquet_id)
        if not b:
            return err("bouquet not found", 404)
        qty = (request.get_json(silent=True) or {}).get("quantity")
        if not _is_int(qty) or qty < 1:
            return err("quantity must be a positive integer", 400)
        b["stock"] += qty
        return jsonify(b)

    @app.post("/orders")
    def create_order():
        data = request.get_json(silent=True) or {}
        bid = data.get("bouquet_id")
        if not _is_int(bid):
            return err("bouquet_id must be an integer", 400)
        bouquet = bouquets.get(bid)
        if not bouquet:
            return err("bouquet not found", 404)
        customer = data.get("customer")
        if not isinstance(customer, str) or not customer.strip():
            return err("customer is required", 400)
        recipient = data.get("recipient", customer)
        if not isinstance(recipient, str) or not recipient.strip():
            return err("recipient must be a non-empty string", 400)
        quantity = data.get("quantity", 1)
        if not _is_int(quantity) or quantity < 1:
            return err("quantity must be a positive integer", 400)
        if not _valid_date(data.get("delivery_date")):
            return err("delivery_date must be YYYY-MM-DD", 400)
        occasion = data.get("occasion", "just_because")
        if occasion not in OCCASIONS:
            return err(f"occasion must be one of {sorted(OCCASIONS)}", 400)
        if quantity > bouquet["stock"]:
            return err("not enough bouquets in stock", 409)
        bouquet["stock"] -= quantity
        subtotal = round(bouquet["price"] * quantity, 2)
        fee = 0.0 if subtotal >= FREE_DELIVERY_OVER else DELIVERY_FEE
        counters["order"] += 1
        o = {"id": counters["order"], "bouquet_id": bid,
             "customer": customer.strip(), "recipient": recipient.strip(),
             "quantity": quantity, "delivery_date": data["delivery_date"],
             "occasion": occasion, "subtotal": subtotal,
             "delivery_fee": fee, "total": round(subtotal + fee, 2),
             "status": "confirmed"}
        orders[o["id"]] = o
        return jsonify(o), 201

    @app.get("/orders")
    def list_orders():
        items = list(orders.values())
        bid = request.args.get("bouquet_id", type=int)
        if bid is not None:
            items = [o for o in items if o["bouquet_id"] == bid]
        for key in ("occasion", "delivery_date", "status"):
            val = request.args.get(key)
            if val is not None:
                items = [o for o in items if str(o[key]).lower() == val.lower()]
        items.sort(key=lambda o: o["delivery_date"])
        return jsonify({"orders": items})

    @app.get("/orders/<int:order_id>")
    def get_order(order_id):
        o = orders.get(order_id)
        return jsonify(o) if o else err("order not found", 404)

    @app.post("/orders/<int:order_id>/cancel")
    def cancel_order(order_id):
        o = orders.get(order_id)
        if not o:
            return err("order not found", 404)
        if o["status"] == "cancelled":
            return err("order already cancelled", 409)
        o["status"] = "cancelled"
        bouquets[o["bouquet_id"]]["stock"] += o["quantity"]
        return jsonify(o)

    @app.get("/revenue")
    def revenue():
        conf = [o for o in orders.values() if o["status"] == "confirmed"]
        by_bouquet, by_occasion = {}, {}
        for o in conf:
            by_bouquet[str(o["bouquet_id"])] = round(
                by_bouquet.get(str(o["bouquet_id"]), 0) + o["total"], 2)
            by_occasion[o["occasion"]] = round(
                by_occasion.get(o["occasion"], 0) + o["total"], 2)
        return jsonify({
            "total_revenue": round(sum(o["total"] for o in conf), 2),
            "merchandise_revenue": round(sum(o["subtotal"] for o in conf), 2),
            "delivery_fees": round(sum(o["delivery_fee"] for o in conf), 2),
            "orders": len(conf),
            "bouquets_sold": sum(o["quantity"] for o in conf),
            "stems_sold": sum(o["quantity"] * bouquets[o["bouquet_id"]]["stems"]
                              for o in conf),
            "by_bouquet": by_bouquet, "by_occasion": by_occasion})

    return app
