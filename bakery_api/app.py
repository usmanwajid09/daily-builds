"""REST bakery API built with Flask.

In-memory store, fresh for each app instance. Endpoints:
- POST/GET /items, GET /items/<id>, POST /items/<id>/restock
- GET /items/low-stock?threshold=5
- POST/GET /orders, GET /orders/<id>
- POST /orders/<id>/advance (pending->baking->ready->delivered)
- POST /orders/<id>/cancel (restores stock)
"""
from flask import Flask, jsonify, request

FLOW = ["pending", "baking", "ready", "delivered"]


def create_app():
    app = Flask(__name__)
    app.config.update(ITEMS={}, ORDERS={}, NEXT_ITEM_ID=1, NEXT_ORDER_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def is_num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    def is_int(v):
        return isinstance(v, int) and not isinstance(v, bool)

    def get_item(item_id):
        item = app.config["ITEMS"].get(item_id)
        return (item, None) if item else (None, err(f"item {item_id} not found", 404))

    def get_order(order_id):
        order = app.config["ORDERS"].get(order_id)
        return (order, None) if order else (None, err(f"order {order_id} not found", 404))

    @app.post("/items")
    def create_item():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required and must be a non-empty string", 400)
        name = name.strip()
        if any(i["name"].lower() == name.lower() for i in app.config["ITEMS"].values()):
            return err(f"item '{name}' already exists", 409)
        price = data.get("price")
        if not is_num(price) or price <= 0:
            return err("price is required and must be a positive number", 400)
        stock = data.get("stock", 0)
        if not is_int(stock) or stock < 0:
            return err("stock must be a non-negative integer", 400)
        item_id = app.config["NEXT_ITEM_ID"]
        app.config["NEXT_ITEM_ID"] += 1
        item = {"id": item_id, "name": name, "price": price, "stock": stock}
        app.config["ITEMS"][item_id] = item
        return jsonify(dict(item)), 201

    @app.get("/items")
    def list_items():
        return jsonify([dict(i) for i in sorted(app.config["ITEMS"].values(), key=lambda x: x["id"])])

    @app.get("/items/low-stock")
    def low_stock():
        raw = request.args.get("threshold", "5")
        try:
            threshold = int(raw)
        except ValueError:
            return err("threshold must be a non-negative integer", 400)
        if threshold < 0:
            return err("threshold must be a non-negative integer", 400)
        items = [dict(i) for i in app.config["ITEMS"].values() if i["stock"] <= threshold]
        return jsonify(sorted(items, key=lambda x: (x["stock"], x["id"])))

    @app.get("/items/<int:item_id>")
    def fetch_item(item_id):
        item, e = get_item(item_id)
        return e if e else jsonify(dict(item))

    @app.post("/items/<int:item_id>/restock")
    def restock(item_id):
        item, e = get_item(item_id)
        if e:
            return e
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        qty = data.get("quantity")
        if not is_int(qty) or qty <= 0:
            return err("quantity is required and must be a positive integer", 400)
        item["stock"] += qty
        return jsonify(dict(item))

    @app.post("/orders")
    def create_order():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        customer = data.get("customer_name")
        if not isinstance(customer, str) or not customer.strip():
            return err("customer_name is required and must be a non-empty string", 400)
        lines = data.get("items")
        if not isinstance(lines, list) or not lines:
            return err("items is required and must be a non-empty list", 400)
        # Aggregate duplicates so stock is checked against the true total.
        wanted = {}
        for line in lines:
            if not isinstance(line, dict):
                return err("each item must be an object with item_id and quantity", 400)
            item_id, qty = line.get("item_id"), line.get("quantity")
            if not is_int(item_id):
                return err("item_id is required and must be an integer", 400)
            if not is_int(qty) or qty <= 0:
                return err("quantity must be a positive integer", 400)
            wanted[item_id] = wanted.get(item_id, 0) + qty
        order_lines, total = [], 0.0
        for item_id, qty in wanted.items():
            item, e = get_item(item_id)
            if e:
                return e
            if qty > item["stock"]:
                return err(f"insufficient stock for '{item['name']}': {item['stock']} available", 409)
            subtotal = round(item["price"] * qty, 2)
            total += subtotal
            order_lines.append({"item_id": item_id, "name": item["name"],
                                "quantity": qty, "unit_price": item["price"], "subtotal": subtotal})
        for line in order_lines:  # only decrement once everything validated
            app.config["ITEMS"][line["item_id"]]["stock"] -= line["quantity"]
        order_id = app.config["NEXT_ORDER_ID"]
        app.config["NEXT_ORDER_ID"] += 1
        order = {"id": order_id, "customer_name": customer.strip(), "items": order_lines,
                 "total": round(total, 2), "status": "pending"}
        app.config["ORDERS"][order_id] = order
        return jsonify(order), 201

    @app.get("/orders")
    def list_orders():
        status = request.args.get("status")
        if status is not None and status not in FLOW + ["cancelled"]:
            return err(f"status must be one of {FLOW + ['cancelled']}", 400)
        orders = sorted(app.config["ORDERS"].values(), key=lambda x: x["id"])
        if status:
            orders = [o for o in orders if o["status"] == status]
        return jsonify(orders)

    @app.get("/orders/<int:order_id>")
    def fetch_order(order_id):
        order, e = get_order(order_id)
        return e if e else jsonify(order)

    @app.post("/orders/<int:order_id>/advance")
    def advance(order_id):
        order, e = get_order(order_id)
        if e:
            return e
        if order["status"] not in FLOW[:-1]:
            return err(f"order in status '{order['status']}' cannot be advanced", 409)
        order["status"] = FLOW[FLOW.index(order["status"]) + 1]
        return jsonify(order)

    @app.post("/orders/<int:order_id>/cancel")
    def cancel(order_id):
        order, e = get_order(order_id)
        if e:
            return e
        if order["status"] not in ("pending", "baking"):
            return err(f"order in status '{order['status']}' cannot be cancelled", 409)
        for line in order["items"]:
            app.config["ITEMS"][line["item_id"]]["stock"] += line["quantity"]
        order["status"] = "cancelled"
        return jsonify(order)

    return app
