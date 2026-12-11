"""Plant Nursery API (Flask, in-memory): stock, orders, low stock.

Plants carry a price and a stock count. An order lists plant
quantities and is rejected whole (409) if any line would oversell;
otherwise stock is decremented and the order total recorded.
Cancelling an order returns its plants to stock. Revenue totals
non-cancelled orders.

Endpoints: POST/GET /plants (?in_stock=), GET /plants/<id>,
POST /plants/<id>/restock, GET /low-stock (?threshold=),
POST/GET /orders, GET /orders/<id>, POST /orders/<id>/cancel,
GET /revenue.
"""
from flask import Flask, jsonify, request

DEFAULT_LOW_STOCK_THRESHOLD = 5


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def create_app():
    app = Flask(__name__)
    app.config.update(PLANTS={}, NEXT_PLANT_ID=1, ORDERS={}, NEXT_ORDER_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def get_plant(pid):
        item = app.config["PLANTS"].get(pid)
        return (item, None) if item else (None, err(f"plant {pid} not found", 404))

    @app.post("/plants")
    def add_plant():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        if not isinstance(data.get("name"), str) or not data["name"].strip():
            return err("name is required and must be a non-empty string", 400)
        price = data.get("price")
        if not _is_number(price) or price <= 0:
            return err("price is required and must be a positive number", 400)
        stock = data.get("stock", 0)
        if not isinstance(stock, int) or isinstance(stock, bool) or stock < 0:
            return err("stock must be a non-negative integer", 400)
        name = data["name"].strip()
        if any(p["name"].lower() == name.lower()
               for p in app.config["PLANTS"].values()):
            return err(f"'{name}' is already in the catalogue", 409)
        pid = app.config["NEXT_PLANT_ID"]
        app.config["NEXT_PLANT_ID"] += 1
        plant = {"id": pid, "name": name, "price": round(float(price), 2),
                 "stock": stock}
        app.config["PLANTS"][pid] = plant
        return jsonify(dict(plant)), 201

    @app.get("/plants")
    def list_plants():
        items = sorted(app.config["PLANTS"].values(), key=lambda p: p["id"])
        in_stock = request.args.get("in_stock")
        if in_stock is not None:
            if in_stock not in ("true", "false"):
                return err("in_stock must be 'true' or 'false'", 400)
            items = [p for p in items
                     if (p["stock"] > 0) == (in_stock == "true")]
        return jsonify([dict(p) for p in items])

    @app.get("/plants/<int:plant_id>")
    def fetch_plant(plant_id):
        plant, failure = get_plant(plant_id)
        return failure or jsonify(dict(plant))

    @app.post("/plants/<int:plant_id>/restock")
    def restock(plant_id):
        plant, failure = get_plant(plant_id)
        if failure:
            return failure
        data = body()
        if data is None or not _positive_int(data.get("quantity")):
            return err("quantity is required and must be a positive integer", 400)
        plant["stock"] += data["quantity"]
        return jsonify(dict(plant))

    @app.get("/low-stock")
    def low_stock():
        raw = request.args.get("threshold", str(DEFAULT_LOW_STOCK_THRESHOLD))
        if not raw.isdigit():
            return err("threshold must be a non-negative integer", 400)
        threshold = int(raw)
        items = [p for p in sorted(app.config["PLANTS"].values(),
                                   key=lambda p: (p["stock"], p["id"]))
                 if p["stock"] <= threshold]
        return jsonify([dict(p) for p in items])

    @app.post("/orders")
    def place_order():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        if not isinstance(data.get("customer"), str) or not data["customer"].strip():
            return err("customer is required and must be a non-empty string", 400)
        items = data.get("items")
        if not isinstance(items, list) or not items:
            return err("items is required and must be a non-empty list", 400)
        # Merge duplicate plant lines before checking stock.
        wanted = {}
        for line in items:
            if not isinstance(line, dict) or not _positive_int(line.get("quantity")):
                return err("each item needs a plant_id and a positive "
                           "integer quantity", 400)
            plant, failure = get_plant(line.get("plant_id"))
            if failure:
                return failure
            wanted[plant["id"]] = wanted.get(plant["id"], 0) + line["quantity"]
        for pid, quantity in wanted.items():
            plant = app.config["PLANTS"][pid]
            if quantity > plant["stock"]:
                return err(f"only {plant['stock']} x '{plant['name']}' in "
                           f"stock, cannot order {quantity}", 409)
        lines, total = [], 0.0
        for pid, quantity in sorted(wanted.items()):
            plant = app.config["PLANTS"][pid]
            plant["stock"] -= quantity
            line_total = round(plant["price"] * quantity, 2)
            total += line_total
            lines.append({"plant_id": pid, "name": plant["name"],
                          "quantity": quantity, "unit_price": plant["price"],
                          "line_total": line_total})
        oid = app.config["NEXT_ORDER_ID"]
        app.config["NEXT_ORDER_ID"] += 1
        order = {"id": oid, "customer": data["customer"].strip(),
                 "items": lines, "total": round(total, 2), "status": "placed"}
        app.config["ORDERS"][oid] = order
        return jsonify(order), 201

    @app.get("/orders")
    def list_orders():
        return jsonify([app.config["ORDERS"][oid]
                        for oid in sorted(app.config["ORDERS"])])

    @app.get("/orders/<int:order_id>")
    def fetch_order(order_id):
        order = app.config["ORDERS"].get(order_id)
        if order is None:
            return err(f"order {order_id} not found", 404)
        return jsonify(order)

    @app.post("/orders/<int:order_id>/cancel")
    def cancel_order(order_id):
        order = app.config["ORDERS"].get(order_id)
        if order is None:
            return err(f"order {order_id} not found", 404)
        if order["status"] == "cancelled":
            return err("order has already been cancelled", 409)
        order["status"] = "cancelled"
        for line in order["items"]:
            app.config["PLANTS"][line["plant_id"]]["stock"] += line["quantity"]
        return jsonify(order)

    @app.get("/revenue")
    def revenue():
        orders = [o for o in app.config["ORDERS"].values()
                  if o["status"] != "cancelled"]
        return jsonify({
            "orders": len(orders),
            "revenue": round(sum(o["total"] for o in orders), 2),
            "plants_in_stock": sum(p["stock"]
                                   for p in app.config["PLANTS"].values()),
        })

    return app
