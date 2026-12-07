"""REST food-truck API built with Flask.

In-memory store, fresh for each app instance. Endpoints:
- POST/GET /menu, GET /menu/<id>, POST /menu/<id>/availability
- POST/GET /orders, GET /orders/<id>,
  POST /orders/<id>/advance (pending->preparing->ready->served),
  POST /orders/<id>/cancel
- POST/GET /locations (dated schedule, overlapping slots -> 409)
- GET /revenue?date=YYYY-MM-DD (served orders only)
"""
import re
from datetime import datetime

from flask import Flask, jsonify, request

_TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
FLOW = ["pending", "preparing", "ready", "served"]


def create_app():
    app = Flask(__name__)
    app.config.update(MENU={}, ORDERS={}, LOCATIONS={},
                      NEXT_ITEM_ID=1, NEXT_ORDER_ID=1, NEXT_LOCATION_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def valid_date(v):
        if not isinstance(v, str):
            return False
        try:
            datetime.strptime(v, "%Y-%m-%d")
            return True
        except ValueError:
            return False

    def valid_time(v):
        return isinstance(v, str) and _TIME_RE.match(v) is not None

    def minutes(t):
        h, m = t.split(":")
        return int(h) * 60 + int(m)

    def lookup(store, key, label):
        obj = app.config[store].get(key)
        return (obj, None) if obj else (None, err(f"{label} {key} not found", 404))

    @app.post("/menu")
    def create_item():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required and must be a non-empty string", 400)
        name = name.strip()
        if any(i["name"].lower() == name.lower() for i in app.config["MENU"].values()):
            return err(f"menu item '{name}' already exists", 409)
        price = data.get("price")
        if not isinstance(price, (int, float)) or isinstance(price, bool) or price <= 0:
            return err("price is required and must be a positive number", 400)
        available = data.get("available", True)
        if not isinstance(available, bool):
            return err("available must be a boolean", 400)
        category = data.get("category", "main")
        if not isinstance(category, str) or not category.strip():
            return err("category must be a non-empty string", 400)
        item_id = app.config["NEXT_ITEM_ID"]
        app.config["NEXT_ITEM_ID"] += 1
        item = {"id": item_id, "name": name, "price": price,
                "category": category.strip(), "available": available}
        app.config["MENU"][item_id] = item
        return jsonify(dict(item)), 201

    @app.get("/menu")
    def list_menu():
        items = sorted(app.config["MENU"].values(), key=lambda x: x["id"])
        raw = request.args.get("available")
        if raw is not None:
            if raw.lower() not in ("true", "false"):
                return err("available must be 'true' or 'false'", 400)
            items = [i for i in items if i["available"] is (raw.lower() == "true")]
        return jsonify([dict(i) for i in items])

    @app.get("/menu/<int:item_id>")
    def fetch_item(item_id):
        item, e = lookup("MENU", item_id, "menu item")
        return e if e else jsonify(dict(item))

    @app.post("/menu/<int:item_id>/availability")
    def set_availability(item_id):
        item, e = lookup("MENU", item_id, "menu item")
        if e:
            return e
        data = body()
        if data is None or not isinstance(data.get("available"), bool):
            return err("available is required and must be a boolean", 400)
        item["available"] = data["available"]
        return jsonify(dict(item))

    @app.post("/orders")
    def create_order():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        customer = data.get("customer_name")
        if not isinstance(customer, str) or not customer.strip():
            return err("customer_name is required and must be a non-empty string", 400)
        if not valid_date(data.get("date")):
            return err("date is required and must be a valid YYYY-MM-DD date", 400)
        lines = data.get("items")
        if not isinstance(lines, list) or not lines:
            return err("items is required and must be a non-empty list", 400)
        wanted = {}
        for line in lines:
            if not isinstance(line, dict):
                return err("each item must be an object with item_id and quantity", 400)
            item_id, qty = line.get("item_id"), line.get("quantity")
            if not isinstance(item_id, int) or isinstance(item_id, bool):
                return err("item_id is required and must be an integer", 400)
            if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
                return err("quantity must be a positive integer", 400)
            wanted[item_id] = wanted.get(item_id, 0) + qty
        order_lines, total = [], 0.0
        for item_id, qty in wanted.items():
            item, e = lookup("MENU", item_id, "menu item")
            if e:
                return e
            if not item["available"]:
                return err(f"menu item '{item['name']}' is not available", 409)
            subtotal = round(item["price"] * qty, 2)
            total += subtotal
            order_lines.append({"item_id": item_id, "name": item["name"], "quantity": qty,
                                "unit_price": item["price"], "subtotal": subtotal})
        oid = app.config["NEXT_ORDER_ID"]
        app.config["NEXT_ORDER_ID"] += 1
        order = {"id": oid, "customer_name": customer.strip(), "date": data["date"],
                 "items": order_lines, "total": round(total, 2), "status": "pending"}
        app.config["ORDERS"][oid] = order
        return jsonify(order), 201

    @app.get("/orders")
    def list_orders():
        orders = sorted(app.config["ORDERS"].values(), key=lambda x: x["id"])
        if request.args.get("date") is not None:
            if not valid_date(request.args["date"]):
                return err("date must be a valid YYYY-MM-DD date", 400)
            orders = [o for o in orders if o["date"] == request.args["date"]]
        status = request.args.get("status")
        if status is not None:
            if status not in FLOW + ["cancelled"]:
                return err(f"status must be one of {FLOW + ['cancelled']}", 400)
            orders = [o for o in orders if o["status"] == status]
        return jsonify(orders)

    @app.get("/orders/<int:order_id>")
    def fetch_order(order_id):
        order, e = lookup("ORDERS", order_id, "order")
        return e if e else jsonify(order)

    @app.post("/orders/<int:order_id>/advance")
    def advance(order_id):
        order, e = lookup("ORDERS", order_id, "order")
        if e:
            return e
        if order["status"] not in FLOW[:-1]:
            return err(f"order in status '{order['status']}' cannot be advanced", 409)
        order["status"] = FLOW[FLOW.index(order["status"]) + 1]
        return jsonify(order)

    @app.post("/orders/<int:order_id>/cancel")
    def cancel(order_id):
        order, e = lookup("ORDERS", order_id, "order")
        if e:
            return e
        if order["status"] not in ("pending", "preparing"):
            return err(f"order in status '{order['status']}' cannot be cancelled", 409)
        order["status"] = "cancelled"
        return jsonify(order)

    @app.post("/locations")
    def create_location():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        if not valid_date(data.get("date")):
            return err("date is required and must be a valid YYYY-MM-DD date", 400)
        location = data.get("location")
        if not isinstance(location, str) or not location.strip():
            return err("location is required and must be a non-empty string", 400)
        for field in ("start_time", "end_time"):
            if not valid_time(data.get(field)):
                return err(f"{field} is required and must be HH:MM (24-hour)", 400)
        if minutes(data["end_time"]) <= minutes(data["start_time"]):
            return err("end_time must be after start_time", 400)
        for slot in app.config["LOCATIONS"].values():
            if slot["date"] == data["date"] and \
                    minutes(data["start_time"]) < minutes(slot["end_time"]) and \
                    minutes(slot["start_time"]) < minutes(data["end_time"]):
                return err("location slot overlaps an existing slot on this date", 409)
        lid = app.config["NEXT_LOCATION_ID"]
        app.config["NEXT_LOCATION_ID"] += 1
        slot = {"id": lid, "date": data["date"], "location": location.strip(),
                "start_time": data["start_time"], "end_time": data["end_time"]}
        app.config["LOCATIONS"][lid] = slot
        return jsonify(slot), 201

    @app.get("/locations")
    def list_locations():
        slots = sorted(app.config["LOCATIONS"].values(),
                       key=lambda x: (x["date"], x["start_time"]))
        if request.args.get("date") is not None:
            if not valid_date(request.args["date"]):
                return err("date must be a valid YYYY-MM-DD date", 400)
            slots = [s for s in slots if s["date"] == request.args["date"]]
        return jsonify(slots)

    @app.get("/revenue")
    def revenue():
        date = request.args.get("date")
        if not valid_date(date):
            return err("date query parameter is required (YYYY-MM-DD)", 400)
        served = [o for o in app.config["ORDERS"].values()
                  if o["date"] == date and o["status"] == "served"]
        return jsonify({"date": date, "served_orders": len(served),
                        "revenue": round(sum(o["total"] for o in served), 2)})

    return app
