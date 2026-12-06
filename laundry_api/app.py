"""Laundry service API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /services`` — create a laundry service (priced per kg)
- ``GET /services`` — list all services
- ``GET /services/<id>`` — fetch one service
- ``POST /orders`` — place a laundry order (items priced from a snapshot
  of each service's price per kg)
- ``GET /orders`` — list all orders, optionally ``?status=<status>``
- ``GET /orders/<id>`` — fetch one order
- ``POST /orders/<id>/advance`` — move the order one status step forward:
  received -> washing -> ready -> delivered
- ``POST /orders/<id>/cancel`` — cancel an order that is not delivered
- ``GET /orders/summary`` — order counts and revenue from delivered orders
"""
from flask import Flask, jsonify, request

STATUSES = ("received", "washing", "ready", "delivered")


def create_app():
    """Return a Flask app with a fresh, empty in-memory laundry store."""
    app = Flask(__name__)
    app.config["SERVICES"] = {}
    app.config["ORDERS"] = {}
    app.config["NEXT_SERVICE_ID"] = 1
    app.config["NEXT_ORDER_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    def _get_service(service_id):
        service = app.config["SERVICES"].get(service_id)
        if service is None:
            return None, _error(f"service {service_id} not found", 404)
        return service, None

    def _get_order(order_id):
        order = app.config["ORDERS"].get(order_id)
        if order is None:
            return None, _error(f"order {order_id} not found", 404)
        return order, None

    def _positive_number(value):
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value > 0
        )

    def _service_view(service):
        return {
            "id": service["id"],
            "name": service["name"],
            "price_per_kg": service["price_per_kg"],
        }

    def _order_view(order):
        return {
            "id": order["id"],
            "customer_name": order["customer_name"],
            "items": [
                {
                    "service_id": item["service_id"],
                    "service_name": item["service_name"],
                    "weight_kg": item["weight_kg"],
                    "price_per_kg": item["price_per_kg"],
                    "line_total": item["line_total"],
                }
                for item in order["items"]
            ],
            "total_weight_kg": order["total_weight_kg"],
            "total_cost": order["total_cost"],
            "status": order["status"],
        }

    # ---- Services -------------------------------------------------

    @app.post("/services")
    def create_service():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        price = data.get("price_per_kg")
        if not _positive_number(price):
            return _error("price_per_kg is required and must be a number > 0", 400)
        service_id = app.config["NEXT_SERVICE_ID"]
        app.config["NEXT_SERVICE_ID"] += 1
        service = {
            "id": service_id,
            "name": name.strip(),
            "price_per_kg": price,
        }
        app.config["SERVICES"][service_id] = service
        return jsonify(_service_view(service)), 201

    @app.get("/services")
    def list_services():
        services = sorted(app.config["SERVICES"].values(), key=lambda s: s["id"])
        return jsonify([_service_view(s) for s in services])

    @app.get("/services/<int:service_id>")
    def get_service(service_id):
        service, err = _get_service(service_id)
        if err is not None:
            return err
        return jsonify(_service_view(service))

    # ---- Orders ---------------------------------------------------

    @app.post("/orders")
    def create_order():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("request body must be a JSON object", 400)
        customer = data.get("customer_name")
        if not isinstance(customer, str) or not customer.strip():
            return _error(
                "customer_name is required and must be a non-empty string", 400
            )
        items = data.get("items")
        if not isinstance(items, list) or not items:
            return _error("items is required and must be a non-empty list", 400)
        priced_items = []
        total_weight = 0
        total_cost = 0
        for item in items:
            if not isinstance(item, dict):
                return _error("each item must be a JSON object", 400)
            service_id = item.get("service_id")
            if isinstance(service_id, bool) or not isinstance(service_id, int):
                return _error("service_id is required and must be an integer", 400)
            service, err = _get_service(service_id)
            if err is not None:
                return err
            weight = item.get("weight_kg")
            if not _positive_number(weight):
                return _error("weight_kg is required and must be a number > 0", 400)
            line_total = round(service["price_per_kg"] * weight, 2)
            priced_items.append(
                {
                    "service_id": service_id,
                    "service_name": service["name"],
                    "weight_kg": weight,
                    "price_per_kg": service["price_per_kg"],
                    "line_total": line_total,
                }
            )
            total_weight += weight
            total_cost += line_total
        order_id = app.config["NEXT_ORDER_ID"]
        app.config["NEXT_ORDER_ID"] += 1
        order = {
            "id": order_id,
            "customer_name": customer.strip(),
            "items": priced_items,
            "total_weight_kg": round(total_weight, 2),
            "total_cost": round(total_cost, 2),
            "status": "received",
        }
        app.config["ORDERS"][order_id] = order
        return jsonify(_order_view(order)), 201

    @app.get("/orders/summary")
    def order_summary():
        orders = app.config["ORDERS"].values()
        delivered = [o for o in orders if o["status"] == "delivered"]
        return jsonify(
            {
                "total_orders": len(app.config["ORDERS"]),
                "delivered_orders": len(delivered),
                "total_revenue": round(sum(o["total_cost"] for o in delivered), 2),
            }
        )

    @app.get("/orders")
    def list_orders():
        status = request.args.get("status")
        orders = sorted(app.config["ORDERS"].values(), key=lambda o: o["id"])
        if status is not None:
            if status not in STATUSES and status != "cancelled":
                return _error(f"unknown status: {status}", 400)
            orders = [o for o in orders if o["status"] == status]
        return jsonify([_order_view(o) for o in orders])

    @app.get("/orders/<int:order_id>")
    def get_order(order_id):
        order, err = _get_order(order_id)
        if err is not None:
            return err
        return jsonify(_order_view(order))

    @app.post("/orders/<int:order_id>/advance")
    def advance_order(order_id):
        order, err = _get_order(order_id)
        if err is not None:
            return err
        if order["status"] == "cancelled":
            return _error(f"order {order_id} is cancelled and cannot advance", 409)
        if order["status"] == "delivered":
            return _error(f"order {order_id} is already delivered", 409)
        order["status"] = STATUSES[STATUSES.index(order["status"]) + 1]
        return jsonify(_order_view(order))

    @app.post("/orders/<int:order_id>/cancel")
    def cancel_order(order_id):
        order, err = _get_order(order_id)
        if err is not None:
            return err
        if order["status"] == "delivered":
            return _error(f"order {order_id} is delivered and cannot be cancelled", 409)
        if order["status"] == "cancelled":
            return _error(f"order {order_id} is already cancelled", 409)
        order["status"] = "cancelled"
        return jsonify(_order_view(order))

    @app.errorhandler(404)
    def handle_404(exc):
        return _error("route not found", 404)

    return app
