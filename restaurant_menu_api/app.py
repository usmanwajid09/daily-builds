"""Restaurant menu CRUD API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /dishes`` — add a dish (``{"name", "category", "price",
  "vegetarian"}``).
- ``GET /menu`` — list dishes, optionally filtered by
  ``?category=`` and/or ``?vegetarian=true|false``.
- ``GET /menu/<id>`` — one dish.
- ``PUT /dishes/<id>`` — update a dish.
- ``DELETE /dishes/<id>`` — remove a dish.
- ``GET /menu/specials`` — the cheapest dish in each category.
"""
from flask import Flask, jsonify, request


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_bool(value):
    return isinstance(value, bool)


def create_app():
    """Return a Flask app with a fresh, empty in-memory dish store."""
    app = Flask(__name__)
    app.config["DISHES"] = {}  # id -> dish dict
    app.config["NEXT_DISH_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    def _validate_dish(data, partial=False):
        """Return (cleaned_fields, error_message) for a dish payload."""
        fields = {}
        if "name" in data or not partial:
            name = data.get("name")
            if not isinstance(name, str) or not name.strip():
                return None, "name is required and must be a non-empty string"
            fields["name"] = name.strip()
        if "category" in data or not partial:
            category = data.get("category")
            if not isinstance(category, str) or not category.strip():
                return None, "category is required and must be a non-empty string"
            fields["category"] = category.strip()
        if "price" in data or not partial:
            price = data.get("price")
            if not _is_number(price) or price <= 0:
                return None, "price is required and must be greater than 0"
            fields["price"] = price
        if "vegetarian" in data or not partial:
            vegetarian = data.get("vegetarian")
            if not _is_bool(vegetarian):
                return None, "vegetarian is required and must be true or false"
            fields["vegetarian"] = vegetarian
        return fields, None

    @app.post("/dishes")
    def add_dish():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        fields, error = _validate_dish(data)
        if error:
            return _error(error, 400)
        dish = {"id": app.config["NEXT_DISH_ID"], **fields}
        app.config["DISHES"][dish["id"]] = dish
        app.config["NEXT_DISH_ID"] += 1
        return jsonify(dish), 201

    @app.get("/menu")
    def list_menu():
        dishes = list(app.config["DISHES"].values())
        category = request.args.get("category")
        if category:
            dishes = [d for d in dishes if d["category"] == category]
        vegetarian = request.args.get("vegetarian")
        if vegetarian is not None:
            want = vegetarian.strip().lower()
            if want not in ("true", "false"):
                return _error("vegetarian filter must be true or false", 400)
            dishes = [d for d in dishes if d["vegetarian"] == (want == "true")]
        return jsonify(dishes)

    @app.get("/menu/specials")
    def list_specials():
        cheapest = {}
        for dish in app.config["DISHES"].values():
            current = cheapest.get(dish["category"])
            if current is None or dish["price"] < current["price"]:
                cheapest[dish["category"]] = dish
        return jsonify(list(cheapest.values()))

    @app.get("/menu/<int:dish_id>")
    def get_dish(dish_id):
        dish = app.config["DISHES"].get(dish_id)
        if dish is None:
            return _error(f"No dish with id {dish_id}", 404)
        return jsonify(dish)

    @app.put("/dishes/<int:dish_id>")
    def update_dish(dish_id):
        dish = app.config["DISHES"].get(dish_id)
        if dish is None:
            return _error(f"No dish with id {dish_id}", 404)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        fields, error = _validate_dish(data, partial=True)
        if error:
            return _error(error, 400)
        dish.update(fields)
        return jsonify(dish)

    @app.delete("/dishes/<int:dish_id>")
    def delete_dish(dish_id):
        dish = app.config["DISHES"].pop(dish_id, None)
        if dish is None:
            return _error(f"No dish with id {dish_id}", 404)
        return jsonify({"deleted": dish_id, "name": dish["name"]})

    return app
