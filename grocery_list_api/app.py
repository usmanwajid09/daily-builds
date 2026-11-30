"""Grocery list API: shopping lists, categorised items, check-off, cost totals.

In-memory Flask REST API. All state lives in the app instance created by
``create_app()``, so every test gets a fresh set of lists.
"""

from flask import Flask, jsonify, request

CATEGORIES = {"produce", "dairy", "bakery", "meat", "pantry", "frozen",
              "household", "other"}


def _error(message, status):
    return jsonify({"error": message}), status


def _list_or_404(app, list_id):
    lst = app.config["lists"].get(list_id)
    if lst is None:
        return None, _error(f"list {list_id} not found", 404)
    return lst, None


def _totals(lst):
    items = list(lst["items"].values())
    checked = [i for i in items if i["checked"]]
    cost = round(sum(i["quantity"] * i["price"] for i in items), 2)
    checked_cost = round(sum(i["quantity"] * i["price"] for i in checked), 2)
    by_category = {}
    for item in items:
        by_category.setdefault(item["category"], {"items": 0, "checked": 0})
        by_category[item["category"]]["items"] += 1
        if item["checked"]:
            by_category[item["category"]]["checked"] += 1
    return {"total_items": len(items), "checked": len(checked),
            "unchecked": len(items) - len(checked),
            "estimated_cost": cost, "checked_cost": checked_cost,
            "by_category": by_category}


def create_app():
    app = Flask(__name__)
    app.config["lists"] = {}
    app.config["next_id"] = {"list": 1, "item": 1}

    def next_id(kind):
        nid = app.config["next_id"][kind]
        app.config["next_id"][kind] += 1
        return nid

    @app.route("/lists", methods=["POST"])
    def create_list():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        lid = next_id("list")
        lst = {"id": lid, "name": name.strip(), "items": {}}
        app.config["lists"][lid] = lst
        return jsonify({"id": lid, "name": lst["name"], "items": []}), 201

    @app.route("/lists", methods=["GET"])
    def list_lists():
        return jsonify([{"id": l["id"], "name": l["name"],
                         "total_items": len(l["items"])}
                        for l in app.config["lists"].values()])

    @app.route("/lists/<int:list_id>", methods=["GET"])
    def get_list(list_id):
        lst, err = _list_or_404(app, list_id)
        if err:
            return err
        body = {"id": lst["id"], "name": lst["name"],
                "items": list(lst["items"].values())}
        body.update(_totals(lst))
        return jsonify(body)

    @app.route("/lists/<int:list_id>", methods=["DELETE"])
    def delete_list(list_id):
        if list_id not in app.config["lists"]:
            return _error(f"list {list_id} not found", 404)
        del app.config["lists"][list_id]
        return jsonify({"message": f"list {list_id} deleted"})

    @app.route("/lists/<int:list_id>/items", methods=["POST"])
    def add_item(list_id):
        lst, err = _list_or_404(app, list_id)
        if err:
            return err
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        quantity = data.get("quantity", 1)
        category = data.get("category", "other")
        price = data.get("price", 0)
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        if not isinstance(quantity, (int, float)) or isinstance(quantity, bool) \
                or quantity <= 0:
            return _error("quantity must be a positive number", 400)
        if not isinstance(category, str) or category.lower() not in CATEGORIES:
            return _error(f"category must be one of: {', '.join(sorted(CATEGORIES))}", 400)
        if not isinstance(price, (int, float)) or isinstance(price, bool) or price < 0:
            return _error("price must be a non-negative number", 400)
        iid = next_id("item")
        item = {"id": iid, "name": name.strip(), "quantity": quantity,
                "category": category.lower(), "price": price, "checked": False}
        lst["items"][iid] = item
        return jsonify(item), 201

    @app.route("/lists/<int:list_id>/items/<int:item_id>", methods=["PATCH"])
    def update_item(list_id, item_id):
        lst, err = _list_or_404(app, list_id)
        if err:
            return err
        item = lst["items"].get(item_id)
        if item is None:
            return _error(f"item {item_id} not found in list {list_id}", 404)
        data = request.get_json(silent=True) or {}
        if "checked" in data:
            if not isinstance(data["checked"], bool):
                return _error("checked must be true or false", 400)
            item["checked"] = data["checked"]
        if "quantity" in data:
            if not isinstance(data["quantity"], (int, float)) \
                    or isinstance(data["quantity"], bool) or data["quantity"] <= 0:
                return _error("quantity must be a positive number", 400)
            item["quantity"] = data["quantity"]
        if "price" in data:
            if not isinstance(data["price"], (int, float)) \
                    or isinstance(data["price"], bool) or data["price"] < 0:
                return _error("price must be a non-negative number", 400)
            item["price"] = data["price"]
        return jsonify(item)

    @app.route("/lists/<int:list_id>/items/<int:item_id>", methods=["DELETE"])
    def delete_item(list_id, item_id):
        lst, err = _list_or_404(app, list_id)
        if err:
            return err
        if item_id not in lst["items"]:
            return _error(f"item {item_id} not found in list {list_id}", 404)
        del lst["items"][item_id]
        return jsonify({"message": f"item {item_id} deleted from list {list_id}"})

    @app.route("/lists/<int:list_id>/summary", methods=["GET"])
    def list_summary(list_id):
        lst, err = _list_or_404(app, list_id)
        if err:
            return err
        body = {"list_id": list_id, "name": lst["name"]}
        body.update(_totals(lst))
        return jsonify(body)

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
