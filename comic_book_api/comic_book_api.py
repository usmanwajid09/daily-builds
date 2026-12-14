"""Comic book shop API: issues catalogue, pull-list subscriptions, arrivals.

In-memory store. Customers subscribe to a series (their pull list). When a
new issue arrives, one copy is pulled for every subscriber of that series
and held as an awaiting-pickup pull copy; the rest go on the shelf for
walk-in sales. Pull copies are then marked picked up at the counter.
"""
from flask import Flask, jsonify, request


def _error(message, status):
    return jsonify({"error": message}), status


def _body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def _clean_str(value):
    return value.strip() if isinstance(value, str) and value.strip() else None


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def create_app():
    """Create the Flask app with a fresh in-memory store."""
    app = Flask(__name__)
    comics, customers, subscriptions, pull_copies = {}, {}, {}, {}
    counters = {"comic": 0, "customer": 0, "subscription": 0, "pull": 0}

    def find_issue(series, issue_number):
        for comic in comics.values():
            if (comic["series"].lower() == series.lower()
                    and comic["issue_number"] == issue_number):
                return comic
        return None

    def add_issue(series, issue_number, price, shelf_stock):
        counters["comic"] += 1
        comic = {"id": counters["comic"], "series": series,
                 "issue_number": issue_number, "price": price,
                 "shelf_stock": shelf_stock}
        comics[comic["id"]] = comic
        return comic

    def validate_issue(data, stock_field):
        series = _clean_str(data.get("series"))
        issue = data.get("issue_number")
        price, stock = data.get("price"), data.get(stock_field, 0)
        if series is None:
            return None, _error("series must be a non-empty string", 400)
        if not _is_int(issue) or issue <= 0:
            return None, _error("issue_number must be a positive integer", 400)
        if not _is_number(price) or price <= 0:
            return None, _error("price must be a positive number", 400)
        if not _is_int(stock) or stock < 0:
            return None, _error(f"{stock_field} must be a non-negative integer", 400)
        return (series, issue, price, stock), None

    @app.post("/comics")
    def create_comic():
        data = _body()
        if data is None:
            return _error("JSON object body required", 400)
        parsed, err = validate_issue(data, "shelf_stock")
        if err:
            return err
        series, issue, price, stock = parsed
        if find_issue(series, issue):
            return _error(f"{series} #{issue} is already catalogued", 409)
        return jsonify(add_issue(series, issue, price, stock)), 201

    @app.get("/comics")
    def list_comics():
        series = request.args.get("series")
        result = list(comics.values())
        if series:
            result = [c for c in result if series.lower() in c["series"].lower()]
        return jsonify(sorted(result, key=lambda c: (c["series"], c["issue_number"])))

    @app.get("/comics/<int:comic_id>")
    def get_comic(comic_id):
        comic = comics.get(comic_id)
        return jsonify(comic) if comic else _error("comic not found", 404)

    @app.post("/comics/<int:comic_id>/sell")
    def sell_comic(comic_id):
        comic = comics.get(comic_id)
        if comic is None:
            return _error("comic not found", 404)
        data = _body() if request.data else {}
        if data is None:
            return _error("JSON object body required", 400)
        quantity = data.get("quantity", 1)
        if not _is_int(quantity) or quantity <= 0:
            return _error("quantity must be a positive integer", 400)
        if quantity > comic["shelf_stock"]:
            return _error(f"only {comic['shelf_stock']} on the shelf", 409)
        comic["shelf_stock"] -= quantity
        return jsonify({"comic": comic, "sold": quantity,
                        "total": round(quantity * comic["price"], 2)})

    @app.post("/customers")
    def create_customer():
        data = _body()
        if data is None:
            return _error("JSON object body required", 400)
        name = _clean_str(data.get("name"))
        if name is None:
            return _error("name must be a non-empty string", 400)
        email = data.get("email")
        if email is not None and (not isinstance(email, str) or "@" not in email):
            return _error("email must contain @", 400)
        if any(c["name"].lower() == name.lower() for c in customers.values()):
            return _error(f"customer {name!r} already exists", 409)
        counters["customer"] += 1
        customer = {"id": counters["customer"], "name": name, "email": email}
        customers[customer["id"]] = customer
        return jsonify(customer), 201

    @app.get("/customers")
    def list_customers():
        return jsonify(list(customers.values()))

    @app.get("/customers/<int:customer_id>")
    def get_customer(customer_id):
        customer = customers.get(customer_id)
        return jsonify(customer) if customer else _error("customer not found", 404)

    @app.post("/subscriptions")
    def create_subscription():
        data = _body()
        if data is None:
            return _error("JSON object body required", 400)
        customer_id = data.get("customer_id")
        series = _clean_str(data.get("series"))
        if not _is_int(customer_id):
            return _error("customer_id must be an integer", 400)
        if series is None:
            return _error("series must be a non-empty string", 400)
        if customer_id not in customers:
            return _error("customer not found", 404)
        for sub in subscriptions.values():
            if (sub["customer_id"] == customer_id
                    and sub["series"].lower() == series.lower()):
                return _error("already subscribed to that series", 409)
        counters["subscription"] += 1
        sub = {"id": counters["subscription"], "customer_id": customer_id,
               "series": series}
        subscriptions[sub["id"]] = sub
        return jsonify(sub), 201

    @app.get("/customers/<int:customer_id>/pull-list")
    def pull_list(customer_id):
        if customer_id not in customers:
            return _error("customer not found", 404)
        subs = [s for s in subscriptions.values()
                if s["customer_id"] == customer_id]
        waiting = [p for p in pull_copies.values()
                   if p["customer_id"] == customer_id
                   and p["status"] == "awaiting_pickup"]
        return jsonify({"customer_id": customer_id,
                        "subscriptions": [s["series"] for s in subs],
                        "awaiting_pickup": waiting})

    @app.delete("/subscriptions/<int:subscription_id>")
    def delete_subscription(subscription_id):
        if subscriptions.pop(subscription_id, None) is None:
            return _error("subscription not found", 404)
        return jsonify({"deleted": subscription_id})

    @app.post("/arrivals")
    def new_arrival():
        data = _body()
        if data is None:
            return _error("JSON object body required", 400)
        parsed, err = validate_issue(data, "copies")
        if err:
            return err
        series, issue, price, copies = parsed
        if copies <= 0:
            return _error("copies must be a positive integer", 400)
        if find_issue(series, issue):
            return _error(f"{series} #{issue} has already arrived", 409)
        subscribers = [s for s in subscriptions.values()
                       if s["series"].lower() == series.lower()]
        if copies < len(subscribers):
            return _error(f"{len(subscribers)} subscribers but only "
                          f"{copies} copies arrived", 409)
        comic = add_issue(series, issue, price, copies - len(subscribers))
        pulled = []
        for sub in subscribers:
            counters["pull"] += 1
            copy = {"id": counters["pull"], "customer_id": sub["customer_id"],
                    "comic_id": comic["id"], "series": series,
                    "issue_number": issue, "price": price,
                    "status": "awaiting_pickup"}
            pull_copies[copy["id"]] = copy
            pulled.append(copy)
        return jsonify({"comic": comic, "pull_copies": pulled}), 201

    @app.get("/pull-copies")
    def list_pull_copies():
        status = request.args.get("status")
        if status is not None and status not in ("awaiting_pickup", "picked_up"):
            return _error("status must be awaiting_pickup or picked_up", 400)
        customer_id = request.args.get("customer_id")
        if customer_id is not None and not customer_id.isdigit():
            return _error("customer_id must be an integer", 400)
        result = list(pull_copies.values())
        if status:
            result = [p for p in result if p["status"] == status]
        if customer_id is not None:
            result = [p for p in result if p["customer_id"] == int(customer_id)]
        return jsonify(result)

    @app.post("/pull-copies/<int:pull_id>/pickup")
    def pickup(pull_id):
        copy = pull_copies.get(pull_id)
        if copy is None:
            return _error("pull copy not found", 404)
        if copy["status"] == "picked_up":
            return _error("already picked up", 409)
        copy["status"] = "picked_up"
        return jsonify(copy)

    @app.errorhandler(404)
    def not_found(_err):
        return _error("route not found", 404)

    return app
