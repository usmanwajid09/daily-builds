"""Vineyard API: wine batches, tasting bookings, bottle sales, revenue."""
import re

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TASTING_PRICE = 25.00


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def create_app():
    app = Flask(__name__)
    batches, tastings, bookings, sales = {}, {}, {}, {}
    counters = {"batch": 0, "tasting": 0, "booking": 0, "sale": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def tasting_view(t):
        booked = sum(b["party_size"] for b in bookings.values()
                     if b["tasting_id"] == t["id"] and b["status"] == "confirmed")
        return {**t, "booked": booked, "spots_left": t["capacity"] - booked}

    @app.post("/batches")
    def create_batch():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required", 400)
        varietal = data.get("varietal")
        if not isinstance(varietal, str) or not varietal.strip():
            return err("varietal is required", 400)
        if any(b["name"].lower() == name.strip().lower() for b in batches.values()):
            return err("a batch with that name already exists", 409)
        vintage = data.get("vintage")
        if not _is_int(vintage) or not 1900 <= vintage <= 2100:
            return err("vintage must be a year 1900-2100", 400)
        bottles = data.get("bottles")
        if not _is_int(bottles) or bottles < 0:
            return err("bottles must be a non-negative integer", 400)
        price = data.get("price_per_bottle")
        if not _is_num(price) or price <= 0:
            return err("price_per_bottle must be positive", 400)
        counters["batch"] += 1
        batch = {"id": counters["batch"], "name": name.strip(),
                 "varietal": varietal.strip(), "vintage": vintage,
                 "bottles": bottles, "initial_bottles": bottles,
                 "price_per_bottle": round(float(price), 2)}
        batches[batch["id"]] = batch
        return jsonify(batch), 201

    @app.get("/batches")
    def list_batches():
        items = list(batches.values())
        varietal = request.args.get("varietal")
        if varietal:
            items = [b for b in items if b["varietal"].lower() == varietal.lower()]
        return jsonify({"batches": items})

    @app.get("/batches/<int:batch_id>")
    def get_batch(batch_id):
        batch = batches.get(batch_id)
        if not batch:
            return err("batch not found", 404)
        return jsonify(batch)

    @app.post("/tastings")
    def create_tasting():
        data = request.get_json(silent=True) or {}
        date = data.get("date")
        if not isinstance(date, str) or not DATE_RE.match(date):
            return err("date must be YYYY-MM-DD", 400)
        start_hour = data.get("start_hour")
        if not _is_int(start_hour) or not 0 <= start_hour <= 23:
            return err("start_hour must be 0-23", 400)
        capacity = data.get("capacity")
        if not _is_int(capacity) or not 1 <= capacity <= 200:
            return err("capacity must be 1-200", 400)
        price = data.get("price_per_person", TASTING_PRICE)
        if not _is_num(price) or price <= 0:
            return err("price_per_person must be positive", 400)
        for t in tastings.values():
            if t["date"] == date and t["start_hour"] == start_hour and t["status"] == "scheduled":
                return err("a tasting already runs at that time", 409)
        counters["tasting"] += 1
        tasting = {"id": counters["tasting"], "date": date,
                   "start_hour": start_hour, "capacity": capacity,
                   "price_per_person": round(float(price), 2),
                   "status": "scheduled"}
        tastings[tasting["id"]] = tasting
        return jsonify(tasting_view(tasting)), 201

    @app.get("/tastings")
    def list_tastings():
        items = list(tastings.values())
        date = request.args.get("date")
        if date:
            items = [t for t in items if t["date"] == date]
        items.sort(key=lambda t: (t["date"], t["start_hour"]))
        return jsonify({"tastings": [tasting_view(t) for t in items]})

    @app.get("/tastings/<int:tasting_id>")
    def get_tasting(tasting_id):
        tasting = tastings.get(tasting_id)
        if not tasting:
            return err("tasting not found", 404)
        return jsonify(tasting_view(tasting))

    @app.post("/tastings/<int:tasting_id>/cancel")
    def cancel_tasting(tasting_id):
        tasting = tastings.get(tasting_id)
        if not tasting:
            return err("tasting not found", 404)
        if tasting["status"] == "cancelled":
            return err("tasting already cancelled", 409)
        tasting["status"] = "cancelled"
        for b in bookings.values():
            if b["tasting_id"] == tasting_id and b["status"] == "confirmed":
                b["status"] = "cancelled"
        return jsonify(tasting_view(tasting))

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        tasting_id = data.get("tasting_id")
        if not _is_int(tasting_id):
            return err("tasting_id must be an integer", 400)
        tasting = tastings.get(tasting_id)
        if not tasting:
            return err("tasting not found", 404)
        if tasting["status"] != "scheduled":
            return err("tasting is cancelled", 409)
        guest = data.get("guest")
        if not isinstance(guest, str) or not guest.strip():
            return err("guest is required", 400)
        party = data.get("party_size")
        if not _is_int(party) or party < 1:
            return err("party_size must be a positive integer", 400)
        if party > tasting_view(tasting)["spots_left"]:
            return err("not enough spots left in this tasting", 409)
        counters["booking"] += 1
        booking = {"id": counters["booking"], "tasting_id": tasting_id,
                   "guest": guest.strip(), "party_size": party,
                   "total": round(tasting["price_per_person"] * party, 2),
                   "status": "confirmed"}
        bookings[booking["id"]] = booking
        return jsonify(booking), 201

    @app.get("/bookings")
    def list_bookings():
        return jsonify({"bookings": list(bookings.values())})

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        booking = bookings.get(booking_id)
        if not booking:
            return err("booking not found", 404)
        if booking["status"] == "cancelled":
            return err("booking already cancelled", 409)
        booking["status"] = "cancelled"
        return jsonify(booking)

    @app.post("/sales")
    def create_sale():
        data = request.get_json(silent=True) or {}
        batch_id = data.get("batch_id")
        if not _is_int(batch_id):
            return err("batch_id must be an integer", 400)
        batch = batches.get(batch_id)
        if not batch:
            return err("batch not found", 404)
        customer = data.get("customer")
        if not isinstance(customer, str) or not customer.strip():
            return err("customer is required", 400)
        bottles = data.get("bottles")
        if not _is_int(bottles) or bottles < 1:
            return err("bottles must be a positive integer", 400)
        if bottles > batch["bottles"]:
            return err("not enough bottles in stock", 409)
        batch["bottles"] -= bottles
        counters["sale"] += 1
        sale = {"id": counters["sale"], "batch_id": batch_id,
                "customer": customer.strip(), "bottles": bottles,
                "unit_price": batch["price_per_bottle"],
                "total": round(batch["price_per_bottle"] * bottles, 2),
                "status": "confirmed"}
        sales[sale["id"]] = sale
        return jsonify(sale), 201

    @app.get("/sales")
    def list_sales():
        return jsonify({"sales": list(sales.values())})

    @app.post("/sales/<int:sale_id>/cancel")
    def cancel_sale(sale_id):
        sale = sales.get(sale_id)
        if not sale:
            return err("sale not found", 404)
        if sale["status"] == "cancelled":
            return err("sale already cancelled", 409)
        sale["status"] = "cancelled"
        batches[sale["batch_id"]]["bottles"] += sale["bottles"]
        return jsonify(sale)

    @app.get("/revenue")
    def revenue():
        confirmed_b = [b for b in bookings.values() if b["status"] == "confirmed"]
        confirmed_s = [s for s in sales.values() if s["status"] == "confirmed"]
        tasting_rev = round(sum(b["total"] for b in confirmed_b), 2)
        bottle_rev = round(sum(s["total"] for s in confirmed_s), 2)
        return jsonify({"total_revenue": round(tasting_rev + bottle_rev, 2),
                        "tasting_revenue": tasting_rev,
                        "bottle_revenue": bottle_rev,
                        "tasting_guests": sum(b["party_size"] for b in confirmed_b),
                        "bottles_sold": sum(s["bottles"] for s in confirmed_s)})

    return app
