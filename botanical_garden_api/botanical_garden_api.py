"""Botanical garden API: plant collections, guided tours, bookings, revenue."""
import re

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DEFAULT_TOUR_PRICE = 8.00


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def create_app():
    app = Flask(__name__)
    collections, plants, tours, bookings = {}, {}, {}, {}
    counters = {"collection": 0, "plant": 0, "tour": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def collection_view(c):
        count = sum(p["count"] for p in plants.values()
                    if p["collection_id"] == c["id"])
        return {**c, "plant_count": count,
                "space_left": c["capacity_plants"] - count}

    def tour_view(t):
        booked = sum(b["spots"] for b in bookings.values()
                     if b["tour_id"] == t["id"] and b["status"] == "confirmed")
        return {**t, "spots_booked": booked, "spots_left": t["capacity"] - booked}

    @app.post("/collections")
    def create_collection():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required", 400)
        if any(c["name"].lower() == name.strip().lower()
               for c in collections.values()):
            return err("a collection with that name already exists", 409)
        capacity = data.get("capacity_plants")
        if not _is_int(capacity) or not 1 <= capacity <= 100000:
            return err("capacity_plants must be 1-100000", 400)
        counters["collection"] += 1
        collection = {"id": counters["collection"], "name": name.strip(),
                      "zone": data.get("zone", "outdoor"),
                      "capacity_plants": capacity}
        collections[collection["id"]] = collection
        return jsonify(collection_view(collection)), 201

    @app.get("/collections")
    def list_collections():
        items = list(collections.values())
        zone = request.args.get("zone")
        if zone:
            items = [c for c in items if c["zone"] == zone]
        return jsonify({"collections": [collection_view(c) for c in items]})

    @app.get("/collections/<int:collection_id>")
    def get_collection(collection_id):
        collection = collections.get(collection_id)
        if not collection:
            return err("collection not found", 404)
        return jsonify(collection_view(collection))

    @app.post("/plants")
    def create_plant():
        data = request.get_json(silent=True) or {}
        species = data.get("species")
        if not isinstance(species, str) or not species.strip():
            return err("species is required", 400)
        collection_id = data.get("collection_id")
        if not _is_int(collection_id):
            return err("collection_id must be an integer", 400)
        collection = collections.get(collection_id)
        if not collection:
            return err("collection not found", 404)
        count = data.get("count", 1)
        if not _is_int(count) or count < 1:
            return err("count must be a positive integer", 400)
        if count > collection_view(collection)["space_left"]:
            return err("collection capacity exceeded", 409)
        counters["plant"] += 1
        plant = {"id": counters["plant"], "species": species.strip(),
                 "common_name": data.get("common_name", species.strip()),
                 "collection_id": collection_id, "count": count}
        plants[plant["id"]] = plant
        return jsonify(plant), 201

    @app.get("/plants")
    def list_plants():
        items = list(plants.values())
        collection_id = request.args.get("collection_id", type=int)
        if collection_id is not None:
            items = [p for p in items if p["collection_id"] == collection_id]
        return jsonify({"plants": items})

    @app.get("/plants/<int:plant_id>")
    def get_plant(plant_id):
        plant = plants.get(plant_id)
        if not plant:
            return err("plant not found", 404)
        return jsonify(plant)

    @app.post("/tours")
    def create_tour():
        data = request.get_json(silent=True) or {}
        title, guide = data.get("title"), data.get("guide")
        if not isinstance(title, str) or not title.strip():
            return err("title is required", 400)
        if not isinstance(guide, str) or not guide.strip():
            return err("guide is required", 400)
        date = data.get("date")
        if not isinstance(date, str) or not DATE_RE.match(date):
            return err("date must be YYYY-MM-DD", 400)
        start_hour = data.get("start_hour")
        hours = data.get("duration_hours", 1)
        capacity = data.get("capacity")
        price = data.get("price", DEFAULT_TOUR_PRICE)
        if not _is_int(start_hour) or not 0 <= start_hour <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(hours) or not 1 <= hours <= 6:
            return err("duration_hours must be 1-6", 400)
        if start_hour + hours > 24:
            return err("tour runs past closing (midnight)", 400)
        if not _is_int(capacity) or not 1 <= capacity <= 200:
            return err("capacity must be 1-200", 400)
        if not _is_num(price) or price < 0:
            return err("price must be non-negative", 400)
        end_hour = start_hour + hours
        for t in tours.values():
            if (t["guide"].lower() == guide.strip().lower()
                    and t["date"] == date and t["status"] == "scheduled"
                    and start_hour < t["end_hour"] and t["start_hour"] < end_hour):
                return err("that guide already leads a tour at that time", 409)
        counters["tour"] += 1
        tour = {"id": counters["tour"], "title": title.strip(),
                "guide": guide.strip(), "date": date,
                "start_hour": start_hour, "end_hour": end_hour,
                "duration_hours": hours, "capacity": capacity,
                "price": round(price, 2), "status": "scheduled"}
        tours[tour["id"]] = tour
        return jsonify(tour_view(tour)), 201

    @app.get("/tours")
    def list_tours():
        items = list(tours.values())
        date = request.args.get("date")
        if date:
            items = [t for t in items if t["date"] == date]
        items.sort(key=lambda t: (t["date"], t["start_hour"]))
        return jsonify({"tours": [tour_view(t) for t in items]})

    @app.get("/tours/<int:tour_id>")
    def get_tour(tour_id):
        tour = tours.get(tour_id)
        if not tour:
            return err("tour not found", 404)
        return jsonify(tour_view(tour))

    @app.post("/tours/<int:tour_id>/cancel")
    def cancel_tour(tour_id):
        tour = tours.get(tour_id)
        if not tour:
            return err("tour not found", 404)
        if tour["status"] == "cancelled":
            return err("tour already cancelled", 409)
        tour["status"] = "cancelled"
        for b in bookings.values():
            if b["tour_id"] == tour_id and b["status"] == "confirmed":
                b["status"] = "cancelled"
        return jsonify(tour_view(tour))

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        tour_id = data.get("tour_id")
        if not _is_int(tour_id):
            return err("tour_id must be an integer", 400)
        tour = tours.get(tour_id)
        if not tour:
            return err("tour not found", 404)
        if tour["status"] != "scheduled":
            return err("tour is cancelled", 409)
        visitor = data.get("visitor")
        if not isinstance(visitor, str) or not visitor.strip():
            return err("visitor is required", 400)
        spots = data.get("spots")
        if not _is_int(spots) or spots < 1:
            return err("spots must be a positive integer", 400)
        if spots > tour_view(tour)["spots_left"]:
            return err("not enough spots left on this tour", 409)
        counters["booking"] += 1
        booking = {"id": counters["booking"], "tour_id": tour_id,
                   "visitor": visitor.strip(), "spots": spots,
                   "unit_price": tour["price"],
                   "total": round(tour["price"] * spots, 2),
                   "status": "confirmed"}
        bookings[booking["id"]] = booking
        return jsonify(booking), 201

    @app.get("/bookings")
    def list_bookings():
        items = list(bookings.values())
        tour_id = request.args.get("tour_id", type=int)
        if tour_id is not None:
            items = [b for b in items if b["tour_id"] == tour_id]
        return jsonify({"bookings": items})

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        booking = bookings.get(booking_id)
        if not booking:
            return err("booking not found", 404)
        return jsonify(booking)

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        booking = bookings.get(booking_id)
        if not booking:
            return err("booking not found", 404)
        if booking["status"] == "cancelled":
            return err("booking already cancelled", 409)
        booking["status"] = "cancelled"
        return jsonify(booking)

    @app.get("/revenue")
    def revenue():
        confirmed = [b for b in bookings.values() if b["status"] == "confirmed"]
        return jsonify({"total_revenue": round(sum(b["total"] for b in confirmed), 2),
                        "spots_sold": sum(b["spots"] for b in confirmed),
                        "bookings": len(confirmed)})

    return app
