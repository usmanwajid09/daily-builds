"""Zoo API: enclosures, animals, feeding schedule, visitor tickets, revenue."""
import re

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PRICES = {"adult": 18.00, "child": 9.00, "senior": 13.00, "family": 45.00}
DIETS = {"herbivore", "carnivore", "omnivore"}


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def create_app():
    app = Flask(__name__)
    enclosures, animals, feedings, tickets = {}, {}, {}, {}
    counters = {"enclosure": 0, "animal": 0, "feeding": 0, "ticket": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def enclosure_view(e):
        count = sum(1 for a in animals.values() if a["enclosure_id"] == e["id"])
        return {**e, "animal_count": count,
                "space_left": e["capacity_animals"] - count}

    @app.post("/enclosures")
    def create_enclosure():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required", 400)
        if any(e["name"].lower() == name.strip().lower()
               for e in enclosures.values()):
            return err("an enclosure with that name already exists", 409)
        capacity = data.get("capacity_animals")
        if not _is_int(capacity) or not 1 <= capacity <= 500:
            return err("capacity_animals must be 1-500", 400)
        counters["enclosure"] += 1
        enclosure = {"id": counters["enclosure"], "name": name.strip(),
                     "habitat": data.get("habitat", "savanna"),
                     "capacity_animals": capacity}
        enclosures[enclosure["id"]] = enclosure
        return jsonify(enclosure_view(enclosure)), 201

    @app.get("/enclosures")
    def list_enclosures():
        return jsonify({"enclosures": [enclosure_view(e)
                                       for e in enclosures.values()]})

    @app.get("/enclosures/<int:enclosure_id>")
    def get_enclosure(enclosure_id):
        enclosure = enclosures.get(enclosure_id)
        if not enclosure:
            return err("enclosure not found", 404)
        return jsonify(enclosure_view(enclosure))

    @app.post("/animals")
    def create_animal():
        data = request.get_json(silent=True) or {}
        name, species = data.get("name"), data.get("species")
        if not isinstance(name, str) or not name.strip():
            return err("name is required", 400)
        if not isinstance(species, str) or not species.strip():
            return err("species is required", 400)
        enclosure_id = data.get("enclosure_id")
        if not _is_int(enclosure_id):
            return err("enclosure_id must be an integer", 400)
        enclosure = enclosures.get(enclosure_id)
        if not enclosure:
            return err("enclosure not found", 404)
        diet = data.get("diet", "herbivore")
        if diet not in DIETS:
            return err("diet must be herbivore, carnivore or omnivore", 400)
        age = data.get("age_years", 0)
        if not _is_num(age) or age < 0:
            return err("age_years must be non-negative", 400)
        if any(a["name"].lower() == name.strip().lower()
               and a["species"].lower() == species.strip().lower()
               for a in animals.values()):
            return err("that animal is already registered", 409)
        if enclosure_view(enclosure)["space_left"] < 1:
            return err("enclosure is full", 409)
        counters["animal"] += 1
        animal = {"id": counters["animal"], "name": name.strip(),
                  "species": species.strip(), "enclosure_id": enclosure_id,
                  "diet": diet, "age_years": age}
        animals[animal["id"]] = animal
        return jsonify(animal), 201

    @app.get("/animals")
    def list_animals():
        items = list(animals.values())
        species = request.args.get("species")
        if species:
            items = [a for a in items if a["species"].lower() == species.lower()]
        enclosure_id = request.args.get("enclosure_id", type=int)
        if enclosure_id is not None:
            items = [a for a in items if a["enclosure_id"] == enclosure_id]
        return jsonify({"animals": items})

    @app.get("/animals/<int:animal_id>")
    def get_animal(animal_id):
        animal = animals.get(animal_id)
        if not animal:
            return err("animal not found", 404)
        return jsonify(animal)

    @app.post("/feedings")
    def create_feeding():
        data = request.get_json(silent=True) or {}
        animal_id = data.get("animal_id")
        if not _is_int(animal_id):
            return err("animal_id must be an integer", 400)
        if animal_id not in animals:
            return err("animal not found", 404)
        date = data.get("date")
        if not isinstance(date, str) or not DATE_RE.match(date):
            return err("date must be YYYY-MM-DD", 400)
        time_hour = data.get("time_hour")
        if not _is_int(time_hour) or not 0 <= time_hour <= 23:
            return err("time_hour must be 0-23", 400)
        food = data.get("food")
        if not isinstance(food, str) or not food.strip():
            return err("food is required", 400)
        amount = data.get("amount_kg")
        if not _is_num(amount) or amount <= 0:
            return err("amount_kg must be positive", 400)
        for f in feedings.values():
            if (f["animal_id"] == animal_id and f["date"] == date
                    and f["time_hour"] == time_hour
                    and f["status"] == "scheduled"):
                return err("that animal already has a feeding at that time", 409)
        counters["feeding"] += 1
        feeding = {"id": counters["feeding"], "animal_id": animal_id,
                   "date": date, "time_hour": time_hour, "food": food.strip(),
                   "amount_kg": amount, "status": "scheduled"}
        feedings[feeding["id"]] = feeding
        return jsonify(feeding), 201

    @app.get("/feedings")
    def list_feedings():
        items = list(feedings.values())
        animal_id = request.args.get("animal_id", type=int)
        if animal_id is not None:
            items = [f for f in items if f["animal_id"] == animal_id]
        date = request.args.get("date")
        if date:
            items = [f for f in items if f["date"] == date]
        items.sort(key=lambda f: (f["date"], f["time_hour"]))
        return jsonify({"feedings": items})

    @app.post("/feedings/<int:feeding_id>/complete")
    def complete_feeding(feeding_id):
        feeding = feedings.get(feeding_id)
        if not feeding:
            return err("feeding not found", 404)
        if feeding["status"] == "completed":
            return err("feeding already completed", 409)
        feeding["status"] = "completed"
        return jsonify(feeding)

    @app.post("/tickets")
    def create_ticket():
        data = request.get_json(silent=True) or {}
        visitor = data.get("visitor")
        if not isinstance(visitor, str) or not visitor.strip():
            return err("visitor is required", 400)
        date = data.get("date")
        if not isinstance(date, str) or not DATE_RE.match(date):
            return err("date must be YYYY-MM-DD", 400)
        category = data.get("category", "adult")
        if category not in PRICES:
            return err("category must be adult, child, senior or family", 400)
        quantity = data.get("quantity", 1)
        if not _is_int(quantity) or quantity < 1:
            return err("quantity must be a positive integer", 400)
        counters["ticket"] += 1
        ticket = {"id": counters["ticket"], "visitor": visitor.strip(),
                  "date": date, "category": category, "quantity": quantity,
                  "unit_price": PRICES[category],
                  "total": round(PRICES[category] * quantity, 2),
                  "status": "confirmed"}
        tickets[ticket["id"]] = ticket
        return jsonify(ticket), 201

    @app.get("/tickets")
    def list_tickets():
        items = list(tickets.values())
        date = request.args.get("date")
        if date:
            items = [t for t in items if t["date"] == date]
        return jsonify({"tickets": items})

    @app.get("/tickets/<int:ticket_id>")
    def get_ticket(ticket_id):
        ticket = tickets.get(ticket_id)
        if not ticket:
            return err("ticket not found", 404)
        return jsonify(ticket)

    @app.post("/tickets/<int:ticket_id>/cancel")
    def cancel_ticket(ticket_id):
        ticket = tickets.get(ticket_id)
        if not ticket:
            return err("ticket not found", 404)
        if ticket["status"] == "cancelled":
            return err("ticket already cancelled", 409)
        ticket["status"] = "cancelled"
        return jsonify(ticket)

    @app.get("/revenue")
    def revenue():
        confirmed = [t for t in tickets.values() if t["status"] == "confirmed"]
        by_category = {c: round(sum(t["total"] for t in confirmed
                                     if t["category"] == c), 2) for c in PRICES}
        return jsonify({"total_revenue": round(sum(t["total"] for t in confirmed), 2),
                        "tickets_sold": sum(t["quantity"] for t in confirmed),
                        "by_category": by_category})

    return app
