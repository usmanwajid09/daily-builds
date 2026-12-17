"""Aquarium API: tanks/exhibits, timed-entry slots, ticket sales, revenue."""
import re

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PRICES = {"adult": 20.00, "child": 10.00, "senior": 15.00}


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return (isinstance(v, (int, float)) and not isinstance(v, bool))


def create_app():
    app = Flask(__name__)
    tanks, slots, tickets = {}, {}, {}
    counters = {"tank": 0, "slot": 0, "ticket": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def tank_view(t):
        return {**t, "space_left": t["capacity_fish"] - t["fish_count"]}

    def slot_view(s):
        sold = sum(t["quantity"] for t in tickets.values()
                   if t["slot_id"] == s["id"] and t["status"] == "confirmed")
        return {**s, "tickets_sold": sold, "spots_left": s["capacity"] - sold}

    @app.post("/tanks")
    def create_tank():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required", 400)
        if any(t["name"].lower() == name.strip().lower() for t in tanks.values()):
            return err("a tank with that name already exists", 409)
        volume = data.get("volume_litres")
        if not _is_num(volume) or volume <= 0:
            return err("volume_litres must be positive", 400)
        capacity = data.get("capacity_fish")
        if not _is_int(capacity) or not 1 <= capacity <= 10000:
            return err("capacity_fish must be 1-10000", 400)
        fish = data.get("fish_count", 0)
        if not _is_int(fish) or fish < 0:
            return err("fish_count must be a non-negative integer", 400)
        if fish > capacity:
            return err("fish_count exceeds tank capacity", 409)
        counters["tank"] += 1
        tank = {"id": counters["tank"], "name": name.strip(),
                "exhibit": data.get("exhibit", "general"),
                "species": data.get("species", "mixed"),
                "volume_litres": volume, "capacity_fish": capacity,
                "fish_count": fish}
        tanks[tank["id"]] = tank
        return jsonify(tank_view(tank)), 201

    @app.get("/tanks")
    def list_tanks():
        items = list(tanks.values())
        exhibit = request.args.get("exhibit")
        if exhibit:
            items = [t for t in items if t["exhibit"] == exhibit]
        return jsonify({"tanks": [tank_view(t) for t in items]})

    @app.get("/tanks/<int:tank_id>")
    def get_tank(tank_id):
        tank = tanks.get(tank_id)
        if not tank:
            return err("tank not found", 404)
        return jsonify(tank_view(tank))

    @app.post("/tanks/<int:tank_id>/add-fish")
    def add_fish(tank_id):
        tank = tanks.get(tank_id)
        if not tank:
            return err("tank not found", 404)
        count = (request.get_json(silent=True) or {}).get("count")
        if not _is_int(count) or count < 1:
            return err("count must be a positive integer", 400)
        if tank["fish_count"] + count > tank["capacity_fish"]:
            return err("tank capacity exceeded", 409)
        tank["fish_count"] += count
        return jsonify(tank_view(tank))

    @app.post("/tanks/<int:tank_id>/remove-fish")
    def remove_fish(tank_id):
        tank = tanks.get(tank_id)
        if not tank:
            return err("tank not found", 404)
        count = (request.get_json(silent=True) or {}).get("count")
        if not _is_int(count) or count < 1:
            return err("count must be a positive integer", 400)
        if count > tank["fish_count"]:
            return err("cannot remove more fish than the tank holds", 409)
        tank["fish_count"] -= count
        return jsonify(tank_view(tank))

    @app.post("/slots")
    def create_slot():
        data = request.get_json(silent=True) or {}
        date = data.get("date")
        if not isinstance(date, str) or not DATE_RE.match(date):
            return err("date must be YYYY-MM-DD", 400)
        start_hour, hours, capacity = (data.get("start_hour"),
                                       data.get("hours", 1),
                                       data.get("capacity"))
        if not _is_int(start_hour) or not 0 <= start_hour <= 23:
            return err("start_hour must be 0-23", 400)
        if not _is_int(hours) or not 1 <= hours <= 4:
            return err("hours must be 1-4", 400)
        if start_hour + hours > 24:
            return err("slot runs past closing (midnight)", 400)
        if not _is_int(capacity) or not 1 <= capacity <= 1000:
            return err("capacity must be 1-1000", 400)
        end_hour = start_hour + hours
        for s in slots.values():
            if (s["date"] == date and s["status"] == "scheduled"
                    and start_hour < s["end_hour"] and s["start_hour"] < end_hour):
                return err("a timed-entry slot already runs at that time", 409)
        counters["slot"] += 1
        slot = {"id": counters["slot"], "date": date, "start_hour": start_hour,
                "end_hour": end_hour, "hours": hours, "capacity": capacity,
                "status": "scheduled"}
        slots[slot["id"]] = slot
        return jsonify(slot_view(slot)), 201

    @app.get("/slots")
    def list_slots():
        items = list(slots.values())
        date = request.args.get("date")
        if date:
            items = [s for s in items if s["date"] == date]
        items.sort(key=lambda s: (s["date"], s["start_hour"]))
        return jsonify({"slots": [slot_view(s) for s in items]})

    @app.get("/slots/<int:slot_id>")
    def get_slot(slot_id):
        slot = slots.get(slot_id)
        if not slot:
            return err("slot not found", 404)
        return jsonify(slot_view(slot))

    @app.post("/slots/<int:slot_id>/cancel")
    def cancel_slot(slot_id):
        slot = slots.get(slot_id)
        if not slot:
            return err("slot not found", 404)
        if slot["status"] == "cancelled":
            return err("slot already cancelled", 409)
        slot["status"] = "cancelled"
        for t in tickets.values():
            if t["slot_id"] == slot_id and t["status"] == "confirmed":
                t["status"] = "cancelled"
        return jsonify(slot_view(slot))

    @app.post("/tickets")
    def create_ticket():
        data = request.get_json(silent=True) or {}
        slot_id = data.get("slot_id")
        if not _is_int(slot_id):
            return err("slot_id must be an integer", 400)
        slot = slots.get(slot_id)
        if not slot:
            return err("slot not found", 404)
        if slot["status"] != "scheduled":
            return err("slot is cancelled", 409)
        visitor = data.get("visitor")
        if not isinstance(visitor, str) or not visitor.strip():
            return err("visitor is required", 400)
        category = data.get("category", "adult")
        if category not in PRICES:
            return err("category must be adult, child or senior", 400)
        quantity = data.get("quantity")
        if not _is_int(quantity) or quantity < 1:
            return err("quantity must be a positive integer", 400)
        if quantity > slot_view(slot)["spots_left"]:
            return err("not enough spots left in this slot", 409)
        counters["ticket"] += 1
        ticket = {"id": counters["ticket"], "slot_id": slot_id,
                  "visitor": visitor.strip(), "category": category,
                  "quantity": quantity, "unit_price": PRICES[category],
                  "total": round(PRICES[category] * quantity, 2),
                  "status": "confirmed"}
        tickets[ticket["id"]] = ticket
        return jsonify(ticket), 201

    @app.get("/tickets")
    def list_tickets():
        items = list(tickets.values())
        slot_id = request.args.get("slot_id", type=int)
        if slot_id is not None:
            items = [t for t in items if t["slot_id"] == slot_id]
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
