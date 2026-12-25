"""Cat cafe API: resident cats, timed visit bookings, adoptions (Flask).

Visits run in fixed daily slots with a shared capacity (default 12
guests per slot) — a booking that would overflow its slot is 409 and
cancelling frees the seats.  Cats can receive adoption applications;
only one application per cat may be pending at a time, approving one
marks the cat adopted (and rejects any other pending application for
it, though the one-pending rule normally prevents that), and adopted
or non-adoptable cats refuse new applications with 409.  Revenue is
confirmed visit fees plus adoption fees for approved applications.
"""

import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
SLOTS = ("10:00", "12:00", "14:00", "16:00", "18:00")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _valid_date(v):
    if not isinstance(v, str) or not DATE_RE.match(v):
        return False
    try:
        date.fromisoformat(v)
        return True
    except ValueError:
        return False


def create_app(capacity_per_slot=12, visit_price_per_person=12.0):
    if not _is_int(capacity_per_slot) or capacity_per_slot <= 0:
        raise ValueError("capacity_per_slot must be a positive integer, "
                         f"got {capacity_per_slot!r}")
    if not _is_num(visit_price_per_person) or visit_price_per_person <= 0:
        raise ValueError("visit_price_per_person must be positive, "
                         f"got {visit_price_per_person!r}")
    app = Flask(__name__)
    cats, visits, applications = {}, {}, {}
    counters = {"cat": 0, "visit": 0, "application": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    @app.errorhandler(404)
    def not_found(_):
        return err("not found", 404)

    @app.post("/cats")
    def create_cat():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("name"), str) or not data["name"].strip():
            return err("name is required", 400)
        age = data.get("age_years")
        if not _is_num(age) or not 0 <= age <= 30:
            return err("age_years must be between 0 and 30", 400)
        fee = data.get("adoption_fee", 75.0)
        if not _is_num(fee) or fee < 0:
            return err("adoption_fee must be non-negative", 400)
        breed = data.get("breed", "")
        if not isinstance(breed, str):
            return err("breed must be a string", 400)
        adoptable = data.get("available_for_adoption", True)
        if not isinstance(adoptable, bool):
            return err("available_for_adoption must be true or false", 400)
        if any(c["name"].lower() == data["name"].strip().lower()
               for c in cats.values()):
            return err("cat already exists", 409)
        counters["cat"] += 1
        cat = {"id": counters["cat"], "name": data["name"].strip(),
               "breed": breed.strip(), "age_years": float(age),
               "adoption_fee": round(float(fee), 2),
               "available_for_adoption": adoptable, "status": "resident"}
        cats[cat["id"]] = cat
        return jsonify(cat), 201

    @app.get("/cats")
    def list_cats():
        return jsonify({"cats": list(cats.values())})

    @app.get("/cats/<int:cat_id>")
    def get_cat(cat_id):
        if cat_id not in cats:
            return err("cat not found", 404)
        return jsonify(cats[cat_id])

    def seats_taken(day, slot):
        return sum(v["party_size"] for v in visits.values()
                   if v["status"] == "confirmed"
                   and v["date"] == day and v["slot"] == slot)

    @app.post("/visits")
    def create_visit():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("visitor_name"), str) \
                or not data["visitor_name"].strip():
            return err("visitor_name is required", 400)
        if not _valid_date(data.get("date")):
            return err("date must be YYYY-MM-DD", 400)
        if data.get("slot") not in SLOTS:
            return err(f"slot must be one of {list(SLOTS)}", 400)
        party = data.get("party_size")
        if not _is_int(party) or party <= 0:
            return err("party_size must be a positive integer", 400)
        taken = seats_taken(data["date"], data["slot"])
        if taken + party > capacity_per_slot:
            return err(f"slot {data['slot']} on {data['date']} has only "
                       f"{capacity_per_slot - taken} seats left", 409)
        counters["visit"] += 1
        visit = {"id": counters["visit"],
                 "visitor_name": data["visitor_name"].strip(),
                 "date": data["date"], "slot": data["slot"],
                 "party_size": party,
                 "price": round(visit_price_per_person * party, 2),
                 "status": "confirmed"}
        visits[visit["id"]] = visit
        return jsonify(visit), 201

    @app.get("/visits")
    def list_visits():
        return jsonify({"visits": list(visits.values())})

    @app.get("/visits/<int:visit_id>")
    def get_visit(visit_id):
        if visit_id not in visits:
            return err("visit not found", 404)
        return jsonify(visits[visit_id])

    @app.post("/visits/<int:visit_id>/cancel")
    def cancel_visit(visit_id):
        if visit_id not in visits:
            return err("visit not found", 404)
        visit = visits[visit_id]
        if visit["status"] == "cancelled":
            return err("visit already cancelled", 409)
        visit["status"] = "cancelled"
        return jsonify(visit)

    @app.post("/adoption-applications")
    def create_application():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("applicant_name"), str) \
                or not data["applicant_name"].strip():
            return err("applicant_name is required", 400)
        email = data.get("email")
        if not isinstance(email, str) or not EMAIL_RE.match(email.strip()):
            return err("a valid email is required", 400)
        cat_id = data.get("cat_id")
        if not _is_int(cat_id):
            return err("cat_id is required", 400)
        if cat_id not in cats:
            return err("cat not found", 404)
        cat = cats[cat_id]
        if cat["status"] == "adopted":
            return err(f"{cat['name']} has already been adopted", 409)
        if not cat["available_for_adoption"]:
            return err(f"{cat['name']} is a permanent resident and is "
                       f"not available for adoption", 409)
        if any(a["cat_id"] == cat_id and a["status"] == "pending"
               for a in applications.values()):
            return err(f"an adoption application for {cat['name']} is "
                       f"already pending", 409)
        counters["application"] += 1
        application = {"id": counters["application"], "cat_id": cat_id,
                       "cat_name": cat["name"],
                       "applicant_name": data["applicant_name"].strip(),
                       "email": email.strip(),
                       "adoption_fee": cat["adoption_fee"],
                       "status": "pending"}
        applications[application["id"]] = application
        return jsonify(application), 201

    @app.get("/adoption-applications")
    def list_applications():
        return jsonify({"adoption_applications":
                        list(applications.values())})

    @app.get("/adoption-applications/<int:app_id>")
    def get_application(app_id):
        if app_id not in applications:
            return err("adoption application not found", 404)
        return jsonify(applications[app_id])

    def decide(app_id, decision):
        if app_id not in applications:
            return err("adoption application not found", 404)
        application = applications[app_id]
        if application["status"] != "pending":
            return err(f"application already {application['status']}", 409)
        application["status"] = decision
        if decision == "approved":
            cats[application["cat_id"]]["status"] = "adopted"
            for other in applications.values():
                if other["cat_id"] == application["cat_id"] \
                        and other["status"] == "pending":
                    other["status"] = "rejected"
        return jsonify(application)

    @app.post("/adoption-applications/<int:app_id>/approve")
    def approve_application(app_id):
        return decide(app_id, "approved")

    @app.post("/adoption-applications/<int:app_id>/reject")
    def reject_application(app_id):
        return decide(app_id, "rejected")

    @app.get("/summary")
    def summary():
        confirmed = [v for v in visits.values()
                     if v["status"] == "confirmed"]
        approved = [a for a in applications.values()
                    if a["status"] == "approved"]
        visit_revenue = round(sum(v["price"] for v in confirmed), 2)
        adoption_revenue = round(sum(a["adoption_fee"] for a in approved), 2)
        return jsonify({
            "cats": len(cats),
            "adopted_cats": sum(1 for c in cats.values()
                                if c["status"] == "adopted"),
            "visits": len(confirmed),
            "cancelled_visits": len(visits) - len(confirmed),
            "guests": sum(v["party_size"] for v in confirmed),
            "pending_applications": sum(
                1 for a in applications.values()
                if a["status"] == "pending"),
            "visit_revenue": visit_revenue,
            "adoption_revenue": adoption_revenue,
            "revenue": round(visit_revenue + adoption_revenue, 2),
        })

    return app
