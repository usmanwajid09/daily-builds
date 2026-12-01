"""Blood donor registry API: donors by blood group, compatibility matching,
and the 56-day minimum gap between donations.

In-memory Flask REST API. All state lives in the app instance created by
``create_app()``, so every test gets a fresh set of donors.
"""
from datetime import date, timedelta

from flask import Flask, jsonify, request

BLOOD_GROUPS = {"O-", "O+", "A-", "A+", "B-", "B+", "AB-", "AB+"}
MIN_GAP_DAYS = 56

# Recipient group -> donor groups that can safely donate to them.
COMPATIBLE_DONORS = {
    "O-": {"O-"},
    "O+": {"O-", "O+"},
    "A-": {"O-", "A-"},
    "A+": {"O-", "O+", "A-", "A+"},
    "B-": {"O-", "B-"},
    "B+": {"O-", "O+", "B-", "B+"},
    "AB-": {"O-", "A-", "B-", "AB-"},
    "AB+": set(BLOOD_GROUPS),
}


def _error(message, status):
    return jsonify({"error": message}), status


def _parse_date(value):
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _normalise_group(value):
    if not isinstance(value, str):
        return None
    cleaned = value.strip().upper()
    return cleaned if cleaned in BLOOD_GROUPS else None


def _eligible(donor, as_of):
    """Eligible if never donated, or at least 56 days since the last donation."""
    last = donor["_last_donation"]
    if last is None:
        return True, None
    gap = (as_of - last).days
    if gap >= MIN_GAP_DAYS:
        return True, None
    return False, f"only {gap} days since last donation on {last.isoformat()}; " \
                  f"must wait {MIN_GAP_DAYS - gap} more day(s)"


def _public(donor, as_of):
    eligible, reason = _eligible(donor, as_of)
    return {
        "id": donor["id"],
        "name": donor["name"],
        "blood_group": donor["blood_group"],
        "phone": donor["phone"],
        "city": donor["city"],
        "last_donation_date": donor["_last_donation"].isoformat()
        if donor["_last_donation"] else None,
        "donation_count": donor["donation_count"],
        "eligible": eligible,
        "ineligible_reason": reason,
    }


def create_app():
    app = Flask(__name__)
    app.config["donors"] = {}
    app.config["next_id"] = 1

    def _as_of():
        raw = request.args.get("as_of")
        if raw is None:
            return date.today()
        parsed = _parse_date(raw)
        return parsed if parsed is not None else None

    def _donor_or_404(donor_id):
        donor = app.config["donors"].get(donor_id)
        if donor is None:
            return None, _error(f"donor {donor_id} not found", 404)
        return donor, None

    @app.route("/donors", methods=["POST"])
    def create_donor():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        group = _normalise_group(data.get("blood_group"))
        phone = data.get("phone")
        city = data.get("city")
        last = data.get("last_donation_date")
        last_date = _parse_date(last) if last is not None else None
        if not isinstance(name, str) or not name.strip():
            return _error("name is required and must be a non-empty string", 400)
        if group is None:
            return _error(
                f"blood_group must be one of: {', '.join(sorted(BLOOD_GROUPS))}", 400)
        if not isinstance(phone, str) or not phone.strip():
            return _error("phone is required and must be a non-empty string", 400)
        if not isinstance(city, str) or not city.strip():
            return _error("city is required and must be a non-empty string", 400)
        if last is not None and last_date is None:
            return _error("last_donation_date must be a YYYY-MM-DD date", 400)
        if last_date is not None and last_date > date.today():
            return _error("last_donation_date cannot be in the future", 400)
        did = app.config["next_id"]
        app.config["next_id"] += 1
        donor = {"id": did, "name": name.strip(), "blood_group": group,
                 "phone": phone.strip(), "city": city.strip(),
                 "_last_donation": last_date,
                 "donation_count": 1 if last_date else 0}
        app.config["donors"][did] = donor
        return jsonify(_public(donor, date.today())), 201

    @app.route("/donors", methods=["GET"])
    def list_donors():
        as_of = _as_of()
        if as_of is None:
            return _error("as_of must be a YYYY-MM-DD date", 400)
        donors = [_public(d, as_of) for d in app.config["donors"].values()]
        group = _normalise_group(request.args.get("blood_group")) \
            if request.args.get("blood_group") else None
        if request.args.get("blood_group") and group is None:
            return _error("blood_group is not a valid blood group", 400)
        if group:
            donors = [d for d in donors if d["blood_group"] == group]
        city = request.args.get("city")
        if city:
            donors = [d for d in donors if d["city"].lower() == city.lower()]
        if request.args.get("eligible") == "true":
            donors = [d for d in donors if d["eligible"]]
        return jsonify(donors)

    @app.route("/donors/<int:donor_id>", methods=["GET"])
    def get_donor(donor_id):
        donor, err = _donor_or_404(donor_id)
        if err:
            return err
        as_of = _as_of()
        if as_of is None:
            return _error("as_of must be a YYYY-MM-DD date", 400)
        return jsonify(_public(donor, as_of))

    @app.route("/donors/<int:donor_id>", methods=["DELETE"])
    def delete_donor(donor_id):
        if donor_id not in app.config["donors"]:
            return _error(f"donor {donor_id} not found", 404)
        del app.config["donors"][donor_id]
        return jsonify({"message": f"donor {donor_id} deleted"})

    @app.route("/donors/<int:donor_id>/donate", methods=["POST"])
    def record_donation(donor_id):
        donor, err = _donor_or_404(donor_id)
        if err:
            return err
        data = request.get_json(silent=True) or {}
        donation_date = _parse_date(data.get("date")) \
            if data.get("date") else date.today()
        if donation_date is None:
            return _error("date must be a YYYY-MM-DD date", 400)
        if donation_date > date.today():
            return _error("date cannot be in the future", 400)
        eligible, reason = _eligible(donor, donation_date)
        if not eligible:
            return _error(f"donor is not eligible to donate yet: {reason}", 409)
        donor["_last_donation"] = donation_date
        donor["donation_count"] += 1
        return jsonify(_public(donor, donation_date))

    @app.route("/donors/<int:donor_id>/eligible", methods=["GET"])
    def check_eligible(donor_id):
        donor, err = _donor_or_404(donor_id)
        if err:
            return err
        as_of = _as_of()
        if as_of is None:
            return _error("as_of must be a YYYY-MM-DD date", 400)
        eligible, reason = _eligible(donor, as_of)
        next_date = None
        if donor["_last_donation"] is not None and not eligible:
            next_date = (donor["_last_donation"]
                         + timedelta(days=MIN_GAP_DAYS)).isoformat()
        return jsonify({"donor_id": donor_id, "eligible": eligible,
                        "reason": reason, "next_eligible_date": next_date})

    @app.route("/match/<group>", methods=["GET"])
    def match_donors(group):
        recipient = _normalise_group(group)
        if recipient is None:
            return _error(
                f"blood group must be one of: {', '.join(sorted(BLOOD_GROUPS))}", 400)
        as_of = _as_of()
        if as_of is None:
            return _error("as_of must be a YYYY-MM-DD date", 400)
        allowed = COMPATIBLE_DONORS[recipient]
        donors = [_public(d, as_of) for d in app.config["donors"].values()
                  if d["blood_group"] in allowed]
        city = request.args.get("city")
        if city:
            donors = [d for d in donors if d["city"].lower() == city.lower()]
        eligible_only = request.args.get("eligible_only", "true").lower() != "false"
        if eligible_only:
            donors = [d for d in donors if d["eligible"]]
        # Universal donors first, then the rest by name.
        donors.sort(key=lambda d: (0 if d["blood_group"] == "O-" else 1,
                                   d["name"]))
        return jsonify({"recipient_group": recipient,
                        "compatible_groups": sorted(allowed),
                        "donor_count": len(donors), "donors": donors})

    @app.route("/stats", methods=["GET"])
    def stats():
        as_of = _as_of()
        if as_of is None:
            return _error("as_of must be a YYYY-MM-DD date", 400)
        donors = list(app.config["donors"].values())
        by_group = {}
        for donor in donors:
            stats = by_group.setdefault(donor["blood_group"],
                                        {"total": 0, "eligible": 0})
            stats["total"] += 1
            if _eligible(donor, as_of)[0]:
                stats["eligible"] += 1
        return jsonify({
            "donor_count": len(donors),
            "eligible_count": sum(1 for d in donors if _eligible(d, as_of)[0]),
            "total_donations": sum(d["donation_count"] for d in donors),
            "by_group": by_group,
        })

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
