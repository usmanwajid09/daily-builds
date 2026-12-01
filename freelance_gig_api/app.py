"""Freelance gig board API: post gigs with a budget, submit bids, award a
bid (the gig closes and the other bids are rejected), per-freelancer
earnings.

In-memory Flask REST API. All state lives in the app instance created by
``create_app()``, so every test gets a fresh set of gigs and bids.
"""
from flask import Flask, jsonify, request

GIG_STATUSES = {"open", "awarded", "cancelled"}
BID_STATUSES = {"pending", "accepted", "rejected"}


def _error(message, status):
    return jsonify({"error": message}), status


def _public_bid(bid):
    return {"id": bid["id"], "gig_id": bid["gig_id"],
            "freelancer": bid["freelancer"], "amount": bid["amount"],
            "proposal": bid["proposal"], "status": bid["status"]}


def _public_gig(gig, bids):
    gig_bids = [_public_bid(b) for b in bids.values() if b["gig_id"] == gig["id"]]
    gig_bids.sort(key=lambda b: b["amount"])
    return {
        "id": gig["id"],
        "title": gig["title"],
        "description": gig["description"],
        "budget": gig["budget"],
        "client": gig["client"],
        "status": gig["status"],
        "awarded_bid_id": gig["awarded_bid_id"],
        "bid_count": len(gig_bids),
        "lowest_bid": gig_bids[0]["amount"] if gig_bids else None,
        "bids": gig_bids,
    }


def create_app():
    app = Flask(__name__)
    app.config["gigs"] = {}
    app.config["bids"] = {}
    app.config["next_id"] = {"gig": 1, "bid": 1}

    def _next(kind):
        nid = app.config["next_id"][kind]
        app.config["next_id"][kind] += 1
        return nid

    def _gig_or_404(gig_id):
        gig = app.config["gigs"].get(gig_id)
        if gig is None:
            return None, _error(f"gig {gig_id} not found", 404)
        return gig, None

    @app.route("/gigs", methods=["POST"])
    def create_gig():
        data = request.get_json(silent=True) or {}
        title = data.get("title")
        description = data.get("description", "")
        budget = data.get("budget")
        client = data.get("client")
        if not isinstance(title, str) or not title.strip():
            return _error("title is required and must be a non-empty string", 400)
        if not isinstance(description, str):
            return _error("description must be a string", 400)
        if not isinstance(budget, (int, float)) or isinstance(budget, bool) \
                or budget <= 0:
            return _error("budget must be a positive number", 400)
        if not isinstance(client, str) or not client.strip():
            return _error("client is required and must be a non-empty string", 400)
        gid = _next("gig")
        gig = {"id": gid, "title": title.strip(),
               "description": description.strip(), "budget": budget,
               "client": client.strip(), "status": "open",
               "awarded_bid_id": None}
        app.config["gigs"][gid] = gig
        return jsonify(_public_gig(gig, app.config["bids"])), 201

    @app.route("/gigs", methods=["GET"])
    def list_gigs():
        gigs = [_public_gig(g, app.config["bids"])
                for g in app.config["gigs"].values()]
        status = request.args.get("status")
        if status:
            if status not in GIG_STATUSES:
                return _error("status must be 'open', 'awarded' or 'cancelled'",
                              400)
            gigs = [g for g in gigs if g["status"] == status]
        client = request.args.get("client")
        if client:
            gigs = [g for g in gigs if g["client"].lower() == client.lower()]
        return jsonify(gigs)

    @app.route("/gigs/<int:gig_id>", methods=["GET"])
    def get_gig(gig_id):
        gig, err = _gig_or_404(gig_id)
        if err:
            return err
        return jsonify(_public_gig(gig, app.config["bids"]))

    @app.route("/gigs/<int:gig_id>/cancel", methods=["POST"])
    def cancel_gig(gig_id):
        gig, err = _gig_or_404(gig_id)
        if err:
            return err
        if gig["status"] != "open":
            return _error(f"gig {gig_id} is already {gig['status']}", 409)
        gig["status"] = "cancelled"
        for bid in app.config["bids"].values():
            if bid["gig_id"] == gig_id and bid["status"] == "pending":
                bid["status"] = "rejected"
        return jsonify(_public_gig(gig, app.config["bids"]))

    @app.route("/gigs/<int:gig_id>/bids", methods=["POST"])
    def submit_bid(gig_id):
        gig, err = _gig_or_404(gig_id)
        if err:
            return err
        if gig["status"] != "open":
            return _error(f"gig {gig_id} is {gig['status']}; "
                          f"bids are only accepted on open gigs", 409)
        data = request.get_json(silent=True) or {}
        freelancer = data.get("freelancer")
        amount = data.get("amount")
        proposal = data.get("proposal", "")
        if not isinstance(freelancer, str) or not freelancer.strip():
            return _error("freelancer is required and must be a non-empty string", 400)
        if not isinstance(amount, (int, float)) or isinstance(amount, bool) \
                or amount <= 0:
            return _error("amount must be a positive number", 400)
        if not isinstance(proposal, str):
            return _error("proposal must be a string", 400)
        if any(b["gig_id"] == gig_id and b["freelancer"].lower() == freelancer.strip().lower()
               for b in app.config["bids"].values()):
            return _error(f"{freelancer.strip()} has already bid on gig {gig_id}", 409)
        bid_id = _next("bid")
        bid = {"id": bid_id, "gig_id": gig_id,
               "freelancer": freelancer.strip(), "amount": amount,
               "proposal": proposal.strip(), "status": "pending"}
        app.config["bids"][bid_id] = bid
        return jsonify(_public_bid(bid)), 201

    @app.route("/gigs/<int:gig_id>/bids", methods=["GET"])
    def list_bids(gig_id):
        gig, err = _gig_or_404(gig_id)
        if err:
            return err
        bids = [_public_bid(b) for b in app.config["bids"].values()
                if b["gig_id"] == gig_id]
        bids.sort(key=lambda b: b["amount"])
        return jsonify(bids)

    @app.route("/gigs/<int:gig_id>/award", methods=["POST"])
    def award_bid(gig_id):
        gig, err = _gig_or_404(gig_id)
        if err:
            return err
        if gig["status"] != "open":
            return _error(f"gig {gig_id} is already {gig['status']}", 409)
        data = request.get_json(silent=True) or {}
        bid_id = data.get("bid_id")
        if not isinstance(bid_id, int) or isinstance(bid_id, bool):
            return _error("bid_id is required and must be an integer", 400)
        bid = app.config["bids"].get(bid_id)
        if bid is None or bid["gig_id"] != gig_id:
            return _error(f"bid {bid_id} not found on gig {gig_id}", 404)
        gig["status"] = "awarded"
        gig["awarded_bid_id"] = bid_id
        for other in app.config["bids"].values():
            if other["gig_id"] == gig_id:
                other["status"] = ("accepted" if other["id"] == bid_id
                                   else "rejected")
        return jsonify(_public_gig(gig, app.config["bids"]))

    @app.route("/freelancers/<name>/bids", methods=["GET"])
    def freelancer_bids(name):
        bids = [_public_bid(b) for b in app.config["bids"].values()
                if b["freelancer"].lower() == name.lower()]
        return jsonify({"freelancer": name, "bid_count": len(bids),
                        "bids": bids})

    @app.route("/freelancers/<name>/earnings", methods=["GET"])
    def freelancer_earnings(name):
        accepted = [_public_bid(b) for b in app.config["bids"].values()
                    if b["freelancer"].lower() == name.lower()
                    and b["status"] == "accepted"]
        return jsonify({
            "freelancer": name,
            "awarded_gigs": len(accepted),
            "total_earnings": round(sum(b["amount"] for b in accepted), 2),
            "gigs": [{"bid_id": b["id"], "gig_id": b["gig_id"],
                      "amount": b["amount"]} for b in accepted],
        })

    @app.route("/stats", methods=["GET"])
    def stats():
        gigs = list(app.config["gigs"].values())
        bids = list(app.config["bids"].values())
        return jsonify({
            "gig_count": len(gigs),
            "open_gigs": sum(1 for g in gigs if g["status"] == "open"),
            "awarded_gigs": sum(1 for g in gigs if g["status"] == "awarded"),
            "total_bids": len(bids),
            "total_awarded_value": round(
                sum(b["amount"] for b in bids if b["status"] == "accepted"), 2),
        })

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
