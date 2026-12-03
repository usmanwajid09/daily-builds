"""Loan / EMI calculator API built with Flask.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /loans`` — create a loan (``{"principal", "annual_rate",
  "years"}``) and get the monthly EMI, total interest and total payment.
- ``GET /loans`` — list loans.
- ``GET /loans/<id>`` — one loan.
- ``GET /loans/<id>/schedule`` — the monthly amortisation schedule
  (EMI, principal part, interest part, remaining balance per month).
"""
from flask import Flask, jsonify, request


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _emi(principal, annual_rate, years):
    """Monthly EMI, rounded to 2 decimals (0% rate is a straight split)."""
    months = years * 12
    monthly_rate = annual_rate / 100.0 / 12.0
    if monthly_rate == 0:
        return round(principal / months, 2)
    factor = (1 + monthly_rate) ** months
    return round(principal * monthly_rate * factor / (factor - 1), 2)


def _schedule(principal, annual_rate, years, emi):
    """Monthly amortisation rows; the last month clears the balance."""
    months = years * 12
    monthly_rate = annual_rate / 100.0 / 12.0
    balance = float(principal)
    rows = []
    for month in range(1, months + 1):
        interest = round(balance * monthly_rate, 2)
        if month == months:
            principal_part = round(balance, 2)
            payment = round(principal_part + interest, 2)
            balance = 0.0
        else:
            principal_part = round(emi - interest, 2)
            payment = emi
            balance = round(balance - principal_part, 2)
        rows.append({
            "month": month,
            "payment": payment,
            "principal": principal_part,
            "interest": interest,
            "balance": balance,
        })
    return rows


def create_app():
    """Return a Flask app with a fresh, empty in-memory loan store."""
    app = Flask(__name__)
    app.config["LOANS"] = {}  # id -> loan dict
    app.config["NEXT_LOAN_ID"] = 1

    def _error(message, status):
        return jsonify({"error": message}), status

    @app.post("/loans")
    def create_loan():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return _error("Request body must be a JSON object", 400)
        principal = data.get("principal")
        annual_rate = data.get("annual_rate")
        years = data.get("years")
        if not _is_number(principal) or principal <= 0:
            return _error("principal is required and must be greater than 0", 400)
        if not _is_number(annual_rate) or annual_rate < 0:
            return _error("annual_rate is required and must be 0 or greater", 400)
        if not _is_number(years) or years <= 0:
            return _error("years is required and must be greater than 0", 400)
        emi = _emi(principal, annual_rate, years)
        months = years * 12
        total_payment = round(emi * months, 2)
        loan = {
            "id": app.config["NEXT_LOAN_ID"],
            "principal": principal,
            "annual_rate": annual_rate,
            "years": years,
            "monthly_emi": emi,
            "total_payment": total_payment,
            "total_interest": round(total_payment - principal, 2),
        }
        app.config["LOANS"][loan["id"]] = loan
        app.config["NEXT_LOAN_ID"] += 1
        return jsonify(loan), 201

    @app.get("/loans")
    def list_loans():
        return jsonify(list(app.config["LOANS"].values()))

    @app.get("/loans/<int:loan_id>")
    def get_loan(loan_id):
        loan = app.config["LOANS"].get(loan_id)
        if loan is None:
            return _error(f"No loan with id {loan_id}", 404)
        return jsonify(loan)

    @app.get("/loans/<int:loan_id>/schedule")
    def get_schedule(loan_id):
        loan = app.config["LOANS"].get(loan_id)
        if loan is None:
            return _error(f"No loan with id {loan_id}", 404)
        schedule = _schedule(
            loan["principal"], loan["annual_rate"], loan["years"],
            loan["monthly_emi"],
        )
        return jsonify({"loan_id": loan_id, "schedule": schedule})

    return app
