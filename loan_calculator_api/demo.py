"""Demo for loan_calculator_api: creates a loan, prints the EMI and
totals, then shows the first and last rows of the amortisation
schedule. Run from the repo root:

    python loan_calculator_api/demo.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loan_calculator_api.app import create_app


def main():
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    loan = client.post("/loans", json={
        "principal": 500000, "annual_rate": 12, "years": 5}).get_json()
    print(f"Loan {loan['id']}: principal {loan['principal']} at "
          f"{loan['annual_rate']}% for {loan['years']} years")
    print(f"  Monthly EMI: {loan['monthly_emi']}")
    print(f"  Total interest: {loan['total_interest']}")
    print(f"  Total payment: {loan['total_payment']}")

    schedule = client.get(f"/loans/{loan['id']}/schedule").get_json()["schedule"]
    print(f"\nAmortisation schedule ({len(schedule)} months):")
    for row in (schedule[0], schedule[1], schedule[-1]):
        print(f"  - month {row['month']}: payment {row['payment']}, "
              f"principal {row['principal']}, interest {row['interest']}, "
              f"balance {row['balance']}")

    bad = client.post("/loans", json={
        "principal": 0, "annual_rate": 12, "years": 5})
    print(f"\nZero principal -> {bad.status_code}: "
          f"{bad.get_json()['error']}")
    missing = client.get("/loans/99/schedule")
    print(f"Unknown loan -> {missing.status_code}: "
          f"{missing.get_json()['error']}")


if __name__ == "__main__":
    main()
