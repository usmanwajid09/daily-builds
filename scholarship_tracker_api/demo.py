"""Demo: add scholarships, move them through the pipeline, show counts/deadlines."""
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scholarship_tracker_api.app import create_app


def main():
    client = create_app().test_client()
    d10 = (date.today() + timedelta(days=10)).isoformat()
    d25 = (date.today() + timedelta(days=25)).isoformat()
    d45 = (date.today() + timedelta(days=45)).isoformat()

    entries = [
        ("HEC Need-Based Scholarship", "HEC Pakistan", 150000, d25, "applied"),
        ("MEXT Undergraduate Scholarship", "Government of Japan", 2500000, d45, "saved"),
        ("DAAD Study Scholarship", "DAAD Germany", 1800000, d10, "interview"),
        ("Commonwealth Scholarship", "UK FCDO", 3000000, d10, "offer"),
    ]
    for name, provider, amount, deadline, status in entries:
        s = client.post("/scholarships", json={
            "name": name, "provider": provider, "amount": amount,
            "deadline": deadline, "status": status}).get_json()
        print(f"Added #{s['id']}: {s['name']} ({s['provider']}) — "
              f"Rs {s['amount']}, deadline {s['deadline']}, status {s['status']}")

    moved = client.patch("/scholarships/2/status",
                         json={"status": "applied"}).get_json()
    print(f"Moved #{moved['id']} '{moved['name']}' to status: {moved['status']}")

    summary = client.get("/summary").get_json()
    print(f"Total scholarships: {summary['total']}")
    for status, count in summary["counts_by_status"].items():
        print(f"  {status}: {count}")
    print(f"Total value of offers: Rs {summary['total_offer_value']}")

    upcoming = client.get("/upcoming?days=30").get_json()
    print(f"Deadlines in the next 30 days: {len(upcoming)}")
    for s in upcoming:
        print(f"  {s['deadline']}: {s['name']} ({s['status']})")


if __name__ == "__main__":
    main()
