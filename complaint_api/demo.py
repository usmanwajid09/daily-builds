"""Demo: file complaints, move one through the workflow, and show the SLA summary.

Runs standalone from any directory, using Flask's test client (no server).
"""
import os
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from complaint_api.app import create_app


def main():
    client = create_app().test_client()
    now = datetime.now(timezone.utc)

    fresh = client.post(
        "/complaints",
        json={
            "title": "Wrong amount charged",
            "description": "Charged twice for the same order.",
            "category": "billing",
            "priority": "high",
        },
    ).get_json()
    print(f"Filed complaint #{fresh['id']}: {fresh['title']} "
          f"({fresh['priority']}, SLA {fresh['sla_hours']}h, "
          f"breached={fresh['sla_breached']})")

    # An urgent complaint filed 6 hours ago: past its 4h SLA, still open.
    old = client.post(
        "/complaints",
        json={
            "title": "App crashes on checkout",
            "description": "Checkout fails every time.",
            "category": "service",
            "priority": "urgent",
            "created_at": (now - timedelta(hours=6)).isoformat(),
        },
    ).get_json()
    print(f"Filed complaint #{old['id']}: {old['title']} "
          f"({old['priority']}, SLA {old['sla_hours']}h, "
          f"breached={old['sla_breached']})")

    client.post(
        "/complaints",
        json={
            "title": "Parcel arrived damaged",
            "description": "Box was crushed in transit.",
            "category": "delivery",
            "priority": "medium",
        },
    )

    # Invalid category is rejected with 400.
    bad = client.post(
        "/complaints",
        json={"title": "Bad one", "category": "nope", "priority": "low"},
    )
    print(f"Invalid category rejected: {bad.status_code} {bad.get_json()}")

    listed = client.get("/complaints").get_json()
    print(f"Listed {len(listed)} complaints")

    billing = client.get("/complaints", query_string={"category": "billing"}).get_json()
    print(f"Billing complaints: {len(billing)}")

    # Move the fresh complaint through the workflow: open -> in_progress.
    moved = client.patch(
        f"/complaints/{fresh['id']}", json={"status": "in_progress"}
    ).get_json()
    print(f"Complaint #{moved['id']} moved to: {moved['status']}")

    # Skipping a step is rejected with 400.
    skipped = client.patch(
        f"/complaints/{fresh['id']}", json={"status": "closed"}
    )
    print(f"Skipped transition rejected: {skipped.status_code} "
          f"{skipped.get_json()}")

    summary = client.get("/complaints/summary").get_json()
    print(f"Summary: total={summary['total']}, "
          f"by_category={summary['by_category']}, "
          f"by_status={summary['by_status']}, "
          f"total_breached={summary['total_breached']}")


if __name__ == "__main__":
    main()
