"""Demo: create tickets, walk the status workflow, assign, and check SLA breaches."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timedelta, timezone

from support_ticket_api.app import create_app


def main():
    client = create_app().test_client()
    now = datetime.now(timezone.utc)

    bug = client.post(
        "/tickets",
        json={
            "title": "Login page crashes on Safari",
            "description": "500 error when submitting the login form.",
            "priority": "high",
        },
    ).get_json()
    print(f"Created ticket #{bug['id']}: {bug['title']!r} "
          f"(priority {bug['priority']}, status {bug['status']}, "
          f"created_at {bug['created_at']})")

    assigned = client.post(
        f"/tickets/{bug['id']}/assign", json={"assignee": "ali"}
    ).get_json()
    print(f"Ticket #{bug['id']} assigned to {assigned['assignee']}")

    for step in ("in_progress", "resolved", "closed"):
        moved = client.post(
            f"/tickets/{bug['id']}/status", json={"status": step}
        ).get_json()
        print(f"Ticket #{bug['id']} -> {moved['status']}")

    bad_jump = client.post(
        f"/tickets/{bug['id']}/status", json={"status": "in_progress"}
    )
    print(f"Reopening a closed ticket rejected: {bad_jump.status_code} "
          f"{bad_jump.get_json()}")

    # SLA demo: one old urgent ticket (breached, 4h SLA), one old low
    # ticket (not breached, 120h SLA), one fresh urgent ticket.
    old_urgent = client.post(
        "/tickets",
        json={
            "title": "Payment gateway down",
            "priority": "urgent",
            "created_at": (now - timedelta(hours=10)).isoformat(),
        },
    ).get_json()
    old_low = client.post(
        "/tickets",
        json={
            "title": "Typo on the about page",
            "priority": "low",
            "created_at": (now - timedelta(hours=10)).isoformat(),
        },
    ).get_json()
    fresh_urgent = client.post(
        "/tickets",
        json={"title": "New urgent report", "priority": "urgent"},
    ).get_json()
    print(f"Created old urgent ticket #{old_urgent['id']} (10h old, SLA 4h), "
          f"old low ticket #{old_low['id']} (10h old, SLA 120h), "
          f"fresh urgent ticket #{fresh_urgent['id']}")

    breached = client.get("/tickets/sla-breached").get_json()
    print(f"SLA-breached tickets: {len(breached)}")
    for ticket in breached:
        print(f"  #{ticket['id']} {ticket['title']!r} ({ticket['priority']}, "
              f"age {ticket['age_hours']}h, sla_breached={ticket['sla_breached']})")

    deleted = client.delete(f"/tickets/{old_low['id']}").get_json()
    print(f"Deleted ticket: {deleted}")
    remaining = client.get("/tickets").get_json()
    print(f"Tickets remaining: {len(remaining)}")


if __name__ == "__main__":
    main()
