"""Demo: create requests, assign one, move statuses, flag an overdue one."""
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from maintenance_api.app import create_app


def main():
    client = create_app().test_client()
    today = date.today()
    yesterday = (today - timedelta(days=1)).isoformat()
    next_week = (today + timedelta(days=7)).isoformat()

    requests = [
        ("Leaking kitchen tap", "plumbing", "high", yesterday),
        ("Flickering hallway light", "electrical", "medium", next_week),
        ("AC not cooling", "hvac", "urgent", next_week),
    ]
    for title, category, priority, due in requests:
        req = client.post("/requests", json={
            "title": title, "category": category, "priority": priority,
            "due_date": due,
        }).get_json()
        print(f"Created request #{req['id']}: {req['title']} "
              f"({req['category']}, {req['priority']}, due {req['due_date']})")

    assigned = client.post("/requests/1/assign",
                           json={"assignee": "Ahmed the plumber"}).get_json()
    print(f"Assigned #{assigned['id']} to {assigned['assignee']}: "
          f"status moved to {assigned['status']}")

    resolved = client.post("/requests/2/status",
                           json={"status": "resolved"}).get_json()
    print(f"Request #{resolved['id']} moved open -> {resolved['status']}")

    bad = client.post("/requests/2/status", json={"status": "in_progress"})
    print(f"Reopening a resolved request -> {bad.status_code} "
          f"{bad.get_json()['error']}")

    overdue = client.get("/requests/overdue").get_json()
    print(f"Overdue requests: {len(overdue)} — "
          f"{overdue[0]['title']} (due {overdue[0]['due_date']}, "
          f"status {overdue[0]['status']})")

    stats = client.get("/stats").get_json()
    print(f"Stats: {stats['total_requests']} requests, {stats['open']} open, "
          f"{stats['in_progress']} in progress, {stats['resolved']} resolved, "
          f"{stats['overdue']} overdue")


if __name__ == "__main__":
    main()
