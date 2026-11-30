"""Demo: create a study group, add members, schedule sessions."""
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from study_group_api.app import create_app


def main():
    client = create_app().test_client()
    day1 = (date.today() + timedelta(days=2)).isoformat()
    day2 = (date.today() + timedelta(days=5)).isoformat()

    group = client.post("/groups", json={
        "name": "Compiler Crew", "subject": "Compiler Construction",
        "max_members": 5}).get_json()
    print(f"Created group #{group['id']}: {group['name']} "
          f"({group['subject']}, max {group['max_members']} members)")

    for name, email in [("Usman", "usman@example.com"),
                        ("Ayesha", "ayesha@example.com"),
                        ("Bilal", "bilal@example.com")]:
        member = client.post(f"/groups/{group['id']}/members", json={
            "name": name, "email": email}).get_json()
        print(f"Joined #{member['id']}: {member['name']} ({member['email']})")

    for topic, day, start in [("Lexical Analysis", day1, "18:00"),
                              ("Parsing Practice", day2, "18:00")]:
        session = client.post(f"/groups/{group['id']}/sessions", json={
            "topic": topic, "date": day, "start_time": start,
            "duration_minutes": 90}).get_json()
        print(f"Scheduled session #{session['id']}: {session['topic']} on "
              f"{session['date']} at {session['start_time']} "
              f"({session['duration_minutes']} min)")

    detail = client.get(f"/groups/{group['id']}").get_json()
    print(f"Group '{detail['name']}' now has {len(detail['members'])} members "
          f"and {len(detail['sessions'])} sessions scheduled")


if __name__ == "__main__":
    main()
