"""Demo: schedule yoga sessions, book one out, filter the schedule.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from yoga_studio_api.app import create_app


def main():
    client = create_app().test_client()
    sunrise = client.post("/sessions", json={"title": "Sunrise Flow", "instructor": "Ayesha",
                                             "level": "beginner", "day": "tuesday",
                                             "time": "06:30", "capacity": 1}).get_json()
    client.post("/sessions", json={"title": "Power Yoga", "instructor": "Bilal",
                                   "level": "advanced", "day": "tuesday", "time": "18:00"})
    print(f"Session {sunrise['id']}: {sunrise['title']} ({sunrise['level']}) spots {sunrise['spots_left']}")
    print(f"Book Usman: {client.post(f'/sessions/{sunrise['id']}/book', json={'member_name': 'Usman'}).get_json()}")
    full = client.post(f"/sessions/{sunrise['id']}/book", json={"member_name": "Hamza"})
    print(f"Book Hamza into full session -> {full.status_code}: {full.get_json()}")
    tuesday = client.get("/sessions?day=tuesday").get_json()
    print(f"Tuesday schedule: {[(s['title'], s['time']) for s in tuesday]}")


if __name__ == "__main__":
    main()
