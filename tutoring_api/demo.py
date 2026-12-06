"""Demo: create a tutor, book sessions, clash (rejected), complete, rate.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tutoring_api.app import create_app


def main():
    client = create_app().test_client()

    tutor = client.post(
        "/tutors",
        json={
            "name": "Ayesha Khan",
            "subjects": ["Math", "Physics"],
            "hourly_rate": 2000,
        },
    ).get_json()
    print(f"Created tutor: {tutor}")

    session1 = client.post(
        "/sessions",
        json={
            "tutor_id": tutor["id"],
            "student_name": "Usman Wajid",
            "subject": "Math",
            "date": "2026-12-20",
            "start_time": "15:00",
            "duration_minutes": 60,
        },
    ).get_json()
    print(f"Booked session 1: {session1} (cost: {session1['cost']})")

    clash = client.post(
        "/sessions",
        json={
            "tutor_id": tutor["id"],
            "student_name": "Hamza",
            "subject": "Physics",
            "date": "2026-12-20",
            "start_time": "15:30",
            "duration_minutes": 30,
        },
    )
    print(f"Overlapping session at 15:30 -> {clash.status_code}: "
          f"{clash.get_json()}")

    session2 = client.post(
        "/sessions",
        json={
            "tutor_id": tutor["id"],
            "student_name": "Hamza",
            "subject": "Physics",
            "date": "2026-12-20",
            "start_time": "17:00",
            "duration_minutes": 60,
        },
    ).get_json()
    print(f"Booked session 2: {session2} (cost: {session2['cost']})")

    completed = client.post(
        f"/sessions/{session1['id']}/complete"
    ).get_json()
    print(f"Completed session {session1['id']}: status "
          f"{completed['status']}")

    rated = client.post(
        f"/sessions/{session1['id']}/rate",
        json={"rating": 5, "comment": "Great lesson!"},
    ).get_json()
    print(f"Rated session {session1['id']}: rating {rated['rating']}, "
          f"comment '{rated['comment']}'")

    tutor = client.get(f"/tutors/{tutor['id']}").get_json()
    print(f"Tutor average rating: {tutor['average_rating']} "
          f"({tutor['ratings_count']} rating)")

    earnings = client.get(f"/tutors/{tutor['id']}/earnings").get_json()
    print(f"Earnings: {earnings['total_earnings']} from "
          f"{earnings['completed_sessions']} completed session(s)")


if __name__ == "__main__":
    main()
