"""Demo: book lessons, clash (rejected), complete one, check progress.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from driving_school_api.app import create_app


def main():
    client = create_app().test_client()
    instructor = client.post("/instructors", json={
        "name": "Ali Raza", "licence_number": "LIC-001", "transmission": "manual"}).get_json()
    student = client.post("/students", json={
        "name": "Usman Wajid", "required_lessons": 10}).get_json()
    print(f"Instructor {instructor['id']}: {instructor['name']}; "
          f"student {student['id']}: {student['name']}")
    lesson = client.post("/lessons", json={
        "instructor_id": instructor["id"], "student_id": student["id"],
        "date": "2026-12-20", "start_time": "10:00", "duration_minutes": 60}).get_json()
    print(f"Booked lesson {lesson['id']}: {lesson['date']} {lesson['start_time']} ({lesson['status']})")
    clash = client.post("/lessons", json={
        "instructor_id": instructor["id"], "student_id": student["id"],
        "date": "2026-12-20", "start_time": "10:30", "duration_minutes": 60})
    print(f"Overlapping lesson at 10:30 -> {clash.status_code}: {clash.get_json()}")
    done = client.post(f"/lessons/{lesson['id']}/complete").get_json()
    print(f"Lesson {done['id']}: {done['status']}")
    progress = client.get(f"/students/{student['id']}/progress").get_json()
    print(f"Progress: {progress['completed_lessons']}/{progress['required_lessons']} "
          f"({progress['percent_complete']}%), ready_for_test={progress['ready_for_test']}")


if __name__ == "__main__":
    main()
