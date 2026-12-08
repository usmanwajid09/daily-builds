"""Demo: book music lessons and show the teacher slot-conflict guard.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from music_lesson_api.app import create_app


def main():
    client = create_app().test_client()
    lesson = client.post("/lessons", json={"teacher": "Ms Khan", "student": "Usman",
                                           "instrument": "piano",
                                           "slot": "2026-12-09 16:00"}).get_json()
    print(f"Lesson {lesson['id']}: {lesson['student']} / {lesson['instrument']} "
          f"with {lesson['teacher']} at {lesson['slot']} ({lesson['status']})")
    clash = client.post("/lessons", json={"teacher": "Ms Khan", "student": "Hamza",
                                          "instrument": "guitar", "slot": "2026-12-09 16:00"})
    print(f"Same teacher, same slot -> {clash.status_code}: {clash.get_json()}")
    done = client.post(f"/lessons/{lesson['id']}/complete").get_json()
    print(f"Lesson {done['id']} now: {done['status']}")
    print(f"Piano lessons: {len(client.get('/lessons?instrument=piano').get_json())}")


if __name__ == "__main__":
    main()
