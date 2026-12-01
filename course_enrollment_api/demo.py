"""Demo: create a course, enroll students, waitlist, drop, promote."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from course_enrollment_api.app import create_app


def main():
    client = create_app().test_client()

    course = client.post("/courses", json={
        "code": "CS4031", "title": "Compiler Construction",
        "capacity": 2}).get_json()
    print(f"Created course #{course['id']}: {course['code']} — "
          f"{course['title']} (capacity {course['capacity']})")

    students = []
    for name, email in [("Usman Wajid", "l236038@lhr.nu.edu.pk"),
                        ("Ayesha Khan", "ayesha@example.com"),
                        ("Bilal Ahmed", "bilal@example.com")]:
        student = client.post("/students",
                              json={"name": name, "email": email}).get_json()
        students.append(student)
        print(f"Registered student #{student['id']}: {student['name']} "
              f"({student['email']})")

    for student in students:
        result = client.post(f"/courses/{course['id']}/enroll",
                             json={"student_id": student["id"]}).get_json()
        extra = (f" (waitlist position {result['position']})"
                 if result["status"] == "waitlisted" else "")
        print(f"{student['name']}: {result['status']}{extra}")

    course = client.get(f"/courses/{course['id']}").get_json()
    print(f"Course now: {course['enrolled_count']} enrolled, "
          f"{course['waitlist_count']} waitlisted, "
          f"{course['seats_left']} seat(s) left")

    dropped = client.post(f"/courses/{course['id']}/drop",
                          json={"student_id": students[0]["id"]}).get_json()
    print(f"Dropped {students[0]['name']}; promoted student id "
          f"{dropped['promoted_student_id']} from the waitlist")

    course = client.get(f"/courses/{course['id']}").get_json()
    enrolled = ", ".join(s["name"] for s in course["enrolled"])
    print(f"Enrolled now: {enrolled}")

    schedule = client.get(f"/students/{students[2]['id']}/schedule").get_json()
    print(f"Bilal's schedule: {schedule['enrolled_count']} enrolled, "
          f"{schedule['waitlisted_count']} waitlisted — "
          f"{', '.join(c['code'] for c in schedule['enrolled'])}")


if __name__ == "__main__":
    main()
