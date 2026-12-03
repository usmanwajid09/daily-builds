"""Demo for grade_calculator_api: adds courses with letter grades and
percentages, then prints the weighted GPA. Run from the repo root:

    python grade_calculator_api/demo.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grade_calculator_api.app import create_app


def main():
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    courses = [
        {"name": "Data Structures", "credits": 3, "grade": "A"},
        {"name": "Operating Systems", "credits": 4, "grade": 85},
        {"name": "Databases", "credits": 3, "grade": "B"},
        {"name": "Compiler Construction", "credits": 3, "grade": 72},
    ]
    print("Added courses:")
    for payload in courses:
        course = client.post("/courses", json=payload).get_json()
        print(f"  - {course['name']}: {course['credits']} credits, "
              f"grade {course['grade']} ({course['points']} points)")

    summary = client.get("/gpa").get_json()
    print(f"\nWeighted GPA: {summary['gpa']} over "
          f"{summary['total_credits']} credits")

    bad = client.post("/courses", json={
        "name": "Bad Course", "credits": 3, "grade": "Z"})
    print(f"\nBad grade letter -> {bad.status_code}: "
          f"{bad.get_json()['error']}")
    bad_pct = client.post("/courses", json={
        "name": "Bad Course", "credits": 3, "grade": 150})
    print(f"Percentage out of range -> {bad_pct.status_code}: "
          f"{bad_pct.get_json()['error']}")


if __name__ == "__main__":
    main()
