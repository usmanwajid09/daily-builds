"""Demo: add medications, log doses, check adherence and missed doses."""
import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medication_tracker_api.app import create_app


def main():
    client = create_app().test_client()
    today = date.today().isoformat()

    med1 = client.post("/medications", json={
        "name": "Metformin", "dosage": "500mg", "frequency_per_day": 2,
        "times": ["08:00", "20:00"],
    }).get_json()
    print(f"Added medication #{med1['id']}: {med1['name']} {med1['dosage']}, "
          f"{med1['frequency_per_day']}x/day at {', '.join(med1['times'])}")

    med2 = client.post("/medications", json={
        "name": "Vitamin D", "dosage": "1000 IU", "frequency_per_day": 1,
        "times": ["09:00"],
    }).get_json()
    print(f"Added medication #{med2['id']}: {med2['name']} {med2['dosage']}, "
          f"{med2['frequency_per_day']}x/day")

    for when in ("08:00", "20:00"):
        dose = client.post(f"/medications/{med1['id']}/doses",
                           json={"date": today, "time": when}).get_json()
        print(f"Logged dose #{dose['id']} for {med1['name']} at {dose['time']} "
              f"(taken={dose['taken']})")

    adherence = client.get(
        f"/medications/{med1['id']}/adherence?start={today}&end={today}"
    ).get_json()
    print(f"Adherence for {med1['name']} today: {adherence['taken_doses']}/"
          f"{adherence['expected_doses']} doses = "
          f"{adherence['adherence_percent']}%")

    adherence2 = client.get(
        f"/medications/{med2['id']}/adherence?start={today}&end={today}"
    ).get_json()
    print(f"Adherence for {med2['name']} today: {adherence2['taken_doses']}/"
          f"{adherence2['expected_doses']} doses = "
          f"{adherence2['adherence_percent']}% (no dose logged yet)")

    missed = client.get("/missed?days=1").get_json()
    print(f"Missed doses today: {len(missed)} entry — "
          f"{missed[0]['medication_name']} missing "
          f"{missed[0]['missed_doses']} dose")

    stats = client.get("/stats").get_json()
    print(f"Stats: {stats['total_medications']} medications, "
          f"{stats['total_doses_logged']} doses logged, "
          f"7-day adherence {stats['adherence_percent_7d']}%")


if __name__ == "__main__":
    main()
