"""Demo: log activities, print daily and weekly CO2 totals."""
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from carbon_footprint_api.app import create_app


def main():
    client = create_app().test_client()
    today = date.today().isoformat()
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    week_start = (date.today() - timedelta(days=date.today().weekday())).isoformat()

    activities = [
        ("car", 25, today, "Drive to university"),
        ("electricity", 8, today, "Home electricity"),
        ("bus", 12, yesterday, "Bus to Lahore"),
        ("beef", 0.5, yesterday, "Beef dinner"),
    ]
    for category, amount, day, desc in activities:
        act = client.post("/activities", json={
            "category": category, "amount": amount, "date": day,
            "description": desc}).get_json()
        print(f"Logged #{act['id']}: {act['amount']} {act['unit']} {act['category']} "
              f"on {act['date']} = {act['kg_co2e']} kg CO2e")

    daily = client.get(f"/summary/daily?date={today}").get_json()
    print(f"Daily total for {today}: {daily['total_kg_co2e']} kg CO2e "
          f"across {daily['activity_count']} activities")
    for category, total in sorted(daily["by_category"].items()):
        print(f"  {category}: {total} kg CO2e")

    weekly = client.get(f"/summary/weekly?start={week_start}").get_json()
    print(f"Weekly total ({weekly['week_start']} to {weekly['week_end']}): "
          f"{weekly['total_kg_co2e']} kg CO2e across "
          f"{weekly['activity_count']} activities")


if __name__ == "__main__":
    main()
