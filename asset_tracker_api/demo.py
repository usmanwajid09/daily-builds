"""Demo: register assets, depreciate them, assign to people, value the portfolio."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asset_tracker_api.app import create_app

AS_OF = "2026-12-01"


def main():
    client = create_app().test_client()

    assets = [
        ("MacBook Pro 14", "laptop", 450000, "2024-12-01", 5, "Usman"),
        ("Office Chair", "furniture", 60000, "2025-12-01", 10, "Usman"),
        ("iPhone 15", "phone", 280000, "2025-12-01", 3, None),
    ]
    for name, category, value, bought, life, person in assets:
        asset = client.post("/assets", json={
            "name": name, "category": category, "purchase_value": value,
            "purchase_date": bought, "useful_life_years": life,
            "assigned_to": person}).get_json()
        print(f"Registered #{asset['id']}: {asset['name']} ({asset['category']}) "
              f"bought Rs {asset['purchase_value']} on {asset['purchase_date']}, "
              f"life {asset['useful_life_years']} yrs")

    for asset_id in (1, 2, 3):
        asset = client.get(f"/assets/{asset_id}",
                           query_string={"as_of": AS_OF}).get_json()
        print(f"Asset #{asset_id} {asset['name']}: current value "
              f"Rs {asset['current_value']} as of {AS_OF} "
              f"(assigned to {asset['assigned_to'] or 'nobody'})")

    phone = client.post("/assets/3/assign",
                        json={"assigned_to": "Hamza"}).get_json()
    print(f"Assigned iPhone 15 to {phone['assigned_to']}")

    portfolio = client.get("/portfolio", query_string={"as_of": AS_OF}).get_json()
    print(f"Portfolio: {portfolio['asset_count']} assets, "
          f"purchase value Rs {portfolio['total_purchase_value']}, "
          f"current value Rs {portfolio['total_current_value']}, "
          f"depreciation Rs {portfolio['total_depreciation']}")
    for category, stats in sorted(portfolio["by_category"].items()):
        print(f"  {category}: {stats['count']} asset(s), "
              f"Rs {stats['current_value']}")
    for person, stats in sorted(portfolio["by_person"].items()):
        print(f"  {person}: {stats['count']} asset(s), "
              f"Rs {stats['current_value']}")


if __name__ == "__main__":
    main()
