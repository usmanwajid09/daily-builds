"""Demo: resident cats, a full visit slot, and an adoption."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cat_cafe_api.cat_cafe_api import create_app


def main():
    client = create_app(capacity_per_slot=6).test_client()
    mochi = client.post("/cats", json={
        "name": "Mochi", "breed": "British Shorthair", "age_years": 2,
        "adoption_fee": 90}).get_json()
    client.post("/cats", json={
        "name": "Chairman Meow", "age_years": 11,
        "available_for_adoption": False})
    print(f"residents: {[c['name'] for c in client.get('/cats').get_json()['cats']]}")

    visit = client.post("/visits", json={
        "visitor_name": "Ayesha", "date": "2026-12-27", "slot": "12:00",
        "party_size": 4}).get_json()
    print(f"visit #{visit['id']}: party of {visit['party_size']} at "
          f"{visit['slot']}, price {visit['price']:.2f}")
    overflow = client.post("/visits", json={
        "visitor_name": "Bilal", "date": "2026-12-27", "slot": "12:00",
        "party_size": 3})
    print(f"over-capacity booking -> {overflow.status_code}: "
          f"{overflow.get_json()['error']}")

    application = client.post("/adoption-applications", json={
        "cat_id": mochi["id"], "applicant_name": "Ayesha",
        "email": "ayesha@example.com"}).get_json()
    approved = client.post(
        f"/adoption-applications/{application['id']}/approve").get_json()
    print(f"adoption of {approved['cat_name']} by "
          f"{approved['applicant_name']}: {approved['status']} "
          f"(fee {approved['adoption_fee']:.2f})")
    print("summary:", client.get("/summary").get_json())


if __name__ == "__main__":
    main()
