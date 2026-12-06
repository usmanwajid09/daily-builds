"""Demo: add medicines, check low-stock alerts, prescribe, dispense,
then fail to dispense a prescription that exceeds the remaining stock.

Runs against Flask's test client — no server is started.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pharmacy_api.app import create_app


def main():
    client = create_app().test_client()

    paracetamol = client.post(
        "/medicines",
        json={
            "name": "Paracetamol",
            "price": 150,
            "stock": 10,
            "low_stock_threshold": 5,
        },
    ).get_json()
    print(f"Added medicine: {paracetamol}")

    amoxicillin = client.post(
        "/medicines",
        json={
            "name": "Amoxicillin",
            "price": 450,
            "stock": 3,
            "low_stock_threshold": 5,
        },
    ).get_json()
    print(f"Added medicine: {amoxicillin}")

    low = client.get("/medicines/low-stock").get_json()
    print(f"Low-stock alerts: {low}")

    prescription = client.post(
        "/prescriptions",
        json={
            "doctor_name": "Dr. Ayesha Khan",
            "patient_name": "Usman Wajid",
            "items": [
                {"medicine_id": paracetamol["id"], "quantity": 2},
                {"medicine_id": amoxicillin["id"], "quantity": 1},
            ],
        },
    ).get_json()
    print(f"Created prescription: {prescription}")
    print(f"Total cost: {prescription['total_cost']}")

    dispensed = client.post(
        f"/prescriptions/{prescription['id']}/dispense"
    ).get_json()
    print(f"Dispensed prescription {prescription['id']}: {dispensed}")

    remaining = client.get("/medicines").get_json()
    print(f"Remaining stock: {remaining}")

    second = client.post(
        "/prescriptions",
        json={
            "doctor_name": "Dr. Ayesha Khan",
            "patient_name": "Usman Wajid",
            "items": [{"medicine_id": amoxicillin["id"], "quantity": 5}],
        },
    ).get_json()
    print(f"Created second prescription: {second}")

    failed = client.post(f"/prescriptions/{second['id']}/dispense")
    print(f"Dispensing 5x Amoxicillin -> {failed.status_code}: "
          f"{failed.get_json()}")


if __name__ == "__main__":
    main()
