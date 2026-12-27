"""Demo: dispatch a few locksmith jobs and print revenue."""
try:
    from .locksmith_dispatch_api import create_app
except ImportError:
    from locksmith_dispatch_api import create_app


def main():
    client = create_app().test_client()
    tech = client.post("/technicians", json={"name": "Sam", "daily_cap": 6}).get_json()
    jobs = [
        {"customer": "Ayesha", "service": "lockout", "address": "12 Mall Rd",
         "emergency": True, "date": "2026-12-28"},
        {"customer": "Bilal", "service": "lock_install", "address": "4 Canal Rd",
         "date": "2026-12-28"},
        {"customer": "Chen", "service": "rekey", "address": "9 Lake View",
         "date": "2026-12-28"},
    ]
    for payload in jobs:
        job = client.post("/jobs", json=payload).get_json()
        client.post(f"/jobs/{job['id']}/dispatch",
                    json={"technician_id": tech["id"]})
        done = client.post(f"/jobs/{job['id']}/complete").get_json()
        print(f"job {done['id']}: {done['service']} for {done['customer']} "
              f"-> ${done['price']:.2f} ({done['status']})")
    summary = client.get("/summary").get_json()
    print(f"Completed: {summary['completed']}  Revenue: ${summary['revenue']:.2f}")


if __name__ == "__main__":
    main()
