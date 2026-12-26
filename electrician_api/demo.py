"""Demo using Flask test_client (no server needed)."""
from electrician_api import create_app

def main():
    client = create_app().test_client()
    print("prices:", client.get("/prices").get_json())
    r = client.post("/jobs", json={"customer": "Ayesha", "service": "wiring",
                                   "date": "2027-01-10", "time": "09:00", "hours": 3})
    job = r.get_json()
    print("booked:", r.status_code, job)
    clash = client.post("/jobs", json={"customer": "Bilal", "service": "repair",
                                       "date": "2027-01-10", "time": "09:00"})
    print("slot clash:", clash.status_code, clash.get_json())
    em = client.post("/jobs", json={"customer": "Chen", "service": "repair",
                                    "date": "2027-01-10", "time": "14:00",
                                    "emergency": True}).get_json()
    print("emergency job:", em)
    client.post(f"/jobs/{job['id']}/complete")
    client.post(f"/jobs/{em['id']}/complete")
    print("revenue:", client.get("/revenue").get_json())
    print("summary:", client.get("/summary").get_json())
    print(f"Headline: revenue {client.get('/revenue').get_json()['total_revenue']} "
          f"from 2 completed jobs (wiring 3h + emergency repair)")

if __name__ == "__main__":
    main()
