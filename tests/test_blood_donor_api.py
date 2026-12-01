"""Tests for the blood donor registry API."""
import pytest

from blood_donor_api.app import create_app

AS_OF = "2026-12-01"


@pytest.fixture()
def client():
    return create_app().test_client()


def _donor(client, name="Ayesha Khan", group="O-", phone="0300-1111111",
           city="Lahore", last=None):
    resp = client.post("/donors", json={
        "name": name, "blood_group": group, "phone": phone,
        "city": city, "last_donation_date": last})
    assert resp.status_code == 201
    return resp.get_json()


def test_create_donor(client):
    donor = _donor(client)
    assert donor["blood_group"] == "O-"
    assert donor["eligible"] is True
    assert donor["donation_count"] == 0


def test_create_donor_validation(client):
    resp = client.post("/donors", json={
        "name": "X", "blood_group": "Z+", "phone": "1", "city": "Lahore"})
    assert resp.status_code == 400
    resp = client.post("/donors", json={
        "name": "X", "blood_group": "a+", "phone": "1", "city": "Lahore"})
    assert resp.status_code == 201  # lower-case group is normalised
    assert resp.get_json()["blood_group"] == "A+"
    resp = client.post("/donors", json={
        "name": " ", "blood_group": "O-", "phone": "1", "city": "Lahore"})
    assert resp.status_code == 400
    resp = client.post("/donors", json={
        "name": "X", "blood_group": "O-", "phone": "1", "city": "Lahore",
        "last_donation_date": "2027-01-01"})
    assert resp.status_code == 400


def test_match_compatibility(client):
    _donor(client, "Ayesha", "O-")
    _donor(client, "Bilal", "A+")
    _donor(client, "Sara", "B+")
    _donor(client, "Danish", "AB+")
    match = client.get(f"/match/A+", query_string={"as_of": AS_OF}).get_json()
    assert match["compatible_groups"] == ["A+", "A-", "O+", "O-"]
    assert [d["name"] for d in match["donors"]] == ["Ayesha", "Bilal"]
    match = client.get("/match/O-", query_string={"as_of": AS_OF}).get_json()
    assert [d["name"] for d in match["donors"]] == ["Ayesha"]
    match = client.get("/match/AB+", query_string={"as_of": AS_OF}).get_json()
    assert match["donor_count"] == 4
    assert client.get("/match/ZZ").status_code == 400


def test_match_excludes_ineligible(client):
    _donor(client, "Ayesha", "O-")
    _donor(client, "Danish", "O+", last="2026-11-20")  # 11 days ago
    match = client.get("/match/O+", query_string={"as_of": AS_OF}).get_json()
    assert [d["name"] for d in match["donors"]] == ["Ayesha"]
    match = client.get("/match/O+", query_string={
        "as_of": AS_OF, "eligible_only": "false"}).get_json()
    assert match["donor_count"] == 2


def test_fifty_six_day_gap(client):
    donor = _donor(client, last="2026-10-06")  # exactly 56 days before 2026-12-01
    status = client.get(f"/donors/{donor['id']}/eligible",
                        query_string={"as_of": AS_OF}).get_json()
    assert status["eligible"] is True
    assert status["next_eligible_date"] is None
    donor = _donor(client, "Late", "A+", last="2026-10-07")  # 55 days
    status = client.get(f"/donors/{donor['id']}/eligible",
                        query_string={"as_of": AS_OF}).get_json()
    assert status["eligible"] is False
    assert status["next_eligible_date"] == "2026-12-02"


def test_record_donation_enforces_gap(client):
    donor = _donor(client, last="2026-11-20")
    resp = client.post(f"/donors/{donor['id']}/donate", json={"date": AS_OF})
    assert resp.status_code == 409
    donor = _donor(client, "Fresh", "B+")
    resp = client.post(f"/donors/{donor['id']}/donate", json={"date": AS_OF})
    assert resp.status_code == 200
    assert resp.get_json()["donation_count"] == 1
    assert resp.get_json()["last_donation_date"] == AS_OF
    assert client.post("/donors/99/donate", json={"date": AS_OF}).status_code == 404


def test_list_filters(client):
    _donor(client, "Ayesha", "O-", city="Lahore")
    _donor(client, "Sara", "B+", city="Karachi")
    assert len(client.get("/donors").get_json()) == 2
    assert len(client.get("/donors",
                          query_string={"blood_group": "O-"}).get_json()) == 1
    assert len(client.get("/donors",
                          query_string={"city": "Karachi"}).get_json()) == 1
    assert client.get("/donors",
                      query_string={"blood_group": "ZZ"}).status_code == 400


def test_stats(client):
    _donor(client, "Ayesha", "O-")
    _donor(client, "Bilal", "A+", last="2026-09-01")
    stats = client.get("/stats", query_string={"as_of": AS_OF}).get_json()
    assert stats["donor_count"] == 2
    assert stats["eligible_count"] == 2
    assert stats["total_donations"] == 1
    assert stats["by_group"]["A+"]["total"] == 1


def test_delete_donor(client):
    donor = _donor(client)
    assert client.delete(f"/donors/{donor['id']}").status_code == 200
    assert client.get(f"/donors/{donor['id']}").status_code == 404
    assert client.delete("/donors/99").status_code == 404
