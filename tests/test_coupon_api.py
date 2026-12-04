"""Tests for the coupon_api Flask app, using Flask's test client."""
import pytest

from coupon_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _coupon(client, code="SAVE10", **extra):
    payload = {
        "code": code,
        "discount_type": "percent",
        "discount_value": 10,
    }
    payload.update(extra)
    return client.post("/coupons", json=payload)


def test_list_starts_empty(client):
    assert client.get("/coupons").get_json() == []


def test_create_coupon_returns_201(client):
    resp = _coupon(
        client, "welcome20", discount_value=20, usage_limit=5,
        expires_at="2099-01-01T00:00:00Z",
    )
    assert resp.status_code == 201
    assert resp.get_json() == {
        "code": "WELCOME20",
        "discount_type": "percent",
        "discount_value": 20,
        "expires_at": "2099-01-01T00:00:00Z",
        "usage_limit": 5,
        "uses": 0,
        "active": True,
    }


def test_create_defaults_no_expiry_no_limit(client):
    coupon = _coupon(client).get_json()
    assert coupon["expires_at"] is None
    assert coupon["usage_limit"] is None
    assert coupon["uses"] == 0
    assert coupon["active"] is True


def test_code_is_uppercased_and_lookup_is_case_insensitive(client):
    _coupon(client, "mixedCase")
    fetched = client.get("/coupons/mIxEdCaSe").get_json()
    assert fetched["code"] == "MIXEDCASE"


def test_duplicate_code_is_409_case_insensitive(client):
    _coupon(client, "SAVE10")
    assert _coupon(client, "save10").status_code == 409
    assert _coupon(client, "SAVE10").status_code == 409


def test_create_validation_errors(client):
    assert _coupon(client, "").status_code == 400
    assert _coupon(client, "   ").status_code == 400
    assert _coupon(client, 42).status_code == 400
    assert client.post("/coupons", json={"code": "X"}).status_code == 400
    assert _coupon(client, "X", discount_type="bogus").status_code == 400
    assert _coupon(client, "X", discount_type="Percent").status_code == 400
    assert _coupon(client, "X", discount_value=0).status_code == 400
    assert _coupon(client, "X", discount_value=-5).status_code == 400
    assert _coupon(client, "X", discount_value="ten").status_code == 400
    assert _coupon(client, "X", discount_value=True).status_code == 400
    assert _coupon(client, "X", discount_value=100).status_code == 201
    assert _coupon(
        client, "Y", discount_type="fixed", discount_value=500
    ).status_code == 201
    assert _coupon(client, "Z1", expires_at="not-a-date").status_code == 400
    assert _coupon(client, "Z2", expires_at=12345).status_code == 400
    assert _coupon(client, "Z3", usage_limit=0).status_code == 400
    assert _coupon(client, "Z4", usage_limit=-2).status_code == 400
    assert _coupon(client, "Z5", usage_limit=1.5).status_code == 400
    assert _coupon(client, "Z6", usage_limit="3").status_code == 400
    assert client.post("/coupons", json="not an object").status_code == 400
    assert client.post("/coupons").status_code == 400


def test_get_coupon_and_404(client):
    _coupon(client, "SAVE10")
    assert client.get("/coupons/SAVE10").get_json()["discount_value"] == 10
    assert client.get("/coupons/save10").status_code == 200
    assert client.get("/coupons/NOPE").status_code == 404
    assert client.get("/coupons/NOPE").get_json() == {
        "error": "coupon NOPE not found"
    }


def test_list_coupons(client):
    _coupon(client, "B-CODE")
    _coupon(client, "A-CODE")
    codes = [c["code"] for c in client.get("/coupons").get_json()]
    assert codes == ["A-CODE", "B-CODE"]


def test_validate_percent_discount(client):
    _coupon(client, "SAVE10")
    resp = client.post("/coupons/save10/validate", json={"cart_total": 250})
    assert resp.status_code == 200
    assert resp.get_json() == {
        "code": "SAVE10",
        "valid": True,
        "discount": 25.0,
        "final_total": 225.0,
    }


def test_validate_percent_rounds_to_2dp(client):
    _coupon(client, "P33", discount_value=33)
    resp = client.post("/coupons/P33/validate", json={"cart_total": 19.99})
    assert resp.get_json()["discount"] == 6.6
    assert resp.get_json()["final_total"] == 13.39


def test_validate_fixed_discount_and_cap(client):
    _coupon(client, "FLAT50", discount_type="fixed", discount_value=50)
    resp = client.post("/coupons/FLAT50/validate", json={"cart_total": 30})
    assert resp.get_json()["discount"] == 30
    assert resp.get_json()["final_total"] == 0
    resp = client.post("/coupons/FLAT50/validate", json={"cart_total": 80})
    assert resp.get_json()["discount"] == 50
    assert resp.get_json()["final_total"] == 30


def test_validate_does_not_consume_uses(client):
    _coupon(client, "SAVE10", usage_limit=1)
    client.post("/coupons/SAVE10/validate", json={"cart_total": 100})
    assert client.get("/coupons/SAVE10").get_json()["uses"] == 0


def test_validate_errors(client):
    _coupon(client, "SAVE10")
    assert client.post("/coupons/NOPE/validate", json={"cart_total": 10}).status_code == 404
    assert client.post("/coupons/SAVE10/validate", json={}).status_code == 400
    assert client.post("/coupons/SAVE10/validate", json={"cart_total": 0}).status_code == 400
    assert client.post("/coupons/SAVE10/validate", json={"cart_total": -1}).status_code == 400
    assert client.post("/coupons/SAVE10/validate", json={"cart_total": "10"}).status_code == 400
    assert client.post("/coupons/SAVE10/validate", json={"cart_total": True}).status_code == 400
    assert client.post("/coupons/SAVE10/validate").status_code == 400


def test_validate_expired_is_409(client):
    _coupon(client, "OLD", expires_at="2020-01-01T00:00:00Z")
    resp = client.post("/coupons/OLD/validate", json={"cart_total": 100})
    assert resp.status_code == 409
    assert "expired" in resp.get_json()["error"]


def test_validate_exhausted_is_409(client):
    _coupon(client, "ONCE", usage_limit=1)
    client.post("/coupons/ONCE/redeem", json={"cart_total": 100})
    resp = client.post("/coupons/ONCE/validate", json={"cart_total": 100})
    assert resp.status_code == 409
    assert "exhausted" in resp.get_json()["error"]


def test_redeem_increments_uses_and_reports_remaining(client):
    _coupon(client, "SAVE10", usage_limit=3)
    first = client.post("/coupons/SAVE10/redeem", json={"cart_total": 100})
    assert first.status_code == 200
    assert first.get_json() == {
        "code": "SAVE10",
        "valid": True,
        "discount": 10.0,
        "final_total": 90.0,
        "uses": 1,
        "uses_remaining": 2,
    }
    second = client.post("/coupons/SAVE10/redeem", json={"cart_total": 50})
    assert second.get_json()["uses"] == 2
    assert second.get_json()["uses_remaining"] == 1
    third = client.post("/coupons/SAVE10/redeem", json={"cart_total": 50})
    assert third.get_json()["uses_remaining"] == 0
    fourth = client.post("/coupons/SAVE10/redeem", json={"cart_total": 50})
    assert fourth.status_code == 409
    assert client.get("/coupons/SAVE10").get_json()["uses"] == 3


def test_redeem_unlimited_reports_null_remaining(client):
    _coupon(client, "SAVE10")
    resp = client.post("/coupons/SAVE10/redeem", json={"cart_total": 100})
    assert resp.get_json()["uses_remaining"] is None
    assert resp.get_json()["uses"] == 1


def test_redeem_errors(client):
    _coupon(client, "SAVE10")
    assert client.post("/coupons/NOPE/redeem", json={"cart_total": 10}).status_code == 404
    assert client.post("/coupons/SAVE10/redeem", json={"cart_total": 0}).status_code == 400
    assert client.post("/coupons/SAVE10/redeem", json={}).status_code == 400
    assert client.get("/coupons/SAVE10").get_json()["uses"] == 0


def test_redeem_expired_is_409(client):
    _coupon(client, "OLD", expires_at="2020-06-01T12:00:00+00:00")
    assert client.post("/coupons/OLD/redeem", json={"cart_total": 100}).status_code == 409
    assert client.get("/coupons/OLD").get_json()["uses"] == 0


def test_naive_expiry_treated_as_utc(client):
    _coupon(client, "FUTURE", expires_at="2099-01-01T00:00:00")
    assert client.post("/coupons/FUTURE/validate", json={"cart_total": 10}).status_code == 200
    _coupon(client, "PAST", expires_at="2020-01-01T00:00:00")
    assert client.post("/coupons/PAST/validate", json={"cart_total": 10}).status_code == 409


def test_delete_coupon(client):
    _coupon(client, "GONE")
    assert client.delete("/coupons/gone").get_json() == {"deleted": "GONE"}
    assert client.get("/coupons/GONE").status_code == 404
    assert client.delete("/coupons/GONE").status_code == 404


def test_unknown_route_is_404(client):
    assert client.get("/nope").status_code == 404
