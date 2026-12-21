import pytest
import requests

# Every test in this file is part of the regression suite.
pytestmark = pytest.mark.regression

# A valid shipment. Each case below changes just one field of it.
VALID = {
    "origin": "Karachi",
    "destination": "Lahore",
    "weight_kg": 12.5,
    "priority": "express",
}

# Marker meaning "remove this field from the payload".
MISSING = object()

# parametrize runs one test function many times, once per case below.
# xfail marks a case as an "expected failure": a known bug. With strict=True,
# the case fails the run if it unexpectedly passes, so we notice when the bug is fixed.
EMPTY_ORIGIN_BUG = pytest.mark.xfail(reason="BUG-001: API accepts empty origin", strict=True)
EMPTY_DESTINATION_BUG = pytest.mark.xfail(reason="BUG-001: API accepts empty destination", strict=True)


@pytest.mark.parametrize(
    "field, value",
    [
        pytest.param("weight_kg", 0, id="weight-zero"),
        pytest.param("weight_kg", -5, id="weight-negative"),
        pytest.param("weight_kg", "abc", id="weight-not-a-number"),
        pytest.param("origin", MISSING, id="origin-missing"),
        pytest.param("destination", MISSING, id="destination-missing"),
        pytest.param("priority", "urgent", id="priority-invalid"),
        pytest.param("origin", "", id="origin-empty", marks=EMPTY_ORIGIN_BUG),
        pytest.param("destination", "", id="destination-empty", marks=EMPTY_DESTINATION_BUG),
    ],
)
def test_invalid_shipment_returns_422(base_url, api_headers, field, value):
    # Bad input must be rejected with 422.
    payload = dict(VALID)
    if value is MISSING:
        del payload[field]
    else:
        payload[field] = value
    response = requests.post(f"{base_url}/shipments", json=payload, headers=api_headers, timeout=5)
    assert response.status_code == 422


@pytest.mark.parametrize("priority", ["standard", "express"])
def test_valid_priority_returns_201(base_url, api_headers, priority):
    # Both allowed priorities must be accepted.
    payload = {**VALID, "priority": priority}
    response = requests.post(f"{base_url}/shipments", json=payload, headers=api_headers, timeout=5)
    assert response.status_code == 201
