# Shared fixtures. pytest loads this file automatically, so tests need no import.
import pytest
import requests


@pytest.fixture
def base_url():
    # Where the running API lives.
    return "http://127.0.0.1:8000"


@pytest.fixture
def api_headers():
    # Header that the /shipments endpoints require.
    return {"X-API-Key": "test-key-123"}


# autouse=True means this runs before every test, without being asked for.
@pytest.fixture(autouse=True)
def reset_rate_limit(base_url):
    # Clear the rate-limit history so earlier tests can't cause a 429.
    response = requests.post(f"{base_url}/test/reset", timeout=5)
    # Stop here with a clear error if the reset did not work.
    assert response.status_code == 200, "Reset failed: restart the server with test mode on"
