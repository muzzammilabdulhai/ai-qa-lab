# Shared fixtures. pytest loads this file automatically, so tests need no import.
import pytest


@pytest.fixture
def base_url():
    # Where the running API lives.
    return "http://127.0.0.1:8000"


@pytest.fixture
def api_headers():
    # Header that the /shipments endpoints require.
    return {"X-API-Key": "test-key-123"}
