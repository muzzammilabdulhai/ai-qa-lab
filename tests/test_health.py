import pytest
import requests

# Every test in this file is part of the regression suite.
pytestmark = pytest.mark.regression


# smoke = critical quick check.
@pytest.mark.smoke
def test_health(base_url):
    # pytest passes in base_url from the fixture in conftest.py.
    response = requests.get(f"{base_url}/health", timeout=5)

    # The health check needs no API key.
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
