"""Small Python SDK for the FleetMind Ops API."""

from .client import (
    AuthError,
    FleetMindClient,
    FleetMindConnectionError,
    FleetMindError,
    NotFoundError,
    RateLimitError,
    ValidationError,
)

__version__ = "1.0.0"

__all__ = [
    "AuthError",
    "FleetMindClient",
    "FleetMindConnectionError",
    "FleetMindError",
    "NotFoundError",
    "RateLimitError",
    "ValidationError",
]
