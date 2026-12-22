"""EBO Brain HTTP client package for communicating with ebo_body."""

from .client import (
    ALLOWED_ACTIONS,
    DEFAULT_BODY_CONFIG_PATH,
    BodyClient,
    BodyClientConfig,
    BodyClientError,
)

__all__ = [
    "ALLOWED_ACTIONS",
    "DEFAULT_BODY_CONFIG_PATH",
    "BodyClient",
    "BodyClientConfig",
    "BodyClientError",
]
