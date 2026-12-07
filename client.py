"""HTTP client for the penguin_predict backend."""

import os

import requests

TIMEOUT_SECONDS = 120


class BackendError(Exception):
    """Raised when the backend rejects the file or cannot be reached."""


def predict(file_name, file_bytes):
    """Send a CSV to POST /predict and return the JSON result."""
    backend_url = os.environ.get("BACKEND_URL")
    if not backend_url:
        raise BackendError("BACKEND_URL is not set.")
    url = f"{backend_url}/predict"
    try:
        response = requests.post(
            url,
            files={"file": (file_name, file_bytes, "text/csv")},
            timeout=TIMEOUT_SECONDS,
        )
    except requests.RequestException as err:
        raise BackendError(f"Cannot connect to the backend at {url}.") from err
    if response.status_code == 422:
        detail = response.json().get("detail", "invalid file")
        raise BackendError(f"The backend rejected the file: {detail}")
    if not response.ok:
        raise BackendError(f"Backend error {response.status_code}.")
    return response.json()
