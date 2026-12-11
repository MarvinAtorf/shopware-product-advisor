"""Minimal Shopware Admin API client (OAuth client credentials, urllib only).

Used by scripts/seed_products.py and tools/product_images. Errors end the
command with SystemExit and a short message, because both callers are CLIs.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from advisor.source import read_env_file

ADMIN_ENV_KEYS = ("SHOPWARE_URL", "SHOPWARE_ACCESS_KEY_ID", "SHOPWARE_SECRET_ACCESS_KEY")


class ShopwareClient:
    """Minimal Admin API client. The access token is kept in memory only."""

    def __init__(self, base_url: str, access_key_id: str, secret: str) -> None:
        self.base_url = base_url.rstrip("/")
        self._access_key_id = access_key_id
        self._secret = secret
        self._token: str | None = None

    @classmethod
    def from_env_values(cls, values: dict[str, str]) -> ShopwareClient:
        missing = [key for key in ADMIN_ENV_KEYS if not values.get(key)]
        if missing:
            raise SystemExit(f".env is missing {', '.join(missing)}.")
        return cls(
            values["SHOPWARE_URL"],
            values["SHOPWARE_ACCESS_KEY_ID"],
            values["SHOPWARE_SECRET_ACCESS_KEY"],
        )

    @classmethod
    def from_env(cls) -> ShopwareClient:
        return cls.from_env_values(read_env_file())

    def authenticate(self) -> None:
        body = self._send(
            "POST",
            "/api/oauth/token",
            {
                "grant_type": "client_credentials",
                "client_id": self._access_key_id,
                "client_secret": self._secret,
            },
            auth=False,
        )
        token = body.get("access_token") if isinstance(body, dict) else None
        if not isinstance(token, str) or not token:
            raise SystemExit("Admin API token response did not contain access_token.")
        self._token = token

    def request(self, method: str, path: str, payload: dict[str, Any] | None) -> Any:
        if self._token is None:
            self.authenticate()
        return self._send(method, path, payload, auth=True)

    def upload_binary(self, path: str, data: bytes, content_type: str) -> Any:
        """POST a raw body, e.g. /api/_action/media/{id}/upload?extension=png&fileName=..."""
        if self._token is None:
            self.authenticate()
        return self._send_raw("POST", path, data, content_type, auth=True)

    def _send(self, method: str, path: str, payload: dict[str, Any] | None, *, auth: bool) -> Any:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        return self._send_raw(method, path, data, "application/json", auth=auth)

    def _send_raw(
        self,
        method: str,
        path: str,
        data: bytes | None,
        content_type: str,
        *,
        auth: bool,
    ) -> Any:
        headers = {"Accept": "application/json", "Content-Type": content_type}
        if auth:
            if self._token is None:
                raise RuntimeError("authenticate() must run before an authorized request.")
            headers["Authorization"] = f"Bearer {self._token}"
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = _error_detail(exc.read().decode("utf-8", errors="replace"))
            raise SystemExit(f"Shopware {method} {path} failed ({exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise SystemExit(f"Could not reach {self.base_url}: {exc.reason}") from exc
        if not raw:
            return None
        return json.loads(raw)

    def search(self, entity: str, criteria: dict[str, Any]) -> dict[str, Any]:
        body = self.request("POST", f"/api/search/{entity}", criteria)
        if not isinstance(body, dict):
            raise SystemExit(f"Unexpected search response for {entity}.")
        return body

    def sync(self, operations: dict[str, Any]) -> None:
        self.request("POST", "/api/_action/sync", operations)


def _error_detail(raw: str) -> str:
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        return raw[:500]
    errors = body.get("errors") if isinstance(body, dict) else None
    if isinstance(errors, list) and errors and isinstance(errors[0], dict):
        detail = errors[0].get("detail") or errors[0].get("title") or errors[0]
        return str(detail)[:500]
    return raw[:500]
