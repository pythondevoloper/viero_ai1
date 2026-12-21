import hashlib
import json
import os
import platform
import uuid
from pathlib import Path

import httpx

CLI_API_URL = os.environ.get("VIERO_API_URL", "https://viero.uz").rstrip("/")
LICENSE_FILE = Path.home() / ".viero_license"


def _device_id() -> str:
    raw = f"{platform.system()}|{platform.machine()}|{platform.node()}|{uuid.getnode()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _license_key() -> str:
    env_key = os.environ.get("VIERO_LICENSE_KEY", "").strip()
    if env_key:
        return env_key
    if not LICENSE_FILE.is_file():
        return ""
    try:
        raw = LICENSE_FILE.read_text(encoding="utf-8", errors="replace").strip()
        if raw.startswith("{"):
            data = json.loads(raw)
            return str(data.get("license_key") or "").strip()
    except Exception:
        return ""
    return ""


def fetch_model_url(tier: str | None = None, force: bool = False) -> str:
    return CLI_API_URL


def ask_model(
    prompt: str,
    system: str | None = None,
    timeout: float | None = None,
    tier: str | None = None,
) -> str:
    license_key = _license_key()
    if not license_key:
        raise RuntimeError(
            "Litsenziya kaliti topilmadi. Avval viero_cli.py orqali faollashtiring "
            "yoki VIERO_LICENSE_KEY o'rnating."
        )
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = {
        "license_key": license_key,
        "device_id": _device_id(),
        "messages": messages,
        "max_tokens": 4096,
        "temperature": 0.2,
    }
    if timeout is None:
        timeout = float(os.environ.get("VIERO_CLI_TIMEOUT", "600"))
    try:
        r = httpx.post(f"{CLI_API_URL}/api/cli/chat", json=payload, timeout=timeout)
        r.raise_for_status()
        data = r.json()
    except httpx.HTTPStatusError as exc:
        detail = f"Server xatosi ({exc.response.status_code})"
        try:
            body = exc.response.json()
            detail = str(body.get("detail") or body.get("error") or detail)
        except Exception:
            pass
        raise RuntimeError(detail) from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Server bilan aloqa yo'q: {exc}") from exc
    return str(data.get("response") or "")
