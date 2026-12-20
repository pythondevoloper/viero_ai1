import os
import time
import httpx

OWNER = "pythondevoloper"
REPO = "viero_ai1"
BRANCH = "main"
TIER = os.environ.get("VIERO_TIER", "ultra")
REFRESH_SECONDS = 5 * 3600 + 15 * 60
ALLOW_DIRECT_TUNNEL = os.environ.get("VIERO_ALLOW_DIRECT_TUNNEL", "0").lower() in {
    "1",
    "true",
    "yes",
    "on",
}
MODEL_URL_OVERRIDE = os.environ.get("VIERO_MODEL_URL", "").strip().rstrip("/")

_cache: dict[str, tuple[str, float]] = {}


def _raw(path: str) -> str:
    return f"https://raw.githubusercontent.com/{OWNER}/{REPO}/{BRANCH}/{path}"


def _parse_url(text: str) -> str:
    first = text.strip().splitlines()[0].strip()
    if "http" in first and first.index("http") > 0:
        first = first.split(":", 1)[1].strip()
    if not first.startswith("http"):
        raise ValueError(f"Noto'g'ri URL: {first!r}")
    return first


def fetch_model_url(tier: str | None = None, force: bool = False) -> str:
    tier = tier or TIER
    if MODEL_URL_OVERRIDE:
        return MODEL_URL_OVERRIDE
    if not ALLOW_DIRECT_TUNNEL:
        raise RuntimeError(
            "To'g'ridan-to'g'ri tunnel klienti o'chirilgan. "
            "Viero backend orqali ishlating (viero_cli.py) yoki "
            "VIERO_ALLOW_DIRECT_TUNNEL=1 yoki VIERO_MODEL_URL ni o'rnating."
        )
    now = time.time()

    cached = _cache.get(tier)
    if not force and cached and (now - cached[1] < REFRESH_SECONDS):
        return cached[0]

    # Avval url_<tier>.txt, bo'lmasa current_url.txt
    for path in (f"url_{tier}.txt", "current_url.txt"):
        try:
            r = httpx.get(_raw(path), timeout=15.0)
            r.raise_for_status()
            url = _parse_url(r.text)
            _cache[tier] = (url, now)
            return url
        except Exception as e:
            last_err = e

    if cached:
        print(f"[viero] URL yangilab bo'lmadi ({last_err}), cache ishlatiladi.")
        return cached[0]

    raise RuntimeError(f"Model URL olinmadi (tier={tier}): {last_err}")


def ask_model(prompt: str, system: str | None = None, timeout: float = 60.0, tier: str | None = None) -> str:
    base = fetch_model_url(tier=tier).rstrip("/")
    payload = {"model": "viero", "prompt": prompt, "system": system or "", "stream": False}
    for attempt in range(2):
        try:
            r = httpx.post(f"{base}/api/generate", json=payload, timeout=timeout)
            r.raise_for_status()
            return r.json().get("response", "")
        except Exception:
            if attempt == 0:
                base = fetch_model_url(tier=tier, force=True).rstrip("/")
                continue
            raise
