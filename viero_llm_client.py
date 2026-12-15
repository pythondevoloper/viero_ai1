import os
import time
import httpx

OWNER = "pythondevoloper"
REPO = "viero_ai1"                      # TUZATILDI
BRANCH = "main"
CURRENT_URL_FILE = "current_url.txt"
REFRESH_SECONDS = 5 * 3600 + 15 * 60    # TUZATILDI: 5 soat 15 daqiqa

_url_cache = {"url": None, "ts": 0.0}


def _raw_url() -> str:
    return f"https://raw.githubusercontent.com/{OWNER}/{REPO}/{BRANCH}/{CURRENT_URL_FILE}"


def fetch_model_url(force: bool = False) -> str:
    now = time.time()
    if not force and _url_cache["url"] and (now - _url_cache["ts"] < REFRESH_SECONDS):
        return _url_cache["url"]

    try:
        r = httpx.get(_raw_url(), timeout=15.0)
        r.raise_for_status()
        text = r.text.strip().splitlines()[0].strip()
        # Format: "ultra:https://..." yoki faqat "https://..."
        url = text.split(":", 1)[1].strip() if "http" in text and text.index("http") > 0 else text
        if not url.startswith("http"):
            raise ValueError(f"Noto'g'ri URL formati: {text!r}")
        _url_cache.update({"url": url, "ts": now})
        return url
    except Exception as e:
        if _url_cache["url"]:
            print(f"[viero_llm_client] URL yangilab bo'lmadi ({e}), cache ishlatiladi.")
            return _url_cache["url"]
        raise RuntimeError(f"Model URL olinmadi ({_raw_url()}): {e}") from e


def ask_model(prompt: str, system: str | None = None, timeout: float = 60.0) -> str:
    base = fetch_model_url().rstrip("/")
    payload = {
        "model": "viero",
        "prompt": prompt,
        "system": system or "",
        "stream": False,
    }
    for attempt in range(2):
        try:
            r = httpx.post(f"{base}/api/generate", json=payload, timeout=timeout)
            r.raise_for_status()
            return r.json().get("response", "")
        except Exception:
            if attempt == 0:
                base = fetch_model_url(force=True).rstrip("/")
                continue
            raise


if __name__ == "__main__":
    print("Model URL:", fetch_model_url(force=True))
    print(ask_model("Salom, Viero!"))
