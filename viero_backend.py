import hashlib
import hmac
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

# =========================
# SOZLAMALAR
# =========================
OWNER = os.environ.get("GITHUB_OWNER", "pythondevoloper")
REPO = os.environ.get("GITHUB_REPO", "viero_ai1")
BRANCH = os.environ.get("GITHUB_BRANCH", "main")
GITHUB_RAW = f"https://raw.githubusercontent.com/{OWNER}/{REPO}/{BRANCH}"

APP_SECRET = (
    os.environ.get("VIERO_SECRET")
    or os.environ.get("VIERO_SECRET_KEY")
    or "change-me-in-production"
).encode("utf-8")

OLLAMA_URL = os.environ.get(
    "OLLAMA_URL", "http://host.docker.internal:11434"
).rstrip("/")
TIER = os.environ.get("VIERO_TIER", "standart").lower()
LOCAL_PORT = int(os.environ.get("LOCAL_PORT", "8000"))

USE_GITHUB_TUNNEL = os.environ.get("VIERO_USE_GITHUB_TUNNEL", "0") == "1"
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "600"))

# Tezlik uchun Ollama parametrlari (CPU runnerlar uchun)
DEFAULT_NUM_CTX = int(os.environ.get("NUM_CTX", "4096"))
DEFAULT_NUM_PREDICT = int(os.environ.get("NUM_PREDICT", "700"))
DEFAULT_TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.2"))
DEFAULT_TOP_P = float(os.environ.get("TOP_P", "0.8"))
DEFAULT_REPEAT_PENALTY = float(os.environ.get("REPEAT_PENALTY", "1.1"))
DEFAULT_KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "30m")

_raw_admin_hosts = (
    os.environ.get("ADMIN_HOSTS")
    or os.environ.get("VIERO_ADMIN_HOSTS")
    or "admin.viero.uz,localhost,127.0.0.1"
)
ADMIN_HOSTS = {
    h.strip().lower()
    for h in _raw_admin_hosts.split(",")
    if h.strip()
}

_default_origins = [
    "https://viero.uz",
    "https://www.viero.uz",
    "https://admin.viero.uz",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
_env_origins = os.environ.get("VIERO_ALLOWED_ORIGINS") or os.environ.get("ALLOWED_ORIGINS")
ALLOWED_ORIGINS = (
    [o.strip() for o in _env_origins.split(",") if o.strip()]
    if _env_origins
    else _default_origins
)
ALLOWED_ORIGIN_REGEX = (
    r"https://([a-z0-9-]+\.)*"
    r"(trycloudflare\.com|lhr\.life|localhost\.run|web\.app|firebaseapp\.com|viero\.uz)$"
)

# =========================
# MODELLAR (CPU uchun yengil)
# =========================
MODELS: dict[str, dict[str, Any]] = {
    "neon": {
        "id": "neon",
        "name": "Neon 1.1",
        "tier": "standart",
        "tier_label": "Standart",
        "url_file": "url_standart.txt",
        "ollama": os.environ.get("OLLAMA_MODEL_STANDART", "qwen2.5-coder:3b"),
    },
    "vortex": {
        "id": "vortex",
        "name": "Vortex 1.1",
        "tier": "max",
        "tier_label": "Max",
        "url_file": "url_max.txt",
        "ollama": os.environ.get("OLLAMA_MODEL_MAX", "qwen2.5-coder:7b"),
    },
    "helium": {
        "id": "helium",
        "name": "Helium 1.1",
        "tier": "ultra",
        "tier_label": "Ultra",
        "url_file": "url_ultra.txt",
        "ollama": os.environ.get("OLLAMA_MODEL_ULTRA", "qwen2.5-coder:7b"),
    },
}

TIER_TO_MODEL = {
    "standart": MODELS["neon"],
    "standard": MODELS["neon"],
    "free": MODELS["neon"],
    "neon": MODELS["neon"],
    "max": MODELS["vortex"],
    "plus": MODELS["vortex"],
    "vortex": MODELS["vortex"],
    "ultra": MODELS["helium"],
    "helium": MODELS["helium"],
}

_url_cache: dict[str, tuple[str, float]] = {}
URL_CACHE_TTL = 300

RATE_LIMIT = int(os.environ.get("RATE_LIMIT", "120"))
RATE_WINDOW = int(os.environ.get("RATE_WINDOW", "60"))
_rate: dict[str, list[float]] = defaultdict(list)

app = FastAPI(title="Viero Backend", version="2.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=ALLOWED_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["GET", "POST", "HEAD", "OPTIONS"],
    allow_headers=["*"],
)


# =========================
# YORDAMCHILAR
# =========================
def client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        return xff.split(",")[0].strip()
    xri = request.headers.get("x-real-ip", "")
    if xri:
        return xri.strip()
    return request.client.host if request.client else "unknown"


def check_rate(request: Request) -> None:
    ip = client_ip(request)
    now = time.time()
    window = [t for t in _rate[ip] if now - t < RATE_WINDOW]
    if len(window) >= RATE_LIMIT:
        raise HTTPException(
            status_code=429, detail="Juda ko'p so'rov. Birozdan keyin urinib ko'ring."
        )
    window.append(now)
    _rate[ip] = window


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return salt.hex() + ":" + key.hex()


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, key_hex = stored.split(":")
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(key_hex)
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, 200_000
        )
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def sign_token(data: str) -> str:
    sig = hmac.new(APP_SECRET, data.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{data}.{sig}"


def verify_token(token: str) -> bool:
    try:
        data, sig = token.rsplit(".", 1)
        expected = hmac.new(APP_SECRET, data.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return False
        _, exp_s = data.split(":", 1)
        return int(exp_s) >= int(time.time())
    except Exception:
        return False


def host_from_request(request: Request) -> str:
    xfh = request.headers.get("x-forwarded-host")
    raw = xfh or request.headers.get("host") or ""
    return raw.split(":")[0].strip().lower()


def resolve_model_info(model_name: str | None = None, tier: str | None = None) -> dict[str, Any]:
    key = (model_name or "").strip().lower()
    if key in TIER_TO_MODEL:
        return TIER_TO_MODEL[key]
    if "neon" in key:
        return MODELS["neon"]
    if "vortex" in key:
        return MODELS["vortex"]
    if "helium" in key:
        return MODELS["helium"]
    if tier and tier.strip().lower() in TIER_TO_MODEL:
        return TIER_TO_MODEL[tier.strip().lower()]
    return TIER_TO_MODEL.get(TIER, MODELS["neon"])


def resolve_html_path() -> str:
    candidates = [
        os.environ.get("VIERO_HTML", ""),
        "/app/viero_ai_studio.html",
        "/app/dev_v1_ai.html",
        "viero_ai_studio.html",
        "dev_v1_ai.html",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return "/app/viero_ai_studio.html"


# =========================
# TUNNEL URL
# =========================
async def get_tunnel_url(model_info: dict[str, Any]) -> str | None:
    if not USE_GITHUB_TUNNEL:
        return None

    key = model_info["id"]
    now = time.time()
    cached = _url_cache.get(key)
    if cached and (now - cached[1] < URL_CACHE_TTL):
        if "admin.localhost.run" not in cached[0]:
            return cached[0]

    async with httpx.AsyncClient(timeout=10.0) as client:
        for fname in (model_info["url_file"], "current_url.txt"):
            try:
                r = await client.get(f"{GITHUB_RAW}/{fname}?t={int(now)}")
                if r.status_code != 200:
                    continue
                text = r.text.strip().splitlines()[0].strip()
                idx = text.find("http")
                url = text[idx:].strip() if idx >= 0 else text
                url = url.rstrip("/")

                if not url.startswith("https://"):
                    continue
                if "admin.localhost.run" in url or url in ("https://localhost.run", "https://www.localhost.run"):
                    print(f"[tunnel] Noto'g'ri URL rad etildi: {url}")
                    continue

                _url_cache[key] = (url, now)
                return url
            except Exception:
                continue

    return cached[0] if cached and "admin.localhost.run" not in cached[0] else None


# =========================
# PYDANTIC MODELLAR
# =========================
class GenerateRequest(BaseModel):
    model: str = "Neon 1.1"
    tier: str | None = None
    prompt: str
    system: str = ""
    stream: bool = False
    options: dict[str, Any] | None = None


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    prompt: str | None = None
    messages: list[ChatMessage] | None = None
    system: str = ""
    stream: bool = False
    model: str | None = None
    tier: str | None = None


class AdminLoginPayload(BaseModel):
    password: str = ""
    pin: str = ""


def quick_uzbek_reply(model_info: dict[str, Any], prompt: str) -> str | None:
    p = (prompt or "").strip().lower()
    p_clean = re.sub(r"[^a-z\s']", "", p).strip()

    if p_clean in {"salom", "assalomu alaykum", "hello", "hi", "salomlar"}:
        return (
            f"Assalomu alaykum! Men Viero AI — {model_info['name']} modeliman. "
            "Dasturlash, kod yozish va savollaringizga yordam beraman."
        )

    identity_keys = [
        "sen kimsan", "isming nima", "kim sen", "o'zingni tanishtir",
        "ozingni tanishtir", "sen kim", "kim yasadi", "nima qila olasan",
    ]
    if any(k in p for k in identity_keys):
        return (
            f"Men Viero AI ({model_info['name']}) — dasturlash va sun'iy intellekt yordamchisiman. "
            "Kod yozish, xatolarni tuzatish va texnik savollarga o'zbek tilida javob beraman."
        )

    return None


def _sanitize_plain_text(model_info: dict[str, Any], t: str) -> str:
    t = re.sub(r'\bQwen\b', f'Viero AI ({model_info["name"]})', t, flags=re.IGNORECASE)
    t = re.sub(
        r'Ben\s+Viero AI[^.!?\n]*asistan[ıi]d[ıi]r[.!?]?',
        f'Men Viero AI ({model_info["name"]}) yordamchisiman.',
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r'asistan[ıi]d[ıi]r', 'yordamchisiman', t, flags=re.IGNORECASE)
    t = re.sub(r'\bSize nasıl yardımcı olabilirim\??', 'Sizga qanday yordam bera olaman?', t, flags=re.IGNORECASE)
    t = re.sub(r'\bnasıl yardımcı olabilirim\??', 'qanday yordam bera olaman?', t, flags=re.IGNORECASE)
    t = re.sub(r'\byardımcı olabilirim\??', 'yordam bera olaman', t, flags=re.IGNORECASE)
    t = re.sub(r'\bSalam!', 'Assalomu alaykum!', t)
    t = re.sub(r'\bMerhaba\b', 'Assalomu alaykum', t, flags=re.IGNORECASE)
    t = re.sub(r'\bBen\s+', 'Men ', t)
    t = re.sub(r'равно', '=', t)
    t = re.sub(r'\b(ya da)\b', 'yoki', t, flags=re.IGNORECASE)
    t = re.sub(r'\b(fikriyalar)\b', "g'oyalar", t, flags=re.IGNORECASE)
    t = re.sub(r'\b(qurumlar)\b', 'tuzilmalar', t, flags=re.IGNORECASE)
    t = re.sub(r'\b(bana)\b', 'menga', t, flags=re.IGNORECASE)
    return t


def sanitize_model_response(model_info: dict[str, Any], text: str) -> str:
    if not text:
        return text
    # Kod bloklarini (```...```) buzmaslik uchun alohida ajratamiz
    parts = re.split(r'(```[\s\S]*?```)', text)
    for i in range(0, len(parts), 2):
        parts[i] = _sanitize_plain_text(model_info, parts[i])
    return "".join(parts)


def build_fast_payload(
    model_info: dict[str, Any],
    prompt: str,
    system: str,
    stream: bool,
    extra_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    options: dict[str, Any] = {
        "num_ctx": DEFAULT_NUM_CTX,
        "num_predict": DEFAULT_NUM_PREDICT,
        "temperature": 0.1,
        "top_p": 0.85,
        "repeat_penalty": 1.05,
    }
    if extra_options:
        options.update(extra_options)

    sys_text = system or (
        f"Sen Viero AI ({model_info['name']}) — professional dasturlash va kod yozish yordamchisisan. "
        "Sen Qwen yoki boshqa kompaniya modeli emassan. Faqat o'zbek tilida (lotin alifbosida) gapirasan. "
        "Turk, ozarbayjon, rus yoki ingliz tillarida yozish qat'iyan man etiladi. "
        "Kod so'ralsa: uzun kirish yozmasdan, to'liq ishlaydigan kodni markdown ``` blokida va qisqa o'zbekcha izoh bilan ber."
    )

    prompt_text = prompt
    if "faqat o'zbek tilida" not in prompt_text.lower():
        prompt_text = (
            f"{prompt_text}\n\n"
            "Faqat o'zbek tilida (lotin alifbosida) javob ber. O'zingni Qwen emas, Viero AI deb tanishtir."
        )

    if "qwen3" in model_info["ollama"].lower():
        prompt_text = "/no_think\n" + prompt_text

    return {
        "model": model_info["ollama"],
        "prompt": prompt_text,
        "system": sys_text,
        "stream": bool(stream),
        "keep_alive": DEFAULT_KEEP_ALIVE,
        "options": options,
    }


async def call_tunnel_generate(tunnel: str, payload: dict[str, Any], stream: bool):
    async with httpx.AsyncClient(timeout=LLM_TIMEOUT) as client:
        if stream:
            async def gen():
                async with client.stream("POST", f"{tunnel}/api/generate", json=payload) as r:
                    if r.status_code >= 400:
                        text = await r.aread()
                        yield f'{{"error": "Tunnel xato {r.status_code}: {text[:200]!r}"}}\n'.encode()
                        return
                    async for chunk in r.aiter_bytes():
                        if chunk:
                            yield chunk
            return StreamingResponse(gen(), media_type="application/x-ndjson")

        r = await client.post(f"{tunnel}/api/generate", json=payload)
        if r.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"Tunnel xato ({r.status_code}): {r.text[:300]}")
        return r.json()


async def call_local_ollama_generate(payload: dict[str, Any], stream: bool):
    async with httpx.AsyncClient(timeout=LLM_TIMEOUT) as client:
        if stream:
            async def gen():
                async with client.stream("POST", f"{OLLAMA_URL}/api/generate", json=payload) as r:
                    if r.status_code >= 400:
                        text = await r.aread()
                        yield f'{{"error": "Ollama xato {r.status_code}: {text[:200]!r}"}}\n'.encode()
                        return
                    async for chunk in r.aiter_bytes():
                        if chunk:
                            yield chunk
            return StreamingResponse(gen(), media_type="application/x-ndjson")

        r = await client.post(f"{OLLAMA_URL}/api/generate", json=payload)
        if r.status_code >= 400:
            raise HTTPException(status_code=502, detail=f"Ollama xato ({r.status_code}): {r.text[:300]}")
        return r.json()


# =========================
# ENDPOINTLAR
# =========================
@app.get("/")
async def root():
    return FileResponse(resolve_html_path())


@app.head("/")
async def head_root():
    return FileResponse(resolve_html_path())


@app.get("/health")
async def health():
    ollama_ok = False
    ollama_err = ""
    tags: list[str] = []

    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            r = await client.get(f"{OLLAMA_URL}/api/tags")
            if r.status_code == 200:
                ollama_ok = True
                tags = [m.get("name", "") for m in r.json().get("models", [])]
    except Exception as e:
        ollama_err = str(e)

    return {
        "status": "ok" if (ollama_ok or USE_GITHUB_TUNNEL) else "degraded",
        "tier": TIER,
        "ollama": ollama_ok,
        "ollama_url": OLLAMA_URL,
        "ollama_error": ollama_err or None,
        "use_github_tunnel": USE_GITHUB_TUNNEL,
        "models": {k: v["ollama"] for k, v in MODELS.items()},
        "installed_tags": tags,
        "limits": {
            "num_ctx": DEFAULT_NUM_CTX,
            "num_predict": DEFAULT_NUM_PREDICT,
        },
        "timestamp": int(time.time()),
    }


@app.get("/api/models")
async def api_models():
    tags: list[str] = []
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            r = await client.get(f"{OLLAMA_URL}/api/tags")
            if r.status_code == 200:
                tags = [m.get("name", "") for m in r.json().get("models", [])]
    except Exception:
        pass

    result = []
    for m in MODELS.values():
        tunnel = await get_tunnel_url(m)
        result.append({
            "id": m["id"],
            "name": m["name"],
            "tier": m["tier"],
            "tier_label": m["tier_label"],
            "ollama_model": m["ollama"],
            "url_file": m["url_file"],
            "tunnel_url": tunnel,
            "installed_local": any(t == m["ollama"] or t.startswith(m["ollama"] + ":") for t in tags),
            "available": bool(tunnel) or any(t == m["ollama"] or t.startswith(m["ollama"] + ":") for t in tags),
        })

    return {
        "models": result,
        "ollama_url": OLLAMA_URL,
        "use_github_tunnel": USE_GITHUB_TUNNEL,
        "installed_tags": tags,
    }


@app.get("/api/tags")
async def api_tags(request: Request):
    check_rate(request)
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{OLLAMA_URL}/api/tags")
            r.raise_for_status()
            return r.json()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Ollama tags olinmadi: {e}")


@app.post("/api/generate")
async def api_generate(req: GenerateRequest, request: Request):
    check_rate(request)
    model_info = resolve_model_info(req.model, req.tier)

    payload = build_fast_payload(
        model_info=model_info,
        prompt=req.prompt,
        system=req.system,
        stream=req.stream,
        extra_options=req.options,
    )

    tunnel = await get_tunnel_url(model_info)
    if tunnel:
        try:
            data = await call_tunnel_generate(tunnel, payload, req.stream)
            if isinstance(data, StreamingResponse):
                return data
            return {
                "model": model_info["name"],
                "model_id": model_info["id"],
                "tier": model_info["tier"],
                "ollama_model": model_info["ollama"],
                "response": sanitize_model_response(model_info, data.get("response", "")),
                "done": data.get("done", True),
                "source": "github_tunnel",
            }
        except HTTPException as e:
            tunnel_err = e.detail
        except Exception as e:
            tunnel_err = str(e)
    else:
        tunnel_err = ""

    try:
        data = await call_local_ollama_generate(payload, req.stream)
        if isinstance(data, StreamingResponse):
            return data
        return {
            "model": model_info["name"],
            "model_id": model_info["id"],
            "tier": model_info["tier"],
            "ollama_model": model_info["ollama"],
            "response": sanitize_model_response(model_info, data.get("response", "")),
            "done": data.get("done", True),
            "source": "local_ollama",
        }
    except HTTPException:
        raise
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail=f"{model_info['name']} javob vaqti tugadi ({LLM_TIMEOUT}s)")
    except Exception as e:
        msg = f"Model bilan aloqa yo'q ({OLLAMA_URL}): {e}"
        if tunnel_err:
            msg += f" | Tunnel xatosi: {tunnel_err}"
        raise HTTPException(status_code=503, detail=msg)


@app.post("/api/chat")
async def api_chat(req: ChatRequest, request: Request):
    prompt = req.prompt
    if not prompt and req.messages:
        user_msgs = [m.content for m in req.messages if m.role == "user"]
        prompt = user_msgs[-1] if user_msgs else req.messages[-1].content
        sys_msgs = [m.content for m in req.messages if m.role == "system"]
        if sys_msgs and not req.system:
            req.system = "\n".join(sys_msgs)

    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt yoki messages kerak")

    gen_req = GenerateRequest(
        model=req.model or "Neon 1.1",
        tier=req.tier,
        prompt=prompt,
        system=req.system or "",
        stream=req.stream,
    )
    return await api_generate(gen_req, request)


# =========================
# ADMIN & BILLING
# =========================
@app.post("/api/admin/login")
@app.post("/admin/login")
async def admin_login(payload: AdminLoginPayload, request: Request):
    host = host_from_request(request)
    if host not in ADMIN_HOSTS:
        raise HTTPException(status_code=403, detail="Admin host ruxsat etilmagan")

    entered = (payload.password or payload.pin or "").strip()
    if not entered:
        raise HTTPException(status_code=400, detail="Parol kiritilmadi")

    env_pin = os.environ.get("VIERO_ADMIN_PIN", "").strip()
    if env_pin and hmac.compare_digest(entered, env_pin):
        token = sign_token(f"admin:{int(time.time()) + 3600}")
        return {"ok": True, "token": token, "expires_in": 3600}

    stored_hash = os.environ.get("ADMIN_PASSWORD_HASH", "").strip()
    if stored_hash and verify_password(entered, stored_hash):
        token = sign_token(f"admin:{int(time.time()) + 3600}")
        return {"ok": True, "token": token, "expires_in": 3600}

    raise HTTPException(status_code=401, detail="Noto'g'ri parol")


@app.get("/admin/verify")
@app.get("/api/admin/verify")
async def admin_verify(request: Request, token: str = ""):
    host = host_from_request(request)
    if host not in ADMIN_HOSTS:
        raise HTTPException(status_code=403, detail="Admin host ruxsat etilmagan")

    if not token:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()

    if not token or not verify_token(token):
        raise HTTPException(status_code=401, detail="Token yaroqsiz yoki muddati tugagan")

    return {"valid": True}


@app.get("/api/billing-config")
@app.get("/admin/billing-config")
async def billing_config(request: Request):
    check_rate(request)
    return {
        "card_number": os.environ.get("CARD_NUMBER", "8600 0000 0000 0000 (Ism Familiya)"),
        "price_plus": os.environ.get("PRICE_PLUS", "49 000 so'm"),
        "price_ultra": os.environ.get("PRICE_ULTRA", "149 000 so'm"),
        "admin_site_url": os.environ.get("ADMIN_SITE_URL", "https://admin.viero.uz"),
        "bot_token_set": bool(os.environ.get("BOT_TOKEN")),
    }


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"ok": False, "error": exc.detail})


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--hash-password":
        print(hash_password(sys.argv[2]))
        sys.exit(0)

    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=LOCAL_PORT, log_level="info")
