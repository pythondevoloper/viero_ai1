import asyncio
import hashlib
import hmac
import os
import sys
import time
from collections import defaultdict
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

# =========================
# SOZLAMALAR (ENV)
# =========================
APP_SECRET = os.environ.get("VIERO_SECRET", "change-me-in-production").encode()
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
TIER = os.environ.get("VIERO_TIER", "standart").lower()
LOCAL_PORT = int(os.environ.get("LOCAL_PORT", "8000"))

# Ixtiyoriy API key: bo'sh bo'lsa himoya o'chirilgan
API_KEY = os.environ.get("VIERO_API_KEY", "").strip()

# Tier -> Ollama modeli
TIER_MODELS = {
    "ultra": os.environ.get("OLLAMA_MODEL_ULTRA", "qwen2.5:0.5b"),
    "max": os.environ.get("OLLAMA_MODEL_MAX", "qwen2.5:1.5b"),
    "standart": os.environ.get("OLLAMA_MODEL_STANDART", "qwen2.5:0.5b"),
}


def get_tier_model(tier: str | None = None) -> str:
    t = (tier or TIER).lower()
    if t == "plus":
        t = "max"
    return TIER_MODELS.get(t, TIER_MODELS["standart"])


ACTIVE_MODEL = os.environ.get("OLLAMA_MODEL") or get_tier_model(TIER)

# CORS
ALLOWED_ORIGINS = [
    "https://viero.uz",
    "https://www.viero.uz",
    "https://admin.viero.uz",
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:8000",
    "http://localhost:8000",
]
# Tunnel va Firebase hosting domenlariga ruxsat
ALLOWED_ORIGIN_REGEX = (
    r"https://([a-z0-9-]+\.)*(trycloudflare\.com|lhr\.life|localhost\.run|"
    r"web\.app|firebaseapp\.com|viero\.uz)$"
)

# Admin hostlar
ADMIN_HOSTS = {
    h.strip().lower()
    for h in os.environ.get(
        "ADMIN_HOSTS", "admin.viero.uz,localhost,127.0.0.1"
    ).split(",")
    if h.strip()
}

# Rate limit
RATE_LIMIT = int(os.environ.get("RATE_LIMIT", "60"))
RATE_WINDOW = int(os.environ.get("RATE_WINDOW", "60"))
_rate: dict[str, list[float]] = defaultdict(list)

app = FastAPI(title="Viero Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=ALLOWED_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# =========================
# XAVFSIZLIK YORDAMCHILARI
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
        raise HTTPException(status_code=429, detail="Juda ko'p so'rov. Birozdan keyin urinib ko'ring.")
    window.append(now)
    _rate[ip] = window


def check_api_key(request: Request) -> None:
    if not API_KEY:
        return
    auth = request.headers.get("authorization", "")
    token = ""
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
    if not token:
        token = request.headers.get("x-api-key", "").strip()
    if not hmac.compare_digest(token, API_KEY):
        raise HTTPException(status_code=401, detail="Noto'g'ri yoki yo'q API key")


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return salt.hex() + ":" + key.hex()


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, key_hex = stored.split(":")
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(key_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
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
        return hmac.compare_digest(sig, expected)
    except Exception:
        return False


def host_from_request(request: Request) -> str:
    xfh = request.headers.get("x-forwarded-host")
    raw = xfh or request.headers.get("host") or ""
    return raw.split(":")[0].strip().lower()


# =========================
# PYDANTIC MODELLAR
# =========================
class ChatRequest(BaseModel):
    prompt: str
    system: str = ""
    stream: bool = False
    model: str | None = None


class GenerateRequest(BaseModel):
    model: str = "viero"
    prompt: str
    system: str = ""
    stream: bool = False
    options: dict[str, Any] | None = None


class OllamaChatMessage(BaseModel):
    role: str
    content: str


class OllamaChatRequest(BaseModel):
    model: str = "viero"
    messages: list[OllamaChatMessage]
    stream: bool = False
    options: dict[str, Any] | None = None


# =========================
# OLLAMA BILAN ISHLASH
# =========================
def resolve_model(requested: str | None) -> str:
    if not requested or requested.lower() in {"viero", "auto", "default"}:
        return ACTIVE_MODEL
    return requested


async def ollama_health() -> tuple[bool, str]:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{OLLAMA_URL}/api/tags")
            if r.status_code == 200:
                return True, ""
            return False, f"HTTP {r.status_code}"
    except Exception as e:
        return False, str(e)


async def ollama_generate_json(
    model: str, prompt: str, system: str = "", options: dict[str, Any] | None = None
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "system": system or "",
        "stream": False,
    }
    if options:
        payload["options"] = options
    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            r = await client.post(f"{OLLAMA_URL}/api/generate", json=payload)
            if r.status_code >= 400:
                raise HTTPException(
                    status_code=502,
                    detail=f"Ollama xato ({r.status_code}): {r.text[:300]}",
                )
            return r.json()
    except HTTPException:
        raise
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Ollama javob berish vaqti tugadi")
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Ollama bilan aloqa yo'q: {e}")


async def ollama_generate_stream(
    model: str, prompt: str, system: str = "", options: dict[str, Any] | None = None
):
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "system": system or "",
        "stream": True,
    }
    if options:
        payload["options"] = options

    async def gen():
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("POST", f"{OLLAMA_URL}/api/generate", json=payload) as r:
                    if r.status_code >= 400:
                        text = await r.aread()
                        yield f'{{"error": "Ollama xato {r.status_code}: {text[:200]!r}"}}\n'.encode()
                        return
                    async for chunk in r.aiter_bytes():
                        if chunk:
                            yield chunk
        except Exception as e:
            yield f'{{"error": "Ollama stream xatosi: {str(e)!r}"}}\n'.encode()

    return StreamingResponse(gen(), media_type="application/x-ndjson")


async def ollama_chat_json(
    model: str,
    messages: list[dict[str, str]],
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    if options:
        payload["options"] = options
    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            r = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
            if r.status_code >= 400:
                raise HTTPException(
                    status_code=502,
                    detail=f"Ollama chat xato ({r.status_code}): {r.text[:300]}",
                )
            return r.json()
    except HTTPException:
        raise
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Ollama chat javob vaqti tugadi")
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Ollama chat aloqasi yo'q: {e}")


# =========================
# ENDPOINTLAR
# =========================
@app.get("/")
async def root():
    return {
        "name": "Viero Backend",
        "tier": TIER,
        "model": ACTIVE_MODEL,
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    ok, err = await ollama_health()
    return {
        "status": "ok" if ok else "degraded",
        "tier": TIER,
        "model": ACTIVE_MODEL,
        "ollama": ok,
        "ollama_url": OLLAMA_URL,
        "error": err or None,
        "timestamp": int(time.time()),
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
    check_api_key(request)

    model = resolve_model(req.model)

    if req.stream:
        return await ollama_generate_stream(
            model=model,
            prompt=req.prompt,
            system=req.system,
            options=req.options,
        )

    data = await ollama_generate_json(
        model=model,
        prompt=req.prompt,
        system=req.system,
        options=req.options,
    )
    return {
        "model": data.get("model", model),
        "response": data.get("response", ""),
        "done": data.get("done", True),
        "tier": TIER,
    }


@app.post("/api/chat")
async def api_chat(req: ChatRequest, request: Request):
    check_rate(request)
    check_api_key(request)

    model = resolve_model(req.model)
    messages: list[dict[str, str]] = []
    if req.system:
        messages.append({"role": "system", "content": req.system})
    messages.append({"role": "user", "content": req.prompt})

    data = await ollama_chat_json(model=model, messages=messages)
    msg = (data.get("message") or {}).get("content", "")
    return {
        "model": data.get("model", model),
        "response": msg,
        "done": data.get("done", True),
        "tier": TIER,
    }


@app.post("/api/ollama/chat")
async def api_ollama_chat(req: OllamaChatRequest, request: Request):
    """Ollama native /api/chat formatini qabul qiladi."""
    check_rate(request)
    check_api_key(request)

    model = resolve_model(req.model)
    messages = [{"role": m.role, "content": m.content} for m in req.messages]
    data = await ollama_chat_json(model=model, messages=messages, options=req.options)
    return data


# =========================
# ADMIN ENDPOINTLAR
# =========================
@app.post("/admin/login")
async def admin_login(request: Request, password: str = ""):
    host = host_from_request(request)
    if host not in ADMIN_HOSTS:
        raise HTTPException(status_code=403, detail="Admin host ruxsat etilmagan")

    stored = os.environ.get("ADMIN_PASSWORD_HASH", "")
    if not stored:
        raise HTTPException(status_code=500, detail="ADMIN_PASSWORD_HASH sozlanmagan")

    if not verify_password(password, stored):
        raise HTTPException(status_code=401, detail="Noto'g'ri parol")

    exp = int(time.time()) + 3600
    token = sign_token(f"admin:{exp}")
    return {"token": token, "expires_in": 3600}


@app.get("/admin/verify")
async def admin_verify(request: Request, token: str = ""):
    host = host_from_request(request)
    if host not in ADMIN_HOSTS:
        raise HTTPException(status_code=403, detail="Admin host ruxsat etilmagan")
    if not verify_token(token):
        raise HTTPException(status_code=401, detail="Token yaroqsiz")
    try:
        payload = token.rsplit(".", 1)[0]
        _, exp_s = payload.split(":", 1)
        if int(exp_s) < int(time.time()):
            raise HTTPException(status_code=401, detail="Token muddati tugagan")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="Token formati xato")
    return {"valid": True}


# =========================
# GLOBAL XATO HANDLER
# =========================
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"ok": False, "error": exc.detail},
    )


# =========================
# ISHGA TUSHIRISH
# =========================
if __name__ == "__main__":
    # Parol xeshini yaratish: python viero_backend.py --hash-password "parol"
    if len(sys.argv) >= 3 and sys.argv[1] == "--hash-password":
        print(hash_password(sys.argv[2]))
        sys.exit(0)

    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=LOCAL_PORT,
        log_level="info",
    )
