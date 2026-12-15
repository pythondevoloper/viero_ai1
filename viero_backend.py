import hashlib
import hmac
import os
import time
from collections import defaultdict

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

APP_SECRET = os.environ.get("VIERO_SECRET", "change-me-in-production").encode()

ADMIN_HOSTS = {"admin.viero.uz", "localhost", "127.0.0.1"}
ALLOWED_ORIGINS = [
    "https://viero.uz",
    "https://www.viero.uz",
    "https://admin.viero.uz",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

app = FastAPI(title="Viero Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_rate = defaultdict(list)
RATE_LIMIT = 30
RATE_WINDOW = 60


def check_rate(ip: str):
    now = time.time()
    window = [t for t in _rate[ip] if now - t < RATE_WINDOW]
    if len(window) >= RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Juda ko'p so'rov")
    window.append(now)
    _rate[ip] = window


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    key = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)
    return salt.hex() + ":" + key.hex()


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, key_hex = stored.split(":")
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(key_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def sign_token(data: str) -> str:
    sig = hmac.new(APP_SECRET, data.encode(), hashlib.sha256).hexdigest()
    return f"{data}.{sig}"


def verify_token(token: str) -> bool:
    try:
        data, sig = token.rsplit(".", 1)
        expected = hmac.new(APP_SECRET, data.encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected)
    except Exception:
        return False


def host_from_request(request: Request) -> str:
    xfh = request.headers.get("x-forwarded-host")
    host = (xfh or request.headers.get("host") or "").split(":")[0].lower()
    return host


class ChatRequest(BaseModel):
    prompt: str
    system: str = ""


@app.get("/health")
def health():
    return {"status": "ok", "tier": os.environ.get("VIERO_TIER", "standart")}


@app.post("/api/chat")
async def chat(req: ChatRequest, request: Request):
    client_ip = request.headers.get("x-forwarded-for", request.client.host).split(",")[0].strip()
    check_rate(client_ip)
    return {"response": f"[{os.environ.get('VIERO_TIER', 'standart')}] {req.prompt}", "echo": True}


@app.post("/admin/login")
async def admin_login(request: Request, password: str = ""):
    host = host_from_request(request)
    if host not in ADMIN_HOSTS:
        raise HTTPException(status_code=403, detail="Admin host ruxsat etilmagan")
    # Parolni DB/env orqali tekshiring
    if verify_password(password, os.environ.get("ADMIN_PASSWORD_HASH", "")):
        return {"token": sign_token(f"admin:{int(time.time())}")}
    raise HTTPException(status_code=401, detail="Noto'g'ri parol")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("LOCAL_PORT", "8000")))
