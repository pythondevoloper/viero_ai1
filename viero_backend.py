from __future__ import annotations

import asyncio
import base64
import calendar
import codecs
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

_raw_secret = os.environ.get("VIERO_SECRET_KEY") or os.environ.get("VIERO_SECRET")
APP_SECRET = (_raw_secret or secrets.token_urlsafe(48)).encode("utf-8")
BOT_API_SECRET = os.environ.get("VIERO_BOT_SECRET", "").strip()
TELEGRAM_LINK_TTL_SECONDS = int(os.environ.get("TELEGRAM_LINK_TTL_SECONDS", "86400"))
TELEGRAM_BOT_USERNAME = (
    os.environ.get("TELEGRAM_BOT_USERNAME")
    or os.environ.get("VIERO_BOT_USERNAME")
    or os.environ.get("BOT_USERNAME")
    or ""
).strip().lstrip("@")
FIREBASE_PROJECT_ID = os.environ.get("FIREBASE_PROJECT_ID", "viero-ai-32bce")
FIREBASE_API_KEY = os.environ.get(
    "FIREBASE_API_KEY", "AIzaSyAKZ-PIr1JKI9d7hl4jqOTbMOcn9ITPqCQ"
)
FIREBASE_JWKS_URL = (
    "https://www.googleapis.com/service_accounts/v1/jwk/"
    "securetoken@system.gserviceaccount.com"
)

TIER = os.environ.get("VIERO_TIER", "standart").lower()
LOCAL_PORT = int(os.environ.get("LOCAL_PORT", "8000"))
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "600"))

DEFAULT_NUM_CTX = int(os.environ.get("NUM_CTX", "4096"))
DEFAULT_NUM_PREDICT = int(os.environ.get("NUM_PREDICT", "700"))
DEFAULT_TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.2"))
DEFAULT_TOP_P = float(os.environ.get("TOP_P", "0.8"))
DEFAULT_REPEAT_PENALTY = float(os.environ.get("REPEAT_PENALTY", "1.1"))

_raw_admin_hosts = (
    os.environ.get("ADMIN_HOSTS")
    or os.environ.get("VIERO_ADMIN_HOSTS")
    or "admin.viero.uz,localhost,127.0.0.1"
)
ADMIN_HOSTS = {h.strip().lower() for h in _raw_admin_hosts.split(",") if h.strip()}

_raw_trusted_proxies = os.environ.get(
    "VIERO_TRUSTED_PROXIES",
    "127.0.0.1,::1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16",
)


def _parse_proxy_networks(value: str) -> list[ipaddress._BaseNetwork]:
    networks: list[ipaddress._BaseNetwork] = []
    for item in (value or "").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            networks.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            continue
    return networks


TRUSTED_PROXY_NETWORKS = _parse_proxy_networks(_raw_trusted_proxies)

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
ALLOWED_ORIGIN_REGEX = os.environ.get(
    "VIERO_ALLOWED_ORIGIN_REGEX", r"https://([a-z0-9-]+\.)*viero\.uz$"
)

PLANS: dict[str, dict[str, Any]] = {
    "standart": {"name": "Standart", "tokens": 1000, "daily_bonus": 50},
    "pro": {"name": "Pro", "tokens": 2500, "daily_bonus": 100},
    "plus": {"name": "Max", "tokens": 5000, "daily_bonus": 150},
    "ultra": {"name": "Ultra", "tokens": 25000, "daily_bonus": 500},
}
SUPPORT_STATUSES = ["Yuborildi", "Ko'rib chiqilmoqda", "Hal qilindi"]
ACTIVATION_PREFIXES = {
    "standart": "STANDART",
    "pro": "PRO",
    "plus": "MAX",
    "ultra": "ULTRA",
}

MODELS: dict[str, dict[str, Any]] = {
    "neon": {
        "id": "neon",
        "name": "Neon 1.1",
        "tier": "standart",
        "tier_label": "Standart",
    },
    "vortex": {
        "id": "vortex",
        "name": "Vortex 1.1",
        "tier": "pro",
        "tier_label": "Pro",
    },
    "helium": {
        "id": "helium",
        "name": "Helium 1.1",
        "tier": "max",
        "tier_label": "Max",
    },
    "astra": {
        "id": "astra",
        "name": "Astra 1.1",
        "tier": "ultra",
        "tier_label": "Ultra",
    },
}

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "opencode": {
        "label": "OpenCode Zen",
        "base_url_env": "OPENCODE_BASE_URL",
        "default_base_url": "https://opencode.ai/inference/openai/v1",
        "key_env": "OPENCODE_API_KEY",
    },
    "deepseek": {
        "label": "DeepSeek",
        "base_url_env": "DEEPSEEK_BASE_URL",
        "default_base_url": "https://api.deepseek.com",
        "key_env": "DEEPSEEK_API_KEY",
    },
    "groq": {
        "label": "Groq",
        "base_url_env": "GROQ_BASE_URL",
        "default_base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
    },
    "novita": {
        "label": "Novita",
        "base_url_env": "NOVITA_BASE_URL",
        "default_base_url": "https://api.novita.ai/openai/v1",
        "key_env": "NOVITA_API_KEY",
    },
    "requesty": {
        "label": "Requesty",
        "base_url_env": "REQUESTY_BASE_URL",
        "default_base_url": "https://router.requesty.ai/v1",
        "key_env": "REQUESTY_API_KEY",
    },
    "zai": {
        "label": "Z.AI",
        "base_url_env": "ZAI_BASE_URL",
        "default_base_url": "https://api.z.ai/api/paas/v4",
        "key_env": "ZAI_API_KEY",
    },
    "orcarouter": {
        "label": "OrcaRouter",
        "base_url_env": "ORCAROUTER_BASE_URL",
        "default_base_url": "https://api.orcarouter.ai/v1",
        "key_env": "ORCAROUTER_API_KEY",
    },
    "ccode": {
        "label": "CCode",
        "base_url_env": "CCODE_BASE_URL",
        "default_base_url": "https://api.ccode.si/v1",
        "key_env": "CCODE_API_KEY",
    },
    "axforge": {
        "label": "AxForge",
        "base_url_env": "AXFORGE_BASE_URL",
        "default_base_url": "https://api.axforge.ai/v1",
        "key_env": "AXFORGE_API_KEY",
    },
}

API_ROUTES: dict[str, list[dict[str, str]]] = {
    "standart": [
        {"provider": "zai", "model": "glm-4.7-flash"},
        {"provider": "groq", "model": "openai/gpt-oss-20b"},
        {"provider": "novita", "model": "qwen/qwen3.8-flash"},
        {"provider": "requesty", "model": "google/gemma-4-31b-it"},
    ],
    "pro": [
        {"provider": "orcarouter", "model": "deepseek/deepseek-v4.1-flash-1214-free"},
        {"provider": "ccode", "model": "deepseek-v4.1-flash-1214"},
        {"provider": "axforge", "model": "deepseek-v4.1-flash"},
        {"provider": "deepseek", "model": "deepseek-flash"},
        {"provider": "opencode", "model": "deepseek-v4.1-flash"},
    ],
    "max": [
        {"provider": "orcarouter", "model": "deepseek/deepseek-v4.1-flash-1214-free"},
        {"provider": "ccode", "model": "deepseek-v4.1-flash-1214"},
        {"provider": "axforge", "model": "deepseek-v4.1-flash"},
        {"provider": "deepseek", "model": "deepseek-flash"},
        {"provider": "opencode", "model": "deepseek-v4.1-flash"},
    ],
    "ultra": [
        {"provider": "deepseek", "model": "deepseek-v4-pro"},
        {"provider": "orcarouter", "model": "deepseek/deepseek-v4-pro"},
        {"provider": "opencode", "model": "qwen3.6-plus"},
    ],
    "cli_max": [
        {
            "provider": "orcarouter",
            "model": "deepseek/deepseek-v4.1-flash-1214-free",
            "cli_key_env": "VIERO_CLI_ORCAROUTER_API_KEY",
        },
        {
            "provider": "ccode",
            "model": "deepseek-v4.1-flash-1214",
            "cli_key_env": "VIERO_CLI_CCODE_API_KEY",
        },
        {
            "provider": "axforge",
            "model": "deepseek-v4.1-flash",
            "cli_key_env": "VIERO_CLI_AXFORGE_API_KEY",
        },
        {
            "provider": "deepseek",
            "model": "deepseek-flash",
            "cli_key_env": "VIERO_CLI_DEEPSEEK_API_KEY",
            "cli_requires_separate": "1",
        },
        {
            "provider": "opencode",
            "model": "deepseek-v4.1-flash",
            "cli_key_env": "VIERO_CLI_OPENCODE_API_KEY",
            "cli_requires_separate": "1",
        },
    ],
    "cli_ultra": [
        {
            "provider": "deepseek",
            "model": "deepseek-v4-pro",
            "cli_key_env": "VIERO_CLI_DEEPSEEK_API_KEY",
            "cli_requires_separate": "1",
        },
        {
            "provider": "orcarouter",
            "model": "deepseek/deepseek-v4-pro",
            "cli_key_env": "VIERO_CLI_ORCAROUTER_API_KEY",
        },
        {
            "provider": "opencode",
            "model": "qwen3.6-plus",
            "cli_key_env": "VIERO_CLI_OPENCODE_API_KEY",
            "cli_requires_separate": "1",
        },
    ],
}


def resolve_api_routes(route_key: str) -> list[dict[str, Any]]:
    key = (route_key or "").strip().lower()
    raw_routes = API_ROUTES.get(key, [])
    routes: list[dict[str, Any]] = []
    route_env = key.upper()
    for idx, raw in enumerate(raw_routes, 1):
        provider = raw["provider"]
        cfg = PROVIDER_DEFAULTS[provider]
        slot_prefix = f"VIERO_{route_env}_{idx}"
        base_url = (
            os.environ.get(f"{slot_prefix}_BASE_URL", "").strip().rstrip("/")
            or os.environ.get(cfg["base_url_env"], "").strip().rstrip("/")
            or cfg["default_base_url"]
        )
        model = (
            os.environ.get(f"{slot_prefix}_MODEL", "").strip()
            or raw["model"]
        )
        api_key = os.environ.get(f"{slot_prefix}_API_KEY", "").strip()
        if not api_key:
            cli_key_env = raw.get("cli_key_env", "")
            if cli_key_env and key.startswith("cli_"):
                cli_key = os.environ.get(cli_key_env, "").strip()
                if cli_key:
                    api_key = cli_key
                elif raw.get("cli_requires_separate") != "1":
                    api_key = os.environ.get(cfg["key_env"], "").strip()
            elif not key.startswith("cli_"):
                api_key = os.environ.get(cfg["key_env"], "").strip()
        routes.append(
            {
                "slot": idx,
                "provider": provider,
                "provider_label": cfg["label"],
                "base_url": base_url,
                "model": model,
                "api_key": api_key,
            }
        )
    return routes


def configured_api_routes(route_key: str) -> list[dict[str, Any]]:
    return [r for r in resolve_api_routes(route_key) if r.get("api_key")]


def api_route_summary() -> dict[str, int]:
    return {
        key: len(configured_api_routes(key))
        for key in ("standart", "pro", "max", "ultra", "cli_max", "cli_ultra")
    }

PLAN_TIER_RANK = {"standart": 0, "pro": 1, "plus": 2, "max": 2, "ultra": 3}
MODEL_TIER_RANK = {"standart": 0, "pro": 1, "max": 2, "ultra": 3}

TIER_TO_MODEL = {
    "standart": MODELS["neon"],
    "standard": MODELS["neon"],
    "free": MODELS["neon"],
    "neon": MODELS["neon"],
    "pro": MODELS["vortex"],
    "vortex": MODELS["vortex"],
    "max": MODELS["helium"],
    "plus": MODELS["helium"],
    "helium": MODELS["helium"],
    "dev_plus": MODELS["helium"],
    "ultra": MODELS["astra"],
    "astra": MODELS["astra"],
    "dev_ultra": MODELS["astra"],
}

try:
    from sqlalchemy import (
        Boolean,
        case,
        Column,
        DateTime,
        ForeignKey,
        Integer,
        String,
        Text,
        create_engine,
        func,
        inspect,
        text,
        update,
        or_,
        UniqueConstraint,
    )
    from sqlalchemy.exc import IntegrityError
    from sqlalchemy.orm import Session, declarative_base, sessionmaker

    DB_DRIVER_AVAILABLE = True
except Exception:
    DB_DRIVER_AVAILABLE = False
    Session = Any  # type: ignore
    User = Any  # type: ignore

try:
    import jwt
    from jwt import PyJWKClient

    JWT_AVAILABLE = True
except Exception:
    JWT_AVAILABLE = False
    PyJWKClient = None  # type: ignore

ALLOW_ANONYMOUS_GENERATE = os.environ.get(
    "VIERO_ALLOW_ANONYMOUS_GENERATE", "0"
).lower() in {"1", "true", "yes", "on"}

if DB_DRIVER_AVAILABLE:
    DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./viero_ai.db")
    connect_args = (
        {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
    )
    engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base = declarative_base()

    class User(Base):
        __tablename__ = "users"

        id = Column(Integer, primary_key=True, index=True)
        firebase_uid = Column(String(128), unique=True, index=True, nullable=True)
        email = Column(String(255), unique=True, index=True, nullable=False)
        full_name = Column(String(120), default="Foydalanuvchi")
        password_hash = Column(String(255), nullable=False, default="")
        plan_key = Column(String(32), default="standart", nullable=False)
        tokens = Column(Integer, default=1000, nullable=False)
        plan_expires_at = Column(DateTime(timezone=True), nullable=True)
        last_daily_bonus_date = Column(String(10), default="")
        last_monthly_reset = Column(String(7), default="")
        created_at = Column(DateTime(timezone=True), server_default=func.now())

    class ActivationCode(Base):
        __tablename__ = "activation_codes"

        id = Column(Integer, primary_key=True, index=True)
        code = Column(String(64), unique=True, index=True, nullable=False)
        plan_key = Column(String(32), nullable=False)
        issued_to_email = Column(String(255), default="")
        used = Column(Boolean, default=False, nullable=False)
        used_by_email = Column(String(255), default="")
        created_at = Column(DateTime(timezone=True), server_default=func.now())

    class TokenUsageLog(Base):
        __tablename__ = "token_usage_logs"

        id = Column(Integer, primary_key=True, index=True)
        user_id = Column(
            Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False
        )
        model_name = Column(String(64), nullable=False)
        cost = Column(Integer, nullable=False)
        remaining_tokens = Column(Integer, nullable=False)
        created_at = Column(DateTime(timezone=True), server_default=func.now())

    class SupportTicket(Base):
        __tablename__ = "support_tickets"

        id = Column(Integer, primary_key=True, index=True)
        ticket_code = Column(String(24), unique=True, index=True, nullable=False)
        user_id = Column(
            Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True
        )
        category = Column(String(64), nullable=False)
        contact = Column(String(120), default="")
        message = Column(Text, nullable=False)
        plan_name = Column(String(32), default="Standart")
        status = Column(String(32), default="Yuborildi", nullable=False)
        created_at = Column(DateTime(timezone=True), server_default=func.now())

    class ChatRecord(Base):
        __tablename__ = "chats"
        __table_args__ = (
            UniqueConstraint("user_id", "client_chat_id", name="ux_chats_user_client"),
        )

        id = Column(Integer, primary_key=True, index=True)
        user_id = Column(
            Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False
        )
        client_chat_id = Column(String(64), index=True, nullable=False)
        title = Column(String(120), default="Yangi suhbat")
        folder = Column(String(32), default="Umumiy")
        pinned = Column(Boolean, default=False)
        messages_json = Column(Text, default="[]")
        updated_at = Column(
            DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
        )

    class BillingSettings(Base):
        __tablename__ = "billing_settings"

        id = Column(Integer, primary_key=True, index=True)
        pro_price = Column(String(120), default="Narxi keyinroq belgilanadi")
        plus_price = Column(String(120), default="Narxi keyinroq belgilanadi")
        ultra_price = Column(String(120), default="Narxi keyinroq belgilanadi")
        card_number = Column(
            String(160),
            default=os.environ.get(
                "CARD_NUMBER", "8600 0000 0000 0000 (Ism Familiya)"
            ),
        )
        updated_at = Column(
            DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
        )

    class TelegramLinkToken(Base):
        __tablename__ = "telegram_link_tokens"

        id = Column(Integer, primary_key=True, index=True)
        token = Column(String(80), unique=True, index=True, nullable=False)
        user_id = Column(
            Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False
        )
        plan_key = Column(String(32), nullable=False)
        status = Column(String(24), default="pending", nullable=False)
        telegram_chat_id = Column(String(64), default="")
        created_at = Column(DateTime(timezone=True), server_default=func.now())
        approved_at = Column(DateTime(timezone=True), nullable=True)

    class CliLicense(Base):
        __tablename__ = "cli_licenses"

        id = Column(Integer, primary_key=True, index=True)
        license_key = Column(String(96), unique=True, index=True, nullable=False)
        device_id_hash = Column(String(128), nullable=False)
        plan_key = Column(String(32), nullable=False)
        expires_at = Column(DateTime(timezone=True), nullable=False)
        created_at = Column(DateTime(timezone=True), server_default=func.now())
        last_seen_at = Column(DateTime(timezone=True), nullable=True)

    class UsageTicket(Base):
        __tablename__ = "usage_tickets"

        id = Column(Integer, primary_key=True, index=True)
        ticket_hash = Column(String(128), unique=True, index=True, nullable=False)
        user_id = Column(
            Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False
        )
        model_name = Column(String(64), nullable=False)
        cost = Column(Integer, nullable=False)
        expires_at = Column(Integer, nullable=False)
        used = Column(Boolean, default=False, nullable=False)
        refunded = Column(Boolean, default=False, nullable=False)
        created_at = Column(DateTime(timezone=True), server_default=func.now())

    Base.metadata.create_all(bind=engine)
    with engine.begin() as _conn:
        try:
            _cols = {c["name"] for c in inspect(_conn).get_columns("users")}
        except Exception:
            _cols = set()
        if _cols and "firebase_uid" not in _cols:
            _conn.execute(text("ALTER TABLE users ADD COLUMN firebase_uid VARCHAR(128)"))
        if _cols:
            try:
                _conn.execute(
                    text(
                        "CREATE UNIQUE INDEX IF NOT EXISTS ix_users_firebase_uid "
                        "ON users (firebase_uid)"
                    )
                )
            except Exception:
                pass
        try:
            _bcols = {
                c["name"] for c in inspect(_conn).get_columns("billing_settings")
            }
        except Exception:
            _bcols = set()
        if _bcols and "pro_price" not in _bcols:
            _conn.execute(
                text(
                    "ALTER TABLE billing_settings ADD COLUMN pro_price "
                    "VARCHAR(120) DEFAULT 'Narxi keyinroq belgilanadi'"
                )
            )
        try:
            _conn.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS ux_chats_user_client "
                    "ON chats (user_id, client_chat_id)"
                )
            )
        except Exception:
            pass

RATE_LIMIT = int(os.environ.get("RATE_LIMIT", "120"))
RATE_WINDOW = int(os.environ.get("RATE_WINDOW", "60"))
_rate: dict[str, list[float]] = defaultdict(list)

app = FastAPI(title="Viero Backend", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=ALLOWED_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
    allow_headers=["*"],
)


def _require_db() -> None:
    if not DB_DRIVER_AVAILABLE:
        raise HTTPException(status_code=503, detail="Ma'lumotlar bazasi sozlanmagan")


def get_db():
    if not DB_DRIVER_AVAILABLE:
        yield None
        return
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso_utc(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def canonical_plan(plan_key: str | None) -> str:
    key = (plan_key or "").strip().lower()
    if key == "max":
        key = "plus"
    return key if key in PLANS else "standart"


def plan_name(plan_key: str | None) -> str:
    return PLANS[canonical_plan(plan_key)]["name"]


def _parse_ip(value: str) -> ipaddress._BaseAddress | None:
    try:
        return ipaddress.ip_address((value or "").strip())
    except ValueError:
        return None


def _is_trusted_proxy(addr: ipaddress._BaseAddress) -> bool:
    return any(addr in network for network in TRUSTED_PROXY_NETWORKS)


def client_ip(request: Request) -> str:
    remote = request.client.host if request.client else "unknown"
    remote_ip = _parse_ip(remote)
    if remote_ip is not None and not _is_trusted_proxy(remote_ip):
        return str(remote_ip)
    xri = request.headers.get("x-real-ip", "").strip()
    parsed = _parse_ip(xri)
    if parsed is not None:
        return str(parsed)
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        parts = [p.strip() for p in xff.split(",") if p.strip()]
        if parts:
            parsed = _parse_ip(parts[-1])
            if parsed is not None:
                return str(parsed)
    return str(remote_ip) if remote_ip is not None else remote


def check_rate(request: Request) -> None:
    if getattr(request.state, "rate_checked", False):
        return
    ip = client_ip(request)
    now = time.time()
    window = [t for t in _rate.get(ip, []) if now - t < RATE_WINDOW]
    if len(window) >= RATE_LIMIT:
        raise HTTPException(
            status_code=429, detail="Juda ko'p so'rov. Birozdan keyin urinib ko'ring."
        )
    window.append(now)
    _rate[ip] = window
    request.state.rate_checked = True
    if len(_rate) > 2048:
        stale_before = now - max(RATE_WINDOW * 5, 300)
        for key in [k for k, v in _rate.items() if not v or v[-1] < stale_before]:
            _rate.pop(key, None)
        if len(_rate) > 2048:
            oldest = sorted(
                _rate.items(), key=lambda kv: kv[1][-1] if kv[1] else 0.0
            )
            for key, _ in oldest[: len(_rate) - 2048]:
                _rate.pop(key, None)


def _should_rate_limit(path: str) -> bool:
    return (
        path == "/viero_cli.py"
        or path.startswith("/api/")
        or path.startswith("/admin/")
    )


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    if request.method != "OPTIONS" and _should_rate_limit(request.url.path):
        try:
            check_rate(request)
        except HTTPException as exc:
            message = exc.detail if isinstance(exc.detail, str) else "Xato"
            return JSONResponse(
                status_code=exc.status_code,
                content={"ok": False, "error": message, "detail": message},
            )
    return await call_next(request)


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return salt.hex() + ":" + key.hex()


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, key_hex = stored.split(":", 1)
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


def decode_token(token: str) -> str | None:
    try:
        data, sig = token.rsplit(".", 1)
        expected = hmac.new(APP_SECRET, data.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        kind, exp_s = data.rsplit(":", 1)
        if int(exp_s) < int(time.time()):
            return None
        return kind
    except Exception:
        return None


def verify_token(token: str) -> bool:
    return decode_token(token) is not None


def host_from_request(request: Request) -> str:
    raw = (request.headers.get("host") or "").strip().lower()
    if raw.startswith("["):
        return raw.split("]", 1)[0] + "]"
    return raw.split(":", 1)[0]


def resolve_model_info(
    model_name: str | None = None, tier: str | None = None
) -> dict[str, Any]:
    key = (model_name or "").strip().lower()
    if key in TIER_TO_MODEL:
        return TIER_TO_MODEL[key]
    if "neon" in key:
        return MODELS["neon"]
    if "vortex" in key:
        return MODELS["vortex"]
    if "helium" in key:
        return MODELS["helium"]
    if "astra" in key:
        return MODELS["astra"]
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


def resolve_privacy_path() -> str | None:
    candidates = [
        os.environ.get("VIERO_PRIVACY", ""),
        "/app/privacy.html",
        "privacy.html",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return None


_fb_jwk_client = None
_fb_token_cache: dict[str, tuple[dict[str, Any], float]] = {}


def _decode_jwt_payload_unverified(token: str) -> dict[str, Any]:
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Token formati noto'g'ri")
    body = parts[1] + "=" * (-len(parts[1]) % 4)
    return json.loads(base64.urlsafe_b64decode(body.encode("ascii")))


def verify_firebase_id_token(id_token: str) -> dict[str, Any]:
    if not id_token:
        raise ValueError("Token yo'q")
    now = time.time()
    cached = _fb_token_cache.get(id_token)
    if cached and cached[1] > now:
        return cached[0]

    payload: dict[str, Any] | None = None
    last_error: Exception | None = None

    if JWT_AVAILABLE:
        try:
            global _fb_jwk_client
            if _fb_jwk_client is None:
                _fb_jwk_client = PyJWKClient(FIREBASE_JWKS_URL, cache_keys=True)
            signing_key = _fb_jwk_client.get_signing_key_from_jwt(id_token)
            payload = jwt.decode(
                id_token,
                signing_key.key,
                algorithms=["RS256"],
                audience=FIREBASE_PROJECT_ID,
                issuer=f"https://securetoken.google.com/{FIREBASE_PROJECT_ID}",
                options={"require": ["exp", "iat", "aud", "iss", "sub"]},
            )
        except Exception as exc:
            last_error = exc
            payload = None

    if payload is None:
        try:
            r = httpx.post(
                "https://identitytoolkit.googleapis.com/v1/accounts:lookup",
                params={"key": FIREBASE_API_KEY},
                json={"idToken": id_token},
                timeout=10.0,
            )
            if r.status_code != 200:
                raise ValueError("Firebase token yaroqsiz")
            users = r.json().get("users") or []
            if not users:
                raise ValueError("Firebase foydalanuvchi topilmadi")
            u = users[0]
            claims = _decode_jwt_payload_unverified(id_token)
            now_int = int(time.time())
            if (
                claims.get("aud") != FIREBASE_PROJECT_ID
                or claims.get("iss")
                != f"https://securetoken.google.com/{FIREBASE_PROJECT_ID}"
                or int(claims.get("exp", 0)) <= now_int
                or claims.get("sub") != u.get("localId")
            ):
                raise ValueError("Firebase token tekshiruvi muvaffaqiyatsiz")
            payload = {
                "sub": u.get("localId"),
                "email": u.get("email", ""),
                "email_verified": bool(u.get("emailVerified")),
                "name": u.get("displayName", "") or claims.get("name", ""),
                "exp": int(claims.get("exp", now_int + 300)),
            }
        except ValueError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Firebase tekshiruv xizmatiga ulanmadi: {exc}") from exc

    if not payload or not payload.get("sub") or not payload.get("email"):
        raise ValueError("Firebase tokenida foydalanuvchi ma'lumoti yo'q")

    exp_ts = min(float(payload.get("exp", now + 300)), now + 300)
    if len(_fb_token_cache) > 500:
        for key in [k for k, v in _fb_token_cache.items() if v[1] <= now]:
            _fb_token_cache.pop(key, None)
    _fb_token_cache[id_token] = (payload, exp_ts)
    return payload


def enforce_plan_expiry(user: User, db: Session) -> bool:  # type: ignore[valid-type]
    locked = db.query(User).filter(User.id == user.id).with_for_update().first()
    if locked is None:
        return False
    user = locked
    plan_key = canonical_plan(user.plan_key)
    if plan_key == "standart" or user.plan_expires_at is None:
        return False
    expires = user.plan_expires_at
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    if expires > utcnow():
        return False
    user.plan_key = "standart"
    user.tokens = PLANS["standart"]["tokens"]
    user.plan_expires_at = None
    db.add(
        TokenUsageLog(
            user_id=user.id,
            model_name="TARIF MUDDATI TUGADI",
            cost=0,
            remaining_tokens=user.tokens,
        )
    )
    db.commit()
    db.refresh(user)
    return True


def ensure_model_tier_allowed(user: User, model_info: dict[str, Any]) -> None:  # type: ignore[valid-type]
    required = MODEL_TIER_RANK.get(model_info.get("tier", "standart"), 0)
    current = PLAN_TIER_RANK.get(canonical_plan(user.plan_key), 0)
    if current < required:
        raise HTTPException(
            status_code=403,
            detail=(
                f"{model_info.get('name', 'Model')} uchun kamida "
                f"{model_info.get('tier_label', 'Max')} tarifi kerak"
            ),
        )


def required_tier_for_spend_model(resolved: str) -> int | None:
    value = (resolved or "").strip().lower()
    if value in {"neon", "neon 1.1", "standart", "standard", "free"}:
        return 0
    if value in {"vortex", "vortex 1.1", "pro"}:
        return 1
    if value in {"helium", "helium 1.1", "dev_plus", "max", "plus"}:
        return 2
    if value in {"astra", "astra 1.1", "dev_ultra", "ultra"}:
        return 3
    return None


def check_and_apply_monthly_reset(user: User, db: Session) -> bool:  # type: ignore[valid-type]
    locked = db.query(User).filter(User.id == user.id).with_for_update().first()
    if locked is None:
        return False
    user = locked
    now = utcnow()
    last_day = calendar.monthrange(now.year, now.month)[1]
    month_key = f"{now.year}-{now.month:02d}"
    prev_month = (now.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
    is_last_hour = now.day == last_day and now.hour == 23
    last_reset = user.last_monthly_reset or ""
    missed_prev = bool(last_reset and last_reset < prev_month)

    if (is_last_hour and last_reset != month_key) or missed_prev:
        plan = PLANS.get(canonical_plan(user.plan_key), PLANS["standart"])
        user.tokens = plan["tokens"]
        user.last_monthly_reset = month_key if is_last_hour else prev_month
        db.add(
            TokenUsageLog(
                user_id=user.id,
                model_name="OYLIK RESET",
                cost=0,
                remaining_tokens=user.tokens,
            )
        )
        db.commit()
        db.refresh(user)
        return True
    if not last_reset:
        user.last_monthly_reset = prev_month
        db.commit()
    return False


def _user_from_firebase_payload(db: Session, payload: dict[str, Any]) -> User:  # type: ignore[valid-type]
    uid = str(payload.get("sub") or "").strip()
    email = str(payload.get("email") or "").strip().lower()
    if not payload.get("email_verified"):
        raise HTTPException(status_code=403, detail="Email tasdiqlanmagan")
    if not uid or not email:
        raise HTTPException(status_code=401, detail="Firebase tokenida email yo'q")

    user = db.query(User).filter(User.firebase_uid == uid).first()
    changed = False
    if not user:
        user = db.query(User).filter(User.email == email).first()
        if user:
            if user.firebase_uid and user.firebase_uid != uid:
                raise HTTPException(
                    status_code=409, detail="Bu email boshqa hisobga bog'langan"
                )
            user.firebase_uid = uid
            changed = True
        else:
            user = User(
                email=email,
                firebase_uid=uid,
                full_name=str(payload.get("name") or email.split("@")[0] or "Foydalanuvchi")[:120],
                password_hash="",
                plan_key="standart",
                tokens=PLANS["standart"]["tokens"],
            )
            db.add(user)
            changed = True
    if user.full_name == "Foydalanuvchi" and payload.get("name"):
        user.full_name = str(payload["name"])[:120]
        changed = True
    plan_key = canonical_plan(user.plan_key)
    if user.plan_key != plan_key:
        user.plan_key = plan_key
        changed = True
    if changed:
        try:
            db.commit()
            db.refresh(user)
        except IntegrityError:
            db.rollback()
            user = db.query(User).filter(User.firebase_uid == uid).first()
            if not user:
                user = db.query(User).filter(User.email == email).first()
                if user:
                    if user.firebase_uid and user.firebase_uid != uid:
                        raise HTTPException(
                            status_code=409, detail="Bu email boshqa hisobga bog'langan"
                        )
                    user.firebase_uid = uid
                    try:
                        db.commit()
                        db.refresh(user)
                    except IntegrityError:
                        db.rollback()
                        user = None
                if not user:
                    raise HTTPException(
                        status_code=409, detail="Bu email boshqa hisobga bog'langan"
                    )
            else:
                db.refresh(user)
    enforce_plan_expiry(user, db)
    check_and_apply_monthly_reset(user, db)
    return user


def get_current_user(
    request: Request, db: Session = Depends(get_db)
) -> User:  # type: ignore[valid-type]
    _require_db()
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Avtorizatsiya talab qilinadi")
    token = auth[7:].strip()
    try:
        payload = verify_firebase_id_token(token)
    except ValueError:
        raise HTTPException(
            status_code=401, detail="Firebase token yaroqsiz yoki muddati tugagan"
        )
    except RuntimeError:
        raise HTTPException(
            status_code=503, detail="Autentifikatsiya xizmati bilan aloqa yo'q"
        )
    return _user_from_firebase_payload(db, payload)


def get_optional_user(request: Request, db: Session = Depends(get_db)) -> User | None:  # type: ignore[valid-type]
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        return None
    try:
        return get_current_user(request, db)
    except HTTPException:
        return None


def require_admin(request: Request) -> str:
    host = host_from_request(request)
    if host not in ADMIN_HOSTS:
        raise HTTPException(status_code=403, detail="Admin host ruxsat etilmagan")
    auth = request.headers.get("authorization", "")
    token = ""
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
    if not token or decode_token(token) != "admin":
        raise HTTPException(
            status_code=401, detail="Admin token yaroqsiz yoki muddati tugagan"
        )
    return token


def _telegram_link_expired(row: "TelegramLinkToken") -> bool:  # type: ignore[valid-type]
    created = getattr(row, "created_at", None)
    if created is None:
        return False
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    return created < utcnow() - timedelta(seconds=TELEGRAM_LINK_TTL_SECONDS)


def _require_bot_secret(request: Request) -> None:
    provided = request.headers.get("x-bot-secret", "").strip()
    if not BOT_API_SECRET or not provided or not hmac.compare_digest(
        provided, BOT_API_SECRET
    ):
        raise HTTPException(status_code=403, detail="Bot ruxsati rad etildi")


def _hash_value(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


EFFORT_LEVELS = {"low": "Low", "medium": "Medium", "high": "High"}
VIDEO_QUALITY_RANK = {"std": 0, "plus": 2, "ultra": 3, "ultra4k": 3}
IMAGE_QUALITY_RANK = {"std": 0, "plus": 2, "ultra": 3}
SPEND_ALLOWED_MODELS = {
    "astra",
    "astra 1.1",
    "auto",
    "chat",
    "dev",
    "dev_plus",
    "dev_ultra",
    "free",
    "helium",
    "helium 1.1",
    "image",
    "max",
    "neon",
    "neon 1.1",
    "office",
    "plus",
    "pro",
    "social",
    "standard",
    "standart",
    "ultra",
    "video",
    "vortex",
    "vortex 1.1",
}


def normalize_spend_options(
    plan_key: str,
    resolved: str,
    effort: str,
    video_quality: str,
    image_quality: str,
) -> tuple[str, str, str]:
    effort_value = EFFORT_LEVELS.get((effort or "Medium").strip().lower())
    if effort_value is None:
        raise HTTPException(status_code=400, detail="Effort qiymati noto'g'ri")
    plan = canonical_plan(plan_key)
    if resolved == "video":
        quality = (video_quality or "std").strip().lower()
        if quality not in VIDEO_QUALITY_RANK:
            raise HTTPException(status_code=400, detail="Video sifati noto'g'ri")
        if PLAN_TIER_RANK.get(plan, 0) < VIDEO_QUALITY_RANK[quality]:
            raise HTTPException(
                status_code=403, detail="Bu video sifati uchun tarifingiz yetarli emas"
            )
        return effort_value, quality, ""
    if resolved == "image":
        quality = (image_quality or "std").strip().lower()
        if quality not in IMAGE_QUALITY_RANK:
            raise HTTPException(status_code=400, detail="Rasm sifati noto'g'ri")
        if PLAN_TIER_RANK.get(plan, 0) < IMAGE_QUALITY_RANK[quality]:
            raise HTTPException(
                status_code=403, detail="Bu rasm sifati uchun tarifingiz yetarli emas"
            )
        return effort_value, "", quality
    return effort_value, "", ""


def token_cost_for(
    plan_key: str,
    model: str,
    effort: str = "Medium",
    video_quality: str = "",
    image_quality: str = "",
) -> int:
    plan = canonical_plan(plan_key)
    resolved = (model or "").strip().lower()
    effort = EFFORT_LEVELS.get((effort or "Medium").strip().lower(), "Medium")
    video_quality = (video_quality or "std").strip().lower()
    image_quality = (image_quality or "std").strip().lower()

    if resolved == "video":
        if plan == "ultra" and video_quality == "ultra4k":
            return 110
        if plan == "ultra" and video_quality == "ultra":
            return 85
        if plan in {"plus", "ultra"} and video_quality == "plus":
            return 60
        return 40
    if resolved == "social":
        if plan == "ultra":
            return 45
        if plan == "plus":
            return 30
        return 20
    if resolved == "office":
        if plan == "ultra":
            return 45
        if plan == "plus":
            return 30
        return 20
    if resolved == "image":
        if plan == "ultra" and image_quality == "ultra":
            return 60
        if plan in {"plus", "ultra"} and image_quality == "plus":
            return 40
        return 25
    if resolved == "dev_ultra":
        return {"Low": 30, "Medium": 45, "High": 65}[effort]
    if resolved == "dev_plus":
        return {"Low": 20, "Medium": 30, "High": 45}[effort]
    if resolved == "dev":
        return {"Low": 15, "Medium": 25, "High": 35}[effort]
    if plan == "ultra":
        return {"Low": 15, "Medium": 22, "High": 32}[effort]
    if plan == "plus":
        return {"Low": 10, "Medium": 15, "High": 22}[effort]
    return {"Low": 5, "Medium": 10, "High": 15}[effort]


def _issue_usage_ticket(db: Session, user: User, model_name: str, cost: int) -> str:  # type: ignore[valid-type]
    raw = secrets.token_urlsafe(32)
    db.add(
        UsageTicket(
            ticket_hash=_hash_value(raw),
            user_id=user.id,
            model_name=model_name[:64],
            cost=cost,
            expires_at=int(time.time()) + 180,
        )
    )
    db.commit()
    return raw


TICKET_MODEL_ALIASES = {
    "neon": {"neon", "neon 1.1", "standart", "standard", "free", "chat", "dev"},
    "vortex": {"vortex", "vortex 1.1", "pro"},
    "helium": {"helium", "helium 1.1", "dev_plus", "max", "plus"},
    "astra": {"astra", "astra 1.1", "dev_ultra", "ultra"},
}


def _consume_usage_ticket(
    db: Session,
    user: User,  # type: ignore[valid-type]
    raw_ticket: str | None,
    expected_model_id: str,
) -> UsageTicket:
    if not raw_ticket:
        raise HTTPException(
            status_code=403, detail="Avval token sarflang (usage ticket yo'q)"
        )
    now = int(time.time())
    row = (
        db.query(UsageTicket)
        .filter(UsageTicket.ticket_hash == _hash_value(raw_ticket.strip()))
        .first()
    )
    if not row:
        raise HTTPException(status_code=403, detail="Usage ticket yaroqsiz")
    if row.user_id != user.id:
        raise HTTPException(status_code=403, detail="Usage ticket boshqa hisobga tegishli")
    if row.used:
        raise HTTPException(status_code=403, detail="Usage ticket allaqachon ishlatilgan")
    if row.expires_at < now:
        raise HTTPException(status_code=403, detail="Usage ticket muddati tugagan")
    ticket_model = (row.model_name or "").strip().lower()
    allowed_aliases = TICKET_MODEL_ALIASES.get(expected_model_id, {expected_model_id})
    if ticket_model not in allowed_aliases:
        raise HTTPException(
            status_code=403, detail="Usage ticket boshqa model uchun olingan"
        )
    minimum_cost = min(
        token_cost_for(plan_key, ticket_model, "Low", "", "") for plan_key in PLANS
    )
    if int(row.cost) < minimum_cost:
        raise HTTPException(
            status_code=403, detail="Usage ticket narxi model tarifiga mos emas"
        )
    claimed = (
        db.query(UsageTicket)
        .filter(
            UsageTicket.id == row.id,
            UsageTicket.used.is_(False),
            UsageTicket.expires_at >= now,
        )
        .update({UsageTicket.used: True}, synchronize_session=False)
    )
    if claimed != 1:
        db.rollback()
        raise HTTPException(status_code=403, detail="Usage ticket allaqachon ishlatilgan")
    db.commit()
    db.refresh(row)
    return row


def _refund_usage_ticket(db: Session, ticket_row: UsageTicket | None) -> None:  # type: ignore[valid-type]
    if ticket_row is None:
        return
    claimed = (
        db.query(UsageTicket)
        .filter(UsageTicket.id == ticket_row.id, UsageTicket.refunded.is_(False))
        .update({UsageTicket.refunded: True}, synchronize_session=False)
    )
    if claimed != 1:
        db.rollback()
        return
    refund = int(ticket_row.cost)
    updated = (
        db.query(User)
        .filter(User.id == ticket_row.user_id)
        .update({User.tokens: func.coalesce(User.tokens, 0) + refund}, synchronize_session="fetch")
    )
    if updated != 1:
        db.rollback()
        return
    user = db.query(User).filter(User.id == ticket_row.user_id).first()
    if not user:
        db.rollback()
        return
    db.add(
        TokenUsageLog(
            user_id=user.id,
            model_name=f"{ticket_row.model_name} (QAYTARILDI)"[:64],
            cost=-refund,
            remaining_tokens=user.tokens,
        )
    )
    db.commit()
    db.refresh(ticket_row)


def _active_plan_expiry(user: User) -> datetime | None:  # type: ignore[valid-type]
    expires = user.plan_expires_at
    if expires is None:
        return None
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    return expires if expires > utcnow() else None


def _apply_plan_grant(user: User, plan_key: str, db: Session) -> str:  # type: ignore[valid-type]
    locked = db.query(User).filter(User.id == user.id).with_for_update().first()
    if locked is not None:
        user = locked
    now = utcnow()
    current_key = canonical_plan(user.plan_key)
    new_key = canonical_plan(plan_key)
    current_rank = PLAN_TIER_RANK.get(current_key, 0)
    new_rank = PLAN_TIER_RANK.get(new_key, 0)
    active_expiry = _active_plan_expiry(user)
    target_key = new_key
    if active_expiry and current_rank > new_rank:
        target_key = current_key
    if target_key == "standart":
        new_expiry = None
        grant_tokens = int(PLANS["standart"]["tokens"])
    else:
        base = max(now, active_expiry) if active_expiry else now
        new_expiry = base + timedelta(days=30)
        grant_tokens = int(PLANS[target_key]["tokens"])
    db.query(User).filter(User.id == user.id).update(
        {
            User.plan_key: target_key,
            User.tokens: case(
                (func.coalesce(User.tokens, 0) < grant_tokens, grant_tokens),
                else_=func.coalesce(User.tokens, 0),
            ),
            User.plan_expires_at: new_expiry,
        },
        synchronize_session=False,
    )
    return target_key


def quick_uzbek_reply(model_info: dict[str, Any], prompt: str) -> str | None:
    raw = (prompt or "").strip()
    if "Yangi xabar:" in raw:
        raw = raw.split("Yangi xabar:")[-1].strip()
    p = raw.lower()
    p_clean = re.sub(r"[^a-z\s']", "", p).strip()

    if p_clean in {"salom", "assalomu alaykum", "hello", "hi", "salomlar"}:
        return (
            f"Assalomu alaykum! Men Viero AI â€” {model_info['name']} modeliman. "
            "Dasturlash, kod yozish va savollaringizga yordam beraman."
        )

    identity_keys = [
        "sen kimsan",
        "isming nima",
        "kim sen",
        "o'zingni tanishtir",
        "ozingni tanishtir",
        "sen kim",
        "kim yasadi",
        "nima qila olasan",
        "haqiqiy model",
        "asl model",
        "qaysi model",
        "qanday model",
        "ai model",
        "bazaviy model",
        "modeling nima",
        "sening model",
        "seni model",
    ]
    if any(k in p for k in identity_keys):
        return (
            f"Men Viero AI ({model_info['name']}) â€” dasturlash va sun'iy intellekt yordamchisiman. "
            "Kod yozish, xatolarni tuzatish va texnik savollarga o'zbek tilida javob beraman."
        )

    return None


def _sanitize_plain_text(model_info: dict[str, Any], t: str) -> str:
    t = re.sub(r"\bQwen\b", f'Viero AI ({model_info["name"]})', t, flags=re.IGNORECASE)
    t = re.sub(
        r"Ben\s+Viero AI[^.!?\n]*asistan[Ä±i]d[Ä±i]r[.!?]?",
        f"Men Viero AI ({model_info['name']}) yordamchisiman.",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r"asistan[Ä±i]d[Ä±i]r", "yordamchisiman", t, flags=re.IGNORECASE)
    t = re.sub(
        r"\bSize nasÄ±l yardÄ±mcÄ± olabilirim\??",
        "Sizga qanday yordam bera olaman?",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(
        r"\bnasÄ±l yardÄ±mcÄ± olabilirim\??",
        "qanday yordam bera olaman?",
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r"\byardÄ±mcÄ± olabilirim\??", "yordam bera olaman", t, flags=re.IGNORECASE)
    t = re.sub(r"\bSalam!", "Assalomu alaykum!", t)
    t = re.sub(r"\bMerhaba\b", "Assalomu alaykum", t, flags=re.IGNORECASE)
    t = re.sub(r"\bBen\s+", "Men ", t)
    t = re.sub(r"Ñ€Ð°Ð²Ð½Ð¾", "=", t)
    t = re.sub(r"\b(ya da)\b", "yoki", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(fikriyalar)\b", "g'oyalar", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(qurumlar)\b", "tuzilmalar", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(bana)\b", "menga", t, flags=re.IGNORECASE)
    return t


def sanitize_model_response(model_info: dict[str, Any], text: str) -> str:
    if not text:
        return text
    parts = re.split(r"(```[\s\S]*?```)", text)
    for i in range(0, len(parts), 2):
        parts[i] = _sanitize_plain_text(model_info, parts[i])
    out = "".join(parts)
    if re.search(r"GitHub Actions tunnel|qwen3:4b", out, flags=re.IGNORECASE):
        return "Kechirasiz, hozir javob berishda vaqtinchalik uzilish yuz berdi. Iltimos, qayta urinib ko'ring."
    return out


OPTION_LIMITS: dict[str, tuple[float, float]] = {
    "num_ctx": (512, float(max(DEFAULT_NUM_CTX, 512))),
    "num_predict": (16, float(max(DEFAULT_NUM_PREDICT, 16))),
    "temperature": (0.0, 1.5),
    "top_p": (0.1, 1.0),
    "repeat_penalty": (0.8, 2.0),
}


def sanitize_generation_options(extra_options: dict[str, Any] | None) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    if not extra_options:
        return cleaned
    for key, (minimum, maximum) in OPTION_LIMITS.items():
        if key not in extra_options:
            continue
        try:
            value = float(extra_options[key])
        except (TypeError, ValueError):
            continue
        if not (value == value and abs(value) != float("inf")):
            continue
        value = max(minimum, min(maximum, value))
        cleaned[key] = int(value) if key in {"num_ctx", "num_predict"} else value
    return cleaned


API_NOT_CONFIGURED_MESSAGE = "Model API kalitlari sozlanmagan"
API_ERROR_MESSAGE = "Model API bilan aloqa yo'q"


def _provider_chat_url(base_url: str) -> str:
    base = (base_url or "").strip().rstrip("/")
    if not base:
        return ""
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def _api_headers(route: dict[str, Any], stream: bool) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {route['api_key']}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
    }


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return ""


def build_api_payload(
    route: dict[str, Any],
    model_info: dict[str, Any],
    prompt: str,
    system: str,
    stream: bool,
    extra_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    options: dict[str, Any] = {
        "num_predict": DEFAULT_NUM_PREDICT,
        "temperature": 0.1,
        "top_p": 0.85,
    }
    if extra_options:
        options.update(sanitize_generation_options(extra_options))

    sys_text = system or (
        f"Sen Viero AI ({model_info['name']}) - professional dasturlash va kod yozish yordamchisisan. "
        "O'zingni faqat Viero AI deb tanishtirasan, boshqa kompaniya yoki model nomini o'zingga bog'lamaysan. "
        "Faqat o'zbek tilida (lotin alifbosida) gapirasan. "
        "Foydalanuvchiga doimo sodda va tushunarli o'zbek tilida (lotin alifbosida) javob ber. "
        "Kod so'ralsa: ortiqcha savollar bermasdan, yetishmagan qismlarini o'zing taxmin qilib, darhol to'liq ishlaydigan kodni markdown ``` blokida va qisqa o'zbekcha izoh bilan ber."
    )

    prompt_text = prompt
    if "faqat o'zbek tilida" not in prompt_text.lower():
        prompt_text = (
            f"{prompt_text}\n\n"
            "Izohni o'zbek tilida (lotin alifbosida) yoz, kod so'ralgan bo'lsa kodni to'liq yoz."
        )

    return {
        "model": route["model"],
        "messages": [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": prompt_text},
        ],
        "stream": bool(stream),
        "max_tokens": max(16, int(options.get("num_predict", DEFAULT_NUM_PREDICT))),
        "temperature": float(options.get("temperature", 0.1)),
        "top_p": float(options.get("top_p", 0.85)),
    }


def _extract_api_message(data: Any) -> tuple[str, list[dict[str, Any]]]:
    if not isinstance(data, dict):
        return "", []
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return "", []
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") or first.get("delta") or {}
    if not isinstance(message, dict):
        return "", []
    content = _content_to_text(message.get("content"))
    tool_calls: list[dict[str, Any]] = []
    for idx, raw_call in enumerate(message.get("tool_calls") or [], 1):
        if not isinstance(raw_call, dict):
            continue
        fn = raw_call.get("function") or {}
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        args = fn.get("arguments")
        if isinstance(args, str):
            args_json = args
        elif isinstance(args, dict):
            args_json = json.dumps(args, ensure_ascii=False)
        else:
            args_json = "{}"
        tool_calls.append(
            {
                "id": raw_call.get("id") or f"call_{idx}",
                "type": "function",
                "function": {"name": fn["name"], "arguments": args_json},
            }
        )
    return content, tool_calls


def _ndjson_line(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")


async def call_api_nonstream(routes: list[dict[str, Any]], make_payload):
    ready = [r for r in routes if r.get("api_key") and r.get("base_url")]
    if not ready:
        raise HTTPException(status_code=502, detail=API_NOT_CONFIGURED_MESSAGE)

    async with httpx.AsyncClient(timeout=LLM_TIMEOUT) as client:
        for route in ready:
            url = _provider_chat_url(route["base_url"])
            try:
                r = await client.post(
                    url,
                    headers=_api_headers(route, stream=False),
                    json=make_payload(route, False),
                )
                if r.status_code >= 400:
                    print(
                        f"[viero-api] {route['provider_label']} slot {route['slot']} "
                        f"HTTP {r.status_code}"
                    )
                    continue
                data = r.json()
            except Exception as exc:
                print(
                    f"[viero-api] {route['provider_label']} slot {route['slot']} "
                    f"{type(exc).__name__}"
                )
                continue
            content, tool_calls = _extract_api_message(data)
            if content.strip() or tool_calls:
                return content, tool_calls, route
            print(
                f"[viero-api] {route['provider_label']} slot {route['slot']} empty response"
            )

    raise HTTPException(status_code=502, detail=API_ERROR_MESSAGE)


def make_api_stream(routes: list[dict[str, Any]], make_payload):
    ready = [r for r in routes if r.get("api_key") and r.get("base_url")]
    if not ready:
        raise HTTPException(status_code=502, detail=API_NOT_CONFIGURED_MESSAGE)

    async def gen():
        async with httpx.AsyncClient(timeout=LLM_TIMEOUT) as client:
            for route in ready:
                emitted = False
                stream_failed = False
                try:
                    async with client.stream(
                        "POST",
                        _provider_chat_url(route["base_url"]),
                        headers=_api_headers(route, stream=True),
                        json=make_payload(route, True),
                    ) as r:
                        if r.status_code >= 400:
                            await r.aread()
                            print(
                                f"[viero-api] {route['provider_label']} slot {route['slot']} "
                                f"HTTP {r.status_code}"
                            )
                            continue
                        async for raw_line in r.aiter_lines():
                            line = (raw_line or "").strip()
                            if not line or line.startswith(":"):
                                continue
                            if line.startswith("data:"):
                                line = line[5:].strip()
                            if not line or line == "[DONE]":
                                continue
                            try:
                                data = json.loads(line)
                            except (TypeError, ValueError):
                                continue
                            if isinstance(data, dict) and data.get("error"):
                                print(
                                    f"[viero-api] {route['provider_label']} slot {route['slot']} "
                                    "stream error"
                                )
                                stream_failed = True
                                break
                            piece, _ = _extract_api_message(data)
                            if piece:
                                emitted = True
                                yield _ndjson_line({"response": piece, "done": False})
                        if stream_failed:
                            if emitted:
                                yield _ndjson_line({"error": API_ERROR_MESSAGE})
                                return
                            continue
                        if emitted:
                            yield _ndjson_line({"response": "", "done": True})
                            return
                except Exception as exc:
                    print(
                        f"[viero-api] {route['provider_label']} slot {route['slot']} "
                        f"{type(exc).__name__}"
                    )
                    if emitted:
                        yield _ndjson_line({"error": API_ERROR_MESSAGE})
                        return
                    continue
        yield _ndjson_line({"error": API_ERROR_MESSAGE})

    return StreamingResponse(gen(), media_type="application/x-ndjson")


def _refund_ticket_by_id(ticket_id: int) -> None:
    if not DB_DRIVER_AVAILABLE:
        return
    db = SessionLocal()
    try:
        row = db.query(UsageTicket).filter(UsageTicket.id == ticket_id).first()
        if row:
            _refund_usage_ticket(db, row)
    except Exception:
        db.rollback()
    finally:
        db.close()


def _refundable_stream(response: StreamingResponse, ticket_id: int) -> StreamingResponse:
    async def gen():
        refund_needed = False
        produced_content = False
        buffer = ""
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        try:
            async for chunk in response.body_iterator:
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8")
                if not chunk:
                    continue
                buffer += decoder.decode(chunk)
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(obj, dict):
                        if obj.get("error"):
                            refund_needed = True
                        elif obj.get("response"):
                            produced_content = True
                yield chunk
            buffer += decoder.decode(b"", final=True)
            tail = buffer.strip()
            if tail:
                try:
                    obj = json.loads(tail)
                except Exception:
                    obj = None
                if isinstance(obj, dict):
                    if obj.get("error"):
                        refund_needed = True
                    elif obj.get("response"):
                        produced_content = True
        except asyncio.CancelledError:
            if not produced_content:
                refund_needed = True
            raise
        except GeneratorExit:
            if not produced_content:
                refund_needed = True
            raise
        except Exception:
            if not produced_content:
                refund_needed = True
            raise
        finally:
            if not produced_content:
                refund_needed = True
            if refund_needed:
                _refund_ticket_by_id(ticket_id)

    return StreamingResponse(
        gen(),
        status_code=response.status_code,
        media_type=response.media_type,
        headers=dict(response.headers),
    )


class GenerateRequest(BaseModel):
    model: str = "Neon 1.1"
    tier: str | None = None
    prompt: str
    system: str = ""
    stream: bool = False
    options: dict[str, Any] | None = None
    usage_ticket: str | None = None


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
    usage_ticket: str | None = None


class AdminLoginPayload(BaseModel):
    password: str = ""
    pin: str = ""


class SpendRequest(BaseModel):
    model: str = "chat"
    resolved_model: str | None = None
    effort: str = "Medium"
    video_quality: str = ""
    image_quality: str = ""


class RedeemRequest(BaseModel):
    code: str


class SupportPublicRequest(BaseModel):
    category: str = "Murojaat"
    contact: str = ""
    message: str
    plan: str = ""


class AdminGrantRequest(BaseModel):
    plan_key: str
    target_email: str = ""


class AdminTicketStatusRequest(BaseModel):
    status: str


class BillingConfigRequest(BaseModel):
    pro_price: str = ""
    plus_price: str
    ultra_price: str
    card_number: str


class TelegramStartRequest(BaseModel):
    plan_key: str


class TelegramPaymentRequest(BaseModel):
    token: str
    action: str = "approve"
    telegram_chat_id: str = ""


class CliActivateRequest(BaseModel):
    code: str
    device_id: str
    email: str = ""


class CliVerifyRequest(BaseModel):
    license_key: str
    device_id: str


class CliChatRequest(BaseModel):
    license_key: str
    device_id: str
    messages: list[dict[str, Any]] = []
    tools: list[dict[str, Any]] = []
    max_tokens: int = 2048
    temperature: float = 0.2


class ChatSyncItem(BaseModel):
    client_chat_id: str
    title: str = "Yangi suhbat"
    folder: str = "Umumiy"
    pinned: bool = False
    messages: list[dict[str, Any]] = []


MAX_CHATS_PER_USER = 200
MAX_CHAT_BYTES_PER_USER = 5_000_000


_admin_failures: dict[str, dict[str, float]] = {}
ADMIN_MAX_FAILURES = 5
ADMIN_LOCK_SECONDS = 300


def _admin_lock_remaining(ip: str) -> int:
    rec = _admin_failures.get(ip)
    if not rec:
        return 0
    now = time.time()
    if rec.get("locked_until", 0) > now:
        return int(rec["locked_until"] - now) + 1
    if rec.get("locked_until", 0):
        _admin_failures.pop(ip, None)
    return 0


def _record_admin_failure(ip: str) -> None:
    now = time.time()
    rec = _admin_failures.get(ip, {"count": 0.0, "locked_until": 0.0})
    if rec.get("locked_until", 0) and rec["locked_until"] <= now:
        rec = {"count": 0.0, "locked_until": 0.0}
    rec["count"] = rec.get("count", 0.0) + 1
    if rec["count"] >= ADMIN_MAX_FAILURES:
        rec["locked_until"] = now + ADMIN_LOCK_SECONDS
        rec["count"] = 0.0
    _admin_failures[ip] = rec
    if len(_admin_failures) > 2048:
        for key, item in list(_admin_failures.items()):
            if item.get("locked_until", 0) and item["locked_until"] <= now:
                _admin_failures.pop(key, None)
        if len(_admin_failures) > 2048:
            oldest = sorted(
                _admin_failures.items(),
                key=lambda kv: max(kv[1].get("locked_until", 0), 0.0),
            )
            for key, _ in oldest[: len(_admin_failures) - 2048]:
                _admin_failures.pop(key, None)


def _billing_dict(db: Session | None) -> dict[str, str]:  # type: ignore[valid-type]
    defaults = {
        "pro_price": os.environ.get("PRICE_PRO", "Narxi keyinroq belgilanadi"),
        "plus_price": os.environ.get("PRICE_PLUS", "Narxi keyinroq belgilanadi"),
        "ultra_price": os.environ.get("PRICE_ULTRA", "Narxi keyinroq belgilanadi"),
        "card_number": os.environ.get(
            "CARD_NUMBER", "8600 0000 0000 0000 (Ism Familiya)"
        ),
        "telegram_bot_username": TELEGRAM_BOT_USERNAME,
    }
    if db is not None and DB_DRIVER_AVAILABLE:
        row = db.query(BillingSettings).first()
        if row:
            return {
                "pro_price": row.pro_price,
                "plus_price": row.plus_price,
                "ultra_price": row.ultra_price,
                "card_number": row.card_number,
                "telegram_bot_username": TELEGRAM_BOT_USERNAME,
            }
    return defaults


@app.get("/")
async def root():
    return FileResponse(resolve_html_path())


@app.head("/")
async def head_root():
    return FileResponse(resolve_html_path())


@app.get("/privacy")
@app.get("/privacy.html")
async def privacy():
    path = resolve_privacy_path()
    if not path:
        raise HTTPException(status_code=404, detail="Maxfiylik sahifasi topilmadi")
    return FileResponse(path)


@app.get("/viero_cli.py")
async def download_cli(request: Request, db: Session = Depends(get_db)):
    check_rate(request)
    if not ALLOW_ANONYMOUS_GENERATE:
        user = await run_in_threadpool(get_current_user, request, db)
        rank = PLAN_TIER_RANK.get(canonical_plan(user.plan_key), 0)
        if rank < PLAN_TIER_RANK["plus"]:
            raise HTTPException(
                status_code=403,
                detail="viero_cli.py faqat Max va Ultra tariflarida yuklanadi",
            )
    candidates = [Path(__file__).with_name("viero_cli.py"), Path("/app/viero_cli.py")]
    for p in candidates:
        if p.is_file():
            return FileResponse(p, media_type="text/x-python", filename="viero_cli.py")
    raise HTTPException(status_code=404, detail="viero_cli.py topilmadi")


@app.get("/health")
async def health():
    summary = api_route_summary()
    web_ready = all(summary[key] > 0 for key in ("standart", "pro", "max", "ultra"))
    return {
        "status": "ok" if (web_ready and DB_DRIVER_AVAILABLE) else "degraded",
        "api": web_ready,
        "api_routes": summary,
        "db": DB_DRIVER_AVAILABLE,
        "timestamp": int(time.time()),
    }


@app.get("/api/models")
async def api_models(request: Request):
    check_rate(request)
    result = []
    for m in MODELS.values():
        routes = resolve_api_routes(m["tier"])
        configured = [r for r in routes if r.get("api_key")]
        result.append(
            {
                "id": m["id"],
                "name": m["name"],
                "tier": m["tier"],
                "tier_label": m["tier_label"],
                "available": bool(configured),
                "api_routes": len(routes),
                "configured_routes": len(configured),
            }
        )

    return {"models": result}


@app.get("/api/tags")
async def api_tags(request: Request):
    check_rate(request)
    models: list[dict[str, Any]] = []
    for tier in ("standart", "pro", "max", "ultra"):
        for route in configured_api_routes(tier):
            models.append(
                {
                    "name": route["model"],
                    "tier": tier,
                    "provider": route["provider_label"],
                }
            )
    return {"models": models}


async def _generate_impl(
    req: GenerateRequest, request: Request
) -> dict[str, Any] | StreamingResponse:
    check_rate(request)
    prompt_text = (req.prompt or "").strip()
    system_text = (req.system or "").strip()
    if not prompt_text:
        raise HTTPException(status_code=400, detail="Prompt bo'sh bo'lishi mumkin emas")
    if len(prompt_text) > 20000:
        raise HTTPException(status_code=413, detail="Prompt juda uzun (maksimum 20000 belgi)")
    if len(system_text) > 8000:
        raise HTTPException(status_code=413, detail="System matni juda uzun")
    db = SessionLocal() if (DB_DRIVER_AVAILABLE and not ALLOW_ANONYMOUS_GENERATE) else None
    ticket_id: int | None = None
    try:
        model_info = resolve_model_info(req.model, req.tier)
        if not ALLOW_ANONYMOUS_GENERATE:
            if db is None:
                raise HTTPException(status_code=503, detail="DB sozlanmagan")
            user = await run_in_threadpool(get_current_user, request, db)
            ensure_model_tier_allowed(user, model_info)
            raw_ticket = request.headers.get("x-usage-ticket") or req.usage_ticket
            ticket_row = _consume_usage_ticket(db, user, raw_ticket, model_info["id"])
            ticket_id = int(ticket_row.id)
            db.close()
            db = None

        quick = quick_uzbek_reply(model_info, prompt_text)
        if quick:
            return {
                "model": model_info["name"],
                "model_id": model_info["id"],
                "tier": model_info["tier"],
                "response": quick,
                "done": True,
                "source": "viero_identity",
                "provider": "Viero",
                "provider_model": "identity",
            }

        routes = resolve_api_routes(model_info["tier"])

        def make_payload(route: dict[str, Any], stream: bool) -> dict[str, Any]:
            return build_api_payload(
                route=route,
                model_info=model_info,
                prompt=prompt_text,
                system=system_text,
                stream=stream,
                extra_options=req.options,
            )

        if req.stream:
            stream_response = make_api_stream(routes, make_payload)
            return (
                _refundable_stream(stream_response, ticket_id)
                if ticket_id is not None
                else stream_response
            )

        content, _, route = await call_api_nonstream(routes, make_payload)
        return {
            "model": model_info["name"],
            "model_id": model_info["id"],
            "tier": model_info["tier"],
            "response": sanitize_model_response(model_info, content),
            "done": True,
            "source": "api",
            "provider": route["provider_label"],
            "provider_model": route["model"],
        }
    except Exception:
        if ticket_id is not None:
            try:
                _refund_ticket_by_id(ticket_id)
            except Exception:
                pass
        raise
    finally:
        if db is not None:
            db.close()


@app.post("/api/generate")
async def api_generate(req: GenerateRequest, request: Request):
    return await _generate_impl(req, request)


@app.post("/api/chat")
async def api_chat(req: ChatRequest, request: Request):
    prompt = (req.prompt or "").strip()
    system = (req.system or "").strip()
    if len(prompt) > 20000:
        raise HTTPException(status_code=413, detail="Prompt juda uzun (maksimum 20000 belgi)")
    history: list[tuple[str, str]] = []
    for msg in (req.messages or [])[-24:]:
        role = (msg.role or "").strip().lower()
        content = (msg.content or "").strip()
        if not content:
            continue
        if role == "system":
            if content not in system:
                system = (system + "\n" + content).strip()
            continue
        if role not in {"user", "assistant"}:
            role = "user"
        history.append((role, content[:4000]))
    if len(system) > 8000:
        system = system[-8000:]

    if prompt:
        if history and history[-1][0] == "user" and history[-1][1] == prompt[:4000]:
            history.pop()
    elif history:
        for idx in range(len(history) - 1, -1, -1):
            if history[idx][0] == "user":
                prompt = history[idx][1]
                history.pop(idx)
                break
        if not prompt and history:
            prompt = history.pop()[1]

    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt yoki messages kerak")

    serialized = prompt
    if history:
        lines = []
        for role, content in history[-12:]:
            label = "Foydalanuvchi" if role == "user" else "Yordamchi"
            lines.append(f"{label}: {content}")
        serialized = (
            "Quyida oldingi suhbat tarixi berilgan. Undagi kontekstni hisobga olib, "
            "joriy so'rovga javob ber.\n\n"
            + "\n".join(lines)
            + "\n\nJoriy so'rov:\n"
            + prompt
        )
    if len(serialized) > 24000:
        serialized = serialized[-24000:]

    gen_req = GenerateRequest(
        model=req.model or "Neon 1.1",
        tier=req.tier,
        prompt=serialized,
        system=system,
        stream=req.stream,
        usage_ticket=req.usage_ticket,
    )
    return await _generate_impl(gen_req, request)


@app.get("/api/me")
async def api_me(user: User = Depends(get_current_user)):  # type: ignore[valid-type]
    plan = PLANS[canonical_plan(user.plan_key)]
    return {
        "ok": True,
        "email": user.email,
        "full_name": user.full_name,
        "plan_key": canonical_plan(user.plan_key),
        "plan_name": plan["name"],
        "tokens": user.tokens,
        "plan_expires_at": iso_utc(user.plan_expires_at),
        "last_daily_bonus_date": user.last_daily_bonus_date or "",
    }


@app.post("/api/tokens/spend")
async def api_tokens_spend(
    req: SpendRequest,
    request: Request,
    user: User = Depends(get_current_user),  # type: ignore[valid-type]
    db: Session = Depends(get_db),
):
    check_rate(request)
    resolved = (req.resolved_model or req.model or "chat").strip().lower()
    if resolved == "auto":
        resolved = "chat"
    if resolved not in SPEND_ALLOWED_MODELS:
        raise HTTPException(status_code=400, detail="Model turi noto'g'ri")
    required_rank = required_tier_for_spend_model(resolved)
    if required_rank is not None:
        current_rank = PLAN_TIER_RANK.get(canonical_plan(user.plan_key), 0)
        if current_rank < required_rank:
            required_label = {0: "Standart", 1: "Pro", 2: "Max", 3: "Ultra"}[required_rank]
            raise HTTPException(
                status_code=403,
                detail=f"{resolved.title()} uchun kamida {required_label} tarifi kerak",
            )
    effort, video_quality, image_quality = normalize_spend_options(
        user.plan_key,
        resolved,
        req.effort,
        req.video_quality,
        req.image_quality,
    )
    cost = token_cost_for(
        user.plan_key,
        resolved,
        effort,
        video_quality,
        image_quality,
    )
    if user.tokens < cost:
        raise HTTPException(status_code=402, detail="Token balansingiz yetarli emas")
    debited = (
        db.query(User)
        .filter(User.id == user.id, User.tokens >= cost)
        .update({User.tokens: User.tokens - cost}, synchronize_session=False)
    )
    if debited != 1:
        db.rollback()
        raise HTTPException(status_code=402, detail="Token balansingiz yetarli emas")
    db.refresh(user)
    db.add(
        TokenUsageLog(
            user_id=user.id,
            model_name=(resolved or "chat").upper()[:64],
            cost=cost,
            remaining_tokens=user.tokens,
        )
    )
    ticket = _issue_usage_ticket(db, user, resolved, cost)
    return {
        "ok": True,
        "cost": cost,
        "tokens": user.tokens,
        "usage_ticket": ticket,
        "model": resolved,
    }


@app.post("/api/plans/daily-bonus")
async def api_daily_bonus(
    request: Request,
    user: User = Depends(get_current_user),  # type: ignore[valid-type]
    db: Session = Depends(get_db),
):
    check_rate(request)
    today = utcnow().strftime("%Y-%m-%d")
    if (user.last_daily_bonus_date or "") == today:
        raise HTTPException(status_code=400, detail="Bugungi kunlik bonus allaqachon olingan")
    plan_key = canonical_plan(user.plan_key)
    bonus = PLANS[plan_key]["daily_bonus"]
    claimed = (
        db.query(User)
        .filter(
            User.id == user.id,
            or_(
                User.last_daily_bonus_date != today,
                User.last_daily_bonus_date.is_(None),
            ),
        )
        .update(
            {
                User.tokens: User.tokens + bonus,
                User.last_daily_bonus_date: today,
            },
            synchronize_session=False,
        )
    )
    if claimed != 1:
        db.rollback()
        raise HTTPException(status_code=400, detail="Bugungi kunlik bonus allaqachon olingan")
    db.refresh(user)
    db.add(
        TokenUsageLog(
            user_id=user.id,
            model_name="KUNLIK BONUS",
            cost=0,
            remaining_tokens=user.tokens,
        )
    )
    db.commit()
    return {"ok": True, "bonus": bonus, "tokens": user.tokens, "date": today}


@app.post("/api/codes/redeem")
@app.post("/api/plans/redeem")
async def redeem_code(
    body: RedeemRequest,
    request: Request,
    user: User = Depends(get_current_user),  # type: ignore[valid-type]
    db: Session = Depends(get_db),
):
    check_rate(request)
    code_str = (body.code or "").strip().upper()
    if len(code_str) < 6 or len(code_str) > 64:
        raise HTTPException(status_code=400, detail="Aktivatsiya kodi noto'g'ri")
    record = db.query(ActivationCode).filter(ActivationCode.code == code_str).first()
    if not record:
        raise HTTPException(status_code=400, detail="Aktivatsiya kodi noto'g'ri")
    if record.used:
        raise HTTPException(
            status_code=400, detail="Bu aktivatsiya kodi allaqachon ishlatilgan"
        )
    bound_email = (record.issued_to_email or "").strip().lower()
    if bound_email and bound_email != (user.email or "").strip().lower():
        raise HTTPException(
            status_code=403, detail="Bu aktivatsiya kodi boshqa emailga berilgan"
        )
    plan_key = canonical_plan(record.plan_key)
    current_key = canonical_plan(user.plan_key)
    if PLAN_TIER_RANK.get(current_key, 0) > PLAN_TIER_RANK.get(plan_key, 0) and _active_plan_expiry(user):
        raise HTTPException(
            status_code=409,
            detail="Faol tarifdan pastroq tarifga o'tib bo'lmaydi. Avval amaldagi tarif tugashini kuting.",
        )
    claimed = (
        db.query(ActivationCode)
        .filter(ActivationCode.id == record.id, ActivationCode.used.is_(False))
        .update(
            {ActivationCode.used: True, ActivationCode.used_by_email: user.email},
            synchronize_session=False,
        )
    )
    if claimed != 1:
        db.rollback()
        raise HTTPException(status_code=400, detail="Bu aktivatsiya kodi allaqachon ishlatilgan")
    applied_key = _apply_plan_grant(user, plan_key, db)
    db.commit()
    db.refresh(user)
    return {
        "ok": True,
        "plan_key": applied_key,
        "plan_name": PLANS[applied_key]["name"],
        "tokens": user.tokens,
        "plan_expires_at": iso_utc(user.plan_expires_at),
    }


@app.post("/api/support/public")
async def create_support_ticket(
    body: SupportPublicRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    _require_db()
    check_rate(request)
    message = (body.message or "").strip()
    category = (body.category or "Murojaat").strip()[:64]
    contact = (body.contact or "").strip()[:120]
    if len(message) < 5 or len(message) > 2000:
        raise HTTPException(
            status_code=400,
            detail="Murojaat matni 5 dan 2000 belgigacha bo'lishi kerak",
        )
    user = await run_in_threadpool(get_optional_user, request, db)
    plan_value = (
        PLANS[canonical_plan(user.plan_key)]["name"]
        if user
        else (body.plan or "Standart").strip()[:32]
    )
    ticket_code = ""
    for _ in range(12):
        candidate = f"#VR-{secrets.randbelow(9000) + 1000}"
        if not db.query(SupportTicket).filter(SupportTicket.ticket_code == candidate).first():
            ticket_code = candidate
            break
    if not ticket_code:
        ticket_code = f"#VR-{int(time.time()) % 100000}"
    ticket = SupportTicket(
        ticket_code=ticket_code,
        user_id=user.id if user else None,
        category=category or "Murojaat",
        contact=contact or (user.email if user else "Mehmon"),
        message=message,
        plan_name=plan_value,
        status="Yuborildi",
    )
    db.add(ticket)
    db.commit()
    return {"ok": True, "ticket_code": ticket_code, "status": ticket.status}


@app.get("/api/support/tickets")
async def list_my_tickets(
    user: User = Depends(get_current_user),  # type: ignore[valid-type]
    db: Session = Depends(get_db),
):
    rows = (
        db.query(SupportTicket)
        .filter(SupportTicket.user_id == user.id)
        .order_by(SupportTicket.id.desc())
        .limit(30)
        .all()
    )
    return [
        {
            "id": r.ticket_code,
            "category": r.category,
            "contact": r.contact,
            "message": r.message,
            "plan": r.plan_name,
            "status": r.status,
            "created_at": iso_utc(r.created_at),
        }
        for r in rows
    ]


@app.get("/api/billing-config")
@app.get("/admin/billing-config")
async def billing_config(request: Request):
    check_rate(request)
    db = SessionLocal() if DB_DRIVER_AVAILABLE else None
    try:
        data = _billing_dict(db)
    finally:
        if db is not None:
            db.close()
    return {
        **data,
        "admin_site_url": os.environ.get("ADMIN_SITE_URL", "https://admin.viero.uz"),
        "bot_token_set": bool(os.environ.get("BOT_TOKEN")),
    }


@app.post("/api/telegram/start-link")
async def telegram_start_link(
    body: TelegramStartRequest,
    request: Request,
    user: User = Depends(get_current_user),  # type: ignore[valid-type]
    db: Session = Depends(get_db),
):
    check_rate(request)
    plan_key = canonical_plan(body.plan_key)
    if plan_key not in {"pro", "plus", "ultra"}:
        raise HTTPException(status_code=400, detail="Faqat Pro, Max yoki Ultra tarifini olish mumkin")
    if not TELEGRAM_BOT_USERNAME:
        raise HTTPException(
            status_code=503,
            detail="Telegram bot username sozlanmagan (TELEGRAM_BOT_USERNAME)",
        )
    token = secrets.token_urlsafe(18)
    db.add(TelegramLinkToken(token=token, user_id=user.id, plan_key=plan_key))
    db.commit()
    return {
        "ok": True,
        "token": token,
        "plan_key": plan_key,
        "plan_name": PLANS[plan_key]["name"],
        "bot_username": TELEGRAM_BOT_USERNAME,
        "url": f"https://t.me/{TELEGRAM_BOT_USERNAME}?start=buy_{token}",
    }


@app.get("/api/telegram/link/{token}")
async def telegram_link_info(token: str, request: Request, db: Session = Depends(get_db)):
    _require_db()
    _require_bot_secret(request)
    row = db.query(TelegramLinkToken).filter(TelegramLinkToken.token == token).first()
    if not row:
        raise HTTPException(status_code=404, detail="Havola topilmadi")
    status_value = row.status
    if status_value == "pending" and _telegram_link_expired(row):
        status_value = "expired"
    return {
        "ok": True,
        "token": row.token,
        "plan_key": canonical_plan(row.plan_key),
        "plan_name": plan_name(row.plan_key),
        "status": status_value,
    }


@app.post("/api/telegram/payment-approved")
async def telegram_payment_approved(
    body: TelegramPaymentRequest, request: Request, db: Session = Depends(get_db)
):
    _require_db()
    _require_bot_secret(request)
    action = (body.action or "approve").strip().lower()
    if action not in {"approve", "reject"}:
        raise HTTPException(status_code=400, detail="Noto'g'ri action")
    row = db.query(TelegramLinkToken).filter(TelegramLinkToken.token == body.token).first()
    if not row:
        raise HTTPException(status_code=404, detail="To'lov sessiyasi topilmadi")
    if row.status == "pending" and _telegram_link_expired(row):
        db.query(TelegramLinkToken).filter(
            TelegramLinkToken.id == row.id,
            TelegramLinkToken.status == "pending",
        ).update({TelegramLinkToken.status: "expired"}, synchronize_session=False)
        db.commit()
        row.status = "expired"
    plan_key = canonical_plan(row.plan_key)
    if action == "reject":
        if row.status == "approved":
            raise HTTPException(status_code=409, detail="Bu to'lov allaqachon tasdiqlangan")
        if row.status == "pending":
            rejected = (
                db.query(TelegramLinkToken)
                .filter(TelegramLinkToken.id == row.id, TelegramLinkToken.status == "pending")
                .update(
                    {
                        TelegramLinkToken.status: "rejected",
                        TelegramLinkToken.telegram_chat_id: str(body.telegram_chat_id or "")[:64],
                    },
                    synchronize_session=False,
                )
            )
            if rejected == 1:
                db.commit()
            else:
                db.rollback()
                fresh = db.query(TelegramLinkToken).filter(TelegramLinkToken.id == row.id).first()
                if fresh and fresh.status == "approved":
                    raise HTTPException(status_code=409, detail="Bu to'lov allaqachon tasdiqlangan")
        else:
            db.refresh(row)
        if row.status == "approved":
            raise HTTPException(status_code=409, detail="Bu to'lov allaqachon tasdiqlangan")
        return {"ok": True, "status": "rejected", "plan_key": plan_key}

    if row.status == "approved":
        return {
            "ok": True,
            "status": "approved",
            "plan_key": plan_key,
            "plan_name": PLANS[plan_key]["name"],
            "already": True,
        }
    if row.status != "pending":
        raise HTTPException(status_code=409, detail="Bu to'lov allaqachon rad etilgan yoki yopilgan")

    user = db.query(User).filter(User.id == row.user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="Foydalanuvchi topilmadi")
    current_key = canonical_plan(user.plan_key)
    if (
        PLAN_TIER_RANK.get(current_key, 0) > PLAN_TIER_RANK.get(plan_key, 0)
        and _active_plan_expiry(user)
    ):
        raise HTTPException(
            status_code=409,
            detail="Foydalanuvchida faol yuqoriroq tarif bor; pastroq tarifni tasdiqlab bo'lmaydi",
        )

    approved = (
        db.query(TelegramLinkToken)
        .filter(TelegramLinkToken.id == row.id, TelegramLinkToken.status == "pending")
        .update(
            {
                TelegramLinkToken.status: "approved",
                TelegramLinkToken.telegram_chat_id: str(body.telegram_chat_id or "")[:64],
                TelegramLinkToken.approved_at: utcnow(),
            },
            synchronize_session=False,
        )
    )
    if approved != 1:
        db.rollback()
        raise HTTPException(status_code=409, detail="To'lov holati o'zgargan, qayta tekshiring")
    applied_key = _apply_plan_grant(user, plan_key, db)
    db.commit()
    db.refresh(user)
    return {
        "ok": True,
        "status": "approved",
        "plan_key": applied_key,
        "plan_name": PLANS[applied_key]["name"],
        "tokens": user.tokens,
        "email": user.email,
    }


@app.post("/api/cli/activate")
async def cli_activate(body: CliActivateRequest, request: Request, db: Session = Depends(get_db)):
    _require_db()
    check_rate(request)
    code_str = (body.code or "").strip().upper()
    device_id = (body.device_id or "").strip()
    if len(code_str) < 6 or len(code_str) > 64:
        raise HTTPException(status_code=400, detail="Aktivatsiya kodi noto'g'ri")
    if len(device_id) < 6:
        raise HTTPException(status_code=400, detail="device_id noto'g'ri")
    record = db.query(ActivationCode).filter(ActivationCode.code == code_str).first()
    if not record:
        raise HTTPException(status_code=400, detail="Aktivatsiya kodi noto'g'ri")
    if record.used:
        raise HTTPException(status_code=400, detail="Kod allaqachon ishlatilgan")
    bound_email = (record.issued_to_email or "").strip().lower()
    provided_email = (body.email or "").strip().lower()
    if bound_email and bound_email != provided_email:
        raise HTTPException(
            status_code=403,
            detail="Bu kod emailga bog'langan; CLI da VIERO_EMAIL ni to'g'ri kiriting",
        )
    plan_key = canonical_plan(record.plan_key)
    if plan_key not in {"plus", "ultra"}:
        raise HTTPException(status_code=403, detail="Viero CLI faqat Max va Ultra uchun")
    device_hash = _hash_value(device_id)
    claimed = (
        db.query(ActivationCode)
        .filter(ActivationCode.id == record.id, ActivationCode.used.is_(False))
        .update(
            {
                ActivationCode.used: True,
                ActivationCode.used_by_email: f"cli:{device_hash[:24]}",
            },
            synchronize_session=False,
        )
    )
    if claimed != 1:
        db.rollback()
        raise HTTPException(status_code=400, detail="Kod allaqachon ishlatilgan")
    expires = utcnow() + timedelta(days=30)
    license_key = f"VL-{secrets.token_hex(24).upper()}"
    db.add(
        CliLicense(
            license_key=license_key,
            device_id_hash=device_hash,
            plan_key=plan_key,
            expires_at=expires,
        )
    )
    db.commit()
    return {
        "ok": True,
        "license_key": license_key,
        "plan_key": plan_key,
        "plan_name": PLANS[plan_key]["name"],
        "expires_at": iso_utc(expires),
    }


def _get_cli_license(db: Session, license_key: str, device_id: str) -> CliLicense:
    key = (license_key or "").strip()
    dev = (device_id or "").strip()
    if not key or not dev:
        raise HTTPException(status_code=401, detail="Litsenziya ma'lumotlari to'liq emas")
    row = db.query(CliLicense).filter(CliLicense.license_key == key).first()
    if not row:
        raise HTTPException(status_code=401, detail="Litsenziya topilmadi")
    if row.device_id_hash != _hash_value(dev):
        raise HTTPException(status_code=401, detail="Litsenziya boshqa qurilmaga bog'langan")
    now = utcnow()
    expires = row.expires_at
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    if expires <= now:
        raise HTTPException(status_code=401, detail="Litsenziya muddati tugagan")
    return row


@app.post("/api/cli/verify")
async def cli_verify(body: CliVerifyRequest, request: Request, db: Session = Depends(get_db)):
    _require_db()
    check_rate(request)
    row = _get_cli_license(db, body.license_key, body.device_id)
    row.last_seen_at = utcnow()
    db.commit()
    return {
        "ok": True,
        "valid": True,
        "plan_key": canonical_plan(row.plan_key),
        "plan_name": plan_name(row.plan_key),
        "expires_at": iso_utc(row.expires_at),
    }


def _sanitize_cli_messages(raw_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not raw_messages:
        raise HTTPException(status_code=400, detail="Xabarlar bo'sh")
    if len(raw_messages) > 100:
        raise HTTPException(status_code=413, detail="CLI xabarlari juda ko'p")
    total_chars = 0
    cleaned: list[dict[str, Any]] = []
    for raw in raw_messages:
        if not isinstance(raw, dict):
            continue
        role = str(raw.get("role") or "").strip().lower()
        if role not in {"system", "user", "assistant", "tool"}:
            continue
        content = raw.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            content = _content_to_text(content)
        if len(content) > 60000:
            raise HTTPException(status_code=413, detail="CLI xabari juda uzun")
        total_chars += len(content)
        if total_chars > 200000:
            raise HTTPException(status_code=413, detail="CLI suhbati juda uzun")
        msg: dict[str, Any] = {"role": role, "content": content}
        if role == "tool" and raw.get("tool_call_id"):
            msg["tool_call_id"] = str(raw["tool_call_id"])
        if role == "assistant" and raw.get("tool_calls"):
            clean_calls: list[dict[str, Any]] = []
            for idx, call in enumerate(raw["tool_calls"], 1):
                if not isinstance(call, dict):
                    continue
                fn = call.get("function") or {}
                if not isinstance(fn, dict) or not fn.get("name"):
                    continue
                args = fn.get("arguments")
                if not isinstance(args, str):
                    args = json.dumps(args or {}, ensure_ascii=False)
                clean_calls.append(
                    {
                        "id": str(call.get("id") or f"call_{idx}"),
                        "type": "function",
                        "function": {"name": str(fn["name"]), "arguments": args},
                    }
                )
            if clean_calls:
                msg["tool_calls"] = clean_calls
        cleaned.append(msg)
    if not cleaned:
        raise HTTPException(status_code=400, detail="CLI xabarlari noto'g'ri")
    return cleaned


@app.post("/api/cli/chat")
async def cli_chat(body: CliChatRequest, request: Request, db: Session = Depends(get_db)):
    _require_db()
    check_rate(request)
    row = _get_cli_license(db, body.license_key, body.device_id)
    plan_key = canonical_plan(row.plan_key)
    row.last_seen_at = utcnow()
    db.commit()

    messages = _sanitize_cli_messages(body.messages)
    tools = body.tools if isinstance(body.tools, list) else []
    if len(tools) > 64:
        raise HTTPException(status_code=413, detail="CLI tool ro'yxati juda katta")
    try:
        if len(json.dumps(tools, ensure_ascii=False)) > 100000:
            raise HTTPException(status_code=413, detail="CLI tool ro'yxati juda katta")
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="CLI tool formati noto'g'ri")
    max_tokens = max(64, min(int(body.max_tokens or 2048), 8192))
    temperature = max(0.0, min(float(body.temperature), 1.5))
    route_key = "cli_ultra" if plan_key == "ultra" else "cli_max"
    routes = resolve_api_routes(route_key)

    def make_payload(route: dict[str, Any], stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": route["model"],
            "messages": messages,
            "stream": False,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        return payload

    content, tool_calls, used_route = await call_api_nonstream(routes, make_payload)
    return {
        "ok": True,
        "response": content,
        "tool_calls": tool_calls,
        "provider": used_route["provider_label"],
        "provider_model": used_route["model"],
        "plan_key": plan_key,
        "route_key": route_key,
    }


@app.post("/api/admin/login")
@app.post("/admin/login")
async def admin_login(payload: AdminLoginPayload, request: Request):
    host = host_from_request(request)
    if host not in ADMIN_HOSTS:
        raise HTTPException(status_code=403, detail="Admin host ruxsat etilmagan")
    ip = client_ip(request)
    wait = _admin_lock_remaining(ip)
    if wait:
        raise HTTPException(
            status_code=429,
            detail=f"Juda ko'p noto'g'ri urinish. {wait} soniyadan keyin urinib ko'ring.",
        )
    entered = (payload.password or payload.pin or "").strip()
    if not entered:
        raise HTTPException(status_code=400, detail="Parol kiritilmadi")

    env_pin = os.environ.get("VIERO_ADMIN_PIN", "").strip()
    if env_pin and hmac.compare_digest(entered, env_pin):
        _admin_failures.pop(ip, None)
        token = sign_token(f"admin:{int(time.time()) + 3600}")
        return {
            "ok": True,
            "token": token,
            "admin_token": token,
            "expires_in": 3600,
        }

    stored_hash = os.environ.get("ADMIN_PASSWORD_HASH", "").strip()
    if stored_hash and verify_password(entered, stored_hash):
        _admin_failures.pop(ip, None)
        token = sign_token(f"admin:{int(time.time()) + 3600}")
        return {
            "ok": True,
            "token": token,
            "admin_token": token,
            "expires_in": 3600,
        }

    _record_admin_failure(ip)
    wait = _admin_lock_remaining(ip)
    if wait:
        raise HTTPException(
            status_code=429,
            detail=f"5 marta noto'g'ri parol. {wait} soniyadan keyin urinib ko'ring.",
        )
    raise HTTPException(status_code=401, detail="Noto'g'ri parol")


@app.get("/admin/verify")
@app.get("/api/admin/verify")
async def admin_verify(request: Request):
    host = host_from_request(request)
    if host not in ADMIN_HOSTS:
        raise HTTPException(status_code=403, detail="Admin host ruxsat etilmagan")
    auth = request.headers.get("authorization", "")
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if not token or decode_token(token) != "admin":
        raise HTTPException(
            status_code=401, detail="Token yaroqsiz yoki muddati tugagan"
        )
    return {"ok": True, "valid": True}


@app.get("/api/admin/codes")
async def admin_list_codes(request: Request, db: Session = Depends(get_db)):
    _require_db()
    require_admin(request)
    rows = db.query(ActivationCode).order_by(ActivationCode.id.desc()).limit(100).all()
    return [
        {
            "code": r.code,
            "plan_key": canonical_plan(r.plan_key),
            "plan_name": plan_name(r.plan_key),
            "issued_to": r.issued_to_email or "",
            "used": bool(r.used),
            "used_by": r.used_by_email or "",
            "created_at": iso_utc(r.created_at),
        }
        for r in rows
    ]


@app.post("/api/admin/grant-plan")
async def admin_grant_plan(
    body: AdminGrantRequest, request: Request, db: Session = Depends(get_db)
):
    _require_db()
    require_admin(request)
    plan_key = canonical_plan(body.plan_key)
    prefix = ACTIVATION_PREFIXES[plan_key]
    code = ""
    for _ in range(20):
        candidate = f"{prefix}-2026-{secrets.token_hex(8).upper()}"
        if not db.query(ActivationCode).filter(ActivationCode.code == candidate).first():
            code = candidate
            break
    if not code:
        raise HTTPException(status_code=500, detail="Kod yaratib bo'lmadi")
    db.add(
        ActivationCode(
            code=code,
            plan_key=plan_key,
            issued_to_email=(body.target_email or "").strip().lower()[:255],
        )
    )
    db.commit()
    return {"ok": True, "code": code, "plan_name": PLANS[plan_key]["name"]}


@app.get("/api/admin/tickets")
async def admin_list_tickets(request: Request, db: Session = Depends(get_db)):
    _require_db()
    require_admin(request)
    rows = db.query(SupportTicket).order_by(SupportTicket.id.desc()).limit(200).all()
    return [
        {
            "id": r.ticket_code,
            "category": r.category,
            "contact": r.contact or "",
            "message": r.message,
            "plan": r.plan_name or "Standart",
            "status": r.status,
            "created_at": iso_utc(r.created_at),
        }
        for r in rows
    ]


@app.patch("/api/admin/tickets/{ticket_code}")
async def admin_update_ticket(
    ticket_code: str,
    body: AdminTicketStatusRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    _require_db()
    require_admin(request)
    status_value = (body.status or "").strip()
    if status_value not in SUPPORT_STATUSES:
        raise HTTPException(status_code=400, detail="Noto'g'ri status")
    row = (
        db.query(SupportTicket)
        .filter(SupportTicket.ticket_code == ticket_code)
        .first()
    )
    if not row:
        raise HTTPException(status_code=404, detail="Murojaat topilmadi")
    row.status = status_value
    db.commit()
    return {"ok": True, "id": row.ticket_code, "status": row.status}


@app.get("/api/admin/billing-config")
async def admin_get_billing_config(request: Request):
    require_admin(request)
    db = SessionLocal() if DB_DRIVER_AVAILABLE else None
    try:
        return _billing_dict(db)
    finally:
        if db is not None:
            db.close()


@app.post("/api/admin/billing-config")
async def admin_update_billing_config(
    body: BillingConfigRequest, request: Request, db: Session = Depends(get_db)
):
    _require_db()
    require_admin(request)
    pro_price = (body.pro_price or "").strip()[:120]
    plus_price = (body.plus_price or "").strip()[:120]
    ultra_price = (body.ultra_price or "").strip()[:120]
    card_number = (body.card_number or "").strip()[:160]
    if not plus_price or not ultra_price or len(card_number) < 4:
        raise HTTPException(status_code=400, detail="Narxlar va karta raqami to'ldirilishi shart")
    row = db.query(BillingSettings).first()
    if not pro_price:
        pro_price = (
            (row.pro_price if row and row.pro_price else "")
            or os.environ.get("PRICE_PRO", "Narxi keyinroq belgilanadi")
        )
    if not row:
        row = BillingSettings(
            pro_price=pro_price,
            plus_price=plus_price,
            ultra_price=ultra_price,
            card_number=card_number,
        )
        db.add(row)
    else:
        row.pro_price = pro_price
        row.plus_price = plus_price
        row.ultra_price = ultra_price
        row.card_number = card_number
    db.commit()
    return {
        "ok": True,
        "pro_price": row.pro_price,
        "plus_price": row.plus_price,
        "ultra_price": row.ultra_price,
        "card_number": row.card_number,
    }


@app.get("/api/chats")
async def get_chats(
    request: Request,
    user: User = Depends(get_current_user),  # type: ignore[valid-type]
    db: Session = Depends(get_db),
):
    check_rate(request)
    rows = (
        db.query(ChatRecord)
        .filter(ChatRecord.user_id == user.id)
        .order_by(ChatRecord.updated_at.desc(), ChatRecord.id.desc())
        .limit(MAX_CHATS_PER_USER)
        .all()
    )
    return [
        {
            "client_chat_id": r.client_chat_id,
            "title": r.title,
            "folder": r.folder,
            "pinned": r.pinned,
            "messages": json.loads(r.messages_json or "[]"),
        }
        for r in rows
    ]


@app.post("/api/chats/sync")
async def sync_chats(
    items: list[ChatSyncItem],
    request: Request,
    user: User = Depends(get_current_user),  # type: ignore[valid-type]
    db: Session = Depends(get_db),
):
    check_rate(request)
    if len(items) > 50:
        raise HTTPException(status_code=413, detail="Bir martada 50 tadan ko'p chat sinxronlanmaydi")
    prepared: list[tuple[str, str, str, bool, str]] = []
    for item in items:
        client_chat_id = (item.client_chat_id or "").strip()[:64]
        if not client_chat_id:
            raise HTTPException(status_code=400, detail="client_chat_id bo'sh")
        title = (item.title or "Yangi suhbat").strip()[:120] or "Yangi suhbat"
        folder = (item.folder or "Umumiy").strip()[:32] or "Umumiy"
        payload_json = json.dumps(item.messages[:200], ensure_ascii=False)
        if len(payload_json) > 400_000:
            raise HTTPException(status_code=413, detail="Chat xabarlari hajmi juda katta")
        prepared.append((client_chat_id, title, folder, bool(item.pinned), payload_json))

    client_ids = list({row[0] for row in prepared})
    existing_rows = (
        db.query(ChatRecord)
        .filter(
            ChatRecord.user_id == user.id,
            ChatRecord.client_chat_id.in_(client_ids),
        )
        .all()
        if client_ids
        else []
    )
    by_id = {row.client_chat_id: row for row in existing_rows}
    count_row = (
        db.query(
            func.count(ChatRecord.id),
            func.coalesce(func.sum(func.length(func.coalesce(ChatRecord.messages_json, ""))), 0),
        )
        .filter(ChatRecord.user_id == user.id)
        .one()
    )
    total_count = int(count_row[0] or 0)
    total_bytes = int(count_row[1] or 0)

    for client_chat_id, title, folder, pinned, payload_json in prepared:
        existing = by_id.get(client_chat_id)
        old_size = len(existing.messages_json or "") if existing else 0
        new_total_bytes = total_bytes - old_size + len(payload_json)
        if existing is None:
            if total_count + 1 > MAX_CHATS_PER_USER:
                raise HTTPException(
                    status_code=413,
                    detail=f"Chatlar soni maksimum {MAX_CHATS_PER_USER} ta",
                )
            total_count += 1
        if new_total_bytes > MAX_CHAT_BYTES_PER_USER:
            raise HTTPException(
                status_code=413, detail="Chatlar umumiy hajmi juda katta"
            )
        total_bytes = new_total_bytes
        if existing:
            existing.title = title
            existing.folder = folder
            existing.pinned = pinned
            existing.messages_json = payload_json
        else:
            record = ChatRecord(
                user_id=user.id,
                client_chat_id=client_chat_id,
                title=title,
                folder=folder,
                pinned=pinned,
                messages_json=payload_json,
            )
            db.add(record)
            by_id[client_chat_id] = record
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="Chat sinxronlashda konflikt, qayta urinib ko'ring")
    return {"ok": True, "synced": len(items)}


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    message = exc.detail if isinstance(exc.detail, str) else "Xato"
    return JSONResponse(
        status_code=exc.status_code,
        content={"ok": False, "error": message, "detail": message},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "ok": False,
            "error": "So'rov ma'lumotlari noto'g'ri",
            "detail": "So'rov ma'lumotlari noto'g'ri",
            "errors": exc.errors(),
        },
    )


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--hash-password":
        print(hash_password(sys.argv[2]))
        sys.exit(0)

    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=LOCAL_PORT, log_level="info")
