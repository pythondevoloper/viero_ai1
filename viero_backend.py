"""Viero AI — Production FastAPI Backend (PostgreSQL / Supabase + SQLite fallback)."""

from __future__ import annotations

import base64
import calendar
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    func,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./viero_ai.db")


def _weak(value: str) -> bool:
    return (not value) or len(value) < 32 or value.lower().startswith("change")


SECRET_KEY = os.getenv("VIERO_SECRET_KEY", "")
if _weak(SECRET_KEY):
    SECRET_KEY = secrets.token_urlsafe(48)
    print("OGOHLANTIRISH: VIERO_SECRET_KEY yo'q yoki kuchsiz (kamida 32 belgi). "
          "Vaqtinchalik tasodifiy kalit ishlatilmoqda: server qayta ishga tushganda tokenlar bekor bo'ladi.")

# Admin PIN endi kamida 8 belgi bo'lishi shart. Yo'q bo'lsa admin panel butunlay o'chiq.
ADMIN_PIN = os.getenv("VIERO_ADMIN_PIN", "").strip()
ADMIN_ENABLED = len(ADMIN_PIN) >= 8
if not ADMIN_ENABLED:
    print("OGOHLANTIRISH: VIERO_ADMIN_PIN o'rnatilmagan yoki 8 belgidan qisqa — admin panel O'CHIRILGAN.")

# Admin API faqat shu domenlardan ishlaydi (nginx Host sarlavhasini o'zgartirmay uzatishi kerak)
ADMIN_HOSTS = {
    h.strip().lower()
    for h in os.getenv("VIERO_ADMIN_HOSTS", "admin.viero.uz,localhost,127.0.0.1").split(",")
    if h.strip()
}
# "*" + allow_credentials xavfli, shuning uchun olib tashlanadi
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "VIERO_ALLOWED_ORIGINS",
        "https://viero.uz,https://www.viero.uz,https://admin.viero.uz,http://localhost:8000,http://127.0.0.1:8000",
    ).split(",")
    if o.strip() and o.strip() != "*"
]
DEBUG = os.getenv("VIERO_DEBUG", "") == "1"
ADMIN_TOKEN_TTL = 2 * 3600
TICKET_STATUSES = ("Yuborildi", "Ko'rib chiqilmoqda", "Hal qilindi")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]{2,}$")

PLANS: Dict[str, Dict[str, Any]] = {
    "standart": {"name": "Standart", "tokens": 1000, "daily_bonus": 50},
    "plus": {"name": "Max", "tokens": 5000, "daily_bonus": 150},
    "ultra": {"name": "Ultra", "tokens": 25000, "daily_bonus": 500},
}

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# ---------------------------------------------------------------------------
# Database Models
# ---------------------------------------------------------------------------
class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    full_name = Column(String(120), default="Foydalanuvchi")
    password_hash = Column(String(255), nullable=False)
    plan_key = Column(String(32), default="standart", nullable=False)
    tokens = Column(Integer, default=1000, nullable=False)
    plan_expires_at = Column(DateTime(timezone=True), nullable=True)
    last_daily_bonus_date = Column(String(10), default="")
    last_monthly_reset = Column(String(7), default="")
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    usage_logs = relationship("TokenUsageLog", back_populates="user", cascade="all, delete-orphan")
    tickets = relationship("SupportTicket", back_populates="user", cascade="all, delete-orphan")
    chats = relationship("ChatRecord", back_populates="user", cascade="all, delete-orphan")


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
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    model_name = Column(String(64), nullable=False)
    cost = Column(Integer, nullable=False)
    remaining_tokens = Column(Integer, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    user = relationship("User", back_populates="usage_logs")


class SupportTicket(Base):
    __tablename__ = "support_tickets"

    id = Column(Integer, primary_key=True, index=True)
    ticket_code = Column(String(24), unique=True, index=True, nullable=False)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    category = Column(String(64), nullable=False)
    contact = Column(String(120), default="")
    message = Column(Text, nullable=False)
    plan_name = Column(String(32), default="Standart")
    status = Column(String(32), default="Yuborildi", nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    user = relationship("User", back_populates="tickets")


class ChatRecord(Base):
    __tablename__ = "chats"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    client_chat_id = Column(String(64), index=True, nullable=False)
    title = Column(String(120), default="Yangi suhbat")
    folder = Column(String(32), default="Umumiy")
    pinned = Column(Boolean, default=False)
    messages_json = Column(Text, default="[]")
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    user = relationship("User", back_populates="chats")


class BillingSettings(Base):
    __tablename__ = "billing_settings"

    id = Column(Integer, primary_key=True, index=True)
    plus_price = Column(String(120), default="Narxi keyinroq belgilanadi")
    ultra_price = Column(String(120), default="Narxi keyinroq belgilanadi")
    card_number = Column(String(160), default=os.getenv("CARD_NUMBER", "8600 0000 0000 0000 (Ism Familiya)"))
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


Base.metadata.create_all(bind=engine)


# ---------------------------------------------------------------------------
# Security Helpers (PBKDF2 + Signed Token + Admin Brute-Force Protection)
# ---------------------------------------------------------------------------
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt, hex_dk = stored.split("$", 1)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
        return hmac.compare_digest(dk.hex(), hex_dk)
    except Exception:
        return False


def create_access_token(user_id: int, email: str, ttl_seconds: int = 86400 * 7) -> str:
    payload = {"sub": user_id, "email": email, "exp": int(time.time()) + ttl_seconds}
    raw = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).decode("utf-8")
    sig = hmac.new(SECRET_KEY.encode("utf-8"), raw.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{raw}.{sig}"


def decode_access_token(token: str) -> Dict[str, Any]:
    try:
        raw, sig = token.split(".", 1)
        expected = hmac.new(SECRET_KEY.encode("utf-8"), raw.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            raise ValueError("Invalid signature")
        payload = json.loads(base64.urlsafe_b64decode(raw.encode("utf-8")).decode("utf-8"))
        if payload.get("exp", 0) < int(time.time()):
            raise ValueError("Token expired")
        return payload
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Noto'g'ri yoki eskirgan token") from exc


def client_ip(request: Request) -> str:
    """nginx X-Real-IP ni o'zi qo'yadi (mijoz o'zgartira olmaydi). Ilova porti tashqariga ochilmasligi shart."""
    real = (request.headers.get("x-real-ip") or "").strip()
    if real:
        return real
    return request.client.host if request.client else "unknown"


_rate_hits: Dict[str, List[float]] = {}


def rate_limit(key: str, limit: int, window_sec: int) -> None:
    now = time.time()
    hits = [t for t in _rate_hits.get(key, []) if now - t < window_sec]
    if len(hits) >= limit:
        _rate_hits[key] = hits
        raise HTTPException(status_code=429, detail="Juda ko'p so'rov. Birozdan keyin urinib ko'ring.")
    hits.append(now)
    _rate_hits[key] = hits
    if len(_rate_hits) > 5000:  # xotira to'lib ketmasligi uchun
        for k in [k for k, v in _rate_hits.items() if not v or now - v[-1] > window_sec]:
            _rate_hits.pop(k, None)


_admin_failures: Dict[str, Dict[str, float]] = {}


def verify_admin_pin_or_403(pin: str, ip: str) -> None:
    rec = _admin_failures.get(ip, {"count": 0, "locked_until": 0.0})
    now = time.time()
    if now < rec["locked_until"]:
        wait_sec = int(rec["locked_until"] - now) + 1
        raise HTTPException(status_code=429, detail=f"Xavfsizlik bloki: {wait_sec} soniyadan keyin urining.")
    # compare_digest str uchun faqat ASCII qabul qiladi -> bytes bilan solishtiramiz
    if not hmac.compare_digest(pin.strip().encode("utf-8"), ADMIN_PIN.encode("utf-8")):
        rec["count"] += 1
        if rec["count"] >= 5:
            rec["locked_until"] = now + 300
            rec["count"] = 0
        _admin_failures[ip] = rec
        raise HTTPException(status_code=403, detail="Admin paroli noto'g'ri!")
    _admin_failures.pop(ip, None)


def create_admin_token() -> str:
    payload = {"role": "admin", "exp": int(time.time()) + ADMIN_TOKEN_TTL}
    raw = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).decode("utf-8")
    sig = hmac.new(SECRET_KEY.encode("utf-8"), raw.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{raw}.{sig}"


def require_admin_host(request: Request) -> None:
    host = (request.headers.get("host") or "").split(":")[0].lower()
    if host not in ADMIN_HOSTS:
        raise HTTPException(status_code=404, detail="Not Found")


def require_admin(request: Request, authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_admin_host(request)
    if not ADMIN_ENABLED:
        raise HTTPException(status_code=503, detail="Admin panel o'chirilgan (VIERO_ADMIN_PIN sozlanmagan)")
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Admin avtorizatsiyasi talab qilinadi")
    payload = decode_access_token(authorization.split(" ", 1)[1].strip())
    if payload.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin huquqi yo'q")
    return payload


def enforce_plan_expiry(user: "User", db: Session) -> None:
    """Muddati tugagan pullik tarifni Standartga tushiradi (avval hech qachon tushmas edi)."""
    exp = user.plan_expires_at
    if user.plan_key == "standart" or exp is None:
        return
    if exp.tzinfo is None:
        exp = exp.replace(tzinfo=timezone.utc)
    if exp < datetime.now(timezone.utc):
        user.plan_key = "standart"
        user.tokens = min(user.tokens, PLANS["standart"]["tokens"])
        user.plan_expires_at = None
        db.add(TokenUsageLog(user_id=user.id, model_name="TARIF MUDDATI TUGADI", cost=0, remaining_tokens=user.tokens))
        db.commit()
        db.refresh(user)


# ---------------------------------------------------------------------------
# Dependencies & Business Logic
# ---------------------------------------------------------------------------
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_and_apply_monthly_reset(user: User, db: Session) -> bool:
    """Replace tokens on the last day of month at 23:00+ (no rollover)."""
    enforce_plan_expiry(user, db)
    now = datetime.now()
    last_day = calendar.monthrange(now.year, now.month)[1]
    month_key = f"{now.year}-{now.month:02d}"
    prev_month = (now.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
    is_last_hour = now.day == last_day and now.hour == 23
    missed_prev = bool(user.last_monthly_reset and user.last_monthly_reset < prev_month)

    if (is_last_hour and user.last_monthly_reset != month_key) or missed_prev:
        plan_cfg = PLANS.get(user.plan_key, PLANS["standart"])
        user.tokens = plan_cfg["tokens"]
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
    if not user.last_monthly_reset:
        user.last_monthly_reset = prev_month
        db.commit()
    return False


def get_current_user(
    authorization: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
) -> User:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Avtorizatsiya talab qilinadi")
    token = authorization.split(" ", 1)[1].strip()
    payload = decode_access_token(token)
    user = db.query(User).filter(User.id == payload.get("sub")).first()
    if not user:
        raise HTTPException(status_code=401, detail="Foydalanuvchi topilmadi")
    check_and_apply_monthly_reset(user, db)
    return user


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class AuthRequest(BaseModel):
    email: str = Field(..., min_length=4, max_length=255)
    password: str = Field(..., min_length=6, max_length=128)
    full_name: str = Field(default="Foydalanuvchi", max_length=120)


class SpendTokenRequest(BaseModel):
    model_name: str = Field(..., min_length=2, max_length=64)
    cost: int = Field(..., ge=1, le=500)


class RedeemCodeRequest(BaseModel):
    code: str = Field(..., min_length=6, max_length=64)


class SupportTicketRequest(BaseModel):
    category: str = Field(..., min_length=2, max_length=64)
    contact: str = Field(default="", max_length=120)
    message: str = Field(..., min_length=5, max_length=2000)


class AdminLoginRequest(BaseModel):
    pin: str = Field(..., min_length=1, max_length=128)


class AdminGrantRequest(BaseModel):
    plan_key: str
    target_email: str = Field(default="", max_length=255)


class BillingConfigRequest(BaseModel):
    plus_price: str = Field(..., min_length=1, max_length=120)
    ultra_price: str = Field(..., min_length=1, max_length=120)
    card_number: str = Field(..., min_length=4, max_length=160)


class AdminTicketStatusRequest(BaseModel):
    status: str = Field(..., max_length=32)


class PublicTicketRequest(BaseModel):
    category: str = Field(..., min_length=2, max_length=64)
    contact: str = Field(default="", max_length=120)
    message: str = Field(..., min_length=5, max_length=2000)
    plan: str = Field(default="Standart", max_length=32)


class PublicRedeemRequest(BaseModel):
    code: str = Field(..., min_length=6, max_length=64)


class ChatSyncItem(BaseModel):
    client_chat_id: str = Field(..., max_length=64)
    title: str = Field(default="Yangi suhbat", max_length=120)
    folder: str = Field(default="Umumiy", max_length=32)
    pinned: bool = False
    messages: List[Dict[str, Any]] = []


# ---------------------------------------------------------------------------
# FastAPI App & Routes
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Viero AI Backend",
    version="1.1.0",
    docs_url="/docs" if DEBUG else None,
    redoc_url=None,
    openapi_url="/openapi.json" if DEBUG else None,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.get("/")
def serve_frontend():
    for fname in ("viero_ai_studio.html", "dev_v1_ai.html"):
        html_path = os.path.join(os.path.dirname(__file__), fname)
        if os.path.exists(html_path):
            return FileResponse(html_path, media_type="text/html")
    return {"service": "Viero AI", "status": "running", "docs": "/docs"}


@app.get("/privacy")
@app.get("/privacy.html")
def privacy_page():
    html_path = os.path.join(os.path.dirname(__file__), "privacy.html")
    if os.path.exists(html_path):
        return FileResponse(html_path, media_type="text/html")
    raise HTTPException(status_code=404, detail="Not Found")


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "viero-ai-backend", "time": datetime.now(timezone.utc).isoformat()}


@app.post("/api/auth/register")
def register(body: AuthRequest, request: Request, db: Session = Depends(get_db)):
    rate_limit(f"reg:{client_ip(request)}", 5, 600)
    email = body.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(status_code=422, detail="Email formati noto'g'ri")
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="Bu email allaqachon ro'yxatdan o'tgan")
    user = User(
        email=email,
        full_name=body.full_name.strip() or "Foydalanuvchi",
        password_hash=hash_password(body.password),
        plan_key="standart",
        tokens=PLANS["standart"]["tokens"],
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return {
        "access_token": create_access_token(user.id, user.email),
        "user": {"email": user.email, "full_name": user.full_name, "plan_key": user.plan_key, "tokens": user.tokens},
    }


@app.post("/api/auth/login")
def login(body: AuthRequest, request: Request, db: Session = Depends(get_db)):
    rate_limit(f"login:{client_ip(request)}", 10, 60)
    email = body.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Email yoki parol noto'g'ri")
    check_and_apply_monthly_reset(user, db)
    return {
        "access_token": create_access_token(user.id, user.email),
        "user": {"email": user.email, "full_name": user.full_name, "plan_key": user.plan_key, "tokens": user.tokens},
    }


@app.get("/api/me")
def get_me(user: User = Depends(get_current_user)):
    plan = PLANS.get(user.plan_key, PLANS["standart"])
    return {
        "email": user.email,
        "full_name": user.full_name,
        "plan_key": user.plan_key,
        "plan_name": plan["name"],
        "tokens": user.tokens,
        "plan_expires_at": user.plan_expires_at.isoformat() if user.plan_expires_at else None,
        "last_daily_bonus_date": user.last_daily_bonus_date,
    }


@app.post("/api/plans/daily-bonus")
def claim_daily_bonus(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    today = datetime.now().strftime("%Y-%m-%d")
    bonus = PLANS.get(user.plan_key, PLANS["standart"])["daily_bonus"]
    updated = (
        db.query(User)
        .filter(User.id == user.id, func.coalesce(User.last_daily_bonus_date, "") != today)
        .update({User.tokens: User.tokens + bonus, User.last_daily_bonus_date: today}, synchronize_session=False)
    )
    if not updated:
        db.rollback()
        raise HTTPException(status_code=400, detail="Bugungi kunlik bonus allaqachon olingan")
    db.commit()
    db.refresh(user)
    db.add(TokenUsageLog(user_id=user.id, model_name="KUNLIK BONUS", cost=0, remaining_tokens=user.tokens))
    db.commit()
    return {"bonus": bonus, "tokens": user.tokens}


def _consume_code(db: Session, code_str: str, used_by: str) -> str:
    """Kodni atomik ravishda 'ishlatilgan' qiladi va tarif kalitini qaytaradi."""
    updated = (
        db.query(ActivationCode)
        .filter(ActivationCode.code == code_str, ActivationCode.used.is_(False))
        .update({ActivationCode.used: True, ActivationCode.used_by_email: used_by}, synchronize_session=False)
    )
    if updated != 1:
        db.rollback()
        raise HTTPException(status_code=400, detail="Aktivatsiya kodi noto'g'ri yoki allaqachon ishlatilgan")
    record = db.query(ActivationCode).filter(ActivationCode.code == code_str).first()
    return record.plan_key


@app.post("/api/plans/redeem")
def redeem_code(
    body: RedeemCodeRequest,
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rate_limit(f"redeem:{client_ip(request)}", 10, 60)
    plan_key = _consume_code(db, body.code.strip().upper(), user.email)
    user.plan_key = plan_key
    user.tokens = PLANS[plan_key]["tokens"]
    user.plan_expires_at = datetime.now(timezone.utc) + timedelta(days=30)
    db.commit()
    return {"plan_key": plan_key, "plan_name": PLANS[plan_key]["name"], "tokens": user.tokens}


@app.post("/api/codes/redeem")
def redeem_code_public(body: PublicRedeemRequest, request: Request, db: Session = Depends(get_db)):
    """Hisobsiz (Firebase bilan kirgan) foydalanuvchilar uchun: kod serverda tekshiriladi."""
    rate_limit(f"redeem:{client_ip(request)}", 8, 60)
    plan_key = _consume_code(db, body.code.strip().upper(), "web")
    db.commit()
    return {"plan_key": plan_key, "plan_name": PLANS[plan_key]["name"], "tokens": PLANS[plan_key]["tokens"]}


@app.post("/api/tokens/spend")
def spend_tokens(body: SpendTokenRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    updated = (
        db.query(User)
        .filter(User.id == user.id, User.tokens >= body.cost)
        .update({User.tokens: User.tokens - body.cost}, synchronize_session=False)
    )
    if not updated:
        db.rollback()
        raise HTTPException(status_code=402, detail="Token balansingiz yetarli emas")
    db.commit()
    db.refresh(user)
    db.add(TokenUsageLog(user_id=user.id, model_name=body.model_name, cost=body.cost, remaining_tokens=user.tokens))
    db.commit()
    return {"tokens": user.tokens}


@app.get("/api/tokens/analytics")
def token_analytics(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    logs = (
        db.query(TokenUsageLog)
        .filter(TokenUsageLog.user_id == user.id)
        .order_by(TokenUsageLog.id.desc())
        .limit(100)
        .all()
    )
    by_model: Dict[str, int] = {}
    total_spent = 0
    for item in logs:
        if item.cost > 0:
            total_spent += item.cost
            by_model[item.model_name] = by_model.get(item.model_name, 0) + item.cost
    return {"balance": user.tokens, "total_spent": total_spent, "by_model": by_model}


@app.post("/api/support/tickets")
def create_support_ticket(
    body: SupportTicketRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    for _ in range(8):
        ticket_code = f"#VR-{secrets.randbelow(900000) + 100000}"
        ticket = SupportTicket(
            ticket_code=ticket_code,
            user_id=user.id,
            category=body.category.strip(),
            contact=(body.contact or user.email).strip(),
            message=body.message.strip(),
            plan_name=PLANS.get(user.plan_key, PLANS["standart"])["name"],
            status=TICKET_STATUSES[0],
        )
        db.add(ticket)
        try:
            db.commit()
            return {"ticket_code": ticket_code, "status": ticket.status}
        except IntegrityError:
            db.rollback()
    raise HTTPException(status_code=503, detail="Murojaat raqamini yaratib bo'lmadi, qayta urinib ko'ring")


@app.post("/api/support/public")
def create_public_ticket(body: PublicTicketRequest, request: Request, db: Session = Depends(get_db)):
    """Saytdan (hisobsiz) kelgan murojaatlar admin panelda ko'rinishi uchun."""
    rate_limit(f"ticket:{client_ip(request)}", 5, 600)
    for _ in range(8):
        ticket_code = f"#VR-{secrets.randbelow(900000) + 100000}"
        db.add(SupportTicket(
            ticket_code=ticket_code,
            user_id=None,
            category=body.category.strip(),
            contact=body.contact.strip() or "Mehmon",
            message=body.message.strip(),
            plan_name=body.plan.strip() or "Standart",
            status=TICKET_STATUSES[0],
        ))
        try:
            db.commit()
            return {"ticket_code": ticket_code}
        except IntegrityError:
            db.rollback()
    raise HTTPException(status_code=503, detail="Murojaat yaratib bo'lmadi")


@app.get("/api/support/tickets")
def list_my_tickets(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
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
            "message": r.message,
            "status": r.status,
            "created_at": r.created_at.isoformat() if r.created_at else "",
        }
        for r in rows
    ]


@app.get("/api/billing-config")
def get_billing_config(db: Session = Depends(get_db)):
    row = db.query(BillingSettings).first()
    if not row:
        return {
            "plus_price": "Narxi keyinroq belgilanadi",
            "ultra_price": "Narxi keyinroq belgilanadi",
            "card_number": os.getenv("CARD_NUMBER", "8600 0000 0000 0000 (Ism Familiya)"),
        }
    return {"plus_price": row.plus_price, "ultra_price": row.ultra_price, "card_number": row.card_number}


@app.post("/api/admin/login")
def admin_login(body: AdminLoginRequest, request: Request):
    require_admin_host(request)
    if not ADMIN_ENABLED:
        raise HTTPException(status_code=503, detail="Admin panel o'chirilgan (VIERO_ADMIN_PIN sozlanmagan)")
    verify_admin_pin_or_403(body.pin, client_ip(request))
    return {"admin_token": create_admin_token(), "expires_in": ADMIN_TOKEN_TTL}


@app.post("/api/admin/billing-config")
def update_billing_config(body: BillingConfigRequest, _admin: Dict[str, Any] = Depends(require_admin), db: Session = Depends(get_db)):
    row = db.query(BillingSettings).first()
    if not row:
        row = BillingSettings(
            plus_price=body.plus_price.strip(),
            ultra_price=body.ultra_price.strip(),
            card_number=body.card_number.strip(),
        )
        db.add(row)
    else:
        row.plus_price = body.plus_price.strip()
        row.ultra_price = body.ultra_price.strip()
        row.card_number = body.card_number.strip()
    db.commit()
    return {"status": "ok", "plus_price": row.plus_price, "ultra_price": row.ultra_price, "card_number": row.card_number}


@app.post("/api/admin/grant-plan")
def admin_grant_plan(body: AdminGrantRequest, _admin: Dict[str, Any] = Depends(require_admin), db: Session = Depends(get_db)):
    if body.plan_key not in PLANS:
        raise HTTPException(status_code=400, detail="Noto'g'ri tarif")
    prefix = "MAX" if body.plan_key == "plus" else body.plan_key.upper()
    for _ in range(5):
        code = f"{prefix}-2026-{secrets.token_hex(6).upper()}"   # 48 bit: topib bo'lmaydi
        db.add(ActivationCode(code=code, plan_key=body.plan_key, issued_to_email=body.target_email.strip().lower()))
        try:
            db.commit()
            return {"code": code, "plan_name": PLANS[body.plan_key]["name"]}
        except IntegrityError:
            db.rollback()
    raise HTTPException(status_code=503, detail="Kod yaratib bo'lmadi, qayta urinib ko'ring")


@app.get("/api/admin/codes")
def admin_list_codes(_admin: Dict[str, Any] = Depends(require_admin), db: Session = Depends(get_db)):
    rows = db.query(ActivationCode).order_by(ActivationCode.id.desc()).limit(50).all()
    return [
        {
            "code": r.code,
            "plan_name": PLANS.get(r.plan_key, PLANS["standart"])["name"],
            "issued_to": r.issued_to_email,
            "used": r.used,
            "used_by": r.used_by_email,
            "created_at": r.created_at.isoformat() if r.created_at else "",
        }
        for r in rows
    ]


@app.get("/api/admin/tickets")
def admin_list_tickets(_admin: Dict[str, Any] = Depends(require_admin), db: Session = Depends(get_db)):
    rows = db.query(SupportTicket).order_by(SupportTicket.id.desc()).limit(100).all()
    return [
        {
            "id": r.ticket_code,
            "category": r.category,
            "contact": r.contact,
            "message": r.message,
            "plan": r.plan_name,
            "status": r.status,
            "created_at": r.created_at.isoformat() if r.created_at else "",
        }
        for r in rows
    ]


@app.patch("/api/admin/tickets/{ticket_code}")
def admin_update_ticket(
    ticket_code: str,
    body: AdminTicketStatusRequest,
    _admin: Dict[str, Any] = Depends(require_admin),
    db: Session = Depends(get_db),
):
    status_value = body.status.strip()
    if status_value not in TICKET_STATUSES:
        raise HTTPException(status_code=400, detail="Noto'g'ri holat")
    ticket = db.query(SupportTicket).filter(SupportTicket.ticket_code == ticket_code).first()
    if not ticket:
        raise HTTPException(status_code=404, detail="Murojaat topilmadi")
    ticket.status = status_value
    db.commit()
    return {"ticket_code": ticket.ticket_code, "status": ticket.status}


@app.get("/api/chats")
def get_chats(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.query(ChatRecord).filter(ChatRecord.user_id == user.id).order_by(ChatRecord.id.desc()).all()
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
def sync_chats(items: List[ChatSyncItem], user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    for item in items[:50]:
        existing = (
            db.query(ChatRecord)
            .filter(ChatRecord.user_id == user.id, ChatRecord.client_chat_id == item.client_chat_id)
            .first()
        )
        payload_json = json.dumps(item.messages[:200], ensure_ascii=False)
        if len(payload_json) > 400_000:
            raise HTTPException(status_code=413, detail="Suhbat hajmi juda katta")
        if existing:
            existing.title = item.title
            existing.folder = item.folder
            existing.pinned = item.pinned
            existing.messages_json = payload_json
        else:
            db.add(
                ChatRecord(
                    user_id=user.id,
                    client_chat_id=item.client_chat_id,
                    title=item.title,
                    folder=item.folder,
                    pinned=item.pinned,
                    messages_json=payload_json,
                )
            )
    db.commit()
    return {"synced": len(items[:50])}
