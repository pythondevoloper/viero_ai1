#!/usr/bin/env python3
"""
Telegram Tarif To'lov Boti (Pro / Max / Ultra)
================================================
Sayt /api/telegram/start-link orqali yaratilgan bir martalik token bilan ishlaydi.
To'lov admin tomonidan tasdiqlanganda backend foydalanuvchi tarifini avtomatik faollashtiradi.
"""
from __future__ import annotations

import html
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
ADMIN_CHAT_ID = os.environ.get("ADMIN_CHAT_ID", "").strip()
CARD_NUMBER = os.environ.get("CARD_NUMBER", "8600 0000 0000 0000 (Karta egasi)")
VIERO_API_URL = os.environ.get("VIERO_API_URL", "http://viero-app:8000").rstrip("/")
BOT_API_SECRET = os.environ.get("VIERO_BOT_SECRET", "").strip()
SITE_URL = os.environ.get("VIERO_SITE_URL", "https://viero.uz").rstrip("/")

PLAN_TITLES = {
    "pro": "Pro (2,500 token)",
    "plus": "Max (5,000 token)",
    "ultra": "Ultra (25,000 token)",
}
PLAN_PRICES = {
    "pro": "Narxi keyinroq belgilanadi (Pro — 2,500 token)",
    "plus": "Narxi keyinroq belgilanadi (Max — 5,000 token)",
    "ultra": "Narxi keyinroq belgilanadi (Ultra — 25,000 token)",
}
USER_PENDING: dict[int, dict[str, str]] = {}


def api_request(method: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
    headers = {"Accept": "application/json"}
    if BOT_API_SECRET:
        headers["X-Bot-Secret"] = BOT_API_SECRET
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{VIERO_API_URL}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8") or "{}")
        except Exception:
            body = {}
        return exc.code, body


def fetch_live_billing() -> tuple[str, dict[str, str]]:
    try:
        code, data = api_request("GET", "/api/billing-config")
        if code == 200:
            card = data.get("card_number") or CARD_NUMBER
            prices = {
                "pro": f"{data.get('pro_price') or PLAN_PRICES['pro']} (Pro — 2,500 token)",
                "plus": f"{data.get('plus_price') or PLAN_PRICES['plus']} (Max — 5,000 token)",
                "ultra": f"{data.get('ultra_price') or PLAN_PRICES['ultra']} (Ultra — 25,000 token)",
            }
            return card, prices
    except Exception:
        pass
    return CARD_NUMBER, PLAN_PRICES


def tg_request(method: str, payload: dict) -> dict:
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/{method}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=35) as resp:
        return json.loads(resp.read().decode("utf-8"))


def send_message(chat_id: int | str, text: str, reply_markup: dict | None = None) -> None:
    payload: dict = {"chat_id": chat_id, "text": text, "parse_mode": "HTML"}
    if reply_markup:
        payload["reply_markup"] = reply_markup
    tg_request("sendMessage", payload)


def copy_message(to_chat_id: int | str, from_chat_id: int | str, message_id: int, caption: str, reply_markup: dict | None = None) -> None:
    payload: dict = {
        "chat_id": to_chat_id,
        "from_chat_id": from_chat_id,
        "message_id": message_id,
        "caption": caption,
        "parse_mode": "HTML",
    }
    if reply_markup:
        payload["reply_markup"] = reply_markup
    tg_request("copyMessage", payload)


def answer_callback(callback_id: str, text: str = "") -> None:
    tg_request("answerCallbackQuery", {"callback_query_id": callback_id, "text": text})


def site_keyboard() -> dict:
    return {
        "inline_keyboard": [[{"text": "Tarif tanlash uchun saytga o'tish", "url": SITE_URL}]]
    }


def send_plan_card_info(chat_id: int, plan_key: str, link_token: str) -> None:
    USER_PENDING[chat_id] = {"plan_key": plan_key, "token": link_token}
    plan_title = PLAN_TITLES.get(plan_key, "Max (5,000 token)")
    live_card, live_prices = fetch_live_billing()
    price_info = live_prices.get(plan_key, "Narxi kelishiladi")
    text = (
        f"<b>Tanlangan tarif:</b> {plan_title}\n"
        f"<b>Tarif haqida:</b> {price_info}\n\n"
        f"💳 <b>To'lov uchun karta raqami:</b>\n"
        f"<code>{html.escape(live_card)}</code>\n\n"
        f"📸 To'lovni amalga oshirgach, <b>chek rasmini yoki PDF faylini</b> shu yerga tashlang.\n"
        f"Admin chekni tasdiqlagach tarif saytdagi hisobingizga avtomatik faollashtiriladi."
    )
    send_message(chat_id, text)


def handle_start(chat_id: int, arg: str) -> None:
    raw = (arg or "").strip()
    low = raw.lower()
    if low.startswith("buy_"):
        token = raw[4:].strip()
        if not token:
            send_message(chat_id, "Havola to'liq emas. Saytdan tarifni qayta tanlang.", site_keyboard())
            return
        try:
            code, info = api_request("GET", f"/api/telegram/link/{urllib.parse.quote(token, safe='')}")
        except Exception:
            send_message(chat_id, "Server bilan aloqa yo'q. Birozdan keyin urinib ko'ring.")
            return
        if code != 200:
            send_message(chat_id, html.escape(info.get("detail") or "To'lov havolasi topilmadi yoki eskirgan."), site_keyboard())
            return
        status = str(info.get("status") or "").lower()
        plan_key = str(info.get("plan_key") or "").lower()
        if plan_key not in PLAN_TITLES:
            send_message(chat_id, "Tarif turi noto'g'ri. Saytdan Pro, Max yoki Ultra ni qayta tanlang.", site_keyboard())
            return
        if status == "expired":
            send_message(chat_id, "Bu to'lov havolasi muddati tugagan. Saytdan yangi havola oling.", site_keyboard())
            return
        if status != "pending":
            send_message(chat_id, "Bu to'lov havolasi allaqachon ishlatilgan. Yangi tarif uchun saytdan qayta boshlang.", site_keyboard())
            return
        send_plan_card_info(chat_id, plan_key, token)
        return
    if low == "support":
        send_message(chat_id, "Qo'llab-quvvatlash uchun saytdagi Support bo'limidagi murojaatni yuboring.")
        return
    send_message(
        chat_id,
        "Assalomu alaykum! Tarifni sayt orqali tanlang — to'lov havolasi avtomatik shu botga ochiladi.",
        site_keyboard(),
    )


def handle_receipt(msg: dict) -> None:
    chat_id = msg["chat"]["id"]
    user = msg.get("from", {})
    username = html.escape(f"@{user['username']}" if user.get("username") else user.get("first_name", "Foydalanuvchi"))
    pending = USER_PENDING.get(chat_id)
    if not pending:
        send_message(chat_id, "Avval saytdan tarifni tanlab, botga kirish havolasi orqali keling.", site_keyboard())
        return
    plan_key = pending["plan_key"]
    token = pending["token"]
    plan_title = PLAN_TITLES.get(plan_key, "Max")
    caption = (
        f"🧾 <b>Yangi to'lov cheki!</b>\n"
        f"👤 Foydalanuvchi: {username} (<code>{chat_id}</code>)\n"
        f"📦 Tarif: <b>{plan_title}</b>\n\n"
        f"Pul tushganini tekshirib tasdiqlang:"
    )
    admin_kb = {
        "inline_keyboard": [
            [
                {"text": f"✅ Tasdiqlash ({plan_title})", "callback_data": f"approve:{token}:{chat_id}"},
                {"text": "❌ Rad etish", "callback_data": f"reject:{token}:{chat_id}"},
            ]
        ]
    }
    copy_message(ADMIN_CHAT_ID, chat_id, msg["message_id"], caption, reply_markup=admin_kb)
    send_message(
        chat_id,
        "📩 Chekingiz adminga yuborildi!\nAdmin pul tushganini tekshirib tasdiqlashini kuting.",
    )


def handle_update(update: dict) -> None:
    if "callback_query" in update:
        cb = update["callback_query"]
        cb_id = cb["id"]
        data = cb.get("data", "")
        from_id = cb["from"]["id"]
        if not (data.startswith("approve:") or data.startswith("reject:")):
            return
        if not ADMIN_CHAT_ID or str(from_id) != str(ADMIN_CHAT_ID):
            answer_callback(cb_id, "Faqat admin tasdiqlay oladi!")
            return
        try:
            action, token, target_chat = data.split(":", 2)
            target_chat = int(target_chat)
        except Exception:
            answer_callback(cb_id, "Callback ma'lumoti noto'g'ri")
            return
        try:
            code, resp = api_request(
                "POST",
                "/api/telegram/payment-approved",
                {"token": token, "action": action, "telegram_chat_id": str(target_chat)},
            )
        except Exception:
            answer_callback(cb_id, "Server bilan aloqa yo'q")
            return
        if code != 200:
            err = str(resp.get("detail") or "To'lovni tasdiqlab bo'lmadi")
            answer_callback(cb_id, err[:180])
            return
        plan_name = str(
            resp.get("plan_name")
            or {"pro": "Pro", "plus": "Max", "ultra": "Ultra"}.get(resp.get("plan_key"), "Max")
        )
        answer_callback(cb_id, f"{plan_name} tasdiqlandi!" if action == "approve" else "Rad etildi")
        if action == "approve":
            send_message(
                target_chat,
                f"✅ <b>To'lovingiz tasdiqlandi!</b>\n"
                f"<b>{html.escape(plan_name)}</b> tarifi 30 kunga hisobingizga faollashtirildi.",
            )
            send_message(
                ADMIN_CHAT_ID,
                f"✅ Foydalanuvchi (<code>{target_chat}</code>) uchun <b>{html.escape(plan_name)}</b> avtomatik faollashtirildi.",
            )
            USER_PENDING.pop(target_chat, None)
        else:
            send_message(
                target_chat,
                "❌ <b>Chek tasdiqlanmadi.</b>\n"
                "Pul tushmagan yoki chek noto'g'ri. Saytdan yangi to'lov havolasini oling.",
                site_keyboard(),
            )
            USER_PENDING.pop(target_chat, None)
        return

    msg = update.get("message")
    if not msg:
        return
    chat_id = msg["chat"]["id"]
    text = (msg.get("text") or "").strip()
    if text.startswith("/start"):
        parts = text.split(maxsplit=1)
        arg = parts[1].strip() if len(parts) > 1 else ""
        handle_start(chat_id, arg)
        return
    if "photo" in msg or "document" in msg:
        handle_receipt(msg)
        return
    send_message(chat_id, "Tarif tanlash uchun saytdan boshlang yoki to'lov chekini (rasm/PDF) yuboring.", site_keyboard())


def run_polling() -> None:
    if not BOT_TOKEN or BOT_TOKEN == "YOUR_TELEGRAM_BOT_TOKEN":
        print("DIQQAT: BOT_TOKEN muhit o'zgaruvchisini kiriting.")
        return
    if not ADMIN_CHAT_ID or ADMIN_CHAT_ID == "YOUR_ADMIN_TELEGRAM_ID":
        print("DIQQAT: ADMIN_CHAT_ID muhit o'zgaruvchisini kiriting.")
        return
    print("Telegram Tarif Boti ishga tushdi...")
    offset = 0
    while True:
        try:
            res = tg_request("getUpdates", {"offset": offset, "timeout": 25})
            for upd in res.get("result", []):
                offset = upd["update_id"] + 1
                handle_update(upd)
        except urllib.error.URLError as exc:
            print(f"Tarmoq xatosi: {exc}")
            time.sleep(3)
        except Exception as exc:
            print(f"Xatolik: {exc}")
            time.sleep(2)


if __name__ == "__main__":
    run_polling()
