#!/usr/bin/env python3
"""
Telegram Tarif To'lov Boti (Standart / Plus / Ultra)
====================================================
Foydalanuvchi oqimi:
1. Foydalanuvchi saytdan `Plus` yoki `Ultra` tanlab botga kiradi (`/start buy_plus` yoki `/start buy_ultra`).
2. Bot foydalanuvchiga karta raqami va ko'rsatmani yuboradi.
3. Foydalanuvchi to'lov chekini (rasm yoki PDF) botga tashlaydi.
4. Bot chekni darhol Adminga (`ADMIN_CHAT_ID`) yuboradi va Tasdiqlash / Rad etish tugmalarini chiqaradi.
5. Admin chekni va pul tushganini tekshirib tasdiqlagach, bot foydalanuvchiga xabar beradi va
   Adminga saytdagi Admin Paneldan foydalanuvchiga Plus/Ultra berishni eslatadi.

Ishga tushirish:
    export BOT_TOKEN="123456:ABC-..."
    export ADMIN_CHAT_ID="987654321"
    export CARD_NUMBER="8600 0000 0000 0000 (Ism Familiya)"
    python3 telegram_tarif_bot.py
"""

from __future__ import annotations

import html
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request


BOT_TOKEN = os.environ.get("BOT_TOKEN", "YOUR_TELEGRAM_BOT_TOKEN")
ADMIN_CHAT_ID = os.environ.get("ADMIN_CHAT_ID", "YOUR_ADMIN_TELEGRAM_ID")
CARD_NUMBER = os.environ.get("CARD_NUMBER", "8600 •••• •••• 0000 (Karta egasi)")
ADMIN_SITE_URL = os.environ.get("ADMIN_SITE_URL", "https://admin.viero.uz")
VIERO_API_URL = os.environ.get("VIERO_API_URL", "http://viero-app:8000").rstrip("/")


def fetch_live_billing() -> tuple[str, dict[str, str]]:
    """Admin paneldan saqlangan karta va tarif narxlarini API dan oladi."""
    try:
        req = urllib.request.Request(f"{VIERO_API_URL}/api/billing-config")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            card = data.get("card_number") or CARD_NUMBER
            prices = {
                "plus": f"{data.get('plus_price') or PLAN_PRICES['plus']} (Max — 5,000 token)",
                "ultra": f"{data.get('ultra_price') or PLAN_PRICES['ultra']} (Ultra — 25,000 token)",
            }
            return card, prices
    except Exception:
        return CARD_NUMBER, PLAN_PRICES

# Narxlarni keyinroq shu yerdan belgilaysiz
PLAN_PRICES = {
    "plus": "Narxi keyinroq belgilanadi (Plus — 5,000 token)",
    "ultra": "Narxi keyinroq belgilanadi (Ultra — 25,000 token)",
}

# Foydalanuvchi tanlagan tarif holati (xotirada)
USER_PENDING_PLAN: dict[int, str] = {}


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


def send_plan_card_info(chat_id: int, plan_key: str) -> None:
    USER_PENDING_PLAN[chat_id] = plan_key
    plan_title = "Plus (5,000 token)" if plan_key == "plus" else "Ultra (25,000 token)"
    live_card, live_prices = fetch_live_billing()
    price_info = live_prices.get(plan_key, "Narxi kelishiladi")
    text = (
        f"<b>Tanlangan tarif:</b> {plan_title}\n"
        f"<b>Tarif haqida:</b> {price_info}\n\n"
        f"💳 <b>To'lov uchun karta raqami:</b>\n"
        f"<code>{live_card}</code>\n\n"
        f"📸 To'lovni amalga oshirgach, <b>chek rasmini yoki PDF faylini</b> shu yerga tashlang.\n"
        f"Admin chekni va pul tushganini tekshirgandan so'ng sizga saytdan <b>{plan_title}</b> beriladi."
    )
    send_message(chat_id, text)


def handle_update(update: dict) -> None:
    if "callback_query" in update:
        cb = update["callback_query"]
        cb_id = cb["id"]
        data = cb.get("data", "")
        from_id = cb["from"]["id"]

        if data in {"choose_plus", "choose_ultra"}:
            plan_key = "plus" if data == "choose_plus" else "ultra"
            answer_callback(cb_id)
            send_plan_card_info(from_id, plan_key)
            return

        if data.startswith("approve:") or data.startswith("reject:"):
            if str(from_id) != str(ADMIN_CHAT_ID):
                answer_callback(cb_id, "Faqat admin tasdiqlay oladi!")
                return

            parts = data.split(":")
            action, target_user_id, plan_key = parts[0], int(parts[1]), parts[2]
            plan_name = "Plus" if plan_key == "plus" else "Ultra"

            if action == "approve":
                answer_callback(cb_id, f"{plan_name} tasdiqlandi!")
                send_message(
                    target_user_id,
                    f"✅ <b>To'lovingiz tasdiqlandi!</b>\n"
                    f"Admin sizga tez orada sayt orqali <b>{plan_name}</b> tarifini faollashtirib beradi."
                )
                send_message(
                    ADMIN_CHAT_ID,
                    f"✅ Foydalanuvchi (<code>{target_user_id}</code>) uchun <b>{plan_name}</b> tasdiqlandi.\n"
                    f"Endi Admin saytdan ({ADMIN_SITE_URL}) unga <b>{plan_name}</b> tarifini bering."
                )
            else:
                answer_callback(cb_id, "Rad etildi")
                send_message(
                    target_user_id,
                    "❌ <b>Chek tasdiqlanmadi.</b>\n"
                    "Pul tushmagan yoki chek noto'g'ri. Iltimos, qayta tekshirib yangi chek yuboring."
                )
            return

    msg = update.get("message")
    if not msg:
        return

    chat_id = msg["chat"]["id"]
    user = msg.get("from", {})
    username = html.escape(f"@{user['username']}" if user.get("username") else user.get("first_name", "Foydalanuvchi"))
    text = (msg.get("text") or "").strip()

    if text.startswith("/start"):
        parts = text.split(maxsplit=1)
        arg = parts[1].strip().lower() if len(parts) > 1 else ""
        if arg == "buy_plus":
            send_plan_card_info(chat_id, "plus")
            return
        if arg == "buy_ultra":
            send_plan_card_info(chat_id, "ultra")
            return

        keyboard = {
            "inline_keyboard": [
                [
                    {"text": "✨ Plus (5,000 token)", "callback_data": "choose_plus"},
                    {"text": "👑 Ultra (25,000 token)", "callback_data": "choose_ultra"},
                ]
            ]
        }
        send_message(
            chat_id,
            "Assalomu alaykum! Qaysi tarifni sotib olmoqchisiz?\n"
            "Tanlaganingizdan so'ng sizga karta raqami yuboriladi:",
            reply_markup=keyboard,
        )
        return

    # Foydalanuvchi chek (rasm yoki hujjat) yuborganda
    if "photo" in msg or "document" in msg:
        plan_key = USER_PENDING_PLAN.get(chat_id, "plus")
        plan_name = "Plus" if plan_key == "plus" else "Ultra"
        caption = (
            f"🧾 <b>Yangi to'lov cheki!</b>\n"
            f"👤 Foydalanuvchi: {username} (<code>{chat_id}</code>)\n"
            f"📦 Tarif: <b>{plan_name}</b>\n\n"
            f"Pul tushganini tekshirib tasdiqlang:"
        )
        admin_kb = {
            "inline_keyboard": [
                [
                    {"text": f"✅ Tasdiqlash ({plan_name})", "callback_data": f"approve:{chat_id}:{plan_key}"},
                    {"text": "❌ Rad etish", "callback_data": f"reject:{chat_id}:{plan_key}"},
                ]
            ]
        }
        copy_message(ADMIN_CHAT_ID, chat_id, msg["message_id"], caption, reply_markup=admin_kb)
        send_message(
            chat_id,
            "📩 Chekingiz adminga yuborildi!\n"
            "Admin pul tushganini tekshirib tasdiqlashini kuting."
        )
        return

    send_message(chat_id, "Tarif tanlash uchun /start bosing yoki to'lov chekini (rasm/PDF) yuboring.")


def run_polling() -> None:
    if BOT_TOKEN == "YOUR_TELEGRAM_BOT_TOKEN":
        print("DIQQAT: Ishga tushirishdan oldin BOT_TOKEN va ADMIN_CHAT_ID muhit o'zgaruvchilarini kiriting.")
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