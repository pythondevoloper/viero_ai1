#!/usr/bin/env bash
set -euo pipefail

# 1. Docker o'rnatish (agar kerak bo'lsa)
if ! command -v docker >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y docker.io docker-compose-v2 openssl
  sudo systemctl enable --now docker
fi
if ! command -v openssl >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y openssl
fi

# 2. .env.aws: har ishga tushirishda yetishmayotgan yoki zaif kalitlarni tuzatish
if [ ! -f .env.aws ]; then
  cp .env.aws.example .env.aws
fi

set_env_value() {
  local key="$1"
  local value="$2"
  if grep -q "^${key}=" .env.aws; then
    sed -i "s|^${key}=.*|${key}=${value}|" .env.aws
  else
    printf '\n%s=%s\n' "$key" "$value" >> .env.aws
  fi
}

get_env_value() {
  grep -E "^${1}=" .env.aws | tail -n 1 | cut -d= -f2- || true
}

ensure_secret() {
  local key="$1"
  local minimum="$2"
  local length="$3"
  local current value
  current=$(get_env_value "$key")
  if [ "${#current}" -lt "$minimum" ]; then
    value=$(openssl rand -base64 48 | tr -d '\n=+/' | cut -c1-"$length")
    set_env_value "$key" "$value"
    printf '%s' "$value"
  fi
}

ensure_secret VIERO_SECRET_KEY 32 48 >/dev/null
ensure_secret VIERO_BOT_SECRET 32 48 >/dev/null
NEW_PIN=$(ensure_secret VIERO_ADMIN_PIN 8 14)
chmod 600 .env.aws

if ! grep -Eq '^VIERO_SECRET_KEY=.{32,}' .env.aws || ! grep -Eq '^VIERO_BOT_SECRET=.{32,}' .env.aws || ! grep -Eq '^VIERO_ADMIN_PIN=.{8,}' .env.aws; then
  echo "XATO: .env.aws da VIERO_SECRET_KEY (>=32), VIERO_BOT_SECRET (>=32) va VIERO_ADMIN_PIN (>=8) bo'lishi shart." >&2
  exit 1
fi

if [ -n "$NEW_PIN" ]; then
  echo "=============================================================="
  echo " Admin paroli (admin.viero.uz uchun): ${NEW_PIN}"
  echo " Uni hoziroq saqlang. Keyin .env.aws dan o'zgartirish mumkin."
  echo "=============================================================="
fi

# 3. Bot uchun alohida muhit fayli: bot konteyneri backend/admin sirlarini ko'rmaydi
BOT_TOKEN_VALUE=$(get_env_value BOT_TOKEN)
ADMIN_CHAT_ID_VALUE=$(get_env_value ADMIN_CHAT_ID)
CARD_NUMBER_VALUE=$(get_env_value CARD_NUMBER)
VIERO_API_URL_VALUE=$(get_env_value VIERO_API_URL)
VIERO_SITE_URL_VALUE=$(get_env_value VIERO_SITE_URL)
TELEGRAM_BOT_USERNAME_VALUE=$(get_env_value TELEGRAM_BOT_USERNAME)
BOT_SECRET_VALUE=$(get_env_value VIERO_BOT_SECRET)
{
  echo "# deploy_aws.sh tomonidan avtomatik yaratilgan; qo'lda tahrirlamang."
  echo "BOT_TOKEN=${BOT_TOKEN_VALUE}"
  echo "ADMIN_CHAT_ID=${ADMIN_CHAT_ID_VALUE}"
  echo "CARD_NUMBER=${CARD_NUMBER_VALUE}"
  echo "VIERO_API_URL=${VIERO_API_URL_VALUE:-http://viero-app:8000}"
  echo "VIERO_BOT_SECRET=${BOT_SECRET_VALUE}"
  echo "VIERO_SITE_URL=${VIERO_SITE_URL_VALUE:-https://viero.uz}"
  echo "TELEGRAM_BOT_USERNAME=${TELEGRAM_BOT_USERNAME_VALUE}"
} > .env.bot
chmod 600 .env.bot

# 4. Papkalar va TLS sertifikatlar
mkdir -p data certs
DOMAIN="${VIERO_DOMAIN:-viero.uz}"
if [ ! -f certs/fullchain.pem ] || [ ! -f certs/privkey.pem ]; then
  echo "OGOHLANTIRISH: certs/ ichida TLS sertifikat yo'q; vaqtinchalik self-signed sertifikat yaratilmoqda."
  echo "Production uchun haqiqiy fullchain.pem va privkey.pem fayllarini certs/ ga qo'ying."
  if ! openssl req -x509 -nodes -newkey rsa:2048 -days 365 \
    -keyout certs/privkey.pem -out certs/fullchain.pem \
    -subj "/CN=${DOMAIN}" \
    -addext "subjectAltName=DNS:${DOMAIN},DNS:www.${DOMAIN},DNS:admin.${DOMAIN}" >/dev/null 2>&1; then
    openssl req -x509 -nodes -newkey rsa:2048 -days 365 \
      -keyout certs/privkey.pem -out certs/fullchain.pem \
      -subj "/CN=${DOMAIN}" >/dev/null 2>&1
  fi
fi
chmod 600 certs/privkey.pem
chmod 644 certs/fullchain.pem
sudo chown -R 10001:10001 data

# 5. Ishga tushirish
if [ -n "$BOT_TOKEN_VALUE" ] && [ -n "$ADMIN_CHAT_ID_VALUE" ] \
  && [ "$BOT_TOKEN_VALUE" != "YOUR_TELEGRAM_BOT_TOKEN" ] \
  && [ "$ADMIN_CHAT_ID_VALUE" != "YOUR_ADMIN_TELEGRAM_ID" ]; then
  COMPOSE_PROFILES=(--profile bot)
else
  COMPOSE_PROFILES=()
  echo "OGOHLANTIRISH: BOT_TOKEN yoki ADMIN_CHAT_ID bo'sh; Telegram bot ishga tushirilmaydi."
  sudo docker compose -f docker-compose.aws.yml --profile bot stop viero-tg-bot >/dev/null 2>&1 || true
fi
sudo docker compose -f docker-compose.aws.yml "${COMPOSE_PROFILES[@]}" up -d --build
sudo docker compose -f docker-compose.aws.yml up -d --force-recreate --no-deps nginx
echo "Viero AI ishga tushdi. DNS: viero.uz, www.viero.uz, admin.viero.uz -> shu server IP."
