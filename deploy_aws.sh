#!/usr/bin/env bash
set -euo pipefail

# 1. Docker o'rnatish (agar kerak bo'lsa)
if ! command -v docker >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y docker.io docker-compose-v2
  sudo systemctl enable --now docker
fi

# 2. .env.aws: birinchi marta kuchli kalit va admin PIN avtomatik yaratiladi
if [ ! -f .env.aws ]; then
  cp .env.aws.example .env.aws
  SECRET=$(openssl rand -base64 48 | tr -d '\n=+/')
  PIN=$(openssl rand -base64 18 | tr -d '\n=+/' | cut -c1-14)
  sed -i "s|^VIERO_SECRET_KEY=.*|VIERO_SECRET_KEY=${SECRET}|; s|^VIERO_ADMIN_PIN=.*|VIERO_ADMIN_PIN=${PIN}|" .env.aws
  chmod 600 .env.aws
  echo "=============================================================="
  echo " Admin paroli (admin.viero.uz uchun): ${PIN}"
  echo " Uni hoziroq saqlang. Keyin .env.aws dan o'zgartirish mumkin."
  echo "=============================================================="
fi
if ! grep -Eq '^VIERO_BOT_SECRET=.{32,}' .env.aws; then
  BOT_SECRET=$(openssl rand -base64 48 | tr -d '\n=+/')
  if grep -q '^VIERO_BOT_SECRET=' .env.aws; then
    sed -i "s|^VIERO_BOT_SECRET=.*|VIERO_BOT_SECRET=${BOT_SECRET}|" .env.aws
  else
    echo "VIERO_BOT_SECRET=${BOT_SECRET}" >> .env.aws
  fi
fi
if ! grep -Eq '^VIERO_SECRET_KEY=.{32,}' .env.aws || ! grep -Eq '^VIERO_BOT_SECRET=.{32,}' .env.aws || ! grep -Eq '^VIERO_ADMIN_PIN=.{8,}' .env.aws; then
  echo "XATO: .env.aws da VIERO_SECRET_KEY (>=32), VIERO_BOT_SECRET (>=32) va VIERO_ADMIN_PIN (>=8) bo'lishi shart." >&2
  exit 1
fi

# 3. Ishga tushirish
mkdir -p data
sudo docker compose -f docker-compose.aws.yml up -d --build
echo "Viero AI 80-portda ishga tushdi. DNS: viero.uz, www.viero.uz, admin.viero.uz -> shu server IP."
