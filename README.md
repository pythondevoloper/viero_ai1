# Viero AI

To'liq web-ilova, CLI, Telegram tarif boti, FastAPI backend va AWS deploy to'plami.

## Ishga tushirish (Lokal / AWS)
```bash
pip install -r requirements_backend.txt
uvicorn viero_backend:app --host 0.0.0.0 --port 8000
```

Docker / AWS EC2 orqali:
```bash
cp .env.aws.example .env.aws
chmod +x deploy_aws.sh && ./deploy_aws.sh
```


## Backend'ni lokal ishga tushirish
```bash
pip install -r requirements_backend.txt
export VIERO_SECRET_KEY="$(python3 -c 'import secrets;print(secrets.token_urlsafe(48))')"
export VIERO_ADMIN_PIN="kamida-8-belgi"      # bo'lmasa admin panel o'chiq turadi
uvicorn viero_backend:app --port 8000
# Admin panelni lokal sinash: http://localhost:8000/?admin=1
```
Muhit o'zgaruvchilari: `.env.aws.example` ga qarang. Model haqida: `README_MODEL.md`, deploy va `admin.viero.uz`: `README_AWS.md`.
