# Viero AI — AWS Deploy Qo'llanmasi

Bu to'plam **Firebase (`viero-ai-32bce`)** ulangan `dev_v1_ai.html` hamda **FastAPI backend (`viero_backend.py`)** ni AWS ga joylash uchun tayyor.

## 1-usul: AWS EC2 (Docker + Nginx — 1 ta buyruq)

1. Fayllarni EC2 (Ubuntu) serverga yuklang.

2. `.env.aws.example` ni `.env.aws` ga nusxalab (`cp .env.aws.example .env.aws`), `VIERO_SECRET_KEY` va xohlasangiz `DATABASE_URL` (AWS RDS) ni yozing. `deploy_aws.sh` har ishga tushishda yetishmayotgan yoki zaif `VIERO_SECRET_KEY`, `VIERO_BOT_SECRET`, `VIERO_ADMIN_PIN` larni avtomatik yaratadi/tuzatadi va `.env.bot` ni bot uchun alohida yaratadi. Bot konteyneri backend/admin sirlarini ko'rmaydi.

3. EC2 Security Group da `80` va `443` portlarni oching va ishga tushiring:

```
chmod +x deploy_aws.sh && ./deploy_aws.sh

```

## 2-usul: AWS App Runner / ECS Fargate

`Dockerfile` tayyor (`8000`-port, `/health` tekshiruvi bilan). GitHub repozitoriyangizni (`pythondevoloper/viero_ai`) AWS App Runner ga ulasangiz avtomatik build va deploy qiladi.

## 3-usul: AWS S3 Static Website (Eng arzon — Firebase bilan)

`dev_v1_ai.html` ichida Firebase Auth va Firestore allaqachon ulangani uchun uni S3 da ham yuritish mumkin:

```
chmod +x deploy_aws_s3.sh && ./deploy_aws_s3.sh sizning-bucket-nomingiz

```
## Admin panel: admin.viero.uz
Admin panel endi **faqat** `https://admin.viero.uz` da ochiladi. `viero.uz/#admin`, `?admin=1`, `/admin` kabi
eski havolalar avtomatik shu domenga yo'naltiriladi, asosiy domenda `/api/admin/*` umuman yo'q (404).

1. DNS: `viero.uz`, `www.viero.uz` va `admin.viero.uz` uchun A yozuvlari EC2 IP manzilini ko'rsatsin.
   Eng oson yo'l: domenni Cloudflare'ga ulab, uchala yozuvni ham "Proxied" qiling (bepul HTTPS). SSL rejimi: Full.
2. `./deploy_aws.sh` — har ishga tushishda kuchli `VIERO_SECRET_KEY`, `VIERO_BOT_SECRET` va `VIERO_ADMIN_PIN` ni tekshiradi, yetishmasa yaratadi.
   **Yangi admin paroli faqat yaratilganda ekranga chiqadi**, uni saqlab qo'ying (keyin `.env.aws` dan ko'rish/o'zgartirish mumkin).
   `certs/` ichida sertifikat bo'lmasa, skript vaqtinchalik self-signed sertifikat yaratadi; production uchun haqiqiy `fullchain.pem` va `privkey.pem` qo'ying.
3. EC2 Security Group'da faqat 80 (va 443) ochiq bo'lsin. 8000-port tashqariga ochilmaydi.
4. Cloudflare ishlatsangiz, `nginx_aws.conf` boshidagi `real_ip_header` sozlamasi Cloudflare IP laridan haqiqiy mijoz IP sini oladi.
5. Admin panelga kirish: `https://admin.viero.uz` → parolni kiriting. Sessiya 1 soat, 5 ta xato urinishdan keyin IP 5 daqiqaga bloklanadi.
6. AI modellari API provayderlari orqali ishlaydi. `.env.aws` ga provayder kalitlarini yozing:
   `ZAI_API_KEY`, `ORCAROUTER_API_KEY`, `CCODE_API_KEY`, `AXFORGE_API_KEY`, `REQUESTY_API_KEY`,
   `OPENCODE_API_KEY`, `DEEPSEEK_API_KEY`, `GROQ_API_KEY`, `NOVITA_API_KEY`; CLI ning Max/Ultra rejimlari uchun
   `VIERO_CLI_DEEPSEEK_API_KEY`, `VIERO_CLI_OPENCODE_API_KEY`, `VIERO_CLI_ORCAROUTER_API_KEY`,
   `VIERO_CLI_CCODE_API_KEY`, `VIERO_CLI_AXFORGE_API_KEY`.
   Batafsil: `README_MODEL.md`. Kalitlar to'liq bo'lmasa `/health` `degraded` qaytaradi; Ollama yoki GitHub tunnel ishlatilmaydi.

Frontend Firebase/S3'da, backend alohida bo'lsa: `dev_v1_ai.html` boshidagi `window.VIERO_API_BASE` qatorini oching
(masalan `https://api.viero.uz`) va backend `VIERO_ALLOWED_ORIGINS` ga frontend domenlarini qo'shing.

## Maxfiylik siyosati
`privacy.html` — `https://viero.uz/privacy` (yoki `/privacy.html`). Kirish oynasida unga havola bor.
Siyosat kodning haqiqiy ishlashiga mos yozilgan; xizmatda biror narsa o'zgarsa (yangi tashqi xizmat, yangi ma'lumot turi),
sahifani ham yangilang. Kompaniya nomi va rasmiy email bo'lsa, `privacy.html` oxiridagi izoh o'rniga qo'shing.

## Autentifikatsiya (Firebase)
Kirish endi haqiqiy: **Google** yoki **Email + parol** (email tasdiqlash majburiy, parolni tiklash bor).
Parollarni faqat Firebase saqlaydi (xeshlangan), biz ko'rmaymiz. Soxta "ism + email" bilan kirish olib tashlandi.

Firebase Console'da bir martalik sozlash (busiz email bilan kirish ishlamaydi):
1. Authentication → Sign-in method → **Email/Password** ni yoqing (Email link kerak emas). Google allaqachon yoqilgan bo'lishi kerak.
2. Authentication → Settings → **Authorized domains**: `viero.uz`, `www.viero.uz` qo'shing (`admin.viero.uz` kerak emas).
3. Authentication → Templates: tasdiqlash va parol tiklash xatlarining tilini/matnini sozlang (ixtiyoriy).
4. Qoidalarni yuklang: `firebase deploy --only firestore:rules` (bulutga faqat email tasdiqlangan egasi kira oladi).

Qurilma bog'lanishi: cookie/localStorage'da email emas, hisob identifikatoridan olingan xesh turadi.
Eski versiyada bog'langan qurilmalar birinchi kirishda avtomatik yangi tizimga o'tkaziladi.
