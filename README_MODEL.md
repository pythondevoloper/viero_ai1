# Viero Dev — jonli AI model (tekin, GitHub Actions)

Viero Dev `qwen2.5-coder:7b` (Ollama) modelidan javob oladi. Model GitHub Actions'da ishlaydi va
har ~5 soat 15 daqiqada o'zini qayta ishga tushiradi. Model ishlamasa, sayt avtomatik ravishda
eski lokal bilimlar bazasiga (`inferResponse`) qaytadi.

## Ishga tushirish
1. Model uchun **alohida public repo** oching (masalan `viero-model`) va ichiga qo'ying:
   `.github/workflows/viero-model.yml`, `.github/scripts/viero_serve.sh`, `current_url.txt`.
2. Repo → Settings → Actions → General → Workflow permissions → **Read and write permissions**.
3. Actions → **Viero Dev model server** → **Run workflow**.
4. 5–10 daqiqadan keyin (birinchi marta model yuklanadi) `current_url.txt` da `https://....trycloudflare.com` paydo bo'ladi.
5. `dev_v1_ai.html` va `viero_ai_studio.html` ichida `VIERO_LLM.owner` / `VIERO_LLM.repo` ni shu repoga moslang.

## Model: qwen2.5-coder:7b haqida
- Kod yozish uchun 3B modeldan ancha yaxshi, lekin GitHub runner'ida **GPU yo'q**: tezlik taxminan 2–5 token/soniya.
- Birinchi javob uchun model RAM'ga yuklanishi kerak; workflow buni oldindan qiladi (`warm_up`), manzil tayyor bo'lgach yoziladi.
- Bir vaqtda bitta so'rov bajariladi (`OLLAMA_NUM_PARALLEL=1`), qolganlari navbatda turadi. Ko'p foydalanuvchi uchun yetarli emas.
- Modelni almashtirish: workflow'dagi `MODEL` va HTML'dagi `VIERO_LLM.model` bir xil bo'lsin.

## Barqarorlik
- `viero_serve.sh` har 60 soniyada Ollama va tunnelni tekshiradi, o'lgan bo'lsa qayta ko'taradi va yangi manzilni yozadi.
- CORS faqat `viero.uz` va `www.viero.uz` (workflow'dagi `OLLAMA_ORIGINS`) uchun ochiq. Boshqa domenda ishlatsangiz, shuni o'zgartiring.

## Muhim cheklovlar
- Tunnel manzili parolsiz: manzilni bilgan odam modeldan to'g'ridan-to'g'ri foydalana oladi (CORS faqat brauzerlarni cheklaydi).
- `current_url.txt` har 5 soatda commit bo'ladi; shuning uchun asosiy loyihadan ALOHIDA repo ishlating.
- GitHub shartlari Actions'ni doimiy server qilib ishlatishni cheklaydi — asosiy hisobda emas, sinab ko'ring.
- Sayt hosting provayderi CSP sarlavhalarini alohida qo'ysa, `connect-src` ga `https://*.trycloudflare.com` va `https://api.github.com` qo'shing.
- `viero_llm_client.py` — eski to'g'ridan-to'g'ri tunnel klienti; xavfsizlik uchun standart holatda o'chirilgan. Saytdan yuklanadigan `viero_cli.py` backend litsenziyasi orqali ishlaydi. Faqat operator ruxsati bilan `VIERO_ALLOW_DIRECT_TUNNEL=1` yoki `VIERO_MODEL_URL` o'rnatilganda ishlaydi.
