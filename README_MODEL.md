# Viero Dev — API modellari (3 bosqichli zaxira)

Viero Dev javoblari backend (`viero_backend.py`) orqali OpenAI-mos `/chat/completions` API
provayderlaridan olinadi. Ollama, GitHub Actions va Cloudflare tunnel ishlatilmaydi.
Har bir tarifda 3 ta slot bor: asosiy provayder ishlamasa, so'rov keyingi slotga o'tadi.

## Joriy standart yo'nalishlar

| Yo'nalish | 1-slot | 2-slot | 3-slot |
|---|---|---|---|
| `standart` | Requesty — `google/gemma-4-31b-it` (bepul) | Groq — `openai/gpt-oss-20b` | Novita — `qwen/qwen3.8-flash` |
| `max` | DeepSeek — `deepseek-flash` | OpenCode Zen — `deepseek-v4.1-flash` | Groq — `openai/gpt-oss-120b` |
| `ultra` | DeepSeek — `deepseek-v4-pro` | OpenCode Zen — `qwen3.6-plus` | Groq — `openai/gpt-oss-120b` |
| `cli_max` | DeepSeek — `deepseek-flash` (alohida kalit) | OpenCode Zen — `deepseek-v4.1-flash` (alohida kalit) | Novita — `deepseek/deepseek-v4.1-flash` |
| `cli_ultra` | DeepSeek — `deepseek-v4-pro` (alohida kalit) | OpenCode Zen — `qwen3.6-plus` (alohida kalit) | Novita — `deepseek/deepseek-v4.1-flash` |

`jadval.txt` dagi ba'zi eski model nomlari
(DeepSeek V4 Flash, Qwen3-8B, Qwen3.7 Plus, DeepSeek-V3.2) provayderlarning 2026-12-21 holatidagi
katalogida topilmadi. Shuning uchun yuqoridagi amaldagi modellar standart qilib qo'yilgan;
hisobingizda eski model mavjud bo'lsa, uni `VIERO_<ROUTE>_<SLOT>_MODEL` orqali almashtiring.

## Provayder kalitlari va manzillari (`.env.aws`)

```env
REQUESTY_API_KEY=
REQUESTY_BASE_URL=https://router.requesty.ai/v1
OPENCODE_API_KEY=
OPENCODE_BASE_URL=https://opencode.ai/inference/openai/v1
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
GROQ_API_KEY=
GROQ_BASE_URL=https://api.groq.com/openai/v1
NOVITA_API_KEY=
NOVITA_BASE_URL=https://api.novita.ai/openai/v1
```

Standart tarifning asosiy sloti Requesty ning bepul `google/gemma-4-31b-it` modelidan foydalanadi
(200 so'rov/kun, 20 so'rov/daqiqa). Kunlik limit tugasa yoki model olib tashlansa, keyingi slotlar
avtomatik ishlaydi.

Kalitlar faqat serverda saqlanadi va API javobida qaytarilmaydi. Bo'sh kalitli slot o'tkazib
yuboriladi.

## CLI uchun alohida kalitlar

`cli_max` va `cli_ultra` yo'nalishlarining 1/2-slotlari umumiy provayder kalitidan foydalanmaydi:

```env
VIERO_CLI_DEEPSEEK_API_KEY=
VIERO_CLI_OPENCODE_API_KEY=
VIERO_CLI_NOVITA_API_KEY=
```

- `VIERO_CLI_DEEPSEEK_API_KEY` va `VIERO_CLI_OPENCODE_API_KEY` bo'lmasa, tegishli CLI slotlari o'chirilgan hisoblanadi.
- `VIERO_CLI_NOVITA_API_KEY` bo'lmasa, 3-slot umumiy `NOVITA_API_KEY` dan foydalanadi.
- `VIERO_<ROUTE>_<SLOT>_API_KEY` slot override to'g'ridan-to'g'ri ishlaydi va CLI uchun alohida kalit talabini chetlab o'tadi.

## Slotni alohida sozlash

Har qanday slot uchun `VIERO_<ROUTE>_<SLOT>_{API_KEY,MODEL,BASE_URL}` ishlatiladi.
`ROUTE`: `STANDART`, `MAX`, `ULTRA`, `CLI_MAX`, `CLI_ULTRA`; `SLOT`: `1`, `2`, `3`.

```env
VIERO_STANDART_1_MODEL=deepseek-v4-flash
VIERO_ULTRA_2_MODEL=qwen3.7-plus
VIERO_MAX_3_BASE_URL=https://api.groq.com/openai/v1
```

Slot sozlamasi provayder umumiy `MODEL`/`BASE_URL`/`API_KEY` dan ustun turadi.

## Zaxira (fallback) va oqim

- Oddiy (streamsiz) so'rov barcha sozlangan slotlarni ketma-ket sinaydi.
- Oqimli (stream) so'rovda slot almashinuvi faqat **birinchi javob qismi kelguncha** mumkin. Matn boshlangandan keyin uzilish bo'lsa, mijozga xato yuboriladi.
- Hech bir slot sozlanmagan bo'lsa, API `503` va "Model API kalitlari sozlanmagan" xatosini qaytaradi; `VIERO_ALLOW_ANONYMOUS_GENERATE=0` bo'lganda anonim generatsiya yopiq.
- Token yechilgan (spend) so'rov muvaffaqiyatsiz bo'lsa, refund qilinadi.

## Health va monitoring

- `GET /health` barcha `standart`, `max`, `ultra` yo'nalishlarida kamida bitta kalit va DB mavjud bo'lsa `ok`, aks holda `degraded` qaytaradi. `api_routes` har bir yo'nalishdagi sozlangan slotlar sonini ko'rsatadi.
- `GET /api/models` mavjud modellar va yo'nalishlar holatini, `GET /api/tags` sozlangan slotlarni qaytaradi.

## CLI

Saytdan yuklanadigan `viero_cli.py` hamda `viero` paketi (`viero/llm_client.py`, `viero/cli.py`)
`/api/cli/chat` endpointidan foydalanadi. Ular litsenziya kaliti va qurilma ID sini yuboradi;
provayder kalitlari mijozga berilmaydi. Paket mijozi `~/.viero_license` yoki `VIERO_LICENSE_KEY`,
server manzili uchun `VIERO_API_URL` (standart `https://viero.uz`) ishlatadi.

## Eski tunnel/Ollama

`VIERO_USE_GITHUB_TUNNEL`, `OLLAMA_*`, `current_url*.txt`, `url_*.txt` va eski workflow endi
backend tomonidan o'qilmaydi. Ularni productionda yoqmang.
