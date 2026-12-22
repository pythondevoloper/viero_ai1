# Viero Dev — API modellari (3 bosqichli zaxira)

Viero Dev javoblari backend (`viero_backend.py`) orqali OpenAI-mos `/chat/completions` API
provayderlaridan olinadi. Ollama, GitHub Actions va Cloudflare tunnel ishlatilmaydi.
Har bir tarifda 3–5 ta slot bor: asosiy provayder ishlamasa, so'rov keyingi slotga o'tadi.

## Joriy standart yo'nalishlar

| Yo'nalish | 1-slot | 2-slot | 3-slot | Zaxira |
|---|---|---|---|---|
| `standart` (Neon 1.1) | Z.AI — `glm-4.7-flash` | Groq — `openai/gpt-oss-20b` | Novita — `qwen/qwen3.8-flash` | Requesty — `google/gemma-4-31b-it` |
| `pro` (Vortex 1.1) | OrcaRouter — `deepseek/deepseek-v4.1-flash-1214-free` | CCode — `deepseek-v4.1-flash-1214` | AxForge — `deepseek-v4.1-flash` | DeepSeek — `deepseek-flash`; OpenCode Zen — `deepseek-v4.1-flash` |
| `max` (Helium 1.1) | OrcaRouter — `deepseek/deepseek-v4.1-flash-1214-free` | CCode — `deepseek-v4.1-flash-1214` | AxForge — `deepseek-v4.1-flash` | DeepSeek — `deepseek-flash`; OpenCode Zen — `deepseek-v4.1-flash` |
| `ultra` (Astra 1.1) | DeepSeek — `deepseek-v4-pro` | OrcaRouter — `deepseek/deepseek-v4-pro` | OpenCode Zen — `qwen3.6-plus` | — |
| `cli_max` (Helium 1.1) | OrcaRouter — `deepseek/deepseek-v4.1-flash-1214-free` | CCode — `deepseek-v4.1-flash-1214` | AxForge — `deepseek-v4.1-flash` | DeepSeek — `deepseek-flash` (alohida kalit); OpenCode Zen — `deepseek-v4.1-flash` (alohida kalit) |
| `cli_ultra` (Astra 1.1) | DeepSeek — `deepseek-v4-pro` (alohida kalit) | OrcaRouter — `deepseek/deepseek-v4-pro` | OpenCode Zen — `qwen3.6-plus` (alohida kalit) | — |

Saytdagi model nomlari: Standart — Neon 1.1, Pro — Vortex 1.1, Max — Helium 1.1, Ultra — Astra 1.1.
Pro, Max va CLI Max bir xil `deepseek-v4.1-flash` provayderlaridan foydalanadi; har bir yo'nalish
uchun alohida kalit kerak bo'lsa `VIERO_PRO_1_API_KEY`, `VIERO_MAX_1_API_KEY`,
`VIERO_CLI_MAX_1_API_KEY` kabi slot override'lardan foydalaning. Yangi provayder kalitlari
qo'shilmaguncha `pro`/`max`/`ultra` yo'nalishlari mavjud DeepSeek/OpenCode zaxirasiga tushadi.

## Provayder kalitlari va manzillari (`.env.aws`)

```env
ZAI_API_KEY=
ZAI_BASE_URL=https://api.z.ai/api/paas/v4
ORCAROUTER_API_KEY=
ORCAROUTER_BASE_URL=https://api.orcarouter.ai/v1
CCODE_API_KEY=
CCODE_BASE_URL=https://api.ccode.si/v1
AXFORGE_API_KEY=
AXFORGE_BASE_URL=https://api.axforge.ai/v1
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

Kalitlar faqat serverda saqlanadi va API javobida qaytarilmaydi. Bo'sh kalitli slot o'tkazib
yuboriladi.

## CLI uchun alohida kalitlar

`cli_max` va `cli_ultra` yo'nalishlarining DeepSeek/OpenCode slotlari umumiy provayder kalitidan
foydalanmaydi:

```env
VIERO_CLI_DEEPSEEK_API_KEY=
VIERO_CLI_OPENCODE_API_KEY=
VIERO_CLI_ORCAROUTER_API_KEY=
VIERO_CLI_CCODE_API_KEY=
VIERO_CLI_AXFORGE_API_KEY=
```

- `VIERO_CLI_DEEPSEEK_API_KEY` va `VIERO_CLI_OPENCODE_API_KEY` bo'lmasa, tegishli CLI slotlari o'chirilgan hisoblanadi.
- `VIERO_CLI_ORCAROUTER_API_KEY`, `VIERO_CLI_CCODE_API_KEY`, `VIERO_CLI_AXFORGE_API_KEY` bo'lmasa, tegishli slot umumiy provayder kalitidan foydalanadi.
- `VIERO_<ROUTE>_<SLOT>_API_KEY` slot override to'g'ridan-to'g'ri ishlaydi va CLI uchun alohida kalit talabini chetlab o'tadi.

## Slotni alohida sozlash

Har qanday slot uchun `VIERO_<ROUTE>_<SLOT>_{API_KEY,MODEL,BASE_URL}` ishlatiladi.
`ROUTE`: `STANDART`, `PRO`, `MAX`, `ULTRA`, `CLI_MAX`, `CLI_ULTRA`; `SLOT`: `1`–`5`.

```env
VIERO_STANDART_1_MODEL=glm-4.7-flash
VIERO_ULTRA_2_MODEL=deepseek/deepseek-v4-pro
VIERO_PRO_1_API_KEY=
VIERO_MAX_3_BASE_URL=https://api.axforge.ai/v1
```

Slot sozlamasi provayder umumiy `MODEL`/`BASE_URL`/`API_KEY` dan ustun turadi.

## Zaxira (fallback) va oqim

- Oddiy (streamsiz) so'rov barcha sozlangan slotlarni ketma-ket sinaydi.
- Oqimli (stream) so'rovda slot almashinuvi faqat **birinchi javob qismi kelguncha** mumkin. Matn boshlangandan keyin uzilish bo'lsa, mijozga xato yuboriladi.
- Hech bir slot sozlanmagan bo'lsa, API `503` va "Model API kalitlari sozlanmagan" xatosini qaytaradi; `VIERO_ALLOW_ANONYMOUS_GENERATE=0` bo'lganda anonim generatsiya yopiq.
- Token yechilgan (spend) so'rov muvaffaqiyatsiz bo'lsa, refund qilinadi.

## Health va monitoring

- `GET /health` barcha `standart`, `pro`, `max`, `ultra` yo'nalishlarida kamida bitta kalit va DB mavjud bo'lsa `ok`, aks holda `degraded` qaytaradi. `api_routes` har bir yo'nalishdagi sozlangan slotlar sonini ko'rsatadi.
- `GET /api/models` mavjud modellar va yo'nalishlar holatini, `GET /api/tags` sozlangan slotlarni qaytaradi.

## CLI

Saytdan yuklanadigan `viero_cli.py` hamda `viero` paketi (`viero/llm_client.py`, `viero/cli.py`)
`/api/cli/chat` endpointidan foydalanadi. Ular litsenziya kaliti va qurilma ID sini yuboradi;
provayder kalitlari mijozga berilmaydi. Paket mijozi `~/.viero_license` yoki `VIERO_LICENSE_KEY`,
server manzili uchun `VIERO_API_URL` (standart `https://viero.uz`) ishlatadi.

## Eski tunnel/Ollama

`VIERO_USE_GITHUB_TUNNEL`, `OLLAMA_*`, `current_url*.txt`, `url_*.txt` va eski workflow endi
backend tomonidan o'qilmaydi. Ularni productionda yoqmang.
