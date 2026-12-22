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
Har bir tarif va uning har bir sloti uchun **alohida API kalit** ishlatiladi. Pro, Max, Ultra,
CLI Max va CLI Ultra bir-birining kalitini ishlatmaydi; ular faqat `VIERO_<ROUTE>_<SLOT>_API_KEY`
qiymatlaridan foydalanadi. Standart yo'nalishida `ZAI_API_KEY`, `GROQ_API_KEY`,
`NOVITA_API_KEY`, `REQUESTY_API_KEY` faqat Standart uchun zaxira kalit bo'lib qoladi;
`VIERO_STANDART_<SLOT>_API_KEY` berilsa u ustun turadi.

## Tarif slotlari va alohida kalitlar (`.env.aws`)

| Yo'nalish | Slot | Provayder | Model | Kalit nomi |
|---|---|---|---|---|
| `standart` | 1 | Z.AI | `glm-4.7-flash` | `VIERO_STANDART_1_API_KEY` (yoki `ZAI_API_KEY`) |
| `standart` | 2 | Groq | `openai/gpt-oss-20b` | `VIERO_STANDART_2_API_KEY` (yoki `GROQ_API_KEY`) |
| `standart` | 3 | Novita | `qwen/qwen3.8-flash` | `VIERO_STANDART_3_API_KEY` (yoki `NOVITA_API_KEY`) |
| `standart` | 4 | Requesty | `google/gemma-4-31b-it` | `VIERO_STANDART_4_API_KEY` (yoki `REQUESTY_API_KEY`) |
| `pro` | 1 | OrcaRouter | `deepseek/deepseek-v4.1-flash-1214-free` | `VIERO_PRO_1_API_KEY` |
| `pro` | 2 | CCode | `deepseek-v4.1-flash-1214` | `VIERO_PRO_2_API_KEY` |
| `pro` | 3 | AxForge | `deepseek-v4.1-flash` | `VIERO_PRO_3_API_KEY` |
| `pro` | 4 | DeepSeek | `deepseek-flash` | `VIERO_PRO_4_API_KEY` |
| `pro` | 5 | OpenCode Zen | `deepseek-v4.1-flash` | `VIERO_PRO_5_API_KEY` |
| `max` | 1 | OrcaRouter | `deepseek/deepseek-v4.1-flash-1214-free` | `VIERO_MAX_1_API_KEY` |
| `max` | 2 | CCode | `deepseek-v4.1-flash-1214` | `VIERO_MAX_2_API_KEY` |
| `max` | 3 | AxForge | `deepseek-v4.1-flash` | `VIERO_MAX_3_API_KEY` |
| `max` | 4 | DeepSeek | `deepseek-flash` | `VIERO_MAX_4_API_KEY` |
| `max` | 5 | OpenCode Zen | `deepseek-v4.1-flash` | `VIERO_MAX_5_API_KEY` |
| `ultra` | 1 | DeepSeek | `deepseek-v4-pro` | `VIERO_ULTRA_1_API_KEY` |
| `ultra` | 2 | OrcaRouter | `deepseek/deepseek-v4-pro` | `VIERO_ULTRA_2_API_KEY` |
| `ultra` | 3 | OpenCode Zen | `qwen3.6-plus` | `VIERO_ULTRA_3_API_KEY` |
| `cli_max` | 1 | OrcaRouter | `deepseek/deepseek-v4.1-flash-1214-free` | `VIERO_CLI_MAX_1_API_KEY` |
| `cli_max` | 2 | CCode | `deepseek-v4.1-flash-1214` | `VIERO_CLI_MAX_2_API_KEY` |
| `cli_max` | 3 | AxForge | `deepseek-v4.1-flash` | `VIERO_CLI_MAX_3_API_KEY` |
| `cli_max` | 4 | DeepSeek | `deepseek-flash` | `VIERO_CLI_MAX_4_API_KEY` |
| `cli_max` | 5 | OpenCode Zen | `deepseek-v4.1-flash` | `VIERO_CLI_MAX_5_API_KEY` |
| `cli_ultra` | 1 | DeepSeek | `deepseek-v4-pro` | `VIERO_CLI_ULTRA_1_API_KEY` |
| `cli_ultra` | 2 | OrcaRouter | `deepseek/deepseek-v4-pro` | `VIERO_CLI_ULTRA_2_API_KEY` |
| `cli_ultra` | 3 | OpenCode Zen | `qwen3.6-plus` | `VIERO_CLI_ULTRA_3_API_KEY` |

## Provayder manzillari (`.env.aws`)

```env
ZAI_BASE_URL=https://api.z.ai/api/paas/v4
ORCAROUTER_BASE_URL=https://api.orcarouter.ai/v1
CCODE_BASE_URL=https://api.ccode.si/v1
AXFORGE_BASE_URL=https://api.axforge.ai/v1
REQUESTY_BASE_URL=https://router.requesty.ai/v1
OPENCODE_BASE_URL=https://opencode.ai/inference/openai/v1
DEEPSEEK_BASE_URL=https://api.deepseek.com
GROQ_BASE_URL=https://api.groq.com/openai/v1
NOVITA_BASE_URL=https://api.novita.ai/openai/v1
```

Kalitlar faqat serverda saqlanadi va API javobida qaytarilmaydi. Bo'sh kalitli slot o'tkazib
yuboriladi. Har bir slot uchun `MODEL` va `BASE_URL` ni ham alohida override qilish mumkin:
`VIERO_<ROUTE>_<SLOT>_{API_KEY,MODEL,BASE_URL}`.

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
