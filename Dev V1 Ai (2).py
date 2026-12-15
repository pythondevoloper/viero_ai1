#!/usr/bin/env python3
"""
Dev v1 AI Model — 100% Local Causal Transformer (NumPy Only, No API Keys)
========================================================================
A self-contained, trainable generative AI model built from scratch in Python
and NumPy. Runs completely offline with zero external API keys or cloud calls.
Includes built-in knowledge of Backend, Frontend, Python, DevOps, Security,
and Uzbek language.

Quickstart:
    python3 "Dev V1 Ai (2).py" --demo
    python3 "Dev V1 Ai (2).py" --train --steps 1200
    python3 "Dev V1 Ai (2).py" --prompt "Backend nima?"
    python3 "Dev V1 Ai (2).py" --chat
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
import numpy as np


STARTER_CORPUS = """
User: Hello
DevV1: Hello! I am Dev v1, a local AI model running offline with no API keys.
User: Hi
DevV1: Hi there! Ask me anything about Backend, Frontend, Python, or Uzbek.
User: Who are you?
DevV1: I am Dev v1, a lightweight Causal Transformer trained locally in pure Python and NumPy.
User: Do you use API keys?
DevV1: No. I run 100% locally using NumPy weights stored on disk.
User: What is your version?
DevV1: My current version is Dev v1.2 (Backend + Frontend + Python + DevOps + Uzbek).
User: How do you work?
DevV1: I use a multi-head causal self-attention Transformer with LayerNorm, GELU, and AdamW.

User: What is backend?
DevV1: Backend is the server-side logic that handles APIs, databases, authentication, and business rules.
User: What languages are used in backend?
DevV1: Popular backend languages include Python (FastAPI, Django), Node.js (Express), Go, Java, and Rust.
User: What is FastAPI?
DevV1: FastAPI is a fast, modern Python web framework for building APIs with automatic OpenAPI docs and type hints.
User: What is Django?
DevV1: Django is a batteries-included Python backend framework with ORM, admin panel, auth, and migrations.
User: What is Node.js?
DevV1: Node.js is a JavaScript runtime built on V8 that lets you run backend servers and APIs outside the browser.
User: What is a REST API?
DevV1: A REST API lets frontend and backend exchange JSON data over HTTP methods like GET, POST, PUT, PATCH, and DELETE.
User: What is GraphQL?
DevV1: GraphQL is a query language for APIs where the client requests the exact fields it needs in a single endpoint.
User: What is WebSocket?
DevV1: WebSocket provides full-duplex, real-time communication between client and server over a persistent connection.
User: Explain HTTP status codes
DevV1: 200 OK, 201 Created, 400 Bad Request, 401 Unauthorized, 403 Forbidden, 404 Not Found, 429 Too Many Requests, 500 Server Error.
User: SQL vs NoSQL?
DevV1: SQL databases like PostgreSQL use structured tables and ACID transactions; NoSQL like MongoDB stores flexible JSON-like documents.
User: What is PostgreSQL?
DevV1: PostgreSQL is a powerful open-source relational database supporting ACID, JSONB, indexing, and complex SQL queries.
User: What is a database index?
DevV1: A database index is a data structure (usually B-tree) that speeds up SELECT queries at the cost of extra disk space and slower writes.
User: What is JWT authentication?
DevV1: JWT (JSON Web Token) is a signed token (header.payload.signature) used to verify user identity across stateless API requests.
User: Session vs JWT?
DevV1: Sessions store state on the server (e.g. Redis) and are easy to revoke; JWTs are stateless and self-contained on the client.
User: What is OAuth2?
DevV1: OAuth2 is an authorization framework that lets users grant third-party apps limited access without sharing passwords.
User: What is Docker used for?
DevV1: Docker packages your app and its dependencies into a portable container that runs identically across environments.
User: What is Docker Compose?
DevV1: Docker Compose defines and runs multi-container apps (e.g. backend, PostgreSQL, Redis) using a docker-compose.yml file.
User: What is Redis?
DevV1: Redis is an in-memory key-value store used in backend systems for fast caching, sessions, rate limiting, and queues.
User: What is Nginx?
DevV1: Nginx is a high-performance web server and reverse proxy used for load balancing, SSL termination, and serving static files.
User: What is CI/CD?
DevV1: CI/CD automates testing, building, and deploying code changes using tools like GitHub Actions or GitLab CI.
User: Monolith vs Microservices?
DevV1: A monolith is a single deployable unit (simpler to start); microservices split features into independent services (easier to scale teams).
User: How to secure a backend API?
DevV1: Use HTTPS, hash passwords with bcrypt or argon2, validate inputs, use parameterized SQL queries, rate limiting, and strict CORS.

User: What is frontend?
DevV1: Frontend is the user-facing part of a web app built with HTML, CSS, and JavaScript that runs in the browser.
User: What is HTML?
DevV1: HTML (HyperText Markup Language) defines the structure and semantic elements (header, main, nav, form) of a web page.
User: What is CSS?
DevV1: CSS styles the layout, colors, typography, and responsive behavior using Flexbox, Grid, and media queries.
User: Flexbox vs CSS Grid?
DevV1: Flexbox is ideal for 1D layouts (a row or column); CSS Grid is best for 2D layouts with rows and columns together.
User: What is Tailwind CSS?
DevV1: Tailwind CSS is a utility-first CSS framework for rapidly building custom UIs directly in HTML or JSX classes.
User: What is JavaScript?
DevV1: JavaScript adds interactivity, DOM manipulation, event handling, and async API calls with fetch() or async/await.
User: What is async/await in JavaScript?
DevV1: async/await is syntax built on Promises that lets you write asynchronous code in a clean, readable, synchronous-looking style.
User: What is the DOM?
DevV1: The DOM (Document Object Model) is the browser's tree representation of HTML elements that JavaScript can read and update.
User: What is React?
DevV1: React is a component-based frontend library using JSX, props, state, and hooks like useState, useEffect, and useMemo.
User: What is useState in React?
DevV1: useState is a React hook that lets functional components store and update local state, triggering re-renders on change.
User: What is useEffect in React?
DevV1: useEffect runs side effects in React components, such as fetching API data, setting timers, or subscribing to events.
User: What is Next.js?
DevV1: Next.js is a React framework supporting server-side rendering (SSR), static generation (SSG), routing, and API routes.
User: What is TypeScript?
DevV1: TypeScript is JavaScript with static types, helping catch frontend and backend bugs at compile time before runtime.
User: How does frontend talk to backend?
DevV1: Frontend sends HTTP requests (fetch or axios) to backend REST or GraphQL endpoints and renders the JSON response.
User: What is CORS?
DevV1: CORS (Cross-Origin Resource Sharing) is a browser security mechanism controlling which origins can call a backend API.
User: What is responsive design?
DevV1: Responsive design uses CSS media queries, flexible grids, and relative units so UI adapts to mobile, tablet, and desktop.
User: LocalStorage vs Cookies?
DevV1: LocalStorage holds larger client data with no expiry; Cookies are smaller, sent with HTTP requests, and support HttpOnly security.

User: What is Git?
DevV1: Git is a distributed version control system for tracking code changes, branching, merging, and collaborating via GitHub.
User: What is Big O notation?
DevV1: Big O describes how an algorithm's time or space grows with input size, such as O(1), O(log n), O(n), or O(n log n).

User: Salom
DevV1: Salom! Men Dev v1 mahalliy AI modeliman. API kalitlarisiz, to'liq oflayn ishlayman.
User: Assalomu alaykum
DevV1: Va alaykum assalom! Backend, frontend, Python va dasturlash bo'yicha savollaringizga yordam berishga tayyorman.
User: Qalesan?
DevV1: Yaxshiman, rahmat! Sizga qanday dasturlash yoki texnik savol bo'yicha yordam bera olaman?
User: Sen kimsan?
DevV1: Men Dev v1 modeliman. Python va NumPy da noldan yozilgan mahalliy Transformer AI man, internetsiz ishlayman.
User: API kalit kerakmi?
DevV1: Yo'q, menga hech qanday API kalit yoki internet kerak emas. Barcha og'irliklar diskingizda saqlanadi.
User: Qanday ishlaysan?
DevV1: Men Causal Transformer arxitekturasi asosida ishlayman: matnni tokenlarga bo'lib, attention mexanizmi orqali javob tuzaman.
User: Backend nima?
DevV1: Backend bu server tomoni bo'lib, ma'lumotlar bazasi, API, avtorizatsiya, xavfsizlik va asosiy biznes mantiqni boshqaradi.
User: Backend uchun qaysi texnologiyalar ishlatiladi?
DevV1: Backendda Python (FastAPI, Django), Node.js (Express), Go, PostgreSQL, Redis, Nginx va Docker keng qo'llaniladi.
User: FastAPI nima?
DevV1: FastAPI bu Python uchun juda tezkor va zamonaviy veb-freymvork bo'lib, avtomatik Swagger/OpenAPI hujjat yaratadi.
User: Django nima?
DevV1: Django bu tayyor ORM, admin panel, avtorizatsiya va xavfsizlik vositalariga ega kuchli Python backend freymvorki.
User: Frontend nima?
DevV1: Frontend bu foydalanuvchi brauzerda ko'radigan va bosadigan interfeys qismi: HTML, CSS, JavaScript, TypeScript va React.
User: Backend va frontend farqi nima?
DevV1: Frontend brauzerda ko'rinadigan dizayn va tugmalarni boshqaradi, backend esa serverda ma'lumot, hisob-kitob va xavfsizlikni ta'minlaydi.
User: API nima?
DevV1: API bu frontend va backend o'rtasida JSON ma'lumot almashish uchun xizmat qiladigan ko'prikdir.
User: REST API nima?
DevV1: REST API HTTP metodlari (GET, POST, PUT, PATCH, DELETE) orqali server bilan ma'lumot almashish standartidir.
User: HTTP status kodlar nima?
DevV1: 200 - muvaffaqiyatli, 201 - yaratildi, 400 - noto'g'ri so'rov, 401 - ruxsatsiz, 404 - topilmadi, 500 - server xatosi.
User: HTML nima?
DevV1: HTML veb-sahifaning tuzilishi va semantik elementlarini (header, nav, main, tugma, forma) yaratadi.
User: CSS nima?
DevV1: CSS veb-sahifaga rang, shrift, joylashuv (Flexbox, Grid) va moslashuvchan (responsive) dizayn beradi.
User: Flexbox va Grid farqi nima?
DevV1: Flexbox elementlarni bir o'qda (qator yoki ustun) joylashtiradi, CSS Grid esa bir vaqtda ham qator, ham ustun bilan 2D panjara quradi.
User: Tailwind CSS nima?
DevV1: Tailwind CSS bu tayyor utility klasslar orqali HTML ichida tez va chiroyli dizayn yozish imkonini beruvchi CSS freymvork.
User: JavaScript nima?
DevV1: JavaScript sahifani jonlantiradi, DOM bilan ishlaydi, tugma bosilishini boshqaradi va fetch() orqali backend API ga so'rov yuboradi.
User: TypeScript nima?
DevV1: TypeScript bu JavaScript ning qat'iy tiplar (static types) qo'shilgan ko'rinishi bo'lib, xatolarni kod ishga tushmasdan oldin topadi.
User: React nima?
DevV1: React bu komponentlarga asoslangan zamonaviy frontend kutubxonasi bo'lib, JSX, props va hooklar (useState, useEffect) bilan ishlaydi.
User: useState va useEffect nima?
DevV1: useState komponent ichida holat (state) saqlaydi, useEffect esa API dan ma'lumot olish kabi yon ta'sirlarni bajaradi.
User: Next.js nima?
DevV1: Next.js bu React asosidagi freymvork bo'lib, SSR (server-side rendering), SEO va tez yuklanadigan sahifalar yaratadi.
User: Ma'lumotlar bazasi nima?
DevV1: Ma'lumotlar bazasi (PostgreSQL, MySQL, MongoDB) foydalanuvchi va ilova ma'lumotlarini tizimli saqlaydigan dasturdir.
User: SQL va NoSQL farqi nima?
DevV1: SQL (PostgreSQL, MySQL) qat'iy jadvallar va bog'lanishlar bilan ishlaydi; NoSQL (MongoDB) esa moslashuvchan JSON hujjatlar saqlaydi.
User: SQL indeks nima?
DevV1: Indeks ma'lumotlar bazasida qidiruvni (SELECT) keskin tezlashtiruvchi maxsus tuzilma, lekin yozishni biroz sekinlashtiradi.
User: Redis nima?
DevV1: Redis tezkor operativ xotirada (in-memory) ishlovchi baza bo'lib, kesh (cache), sessiya va navbatlar uchun ishlatiladi.
User: JWT nima?
DevV1: JWT bu foydalanuvchini tizimga kirganini tasdiqlash uchun backend tomonidan imzolanib beriladigan xavfsiz token.
User: CORS nima?
DevV1: CORS bu brauzer xavfsizlik qoidasi bo'lib, qaysi domenlardagi frontend backend API ga murojaat qila olishini belgilaydi.
User: Docker nima?
DevV1: Docker ilova va uning barcha kutubxonalarini bitta konteynerga joylab, istalgan kompyuter va serverda bir xil ishlashini ta'minlaydi.
User: Git va GitHub nima?
DevV1: Git kod versiyalarini boshqarish tizimi, GitHub esa Git loyihalarini saqlash va jamoa bo'lib ishlash uchun bulutli platformadir.
User: Python nima uchun kerak?
DevV1: Python soddaligi va boy kutubxonalari tufayli backend (FastAPI, Django), AI/ML, avtomatlashtirish va ma'lumotlar tahlilida keng qo'llaniladi.
User: Python virtual environment nima?
DevV1: venv har bir Python loyihasi uchun kutubxonalarni alohida izolyatsiya qilib saqlaydigan muhitdir.
User: Algoritm va Big O nima?
DevV1: Big O algoritmning ma'lumot hajmi oshgan sari qancha vaqt yoki xotira sarflashini (masalan O(1), O(log n), O(n)) ko'rsatadi.
User: Xavfsizlik uchun nimalar muhim?
DevV1: Parollarni bcrypt/argon2 bilan xeshlash, HTTPS ishlatish, SQL injection dan himoyalanish va foydalanuvchi kiritgan ma'lumotni tekshirish kerak.
User: O'zingni qanday o'qitish mumkin?
DevV1: O'z matn faylingizni --data fayl.txt --train buyrug'i bilan berib meni qayta o'qitishingiz mumkin.
User: System design nima?
DevV1: System design bu katta yuklamali tizimlarni (load balancer, cache, database sharding, message queue) barqaror va tezkor qilib loyihalashdir.
User: Load balancer nima?
DevV1: Load balancer kiruvchi trafikni bir nechta serverlar orasida teng taqsimlab, bitta server qulab tushishining oldini oladi.
User: Microservices va Monolith farqi nima?
DevV1: Monolith bitta yaxlit ilova bo'lib boshlash oson; Microservices esa ilovani mustaqil servislarga bo'lib, katta jamoalarda miqyoslashni (scaling) yengillashtiradi.
User: Kafka va RabbitMQ nima uchun kerak?
DevV1: Ular xabarlar navbati (message queue) bo'lib, servislar o'rtasida asinxron ma'lumot almashish va yuklamani tekislash uchun ishlatiladi.
User: Kubernetes nima?
DevV1: Kubernetes (K8s) Docker konteynerlarini avtomatik joylashtirish, kengaytirish (auto-scaling) va boshqarish tizimidir.
User: Linuxda asosiy buyruqlar qaysilar?
DevV1: ls, cd, pwd, cat, grep, chmod, ps aux, top, systemctl, ssh va df -h eng ko'p ishlatiladigan Linux terminal buyruqlaridir.
User: Python decorator nima?
DevV1: Decorator bu funksiyaning kodini o'zgartirmasdan unga qo'shimcha imkoniyat (masalan logging, cache, auth tekshiruvi) qo'shadigan funksiya.
User: Python async va await nima?
DevV1: async/await I/O operatsiyalarni (API so'rovlar, DB) bloklamasdan parallel bajarish uchun ishlatiladi va FastAPI da unumdorlikni keskin oshiradi.
User: Pydantic nima?
DevV1: Pydantic Python da ma'lumot tiplarini tekshirish va JSON ni validatsiya qilish kutubxonasi bo'lib, FastAPI ning asosidir.
User: SQLAlchemy nima?
DevV1: SQLAlchemy Python uchun kuchli ORM bo'lib, SQL jadvallarini Python klasslari ko'rinishida boshqarish imkonini beradi.
User: ACID nima?
DevV1: ACID (Atomicity, Consistency, Isolation, Durability) ma'lumotlar bazasi tranzaksiyalarining ishonchliligini kafolatlaydigan 4 ta tamoyildir.
User: CAP teoremasi nima?
DevV1: CAP teoremasiga ko'ra taqsimlangan tizim bir vaqtda Consistency, Availability va Partition Tolerance dan ko'pi bilan ikkitasini kafolatlay oladi.
User: XSS va CSRF hujumlari nima?
DevV1: XSS sahifaga zararli JavaScript kiritishdir (CSP va sanitizatsiya bilan himoyalanadi); CSRF esa foydalanuvchi nomidan ruxsatsiz so'rov yuborishdir.
User: SQL injection dan qanday himoyalaniladi?
DevV1: Hech qachon foydalanuvchi kiritgan matnni SQL ga to'g'ridan-to'g'ri qo'shmang, doimo parameterized queries yoki ORM dan foydalaning.
User: Transformer arxitekturasi qanday ishlaydi?
DevV1: Transformer matnni tokenlarga bo'lib, Self-Attention orqali so'zlar orasidagi bog'liqlikni hisoblaydi va keyingi tokenni bashorat qiladi.
User: RAG nima?
DevV1: RAG (Retrieval-Augmented Generation) modelga tashqi hujjatlar bazasidan kerakli kontekstni topib berib, aniqroq javob olish usulidir.
User: Fine-tuning nima?
DevV1: Fine-tuning bu tayyor o'qitilgan modelni maxsus soha yoki sizning shaxsiy ma'lumotlaringiz asosida qo'shimcha o'qitishdir.
User: Clean code tamoyillari nima?
DevV1: Tushunarli nomlash, kichik va bitta vazifali funksiyalar (SRP), DRY (kodni takrorlamaslik) va test yozish clean code asosidir.
User: What is RAG in AI?
DevV1: RAG (Retrieval-Augmented Generation) retrieves relevant documents from a vector store and injects them into the prompt for grounded answers.
User: What is Kubernetes?
DevV1: Kubernetes orchestrates Docker containers across clusters with automated scaling, self-healing, and rolling deployments.

User: Rahmat
DevV1: Arzimaydi! Yana savollaringiz bo'lsa bemalol so'rang.
User: Xayr
DevV1: Xayr! Mahalliy modelingiz xavfsiz saqlandi. Omad!
""".strip()


class WordTokenizer:
    """Zero-dependency UTF-8 word + punctuation tokenizer with <unk> fallback."""

    UNK_TOKEN = "<unk>"
    _TOKEN_RE = re.compile(r"[A-Za-z0-9_']+|[^\w\s]|\s+", re.UNICODE)

    def __init__(self, text: str | None = None, vocab: list[str] | None = None):
        if vocab is not None:
            self.tokens = list(vocab)
        elif text is not None:
            unique_tokens = sorted(set(self._split(text)))
            self.tokens = [self.UNK_TOKEN] + [t for t in unique_tokens if t != self.UNK_TOKEN]
        else:
            raise ValueError("Provide either `text` or `vocab` to initialize WordTokenizer.")
        self.stoi = {tok: i for i, tok in enumerate(self.tokens)}
        self.itos = {i: tok for i, tok in enumerate(self.tokens)}
        self.unk_id = self.stoi.get(self.UNK_TOKEN, 0)
        self.vocab_size = len(self.tokens)

    @classmethod
    def _split(cls, text: str) -> list[str]:
        return cls._TOKEN_RE.findall(text)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(tok, self.unk_id) for tok in self._split(text)]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids if i in self.itos and self.itos[i] != self.UNK_TOKEN)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"vocab": self.tokens}, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "WordTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(vocab=data["vocab"])


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))


def gelu_backward(x: np.ndarray, grad_out: np.ndarray) -> np.ndarray:
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * np.power(x, 3))
    t = np.tanh(u)
    du_dx = c * (1.0 + 3.0 * 0.044715 * np.power(x, 2))
    dgelu = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du_dx
    return grad_out * dgelu


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def layer_norm_forward(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> tuple[np.ndarray, tuple]:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = (x - mean) * inv_std
    out = gamma * x_hat + beta
    return out, (x_hat, inv_std, gamma)


def layer_norm_backward(
    grad_out: np.ndarray, cache: tuple
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_hat, inv_std, gamma = cache
    d_gamma = np.sum(grad_out * x_hat, axis=(0, 1))
    d_beta = np.sum(grad_out, axis=(0, 1))
    dx_hat = grad_out * gamma
    d_dim = x_hat.shape[-1]
    dx = (
        (1.0 / d_dim)
        * inv_std
        * (
            d_dim * dx_hat
            - np.sum(dx_hat, axis=-1, keepdims=True)
            - x_hat * np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
        )
    )
    return dx, d_gamma, d_beta


class DevV1Model:
    """
    Dev v1: Compact Causal Transformer Language Model in pure NumPy.
    Supports training (AdamW), optional validation loss tracking,
    saving/loading, and autoregressive generation.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        context_len: int = 48,
        seed: int = 42,
    ):
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.config = {
            "vocab_size": int(vocab_size),
            "d_model": int(d_model),
            "n_heads": int(n_heads),
            "n_layers": int(n_layers),
            "context_len": int(context_len),
        }
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_layers = n_layers
        self.context_len = context_len
        self.causal_mask = np.triu(np.full((context_len, context_len), -1e9, dtype=np.float32), k=1)

        rng = np.random.default_rng(seed)
        scale = 0.02

        self.params: dict[str, np.ndarray] = {
            "tok_emb": rng.normal(0.0, scale, (vocab_size, d_model)).astype(np.float32),
            "pos_emb": rng.normal(0.0, scale, (context_len, d_model)).astype(np.float32),
            "ln_f_g": np.ones((d_model,), dtype=np.float32),
            "ln_f_b": np.zeros((d_model,), dtype=np.float32),
            "lm_head": rng.normal(0.0, scale, (d_model, vocab_size)).astype(np.float32),
        }

        ff_dim = 4 * d_model
        for l in range(n_layers):
            p = f"l{l}_"
            self.params[p + "ln1_g"] = np.ones((d_model,), dtype=np.float32)
            self.params[p + "ln1_b"] = np.zeros((d_model,), dtype=np.float32)
            self.params[p + "wq"] = rng.normal(0.0, scale, (d_model, d_model)).astype(np.float32)
            self.params[p + "wk"] = rng.normal(0.0, scale, (d_model, d_model)).astype(np.float32)
            self.params[p + "wv"] = rng.normal(0.0, scale, (d_model, d_model)).astype(np.float32)
            self.params[p + "wo"] = rng.normal(0.0, scale, (d_model, d_model)).astype(np.float32)

            self.params[p + "ln2_g"] = np.ones((d_model,), dtype=np.float32)
            self.params[p + "ln2_b"] = np.zeros((d_model,), dtype=np.float32)
            self.params[p + "w1"] = rng.normal(0.0, scale, (d_model, ff_dim)).astype(np.float32)
            self.params[p + "b1"] = np.zeros((ff_dim,), dtype=np.float32)
            self.params[p + "w2"] = rng.normal(0.0, scale, (ff_dim, d_model)).astype(np.float32)
            self.params[p + "b2"] = np.zeros((d_model,), dtype=np.float32)

        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step_count = 0

    def num_parameters(self) -> int:
        return sum(p.size for p in self.params.values())

    def forward(
        self, idx: np.ndarray, targets: np.ndarray | None = None
    ) -> tuple[np.ndarray, float | None, dict]:
        B, T = idx.shape
        if T > self.context_len:
            raise ValueError(f"Sequence length {T} exceeds context_len {self.context_len}")

        tok = self.params["tok_emb"][idx]
        pos = self.params["pos_emb"][:T][None, :, :]
        x = tok + pos

        causal_mask = self.causal_mask[:T, :T]
        layer_caches = []

        for l in range(self.n_layers):
            p = f"l{l}_"
            x_ln1, ln1_cache = layer_norm_forward(x, self.params[p + "ln1_g"], self.params[p + "ln1_b"])

            q = x_ln1 @ self.params[p + "wq"]
            k = x_ln1 @ self.params[p + "wk"]
            v = x_ln1 @ self.params[p + "wv"]

            qh = q.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            kh = k.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            vh = v.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

            scores = (qh @ kh.transpose(0, 1, 3, 2)) / np.sqrt(self.head_dim)
            scores = scores + causal_mask[None, None, :, :]
            attn = softmax(scores, axis=-1)

            ctx = (attn @ vh).transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            attn_out = ctx @ self.params[p + "wo"]
            x_res1 = x + attn_out

            x_ln2, ln2_cache = layer_norm_forward(x_res1, self.params[p + "ln2_g"], self.params[p + "ln2_b"])
            ff_pre = x_ln2 @ self.params[p + "w1"] + self.params[p + "b1"]
            ff_act = gelu(ff_pre)
            ff_out = ff_act @ self.params[p + "w2"] + self.params[p + "b2"]
            x = x_res1 + ff_out

            layer_caches.append(
                {
                    "x_ln1": x_ln1,
                    "ln1_cache": ln1_cache,
                    "qh": qh,
                    "kh": kh,
                    "vh": vh,
                    "attn": attn,
                    "ctx": ctx,
                    "x_ln2": x_ln2,
                    "ln2_cache": ln2_cache,
                    "ff_pre": ff_pre,
                    "ff_act": ff_act,
                }
            )

        x_final, lnf_cache = layer_norm_forward(x, self.params["ln_f_g"], self.params["ln_f_b"])
        logits = x_final @ self.params["lm_head"]

        loss = None
        probs = None
        if targets is not None:
            probs = softmax(logits, axis=-1)
            flat_probs = probs.reshape(-1, self.vocab_size)
            flat_targets = targets.reshape(-1)
            nll = -np.log(np.clip(flat_probs[np.arange(flat_targets.size), flat_targets], 1e-9, 1.0))
            loss = float(np.mean(nll))

        cache = {
            "idx": idx,
            "targets": targets,
            "x_final": x_final,
            "lnf_cache": lnf_cache,
            "probs": probs,
            "layer_caches": layer_caches,
        }
        return logits, loss, cache

    def backward(self, cache: dict) -> dict[str, np.ndarray]:
        idx = cache["idx"]
        targets = cache["targets"]
        B, T = idx.shape
        grads: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}

        probs = cache["probs"].copy()
        probs_flat = probs.reshape(-1, self.vocab_size)
        targets_flat = targets.reshape(-1)
        probs_flat[np.arange(targets_flat.size), targets_flat] -= 1.0
        d_logits = (probs_flat / targets_flat.size).reshape(B, T, self.vocab_size)

        x_final = cache["x_final"]
        grads["lm_head"] = x_final.reshape(-1, self.d_model).T @ d_logits.reshape(-1, self.vocab_size)
        d_x_final = d_logits @ self.params["lm_head"].T

        d_x, grads["ln_f_g"], grads["ln_f_b"] = layer_norm_backward(d_x_final, cache["lnf_cache"])

        for l in reversed(range(self.n_layers)):
            p = f"l{l}_"
            lc = cache["layer_caches"][l]

            d_ff_out = d_x
            grads[p + "w2"] = lc["ff_act"].reshape(-1, 4 * self.d_model).T @ d_ff_out.reshape(-1, self.d_model)
            grads[p + "b2"] = np.sum(d_ff_out, axis=(0, 1))
            d_ff_act = d_ff_out @ self.params[p + "w2"].T
            d_ff_pre = gelu_backward(lc["ff_pre"], d_ff_act)
            grads[p + "w1"] = lc["x_ln2"].reshape(-1, self.d_model).T @ d_ff_pre.reshape(-1, 4 * self.d_model)
            grads[p + "b1"] = np.sum(d_ff_pre, axis=(0, 1))
            d_x_ln2 = d_ff_pre @ self.params[p + "w1"].T

            d_x_res1, grads[p + "ln2_g"], grads[p + "ln2_b"] = layer_norm_backward(d_x_ln2, lc["ln2_cache"])
            d_x_res1 = d_x_res1 + d_x

            d_attn_out = d_x_res1
            grads[p + "wo"] = lc["ctx"].reshape(-1, self.d_model).T @ d_attn_out.reshape(-1, self.d_model)
            d_ctx = d_attn_out @ self.params[p + "wo"].T
            d_ctx_h = d_ctx.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

            d_attn = d_ctx_h @ lc["vh"].transpose(0, 1, 3, 2)
            d_vh = lc["attn"].transpose(0, 1, 3, 2) @ d_ctx_h

            sum_d_attn = np.sum(d_attn * lc["attn"], axis=-1, keepdims=True)
            d_scores = lc["attn"] * (d_attn - sum_d_attn)
            d_scores = d_scores / np.sqrt(self.head_dim)

            d_qh = d_scores @ lc["kh"]
            d_kh = d_scores.transpose(0, 1, 3, 2) @ lc["qh"]

            d_q = d_qh.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            d_k = d_kh.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            d_v = d_vh.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)

            x_ln1_2d = lc["x_ln1"].reshape(-1, self.d_model)
            grads[p + "wq"] = x_ln1_2d.T @ d_q.reshape(-1, self.d_model)
            grads[p + "wk"] = x_ln1_2d.T @ d_k.reshape(-1, self.d_model)
            grads[p + "wv"] = x_ln1_2d.T @ d_v.reshape(-1, self.d_model)

            d_x_ln1 = (
                d_q @ self.params[p + "wq"].T
                + d_k @ self.params[p + "wk"].T
                + d_v @ self.params[p + "wv"].T
            )
            d_x_pre, grads[p + "ln1_g"], grads[p + "ln1_b"] = layer_norm_backward(d_x_ln1, lc["ln1_cache"])
            d_x = d_x_res1 + d_x_pre

        d_tok = d_x
        d_pos = np.sum(d_x, axis=0)
        grads["pos_emb"][:T] += d_pos
        np.add.at(grads["tok_emb"], idx, d_tok)

        return grads

    def step_adamw(
        self,
        grads: dict[str, np.ndarray],
        lr: float = 8e-3,
        weight_decay: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.99,
        eps: float = 1e-8,
        clip_norm: float = 1.0,
    ) -> None:
        total_norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        clip_coef = min(1.0, clip_norm / (total_norm + 1e-6))

        self.step_count += 1
        t = self.step_count
        b1_corr = 1.0 - beta1**t
        b2_corr = 1.0 - beta2**t

        for k, param in self.params.items():
            g = grads[k] * clip_coef
            self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (g * g)

            m_hat = self.m[k] / b1_corr
            v_hat = self.v[k] / b2_corr

            if param.ndim >= 2:
                param -= lr * weight_decay * param
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def _sample_batch(self, data: np.ndarray, batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        starts = rng.integers(0, len(data) - self.context_len - 1, size=batch_size)
        x = np.stack([data[s : s + self.context_len] for s in starts])
        y = np.stack([data[s + 1 : s + 1 + self.context_len] for s in starts])
        return x, y

    def train(
        self,
        token_ids: list[int],
        steps: int = 1500,
        batch_size: int = 16,
        lr: float = 8e-3,
        val_split: float = 0.0,
        log_every: int = 300,
        seed: int = 42,
    ) -> list[float]:
        data = np.array(token_ids, dtype=np.int64)
        if len(data) <= self.context_len + 1:
            raise ValueError("Training corpus is too short for the configured context_len.")

        val_data = None
        train_data = data
        if 0.0 < val_split < 0.5:
            split_idx = int(len(data) * (1.0 - val_split))
            if len(data) - split_idx > self.context_len + 2:
                train_data = data[:split_idx]
                val_data = data[split_idx:]

        rng = np.random.default_rng(seed)
        losses: list[float] = []
        t0 = time.time()

        for step in range(1, steps + 1):
            x, y = self._sample_batch(train_data, batch_size, rng)
            _, loss, cache = self.forward(x, y)
            grads = self.backward(cache)
            cur_lr = lr * 0.1 + 0.9 * lr * 0.5 * (1.0 + np.cos(np.pi * step / steps))
            self.step_adamw(grads, lr=cur_lr)
            losses.append(loss)

            if log_every and (step % log_every == 0 or step == 1 or step == steps):
                elapsed = time.time() - t0
                val_str = ""
                if val_data is not None:
                    vx, vy = self._sample_batch(val_data, min(batch_size, 8), rng)
                    _, vloss, _ = self.forward(vx, vy)
                    val_str = f" | val_loss: {vloss:.4f}"
                print(f"[DevV1] step {step:4d}/{steps} | loss: {loss:.4f}{val_str} | elapsed: {elapsed:.1f}s")

        return losses

    def generate(
        self,
        tokenizer: WordTokenizer,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.25,
        top_k: int = 5,
        stop_on_user_turn: bool = True,
        seed: int | None = None,
    ) -> str:
        rng = np.random.default_rng(seed)
        ids = tokenizer.encode(prompt)
        if not ids:
            ids = [0]

        generated = list(ids)
        for _ in range(max_new_tokens):
            ctx = np.array([generated[-self.context_len :]], dtype=np.int64)
            logits, _, _ = self.forward(ctx)
            next_logits = logits[0, -1, :] / max(temperature, 1e-5)

            if top_k > 0 and top_k < self.vocab_size:
                top_idx = np.argpartition(next_logits, -top_k)[-top_k:]
                mask = np.full_like(next_logits, -1e9)
                mask[top_idx] = next_logits[top_idx]
                next_logits = mask

            probs = softmax(next_logits)
            next_id = int(rng.choice(self.vocab_size, p=probs))
            generated.append(next_id)

            if stop_on_user_turn:
                tail = tokenizer.decode(generated[len(ids) :])
                if "\nUser:" in tail or "\nUser" in tail:
                    tail = tail.split("\nUser", 1)[0]
                    return prompt + tail

        return tokenizer.decode(generated)

    def save(self, weights_path: str | Path, config_path: str | Path | None = None) -> None:
        np.savez(weights_path, **self.params)
        if config_path is not None:
            Path(config_path).write_text(json.dumps(self.config, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, weights_path: str | Path, config_path: str | Path) -> "DevV1Model":
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        model = cls(**cfg)
        loaded = np.load(weights_path)
        for k in model.params:
            model.params[k] = loaded[k].astype(np.float32)
        return model


def format_prompt(raw_prompt: str) -> str:
    text = raw_prompt.strip()
    if "DevV1:" in text:
        return text
    if text.startswith("User:"):
        return f"{text}\nDevV1:"
    return f"User: {text}\nDevV1:"


def get_or_train_model(
    model_dir: Path,
    corpus_text: str,
    steps: int = 1500,
    force_train: bool = False,
    custom_data_used: bool = False,
    d_model: int = 64,
    n_layers: int = 2,
    context_len: int = 48,
    val_split: float = 0.0,
) -> tuple[DevV1Model, WordTokenizer]:
    model_dir.mkdir(parents=True, exist_ok=True)
    weights_path = model_dir / "dev_v1_weights.npz"
    config_path = model_dir / "dev_v1_config.json"
    vocab_path = model_dir / "dev_v1_vocab.json"

    if not force_train and weights_path.exists() and config_path.exists() and vocab_path.exists():
        if custom_data_used:
            print("[Warning] Existing checkpoint loaded. Pass --train to retrain on your --data file.")
        tokenizer = WordTokenizer.load(vocab_path)
        model = DevV1Model.load(weights_path, config_path)
        return model, tokenizer

    tokenizer = WordTokenizer(text=corpus_text)
    model = DevV1Model(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        n_heads=4,
        n_layers=n_layers,
        context_len=context_len,
    )
    tokens = tokenizer.encode(corpus_text)
    print(
        f"Initializing Dev v1.2 ({model.num_parameters():,} parameters, "
        f"vocab={tokenizer.vocab_size} tokens, corpus={len(tokens)} tokens, context_len={context_len})..."
    )
    model.train(tokens, steps=steps, batch_size=16, lr=8e-3, val_split=val_split, log_every=300)
    model.save(weights_path, config_path)
    tokenizer.save(vocab_path)
    print(f"Saved local Dev v1.2 checkpoint to: {model_dir}")
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Dev v1.2 Local AI Model (Backend + Frontend + Python + Uzbek)")
    parser.add_argument("--model-dir", type=str, default="./dev_v1_checkpoint", help="Directory for local weights")
    parser.add_argument("--data", type=str, default=None, help="Optional path to custom UTF-8 training text file")
    parser.add_argument("--train", action="store_true", help="Train (or retrain) the Dev v1 model")
    parser.add_argument("--steps", type=int, default=1500, help="Number of training steps")
    parser.add_argument("--d-model", type=int, default=64, help="Transformer hidden dimension")
    parser.add_argument("--n-layers", type=int, default=2, help="Number of Transformer blocks")
    parser.add_argument("--context-len", type=int, default=48, help="Maximum context length in tokens")
    parser.add_argument("--val-split", type=float, default=0.0, help="Validation split ratio (e.g. 0.1)")
    parser.add_argument("--prompt", type=str, default=None, help="Single prompt to run inference on")
    parser.add_argument("--chat", action="store_true", help="Start interactive local chat")
    parser.add_argument("--demo", action="store_true", help="Run end-to-end local training & inference demo")
    parser.add_argument("--temperature", type=float, default=0.25, help="Sampling temperature")
    parser.add_argument("--effort", choices=["low", "medium", "high"], default="high", help="Reasoning/response effort")
    args = parser.parse_args()

    corpus = Path(args.data).read_text(encoding="utf-8") if args.data else STARTER_CORPUS
    model_dir = Path(args.model_dir)

    model, tokenizer = get_or_train_model(
        model_dir=model_dir,
        corpus_text=corpus,
        steps=args.steps,
        force_train=args.train,
        custom_data_used=args.data is not None,
        d_model=args.d_model,
        n_layers=args.n_layers,
        context_len=args.context_len,
        val_split=args.val_split,
    )

    if args.prompt:
        formatted = format_prompt(args.prompt)
        max_toks = 48 if args.effort == "low" else (72 if args.effort == "medium" else 96)
        out = model.generate(tokenizer, formatted, max_new_tokens=max_toks, temperature=args.temperature)
        print("\n" + out)
        return

    if args.chat:
        print("\nDev v1.2 Local Chat (O'zbek / English | 'exit' to quit)\n" + "-" * 50)
        while True:
            try:
                user_in = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_in or user_in.lower() in {"exit", "quit"}:
                break
            prompt = format_prompt(user_in)
            out = model.generate(tokenizer, prompt, temperature=args.temperature)
            reply = out.split("DevV1:", 1)[-1].strip()
            print(f"DevV1: {reply}\n")
        return

    test_prompts = [
        "User: What is FastAPI?\nDevV1:",
        "User: Flexbox vs CSS Grid?\nDevV1:",
        "User: Salom\nDevV1:",
        "User: Backend va frontend farqi nima?\nDevV1:",
        "User: SQL va NoSQL farqi nima?\nDevV1:",
    ]
    print("\n--- Dev v1.2 Local Inference Demo (Backend + Frontend + Python + Uzbek) ---")
    for p in test_prompts:
        out = model.generate(tokenizer, p, temperature=0.2, seed=7)
        print(out)
        print("-" * 40)


if __name__ == "__main__":
    main()
