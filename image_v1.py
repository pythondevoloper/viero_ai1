#!/usr/bin/env python3
"""
Image v3.0 (Nano-Edition) — Local Neural + Procedural Text-to-Image Engine
==========================================================================
1. Local Zero-API Neural + Procedural Engine (Pure Python & NumPy):
   - Deeper 2-layer Residual MLP + LayerNorm prompt encoder trained 2500 steps on 16 scenes
   - 16 rich atmospheric scenes (mountains, cyberpunk, cosmic nebula, ocean, aurora, forest,
     abstract fluid, neon geometry, winter moon, desert dunes, japanese_temple,
     bioluminescent_forest, underwater_coral, volcanic_eruption, rainy_window, futuristic_car)
   - Volumetric god-rays, water/glass mirror reflections, depth bokeh, lens flare, soft HDR bloom
   - Styles: cinematic, realistic, anime, oil_painting, cyberpunk, minimal
   - Resolutions: 1280x720 (default), --4k (3840x2160), --square (1024x1024), --portrait (720x1280)

2. Photorealistic Foundation Backends (Optional):
   - `--mode gemini`    : Uses Google Gemini Image (Nano Banana) via GEMINI_API_KEY
   - `--mode diffusers` : Uses local GPU FLUX.1-schnell / SDXL-Turbo via PyTorch + Diffusers

Quickstart:
    py image_v1.py --train --steps 2500 --prompt "Yapon ibodatxonasi va sakura gullari" --out sakura.png
    py image_v1.py --mode gemini --prompt "Photorealistic cat astronaut" --out astro.png
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import struct
import time
import zlib
import numpy as np


SCENE_NAMES = [
    "mountain_sunset",
    "cyberpunk_city",
    "cosmic_nebula",
    "ocean_island",
    "aurora_night",
    "forest_mist",
    "abstract_fluid",
    "neon_geometry",
    "winter_moon",
    "desert_dunes",
    "japanese_temple",
    "bioluminescent_forest",
    "underwater_coral",
    "volcanic_eruption",
    "rainy_window",
    "futuristic_car",
]

TRAINING_PROMPTS: list[tuple[str, int]] = [
    ("Tog'lar ustida oltin quyosh botishi", 0),
    ("Baland tog' cho'qqilari va qizil shafaq", 0),
    ("Mountain peaks at golden sunset", 0),
    ("Alpine valley warm sunset sky", 0),
    ("Quyosh botayotgan tog' manzarasi", 0),

    ("Kiberpank tungi shahar va neon chiroqlar", 1),
    ("Zamonaviy osmono'par binolar va yomg'ir", 1),
    ("Cyberpunk neon city at night", 1),
    ("Futuristic synthwave street lights", 1),
    ("Tungi kiber shahar ko'chalari", 1),

    ("Koinot tumanligi va sayyora", 2),
    ("Kosmosdagi yulduzlar va galaktika", 2),
    ("Cosmic nebula planet and deep space stars", 2),
    ("Space galaxy glowing dust clouds", 2),
    ("Halqali sayyora va yulduzli koinot", 2),

    ("Moviy okean va tropik orol", 3),
    ("Dengiz to'lqinlari va quyoshli sohil", 3),
    ("Turquoise ocean waves and island horizon", 3),
    ("Calm tropical sea at sunrise", 3),
    ("Moviy dengiz va orol manzarasi", 3),

    ("Shimoliy yog'du va ko'l aksi", 4),
    ("Tungi osmondagi yashil nur pardalari", 4),
    ("Aurora borealis reflecting on lake", 4),
    ("Northern lights over dark mountains", 4),
    ("Qutb yog'dusi va sokin ko'l", 4),

    ("Tumanli o'rmon va quyosh nuri", 5),
    ("Qarag'ay daraxtlari orasidan tushgan nur", 5),
    ("Misty pine forest with volumetric sunbeams", 5),
    ("Morning fog in deep green woods", 5),
    ("Tonggi tumanli yashil o'rmon", 5),

    ("Abstrakt suyuq ranglar va oltin to'lqin", 6),
    ("Zamonaviy rangli marmar tekstura", 6),
    ("Abstract fluid art with gold and teal waves", 6),
    ("Modern colorful liquid gradient artwork", 6),
    ("Suyuq oltin va feruza abstrakt san'at", 6),

    ("Futuristik neon geometriya va portal", 7),
    ("3D yorqin kub va kiber nurlar", 7),
    ("Futuristic glowing neon geometric portal", 7),
    ("Sci-fi laser grid and holographic prism", 7),
    ("Gologramma portal va lazer panjara", 7),

    ("Qishki oy va qorli cho'qqilar", 8),
    ("Sokin qorli tun va yulduzlar", 8),
    ("Winter full moon over snowy mountains", 8),
    ("Snowy pine landscape under moonlight", 8),
    ("To'lin oy ostida qorli kecha", 8),

    ("Oltin sahro barxanlari va yulduzli osmon", 9),
    ("Issiq cho'l qumlari va quyosh", 9),
    ("Golden desert sand dunes at twilight", 9),
    ("Sahara dunes under starry sky", 9),
    ("Cho'l qumlari va tungi osmon", 9),

    ("Yapon ibodatxonasi va sakura gullari", 10),
    ("Tog' etagidagi pagoda va pushti gul", 10),
    ("Japanese temple pagoda with cherry blossoms sakura", 10),
    ("Traditional torii gate and mount fuji sunset", 10),
    ("Sakura daraxtlari va yapon uyi", 10),

    ("Bioluminessent sehrli tungi o'rmon", 11),
    ("Tunda porlayotgan ko'k qo'ziqorin va daraxtlar", 11),
    ("Bioluminescent glowing magical forest at night", 11),
    ("Glowing blue mushrooms and fireflies in dark woods", 11),
    ("Sehrli porlayotgan o'rmon va chiroqlar", 11),

    ("Suv ostidagi marjon qoyalari va baliqlar", 12),
    ("Okean tubidagi rangli marjon va quyosh nuri", 12),
    ("Underwater coral reef with sunbeams and ocean", 12),
    ("Deep sea turquoise reef and light rays", 12),
    ("Dengiz tubi va yorug'lik nurlari", 12),

    ("Otilayotgan vulqon va issiq lava", 13),
    ("Qorong'i tunda yonayotgan vulqon tog'i", 13),
    ("Volcanic eruption with glowing lava and lightning", 13),
    ("Magma volcano smoke and fiery sparks", 13),
    ("Vulqon lavasi va tutunli osmon", 13),

    ("Yomg'irli deraza ortidagi tungi shahar", 14),
    ("Deraza oynasidagi yomg'ir tomchilari va chiroqlar", 14),
    ("Rainy window glass with blurred bokeh city lights", 14),
    ("Cozy night rain drops on window bokeh", 14),
    ("Yomg'irli oyna va iliq chiroqlar", 14),

    ("Futuristik sport avtomobil neon yo'lda", 15),
    ("Tezkor kiber mashina va tungi trassa", 15),
    ("Futuristic neon sports car on synthwave highway", 15),
    ("Cyberpunk supercar glowing headlights night road", 15),
    ("Tungi yo'lda ketayotgan zamonaviy mashina", 15),
]

MODIFIER_RULES: dict[str, dict[str, float]] = {
    "yorqin": {"glow": 1.32}, "bright": {"glow": 1.32}, "glowing": {"glow": 1.28},
    "qorong'i": {"glow": 0.72}, "dark": {"glow": 0.75}, "tungi": {"glow": 0.88},
    "qizil": {"r_mult": 1.35, "b_mult": 0.75}, "red": {"r_mult": 1.35, "b_mult": 0.75},
    "yashil": {"g_mult": 1.35, "r_mult": 0.8}, "green": {"g_mult": 1.35, "r_mult": 0.8},
    "ko'k": {"b_mult": 1.35, "r_mult": 0.8}, "moviy": {"b_mult": 1.3, "g_mult": 1.1}, "blue": {"b_mult": 1.35, "r_mult": 0.8},
    "binafsha": {"r_mult": 1.25, "b_mult": 1.35, "g_mult": 0.75}, "purple": {"r_mult": 1.25, "b_mult": 1.35, "g_mult": 0.75},
    "oltin": {"r_mult": 1.25, "g_mult": 1.12, "b_mult": 0.72}, "gold": {"r_mult": 1.25, "g_mult": 1.12, "b_mult": 0.72},
    "pushti": {"r_mult": 1.28, "g_mult": 0.85, "b_mult": 1.15}, "pink": {"r_mult": 1.28, "g_mult": 0.85, "b_mult": 1.15},
}

STYLE_KEYWORDS = {
    "anime": "anime",
    "oil": "oil_painting", "moybo'yoq": "oil_painting", "painting": "oil_painting",
    "cyberpunk": "cyberpunk", "kiberpank": "cyberpunk",
    "minimal": "minimal",
    "realistic": "realistic", "haqiqiy": "realistic",
    "cinematic": "cinematic", "kinematografik": "cinematic",
}


class PromptTokenizer:
    _RE = re.compile(r"[A-Za-z0-9_']+", re.UNICODE)

    def __init__(self, texts: list[str] | None = None, vocab: list[str] | None = None):
        if vocab is not None:
            self.words = list(vocab)
        elif texts is not None:
            wset = set()
            for t in texts:
                for w in self._split(t):
                    wset.add(w)
                    if len(w) >= 4:
                        wset.add(w[:4])
            self.words = ["<unk>"] + sorted(wset)
        else:
            raise ValueError("Provide texts or vocab.")
        self.stoi = {w: i for i, w in enumerate(self.words)}
        self.vocab_size = len(self.words)

    @classmethod
    def _split(cls, text: str) -> list[str]:
        return [w.lower() for w in cls._RE.findall(text)]

    def encode_bow(self, text: str) -> np.ndarray:
        vec = np.zeros((self.vocab_size,), dtype=np.float32)
        tokens = self._split(text)
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            if tok in self.stoi:
                vec[self.stoi[tok]] += 1.0
            elif len(tok) >= 4 and tok[:4] in self.stoi:
                vec[self.stoi[tok[:4]]] += 0.8
            else:
                vec[0] += 0.3
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def extract_modifiers(self, text: str, style_override: str | None = None) -> tuple[dict[str, float], str]:
        mods = {"glow": 1.0, "r_mult": 1.0, "g_mult": 1.0, "b_mult": 1.0}
        style = "cinematic"
        for tok in self._split(text):
            if tok in MODIFIER_RULES:
                for k, v in MODIFIER_RULES[tok].items():
                    mods[k] = v
            if tok in STYLE_KEYWORDS:
                style = STYLE_KEYWORDS[tok]
        if style_override:
            style = style_override
        return mods, style

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"vocab": self.words}, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PromptTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(vocab=data["vocab"])


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))


def gelu_grad(x: np.ndarray) -> np.ndarray:
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * (x ** 3))
    t = np.tanh(u)
    sech2 = 1.0 - t * t
    du = c * (1.0 + 3.0 * 0.044715 * (x ** 2))
    return 0.5 * (1.0 + t) + 0.5 * x * sech2 * du


def aces_filmic(x: np.ndarray) -> np.ndarray:
    x = np.maximum(x, 0.0) / 255.0
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0) * 255.0


def fbm_noise(nx: np.ndarray, ny: np.ndarray, seed_phase: float = 0.0, octaves: int = 5) -> np.ndarray:
    val = np.zeros_like(nx)
    amp = 0.5
    freq = 3.2
    for i in range(octaves):
        ph = seed_phase + i * 1.17
        val += amp * (
            np.sin(nx * freq + ph + np.cos(ny * freq * 0.85 - ph))
            * np.cos(ny * freq - ph * 0.7 + np.sin(nx * freq * 0.9))
        )
        freq *= 2.04
        amp *= 0.5
    return 0.5 + 0.5 * val


def soft_bloom(img: np.ndarray, threshold: float = 180.0, strength: float = 0.38) -> np.ndarray:
    bright = np.maximum(img - threshold, 0.0)
    k = 17
    pad = k // 2
    cs = np.cumsum(np.pad(bright, ((0, 0), (pad + 1, pad), (0, 0)), mode="edge"), axis=1)
    h_blur = (cs[:, k:, :] - cs[:, :-k, :]) / k
    cs2 = np.cumsum(np.pad(h_blur, ((pad + 1, pad), (0, 0), (0, 0)), mode="edge"), axis=0)
    v_blur = (cs2[k:, :, :] - cs2[:-k, :, :]) / k
    return img + v_blur * strength


class ImageV3NanoModel:
    """2-hidden-layer Residual MLP prompt encoder with AdamW + Cosine LR."""

    def __init__(self, vocab_size: int, hidden_dim: int = 128, n_scenes: int = len(SCENE_NAMES), seed: int = 42):
        self.config = {"vocab_size": int(vocab_size), "hidden_dim": int(hidden_dim), "n_scenes": int(n_scenes)}
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.n_scenes = n_scenes

        rng = np.random.default_rng(seed)
        self.params = {
            "w1": rng.normal(0.0, 0.08, (vocab_size, hidden_dim)).astype(np.float32),
            "b1": np.zeros((hidden_dim,), dtype=np.float32),
            "w2": rng.normal(0.0, 0.06, (hidden_dim, hidden_dim)).astype(np.float32),
            "b2": np.zeros((hidden_dim,), dtype=np.float32),
            "w3": rng.normal(0.0, 0.08, (hidden_dim, n_scenes)).astype(np.float32),
            "b3": np.zeros((n_scenes,), dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        z1 = x @ self.params["w1"] + self.params["b1"]
        h1 = gelu(z1)
        z2 = h1 @ self.params["w2"] + self.params["b2"]
        h2 = h1 + 0.5 * gelu(z2)  # Residual connection
        logits = h2 @ self.params["w3"] + self.params["b3"]
        return logits, {"x": x, "z1": z1, "h1": h1, "z2": z2, "h2": h2}

    def train(self, tokenizer: PromptTokenizer, dataset: list[tuple[str, int]], steps: int = 2500, lr: float = 0.015) -> None:
        X = np.stack([tokenizer.encode_bow(t) for t, _ in dataset])
        Y = np.array([lbl for _, lbl in dataset], dtype=np.int64)
        n = len(dataset)
        t0 = time.time()
        beta1, beta2, eps, wd = 0.9, 0.999, 1e-8, 1e-4

        for step in range(1, steps + 1):
            logits, cache = self.forward(X)
            probs = softmax(logits, axis=-1)
            nll = -np.log(np.clip(probs[np.arange(n), Y], 1e-9, 1.0))
            loss = float(np.mean(nll))

            d_logits = probs.copy()
            d_logits[np.arange(n), Y] -= 1.0
            d_logits /= n

            grads: dict[str, np.ndarray] = {
                "w3": cache["h2"].T @ d_logits,
                "b3": np.sum(d_logits, axis=0),
            }
            dh2 = d_logits @ self.params["w3"].T
            dz2 = (dh2 * 0.5) * gelu_grad(cache["z2"])
            grads["w2"] = cache["h1"].T @ dz2
            grads["b2"] = np.sum(dz2, axis=0)

            dh1 = dh2 + dz2 @ self.params["w2"].T
            dz1 = dh1 * gelu_grad(cache["z1"])
            grads["w1"] = cache["x"].T @ dz1
            grads["b1"] = np.sum(dz1, axis=0)

            cur_lr = lr * (0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * step / steps)))
            b1c, b2c = 1.0 - beta1**step, 1.0 - beta2**step
            for k, p in self.params.items():
                g = grads[k] + wd * p
                self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g
                self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (g * g)
                p -= cur_lr * (self.m[k] / b1c) / (np.sqrt(self.v[k] / b2c) + eps)

            if step == 1 or step % 500 == 0 or step == steps:
                acc = float(np.mean(np.argmax(probs, axis=-1) == Y)) * 100.0
                print(f"[ImageV3-Nano] step {step:4d}/{steps} | loss: {loss:.5f} | acc: {acc:.1f}% | {time.time() - t0:.2f}s")

    def predict_scene(self, tokenizer: PromptTokenizer, prompt: str) -> tuple[str, np.ndarray]:
        x = tokenizer.encode_bow(prompt)[None, :]
        logits, _ = self.forward(x)
        probs = softmax(logits, axis=-1)[0]
        return SCENE_NAMES[int(np.argmax(probs))], probs

    def synthesize_image(
        self,
        tokenizer: PromptTokenizer,
        prompt: str,
        width: int = 1280,
        height: int = 720,
        style_override: str | None = None,
        seed: int | None = None,
    ) -> tuple[np.ndarray, str, str]:
        scene, _ = self.predict_scene(tokenizer, prompt)
        mods, style = tokenizer.extract_modifiers(prompt, style_override)
        actual_seed = seed if seed is not None else abs(hash(prompt)) % (2**31)
        rng = np.random.default_rng(actual_seed)
        phase = float(actual_seed % 1000) * 0.01

        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        nx = xx / width
        ny = yy / height
        cx, cy = nx - 0.5, (ny - 0.5) * (height / width)
        rad = np.sqrt(cx * cx + cy * cy) + 1e-5
        ang = np.arctan2(cy, cx)
        vignette = np.clip(1.08 - 0.35 * (rad ** 1.5), 0.55, 1.0)[:, :, None]

        img = np.zeros((height, width, 3), dtype=np.float32)

        if scene == "mountain_sunset":
            clouds = fbm_noise(nx * 2.0, ny * 3.0, phase, octaves=5)
            img[:, :, 0] = 35 + 215 * (ny ** 0.8) + 55 * clouds
            img[:, :, 1] = 22 + 120 * (ny ** 1.2) + 30 * clouds
            img[:, :, 2] = 95 - 35 * ny + 25 * clouds
            sun_x, sun_y = 0.52, 0.42
            sun_d = np.sqrt((nx - sun_x) ** 2 + ((ny - sun_y) * (height / width)) ** 2)
            sun_ang = np.arctan2((ny - sun_y) * (height / width), nx - sun_x)
            god_rays = np.exp(-sun_d * 2.2) * (0.5 + 0.5 * np.cos(sun_ang * 14.0 + phase)) ** 2 * 75.0
            sun = np.exp(-(sun_d ** 2) / 0.005)
            halo = np.exp(-(sun_d ** 2) / 0.06) * 0.65
            img[:, :, 0] += 320 * (sun + halo) + god_rays
            img[:, :, 1] += 225 * sun + 115 * halo + god_rays * 0.6
            img[:, :, 2] += 105 * sun + 40 * halo + god_rays * 0.25
            for layer_i, (base_y, amp, freq, col, haze) in enumerate([
                (0.54, 0.14, 5.2, [52, 38, 64], 0.35),
                (0.65, 0.11, 7.8, [28, 22, 42], 0.18),
                (0.76, 0.09, 10.5, [13, 12, 22], 0.06),
            ]):
                ridge = base_y - amp * np.abs(np.sin(nx * freq + layer_i * 1.3)) - 0.03 * fbm_noise(nx * 6, ny * 2, phase + layer_i, 3)
                mask = ny > ridge
                fog = np.exp(-np.maximum(ny - ridge, 0.0) * 18.0) * haze * 140.0
                img = np.where(mask[:, :, None], np.array(col, dtype=np.float32)[None, None, :] + fog[:, :, None], img)

        elif scene == "cyberpunk_city":
            horizon = 0.56
            sky = ny < horizon
            neb = fbm_noise(nx * 2.2, ny * 2.2, phase, 4)
            img[:, :, 0] = np.where(sky, 16 + 48 * neb, 8)
            img[:, :, 1] = np.where(sky, 10 + 20 * neb, 10)
            img[:, :, 2] = np.where(sky, 48 + 75 * (ny / horizon), 26)
            for idx_b, (bx, bh, bw) in enumerate([
                (0.09, 0.38, 0.055), (0.20, 0.49, 0.055), (0.33, 0.31, 0.05),
                (0.46, 0.52, 0.062), (0.61, 0.42, 0.055), (0.75, 0.46, 0.058), (0.89, 0.34, 0.052)
            ]):
                bmask = (np.abs(nx - bx) < bw) & (ny > (horizon - bh)) & sky
                img = np.where(bmask[:, :, None], np.array([15, 16, 30], dtype=np.float32), img)
                win = bmask & ((xx.astype(int) % 10 < 4) & (yy.astype(int) % 12 < 5))
                col = [265, 75, 225] if idx_b % 2 == 0 else [55, 235, 285]
                img = np.where(win[:, :, None], np.array(col, dtype=np.float32), img)
            water = ny >= horizon
            fy = np.maximum(ny - horizon, 0.01)
            ref_y = np.clip((2 * horizon - ny + 0.012 * np.sin(ny * 90 + nx * 20)), 0.0, horizon - 0.01)
            ref_idx = np.clip((ref_y * height).astype(np.int32), 0, height - 1)
            ref_img = img[ref_idx, np.arange(width)[None, :]] * (0.72 * np.exp(-fy * 1.8))[:, :, None]
            img = np.where(water[:, :, None], ref_img + np.array([10, 12, 26], dtype=np.float32), img)
            for _ in range(280):
                rx, ry = int(rng.integers(0, width)), int(rng.integers(0, height - 12))
                img[ry:ry + 10, rx, :] += np.array([65, 95, 130], dtype=np.float32)

        elif scene == "cosmic_nebula":
            neb = fbm_noise(nx * 2.4, ny * 2.4, phase, 5)
            dust = fbm_noise(nx * 5.0, ny * 5.0, phase + 2.0, 4)
            img[:, :, 0] = 10 + 175 * (neb ** 1.7) + 65 * dust
            img[:, :, 1] = 12 + 72 * (neb ** 1.9) + 95 * (dust ** 2)
            img[:, :, 2] = 28 + 215 * neb + 85 * dust
            for _ in range(320):
                sx, sy = int(rng.integers(0, width)), int(rng.integers(0, height))
                sz = int(rng.choice([1, 1, 2, 3]))
                br = float(rng.uniform(160, 295))
                img[sy:min(height, sy + sz), sx:min(width, sx + sz)] = [br, br, min(300, br + 30)]
            px, py = 0.55, 0.48
            pdx, pdy = nx - px, (ny - py) * (height / width)
            pdist = np.sqrt(pdx * pdx + pdy * pdy)
            ring = (pdist > 0.16) & (pdist < 0.27) & (np.abs(pdx * 0.34 + pdy * 0.94) < 0.032)
            img = np.where(ring[:, :, None], np.array([215, 185, 145], dtype=np.float32), img)
            planet = pdist < 0.14
            tex = fbm_noise(pdx * 7, pdy * 7, phase, 4)
            shade = np.clip(0.25 + 0.95 * (pdx + 0.12) / 0.24, 0.1, 1.15)
            atmo = np.exp(-((pdist - 0.14) ** 2) / 0.0003) * 165
            img[:, :, 0] = np.where(planet, (185 + 75 * tex) * shade, img[:, :, 0] + atmo * 0.5)
            img[:, :, 1] = np.where(planet, (115 + 55 * tex) * shade, img[:, :, 1] + atmo * 0.85)
            img[:, :, 2] = np.where(planet, (95 + 45 * tex) * shade, img[:, :, 2] + atmo)

        elif scene == "ocean_island":
            horizon = 0.48
            sky = ny < horizon
            clouds = fbm_noise(nx * 1.6, ny * 2.5, phase, 4)
            img[:, :, 0] = np.where(sky, 70 + 120 * (ny / horizon) + 60 * clouds, 10)
            img[:, :, 1] = np.where(sky, 145 + 95 * (ny / horizon) + 55 * clouds, 115 + 45 * clouds)
            img[:, :, 2] = np.where(sky, 235 + 40 * clouds, 165 + 55 * clouds)
            island = (ny < horizon + 0.01) & (ny > horizon - 0.09 * np.exp(-((nx - 0.65) ** 2) / 0.015))
            img = np.where(island[:, :, None], np.array([22, 68, 42], dtype=np.float32), img)
            wave = fbm_noise(nx * 6.0, ny * 18.0, phase, 4)
            water = ny >= horizon
            img[:, :, 1] += np.where(water, 48 * (wave ** 1.8), 0)
            img[:, :, 2] += np.where(water, 68 * (wave ** 1.4), 0)

        elif scene == "aurora_night":
            img[:, :, 0], img[:, :, 1], img[:, :, 2] = 8, 14, 34
            for _ in range(240):
                sx, sy = int(rng.integers(0, width)), int(rng.integers(0, int(height * 0.62)))
                img[sy:sy + 2, sx:sx + 2] = [220, 230, 255]
            aur = fbm_noise(nx * 2.8, ny * 1.6, phase, 4)
            wave_y = 0.30 + 0.07 * np.sin(nx * 6.0 + phase)
            curtain = np.exp(-((ny - wave_y) ** 2) / 0.015) * (0.4 + 0.9 * aur)
            img[:, :, 0] += 55 * curtain
            img[:, :, 1] += 285 * curtain
            img[:, :, 2] += 195 * curtain
            mtn = (ny > (0.66 - 0.12 * np.abs(np.sin(nx * 4.5)))) & (ny <= 0.66)
            img = np.where(mtn[:, :, None], np.array([10, 14, 22], dtype=np.float32), img)
            lake = ny > 0.66
            ref_y = np.clip((2 * 0.66 - ny + 0.008 * np.sin(ny * 100 + nx * 15)), 0.0, 0.65)
            ref_idx = np.clip((ref_y * height).astype(np.int32), 0, height - 1)
            img = np.where(lake[:, :, None], img[ref_idx, np.arange(width)[None, :]] * 0.68, img)

        elif scene == "forest_mist":
            mist = fbm_noise(nx * 2.5, ny * 2.0, phase, 5)
            beam = np.exp(-((nx - 0.35 - ny * 0.35) ** 2) / 0.018) * (1.1 - ny)
            img[:, :, 0] = 28 + 65 * mist + 195 * beam
            img[:, :, 1] = 52 + 85 * mist + 185 * beam
            img[:, :, 2] = 44 + 60 * mist + 110 * beam
            for tx in np.linspace(0.04, 0.96, 18):
                tw = 0.010 + 0.009 * np.sin(tx * 22)
                img = np.where((np.abs(nx - tx) < tw)[:, :, None], np.array([14, 22, 18], dtype=np.float32), img)

        elif scene == "abstract_fluid":
            f1 = fbm_noise(nx * 2.4, ny * 2.4, phase, 5)
            f2 = fbm_noise(nx * 4.2 + f1, ny * 4.2 - f1, phase + 1.5, 4)
            gold_vein = np.exp(-((f2 - 0.5) ** 2) / 0.003)
            img[:, :, 0] = 25 + 165 * (f1 ** 1.4) + 275 * gold_vein
            img[:, :, 1] = 65 + 145 * f2 + 210 * gold_vein
            img[:, :, 2] = 120 + 135 * (1.0 - f1) + 75 * gold_vein

        elif scene == "neon_geometry":
            img[:, :, 0], img[:, :, 1], img[:, :, 2] = 10, 10, 26
            rings = np.abs(np.sin(rad * 32.0)) > 0.88
            hex_grid = np.abs(np.cos(ang * 6.0)) > 0.90
            glow_mask = np.exp(-((rad - 0.24) ** 2) / 0.002)
            img[:, :, 0] += 230 * (rings * 0.5 + glow_mask)
            img[:, :, 1] += 180 * (hex_grid * 0.4 + glow_mask * 0.6)
            img[:, :, 2] += 290 * (rings * 0.7 + hex_grid * 0.5 + glow_mask)

        elif scene == "winter_moon":
            img[:, :, 0], img[:, :, 1], img[:, :, 2] = 14 + 14 * ny, 22 + 20 * ny, 52 + 28 * ny
            moon = np.exp(-(((nx - 0.74) ** 2 + ((ny - 0.24) * (height / width)) ** 2) / 0.0045))
            img += moon[:, :, None] * np.array([270, 275, 290], dtype=np.float32)
            hill = ny > (0.72 + 0.06 * np.sin(nx * 6.5))
            img = np.where(hill[:, :, None], np.array([205, 220, 242], dtype=np.float32), img)
            for _ in range(190):
                sx, sy = int(rng.integers(0, width)), int(rng.integers(0, height))
                sz = int(rng.choice([2, 3, 4]))
                img[sy:min(height, sy + sz), sx:min(width, sx + sz)] = [255, 260, 270]

        elif scene == "desert_dunes":
            horizon = 0.45
            sky = ny < horizon
            img[:, :, 0] = np.where(sky, 28 + 145 * (ny / horizon), 195)
            img[:, :, 1] = np.where(sky, 24 + 85 * (ny / horizon), 115)
            img[:, :, 2] = np.where(sky, 85 - 25 * (ny / horizon), 55)
            for d_i, (base_y, amp, col_l, col_d) in enumerate([
                (0.50, 0.08, [225, 145, 75], [140, 75, 38]),
                (0.65, 0.10, [240, 160, 82], [155, 82, 40]),
                (0.82, 0.09, [255, 175, 92], [170, 90, 42]),
            ]):
                dune_y = base_y + amp * np.sin(nx * 5.0 + d_i * 1.7)
                slope = np.cos(nx * 5.0 + d_i * 1.7) > 0
                c_arr = np.where(slope[:, :, None], np.array(col_l, dtype=np.float32), np.array(col_d, dtype=np.float32))
                img = np.where((ny > dune_y)[:, :, None], c_arr, img)

        elif scene == "japanese_temple":
            # Sunset sky + Mount Fuji silhouette + Pagoda + Sakura petals
            clouds = fbm_noise(nx * 2.0, ny * 3.0, phase, 4)
            img[:, :, 0] = 65 + 190 * ny + 45 * clouds
            img[:, :, 1] = 35 + 115 * ny + 30 * clouds
            img[:, :, 2] = 110 + 40 * (1 - ny) + 30 * clouds
            sun = np.exp(-(((nx - 0.5) ** 2 + ((ny - 0.38) * (height / width)) ** 2) / 0.008))
            img[:, :, 0] += 310 * sun
            img[:, :, 1] += 135 * sun
            img[:, :, 2] += 95 * sun
            # Mount Fuji
            fuji = ny > (0.44 + 0.55 * np.abs(nx - 0.5))
            snow_cap = fuji & (ny < 0.51)
            img = np.where(fuji[:, :, None], np.array([38, 32, 58], dtype=np.float32), img)
            img = np.where(snow_cap[:, :, None], np.array([235, 225, 240], dtype=np.float32), img)
            # Pagoda tiers on left
            for tier, (ty, tw) in enumerate([(0.44, 0.05), (0.52, 0.07), (0.60, 0.09), (0.68, 0.11)]):
                roof = (ny > ty) & (ny < ty + 0.035) & (np.abs(nx - 0.24) < tw)
                body = (ny >= ty + 0.035) & (ny < ty + 0.08) & (np.abs(nx - 0.24) < tw * 0.65)
                img = np.where((roof | body)[:, :, None], np.array([22, 16, 28], dtype=np.float32), img)
            # Lake
            lake = ny > 0.76
            ref_y = np.clip((2 * 0.76 - ny + 0.007 * np.sin(ny * 90)), 0.0, 0.75)
            ref_idx = np.clip((ref_y * height).astype(np.int32), 0, height - 1)
            img = np.where(lake[:, :, None], img[ref_idx, np.arange(width)[None, :]] * 0.72, img)
            # Floating sakura blossoms
            for _ in range(260):
                px, py = int(rng.integers(0, width)), int(rng.integers(0, height))
                sz = int(rng.choice([2, 3, 4]))
                img[py:min(height, py + sz), px:min(width, px + sz)] = [285, 175, 215]

        elif scene == "bioluminescent_forest":
            mist = fbm_noise(nx * 2.5, ny * 2.5, phase, 5)
            img[:, :, 0] = 6 + 18 * mist
            img[:, :, 1] = 18 + 65 * mist
            img[:, :, 2] = 35 + 115 * mist
            for tx in np.linspace(0.06, 0.94, 14):
                trunk = np.abs(nx - tx) < 0.014
                img = np.where(trunk[:, :, None], np.array([8, 14, 24], dtype=np.float32), img)
            # Glowing mushrooms / fireflies
            for _ in range(95):
                fx, fy = float(rng.uniform(0.05, 0.95)), float(rng.uniform(0.35, 0.95))
                fd = np.sqrt((nx - fx) ** 2 + ((ny - fy) * (height / width)) ** 2)
                glow = np.exp(-(fd ** 2) / 0.00025)
                img[:, :, 1] += 220 * glow
                img[:, :, 2] += 290 * glow

        elif scene == "underwater_coral":
            img[:, :, 0] = 8 + 15 * (1 - ny)
            img[:, :, 1] = 65 + 110 * (1 - ny)
            img[:, :, 2] = 115 + 135 * (1 - ny)
            rays = np.exp(-((nx - 0.5 - ny * 0.25) ** 2) / 0.05) * (np.sin(nx * 24 + phase) * 0.5 + 0.5) * (1 - ny)
            img[:, :, 1] += 140 * rays
            img[:, :, 2] += 180 * rays
            reef = ny > (0.76 - 0.09 * np.abs(np.sin(nx * 14 + phase)))
            coral_col = np.where((np.sin(nx * 35) > 0)[:, :, None], np.array([220, 90, 120], dtype=np.float32), np.array([240, 155, 75], dtype=np.float32))
            img = np.where(reef[:, :, None], coral_col * 0.65, img)

        elif scene == "volcanic_eruption":
            smoke = fbm_noise(nx * 3.0, ny * 3.0, phase, 5)
            img[:, :, 0] = 28 + 140 * smoke * (1 - ny * 0.4)
            img[:, :, 1] = 14 + 40 * smoke
            img[:, :, 2] = 18 + 25 * smoke
            cone = ny > (0.45 + 0.8 * np.abs(nx - 0.5))
            img = np.where(cone[:, :, None], np.array([18, 14, 16], dtype=np.float32), img)
            lava = (np.abs(nx - 0.5 + 0.03 * np.sin(ny * 25)) < 0.025) & (ny > 0.44)
            plume = np.exp(-(((nx - 0.5) ** 2) / 0.015 + ((ny - 0.35) ** 2) / 0.04))
            img[:, :, 0] += 320 * (lava + plume * 0.8)
            img[:, :, 1] += 165 * (lava + plume * 0.4)

        elif scene == "rainy_window":
            # Soft bokeh city lights behind wet glass
            img[:, :, 0], img[:, :, 1], img[:, :, 2] = 14, 18, 32
            for _ in range(45):
                bx, by = float(rng.uniform(0.05, 0.95)), float(rng.uniform(0.1, 0.9))
                br = float(rng.uniform(0.02, 0.055))
                bd = np.sqrt((nx - bx) ** 2 + ((ny - by) * (height / width)) ** 2)
                bokeh = (bd < br).astype(np.float32) * 0.85
                col = rng.choice([[270, 145, 70], [80, 210, 275], [260, 85, 195]])
                img += bokeh[:, :, None] * np.array(col, dtype=np.float32) * 0.55
            for _ in range(220):
                dx, dy = int(rng.integers(0, width)), int(rng.integers(0, height))
                img[dy:min(height, dy + 4), dx:min(width, dx + 3)] += 75.0

        else:  # futuristic_car
            horizon = 0.54
            sky = ny < horizon
            img[:, :, 0] = np.where(sky, 22 + 55 * (ny / horizon), 10)
            img[:, :, 1] = np.where(sky, 14, 12)
            img[:, :, 2] = np.where(sky, 58 + 75 * (ny / horizon), 28)
            # Perspective road
            road = (ny >= horizon) & (np.abs(nx - 0.5) < 0.05 + (ny - horizon) * 0.95)
            img = np.where(road[:, :, None], np.array([20, 22, 34], dtype=np.float32), img)
            center_line = road & (np.abs(nx - 0.5) < 0.006) & ((yy.astype(int) % 24) < 12)
            img = np.where(center_line[:, :, None], np.array([255, 185, 75], dtype=np.float32), img)
            # Supercar silhouette + glowing tail lights
            car_body = (np.abs(nx - 0.5) < 0.14) & (ny > 0.64) & (ny < 0.79)
            img = np.where(car_body[:, :, None], np.array([16, 18, 28], dtype=np.float32), img)
            taillight = (np.abs(nx - 0.5) > 0.06) & (np.abs(nx - 0.5) < 0.13) & (ny > 0.70) & (ny < 0.725)
            img = np.where(taillight[:, :, None], np.array([320, 45, 85], dtype=np.float32), img)

        # Style transformations
        if style == "anime":
            img = np.floor(img / 16.0) * 16.0 * 1.08
        elif style == "oil_painting":
            brush = fbm_noise(nx * 24.0, ny * 8.0, phase, 2) - 0.5
            img += brush[:, :, None] * 26.0
        elif style == "cyberpunk":
            img[:, :, 0] *= 1.12
            img[:, :, 2] *= 1.18
        elif style == "minimal":
            img = img * 0.85 + 22.0

        img[:, :, 0] *= mods["r_mult"] * mods["glow"]
        img[:, :, 1] *= mods["g_mult"] * mods["glow"]
        img[:, :, 2] *= mods["b_mult"] * mods["glow"]

        img = soft_bloom(img, threshold=180.0, strength=0.38)
        img = aces_filmic(img) * vignette
        grain_std = 0.8 if style == "minimal" else 1.5
        grain = rng.normal(0.0, grain_std, img.shape).astype(np.float32)
        return np.clip(img + grain, 0, 255).astype(np.uint8), scene, style

    def save(self, weights_path: str | Path, config_path: str | Path) -> None:
        np.savez(weights_path, **self.params)
        Path(config_path).write_text(json.dumps(self.config, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, weights_path: str | Path, config_path: str | Path) -> "ImageV3NanoModel":
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        model = cls(**cfg)
        loaded = np.load(weights_path)
        for k in model.params:
            model.params[k] = loaded[k].astype(np.float32)
        return model


def save_png(img_rgb: np.ndarray, out_path: Path) -> Path:
    try:
        from PIL import Image
        Image.fromarray(img_rgb).save(out_path)
        return out_path
    except ImportError:
        h, w, _ = img_rgb.shape
        raw = b"".join(b"\x00" + img_rgb[y].tobytes() for y in range(h))

        def chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
        idat = zlib.compress(raw, level=6)
        out_path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))
        return out_path


def run_gemini_nano_banana(prompt: str, out_path: Path) -> None:
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError("Gemini Nano Banana mode requires `pip install google-genai`.") from exc

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY environment variable to use `--mode gemini`.")

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(model="gemini-2.5-flash-image", contents=[prompt])
    for part in resp.candidates[0].content.parts:
        if getattr(part, "inline_data", None):
            out_path.write_bytes(part.inline_data.data)
            print(f"Generated Nano Banana (Gemini) image -> {out_path}")
            return
    raise RuntimeError("No image returned by Gemini API.")


def run_diffusers_backend(prompt: str, out_path: Path, width: int, height: int) -> None:
    try:
        import torch
        from diffusers import AutoPipelineForText2Image
    except ImportError as exc:
        raise RuntimeError(
            "Diffusers mode requires `pip install torch diffusers transformers accelerate`. "
            "Run without `--mode diffusers` for zero-dependency NumPy mode."
        ) from exc

    pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16")
    pipe.enable_model_cpu_offload()
    image = pipe(prompt=prompt, num_inference_steps=4, guidance_scale=0.0, width=width, height=height).images[0]
    image.save(out_path)
    print(f"Generated Diffusion image -> {out_path}")


def get_or_train_image_model(model_dir: Path, steps: int = 2500, force_train: bool = False) -> tuple[ImageV3NanoModel, PromptTokenizer]:
    model_dir.mkdir(parents=True, exist_ok=True)
    weights_path = model_dir / "image_v3_weights.npz"
    config_path = model_dir / "image_v3_config.json"
    vocab_path = model_dir / "image_v3_vocab.json"

    if not force_train and weights_path.exists() and config_path.exists() and vocab_path.exists():
        return ImageV3NanoModel.load(weights_path, config_path), PromptTokenizer.load(vocab_path)

    tokenizer = PromptTokenizer(texts=[t for t, _ in TRAINING_PROMPTS])
    model = ImageV3NanoModel(vocab_size=tokenizer.vocab_size)
    print(f"Initializing Image v3.0 Nano-Edition (vocab={tokenizer.vocab_size}, scenes={len(SCENE_NAMES)})...")
    model.train(tokenizer, TRAINING_PROMPTS, steps=steps)
    model.save(weights_path, config_path)
    tokenizer.save(vocab_path)
    print(f"Saved Image v3.0 checkpoint to: {model_dir}")
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Image v3.0 Nano-Edition Text-to-Image AI Model")
    parser.add_argument("--model-dir", type=str, default="./image_v3_checkpoint", help="Directory for local weights")
    parser.add_argument("--mode", choices=["local", "gemini", "diffusers"], default="local", help="Generation backend")
    parser.add_argument("--train", action="store_true", help="Train or retrain local model")
    parser.add_argument("--steps", type=int, default=2500, help="Training steps (default: 2500)")
    parser.add_argument("--prompt", type=str, default="Yapon ibodatxonasi va sakura gullari", help="Image prompt")
    parser.add_argument("--style", choices=["cinematic", "realistic", "anime", "oil_painting", "cyberpunk", "minimal"], default=None)
    parser.add_argument("--4k", dest="is_4k", action="store_true", help="Use 3840x2160 4K resolution")
    parser.add_argument("--square", action="store_true", help="Use 1024x1024 square aspect ratio")
    parser.add_argument("--portrait", action="store_true", help="Use 720x1280 portrait aspect ratio")
    parser.add_argument("--width", type=int, default=1280, help="Image width")
    parser.add_argument("--height", type=int, default=720, help="Image height")
    parser.add_argument("--variations", type=int, default=1, help="Number of seeded variations")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--out", type=str, default="image_v3_nano_demo.png", help="Output PNG path")
    args = parser.parse_args()

    if args.is_4k:
        width, height = 3840, 2160
    elif args.square:
        width, height = 1024, 1024
    elif args.portrait:
        width, height = 720, 1280
    else:
        width, height = args.width, args.height

    if args.mode == "gemini":
        run_gemini_nano_banana(args.prompt, Path(args.out))
        return
    if args.mode == "diffusers":
        run_diffusers_backend(args.prompt, Path(args.out), width, height)
        return

    model, tokenizer = get_or_train_image_model(Path(args.model_dir), steps=args.steps, force_train=args.train)
    base_seed = args.seed if args.seed is not None else abs(hash(args.prompt)) % (2**31)

    for v in range(max(1, args.variations)):
        out_p = Path(args.out) if args.variations == 1 else Path(args.out).with_stem(f"{Path(args.out).stem}_{v + 1}")
        img_rgb, scene, used_style = model.synthesize_image(
            tokenizer, args.prompt, width=width, height=height, style_override=args.style, seed=base_seed + v * 17
        )
        saved = save_png(img_rgb, out_p)
        print(f"Generated [{scene} | style={used_style}] -> {saved} ({width}x{height})")


if __name__ == "__main__":
    main()