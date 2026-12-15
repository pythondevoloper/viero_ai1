#!/usr/bin/env python3
"""
Video v2.2 AI — 100% Local 60 FPS Audio-Visual Text-to-Video Engine
===================================================================
Pure Python & NumPy local text-to-video + procedural stereo audio generator (zero API keys):
- True 60 FPS smooth physics (time-normalized motion, zero GIF 256-color loss)
- Procedural stereo soundscapes synced to each scene (ocean, thunder, fire crackle, synthwave, etc.)
- Optional external audio muxing (`--audio-file`) or silent mode (`--no-audio`)
- Direct raw RGB24 + WAV -> H.264/AAC MP4 pipe via ffmpeg
- Widescreen 16:9 (640x360 @ 60fps default, or --hd for 1280x720)
- Kling-style camera controls (zoom_in, zoom_out, pan_left, pan_right, static)
- Multi-octave fBM volumetric noise + ACES filmic tone-mapping + film grain
- Optional `--mode diffusers` for GPU Video Diffusion models

Quickstart:
    py video_v1.py --train --prompt "Yomg'ir va tungi chaqmoq" --fps 60 --out storm_60fps.mp4
    py video_v1.py --prompt "Cyberpunk neon city pan right" --hd --fps 60 --out neon_hd.mp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import time
import wave
import numpy as np


SCENE_NAMES = [
    "ocean_sunset",
    "space_orbit",
    "neon_city",
    "rain_storm",
    "fire_embers",
    "matrix_code",
    "aurora_borealis",
    "galaxy_spiral",
    "snow_winter",
    "cyber_tunnel",
]

TRAINING_SCENES: list[tuple[str, int]] = [
    ("Okean to'lqinlari va quyosh botishi", 0),
    ("Dengiz ustida qizil quyosh va suv", 0),
    ("Moviy dengiz to'lqinlari harakati", 0),
    ("Ocean waves at golden sunset", 0),
    ("Calm blue sea and glowing sun", 0),

    ("Koinotdagi sayyora va yulduzlar", 1),
    ("Kosmosda aylanayotgan halqali planeta", 1),
    ("Tungi osmon va porlayotgan yulduzlar", 1),
    ("Space planet orbiting with rings and stars", 1),
    ("Deep cosmos moon and starlight", 1),

    ("Tungi shahar chiroqlari va neon", 2),
    ("Zamonaviy shahar va rangli nurlar", 2),
    ("Kiberpank ko'cha va binolar", 2),
    ("Cyberpunk neon city lights at night", 2),
    ("Futuristic synthwave skyline grid", 2),

    ("Yomg'ir va tungi chaqmoq", 3),
    ("Kuchli yomg'ir tomchilari va momaqaldiroq", 3),
    ("Bulutli osmon va yomg'irli kecha", 3),
    ("Heavy rain storm with lightning bolts", 3),
    ("Thunderstorm in dark rainy night", 3),

    ("Olov va uchayotgan uchqunlar", 4),
    ("Issiq alanga va cho'g'lar", 4),
    ("Gulxan olovi harakati", 4),
    ("Burning fire flames and glowing embers", 4),
    ("Campfire sparks rising at night", 4),

    ("Matritsa yashil kodlari", 5),
    ("Ekranda tushayotgan dastur kodlari", 5),
    ("Kiber xaker yashil raqamlar", 5),
    ("Green matrix digital code rain", 5),
    ("Streaming terminal hacker data", 5),

    ("Shimoliy yog'du va tog'lar", 6),
    ("Osmondagi yashil va binafsha nur pardalari", 6),
    ("Qutb yog'dusi va yulduzli tun", 6),
    ("Aurora borealis northern lights over mountains", 6),
    ("Glowing green sky curtains at night", 6),

    ("Aylanayotgan galaktika spirali", 7),
    ("Somon yo'li va yulduzlar uyumi", 7),
    ("Kosmik spiral tumanlik", 7),
    ("Rotating spiral galaxy nebula core", 7),
    ("Milky way spinning star cluster", 7),

    ("Qishki o'rmon va yog'ayotgan qor", 8),
    ("Sokin kechada qor parchalari", 8),
    ("Qorli archa daraxtlari va oy", 8),
    ("Falling snowflakes in winter pine forest", 8),
    ("Snowy night landscape with moon", 8),

    ("Kiber tunnel va 3D nurlar", 9),
    ("Oldinga uchayotgan neon halqalar", 9),
    ("Tezkor portal va geometrik tunnel", 9),
    ("3D neon cyber tunnel flying forward", 9),
    ("Futuristic glowing portal warp speed", 9),
]

MODIFIER_RULES: dict[str, dict[str, float]] = {
    "tez": {"speed": 1.75}, "tezkor": {"speed": 1.75}, "fast": {"speed": 1.75}, "warp": {"speed": 2.0},
    "sekin": {"speed": 0.55}, "sokin": {"speed": 0.6}, "slow": {"speed": 0.55}, "calm": {"speed": 0.6},
    "yorqin": {"glow": 1.35}, "porlayotgan": {"glow": 1.3}, "bright": {"glow": 1.35}, "glowing": {"glow": 1.3},
    "qorong'i": {"glow": 0.72}, "dark": {"glow": 0.75},
    "qizil": {"r_mult": 1.35, "b_mult": 0.75}, "red": {"r_mult": 1.35, "b_mult": 0.75},
    "yashil": {"g_mult": 1.35, "r_mult": 0.8}, "green": {"g_mult": 1.35, "r_mult": 0.8},
    "ko'k": {"b_mult": 1.35, "r_mult": 0.8}, "moviy": {"b_mult": 1.3, "g_mult": 1.1}, "blue": {"b_mult": 1.35, "r_mult": 0.8},
    "binafsha": {"r_mult": 1.25, "b_mult": 1.35, "g_mult": 0.75}, "purple": {"r_mult": 1.25, "b_mult": 1.35, "g_mult": 0.75},
}

CAMERA_KEYWORDS = {
    "yaqinlash": "zoom_in", "zoom": "zoom_in", "dolly": "zoom_in",
    "uzoqlash": "zoom_out",
    "chapga": "pan_left", "left": "pan_left",
    "o'ngga": "pan_right", "right": "pan_right",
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

    def extract_modifiers(self, text: str, camera_override: str | None = None) -> tuple[dict[str, float], str]:
        mods = {"speed": 1.0, "glow": 1.0, "r_mult": 1.0, "g_mult": 1.0, "b_mult": 1.0}
        camera = "zoom_in"
        for tok in self._split(text):
            if tok in MODIFIER_RULES:
                for k, v in MODIFIER_RULES[tok].items():
                    mods[k] = v
            if tok in CAMERA_KEYWORDS:
                camera = CAMERA_KEYWORDS[tok]
        if camera_override:
            camera = camera_override
        return mods, camera

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"vocab": self.words}, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PromptTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(vocab=data["vocab"])


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def aces_filmic(x: np.ndarray) -> np.ndarray:
    x = np.maximum(x, 0.0) / 255.0
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0) * 255.0


def fbm_noise(nx: np.ndarray, ny: np.ndarray, t: float, octaves: int = 4) -> np.ndarray:
    val = np.zeros_like(nx)
    amp = 0.5
    freq = 3.0
    for i in range(octaves):
        phase = t * (0.4 + 0.2 * i)
        val += amp * (
            np.sin(nx * freq + phase + np.cos(ny * freq * 0.8 - phase))
            * np.cos(ny * freq - phase * 0.7 + np.sin(nx * freq * 0.9))
        )
        freq *= 2.05
        amp *= 0.5
    return 0.5 + 0.5 * val


def _fft_filter(sig: np.ndarray, sr: int, low_hz: float = 20.0, high_hz: float = 8000.0, pink: bool = False) -> np.ndarray:
    spec = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / sr)
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    if pink:
        weight = np.where(freqs > 1.0, 1.0 / np.sqrt(np.maximum(freqs, 1.0)), 0.0)
        spec *= mask * weight
    else:
        spec *= mask
    out = np.fft.irfft(spec, n=len(sig))
    mx = np.max(np.abs(out)) + 1e-8
    return out / mx


def synthesize_scene_audio(
    scene: str,
    duration: float,
    sample_rate: int = 44100,
    speed: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Generate procedural stereo PCM int16 soundscape matched to the visual scene."""
    n_samples = max(1, int(round(duration * sample_rate)))
    t = np.linspace(0.0, duration, n_samples, endpoint=False)
    rng = np.random.default_rng(seed)

    noise_l = rng.normal(0.0, 1.0, n_samples)
    noise_r = rng.normal(0.0, 1.0, n_samples)
    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)

    if scene == "ocean_sunset":
        surf_l = _fft_filter(noise_l, sample_rate, 60.0, 950.0, pink=True)
        surf_r = _fft_filter(noise_r, sample_rate, 60.0, 950.0, pink=True)
        swell = 0.45 + 0.55 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.35 * speed * t))
        pad = 0.14 * np.sin(2 * np.pi * 110.0 * t) + 0.09 * np.sin(2 * np.pi * 164.8 * t)
        left = 0.60 * surf_l * swell + pad
        right = 0.60 * surf_r * (0.45 + 0.55 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.35 * speed * t + 0.4))) + pad

    elif scene == "space_orbit":
        drone_l = 0.32 * np.sin(2 * np.pi * 55.0 * t) + 0.18 * np.sin(2 * np.pi * 82.5 * t + 0.3 * np.sin(0.8 * t))
        drone_r = 0.32 * np.sin(2 * np.pi * 55.3 * t) + 0.18 * np.sin(2 * np.pi * 110.0 * t + 0.3 * np.cos(0.8 * t))
        air_l = 0.12 * _fft_filter(noise_l, sample_rate, 180.0, 1400.0, pink=True)
        air_r = 0.12 * _fft_filter(noise_r, sample_rate, 180.0, 1400.0, pink=True)
        left, right = drone_l + air_l, drone_r + air_r

    elif scene == "neon_city":
        beat_hz = 2.0 * speed
        pulse = np.exp(-4.5 * ((t * beat_hz) % 1.0))
        bass_freq = np.where(((t * beat_hz).astype(int) % 4) < 2, 65.41, 73.42)
        bass = 0.42 * np.tanh(1.8 * np.sin(2 * np.pi * bass_freq * t)) * (0.35 + 0.65 * pulse)
        arp = 0.16 * np.sin(2 * np.pi * (261.63 + 65.41 * ((t * beat_hz * 2).astype(int) % 4)) * t) * np.exp(-6.0 * ((t * beat_hz * 2) % 1.0))
        hiss = 0.10 * _fft_filter(noise_l, sample_rate, 1200.0, 6500.0, pink=True)
        left = bass + arp * 0.8 + hiss
        right = bass + arp * 1.1 + 0.10 * _fft_filter(noise_r, sample_rate, 1200.0, 6500.0, pink=True)

    elif scene == "rain_storm":
        rain_l = 0.45 * _fft_filter(noise_l, sample_rate, 500.0, 7500.0, pink=True)
        rain_r = 0.45 * _fft_filter(noise_r, sample_rate, 500.0, 7500.0, pink=True)
        # Sync thunder rumble with the lightning flash cycle (0.55 < sec % 1.4 < 0.65)
        sec = t * speed
        cycle_pos = sec % 1.4
        thunder_env = np.where(cycle_pos >= 0.55, np.exp(-2.8 * (cycle_pos - 0.55)), 0.0)
        rumble_l = 0.70 * _fft_filter(noise_l, sample_rate, 32.0, 190.0, pink=True) * thunder_env
        rumble_r = 0.70 * _fft_filter(noise_r, sample_rate, 32.0, 190.0, pink=True) * thunder_env
        left, right = rain_l + rumble_l, rain_r + rumble_r

    elif scene == "fire_embers":
        roar_l = 0.42 * _fft_filter(noise_l, sample_rate, 40.0, 420.0, pink=True)
        roar_r = 0.42 * _fft_filter(noise_r, sample_rate, 40.0, 420.0, pink=True)
        crackles_l = np.zeros(n_samples)
        crackles_r = np.zeros(n_samples)
        n_pops = max(8, int(18 * duration))
        for idx in rng.integers(0, max(1, n_samples - 400), n_pops):
            pop_len = int(rng.integers(120, 380))
            pop = rng.normal(0, 1, pop_len) * np.exp(-np.linspace(0, 8, pop_len))
            if rng.random() < 0.5:
                crackles_l[idx:idx + pop_len] += 0.65 * pop
            else:
                crackles_r[idx:idx + pop_len] += 0.65 * pop
        left, right = roar_l + crackles_l, roar_r + crackles_r

    elif scene == "matrix_code":
        hum = 0.16 * np.sin(2 * np.pi * 90.0 * t)
        stream = np.zeros(n_samples)
        step = max(1, int(sample_rate / (12.0 * speed)))
        for s in range(0, n_samples - 800, step):
            f_blip = float(rng.choice([523.25, 659.25, 783.99, 1046.5, 1318.5]))
            blen = min(700, n_samples - s)
            bt = np.arange(blen) / sample_rate
            stream[s:s + blen] += 0.25 * np.sin(2 * np.pi * f_blip * bt) * np.exp(-14.0 * bt)
        left = hum + stream * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t))
        right = hum + stream * (0.6 + 0.4 * np.cos(2 * np.pi * 0.7 * t))

    elif scene == "aurora_borealis":
        pad_l = (
            0.20 * np.sin(2 * np.pi * 220.0 * t)
            + 0.15 * np.sin(2 * np.pi * 329.63 * t + 0.4 * np.sin(0.5 * t))
            + 0.10 * np.sin(2 * np.pi * 493.88 * t)
        )
        pad_r = (
            0.20 * np.sin(2 * np.pi * 220.5 * t)
            + 0.15 * np.sin(2 * np.pi * 330.2 * t + 0.4 * np.cos(0.5 * t))
            + 0.10 * np.sin(2 * np.pi * 495.0 * t)
        )
        wind_l = 0.16 * _fft_filter(noise_l, sample_rate, 160.0, 900.0, pink=True)
        wind_r = 0.16 * _fft_filter(noise_r, sample_rate, 160.0, 900.0, pink=True)
        left, right = pad_l + wind_l, pad_r + wind_r

    elif scene == "galaxy_spiral":
        pan = 0.5 + 0.5 * np.sin(2 * np.pi * 0.4 * speed * t)
        chord = 0.22 * np.sin(2 * np.pi * 73.42 * t) + 0.16 * np.sin(2 * np.pi * 146.83 * t) + 0.12 * np.sin(2 * np.pi * 220.0 * t)
        shimmer_l = 0.16 * _fft_filter(noise_l, sample_rate, 250.0, 1800.0, pink=True)
        shimmer_r = 0.16 * _fft_filter(noise_r, sample_rate, 250.0, 1800.0, pink=True)
        left = chord * (0.6 + 0.4 * pan) + shimmer_l
        right = chord * (1.0 - 0.4 * pan) + shimmer_r

    elif scene == "snow_winter":
        gust = 0.45 + 0.55 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.45 * speed * t))
        wind_l = 0.42 * _fft_filter(noise_l, sample_rate, 200.0, 1600.0, pink=True) * gust
        wind_r = 0.42 * _fft_filter(noise_r, sample_rate, 200.0, 1600.0, pink=True) * gust
        chimes = np.zeros(n_samples)
        for idx_c, f_note in enumerate([880.0, 1046.5, 1318.5, 1567.98]):
            pos = int((idx_c + 0.4) / 4.5 * n_samples)
            if pos < n_samples - 2000:
                clen = min(int(0.8 * sample_rate), n_samples - pos)
                ct = np.arange(clen) / sample_rate
                chimes[pos:pos + clen] += 0.16 * np.sin(2 * np.pi * f_note * ct) * np.exp(-4.0 * ct)
        left, right = wind_l + chimes, wind_r + chimes * 0.9

    else:  # cyber_tunnel
        whoosh = 0.25 * _fft_filter(noise_l, sample_rate, 140.0, 2600.0, pink=True) * (0.4 + 0.6 * np.sin(2 * np.pi * 0.8 * speed * t) ** 2)
        riser_freq = 85.0 + 95.0 * (t / max(duration, 1e-3))
        pulse = 0.35 + 0.65 * np.exp(-5.0 * ((t * 2.5 * speed) % 1.0))
        synth = 0.36 * np.tanh(1.6 * np.sin(2 * np.pi * riser_freq * t)) * pulse
        left = synth + whoosh
        right = synth + 0.25 * _fft_filter(noise_r, sample_rate, 140.0, 2600.0, pink=True) * (0.4 + 0.6 * np.cos(2 * np.pi * 0.8 * speed * t) ** 2)

    # Smooth fade-in and fade-out to prevent clicks
    fade_len = min(int(0.15 * sample_rate), n_samples // 4)
    if fade_len > 0:
        env = np.ones(n_samples, dtype=np.float64)
        env[:fade_len] = np.linspace(0.0, 1.0, fade_len)
        env[-fade_len:] = np.linspace(1.0, 0.0, fade_len)
        left *= env
        right *= env

    stereo = np.stack([left, right], axis=-1)
    stereo = np.clip(np.tanh(stereo * 0.95), -0.98, 0.98)
    return (stereo * 32767.0).astype(np.int16)


def write_wav_file(pcm_stereo: np.ndarray, wav_path: Path, sample_rate: int = 44100) -> None:
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_stereo.tobytes())


class VideoV1Model:
    def __init__(self, vocab_size: int, hidden_dim: int = 64, n_scenes: int = len(SCENE_NAMES), seed: int = 42):
        self.config = {"vocab_size": int(vocab_size), "hidden_dim": int(hidden_dim), "n_scenes": int(n_scenes)}
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.n_scenes = n_scenes

        rng = np.random.default_rng(seed)
        self.params = {
            "w1": rng.normal(0.0, 0.08, (vocab_size, hidden_dim)).astype(np.float32),
            "b1": np.zeros((hidden_dim,), dtype=np.float32),
            "w2": rng.normal(0.0, 0.08, (hidden_dim, n_scenes)).astype(np.float32),
            "b2": np.zeros((n_scenes,), dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = np.tanh(x @ self.params["w1"] + self.params["b1"])
        logits = h @ self.params["w2"] + self.params["b2"]
        return logits, h

    def train(self, tokenizer: PromptTokenizer, dataset: list[tuple[str, int]], steps: int = 600, lr: float = 0.02) -> None:
        X = np.stack([tokenizer.encode_bow(t) for t, _ in dataset])
        Y = np.array([lbl for _, lbl in dataset], dtype=np.int64)
        n = len(dataset)
        t0 = time.time()
        beta1, beta2, eps, wd = 0.9, 0.999, 1e-8, 1e-4

        for step in range(1, steps + 1):
            logits, h = self.forward(X)
            probs = softmax(logits, axis=-1)
            nll = -np.log(np.clip(probs[np.arange(n), Y], 1e-9, 1.0))
            loss = float(np.mean(nll))

            d_logits = probs.copy()
            d_logits[np.arange(n), Y] -= 1.0
            d_logits /= n

            grads = {"w2": h.T @ d_logits, "b2": np.sum(d_logits, axis=0)}
            dh = d_logits @ self.params["w2"].T
            d_pre = dh * (1.0 - h * h)
            grads["w1"] = X.T @ d_pre
            grads["b1"] = np.sum(d_pre, axis=0)

            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * step / steps)))
            b1c, b2c = 1.0 - beta1**step, 1.0 - beta2**step
            for k, p in self.params.items():
                g = grads[k] + wd * p
                self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g
                self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (g * g)
                p -= cur_lr * (self.m[k] / b1c) / (np.sqrt(self.v[k] / b2c) + eps)

            if step == 1 or step % 200 == 0 or step == steps:
                acc = float(np.mean(np.argmax(probs, axis=-1) == Y)) * 100.0
                print(f"[VideoV2.2] step {step:3d}/{steps} | loss: {loss:.4f} | acc: {acc:.1f}% | {time.time() - t0:.2f}s")

    def predict_scene(self, tokenizer: PromptTokenizer, prompt: str) -> tuple[str, np.ndarray]:
        x = tokenizer.encode_bow(prompt)[None, :]
        logits, _ = self.forward(x)
        probs = softmax(logits, axis=-1)[0]
        return SCENE_NAMES[int(np.argmax(probs))], probs

    def synthesize_frames(
        self,
        tokenizer: PromptTokenizer,
        prompt: str,
        width: int = 640,
        height: int = 360,
        n_frames: int = 150,
        fps: int = 60,
        camera_override: str | None = None,
        seed: int | None = None,
    ) -> tuple[list[np.ndarray], str, str, float]:
        scene, _ = self.predict_scene(tokenizer, prompt)
        mods, camera = tokenizer.extract_modifiers(prompt, camera_override)
        rng = np.random.default_rng(seed if seed is not None else abs(hash(prompt)) % (2**31))

        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        base_nx = xx / width
        base_ny = yy / height

        # Time-normalized particle speeds (pixels per second) for consistent 24/30/60 FPS physics
        star_x, star_y = rng.uniform(0, width, 180), rng.uniform(0, height, 180)
        star_p, star_s = rng.uniform(0, 2 * np.pi, 180), rng.choice([1, 1, 2], 180)
        drop_x, drop_y, drop_spd = rng.uniform(0, width, 180), rng.uniform(0, height, 180), rng.uniform(180.0, 340.0, 180)
        ember_x, ember_y, ember_spd = rng.uniform(width * 0.2, width * 0.8, 120), rng.uniform(0, height, 120), rng.uniform(55.0, 130.0, 120)
        snow_x, snow_y, snow_spd, snow_sz = rng.uniform(0, width, 190), rng.uniform(0, height, 190), rng.uniform(35.0, 85.0, 190), rng.choice([1, 2, 3], 190)
        cols = width // 8
        mat_y, mat_spd = rng.uniform(0, height, cols), rng.uniform(95.0, 220.0, cols)

        raw_frames: list[np.ndarray] = []

        for f in range(n_frames):
            sec = (f / max(fps, 1)) * mods["speed"]
            prog = f / max(n_frames - 1, 1)
            t = 2.5 * sec

            zoom = 1.0
            pan_x, pan_y = 0.0, 0.0
            if camera == "zoom_in":
                zoom = 1.0 + 0.18 * prog
            elif camera == "zoom_out":
                zoom = 1.18 - 0.18 * prog
            elif camera == "pan_left":
                pan_x = -0.10 * prog
            elif camera == "pan_right":
                pan_x = 0.10 * prog

            nx = (base_nx - 0.5) / zoom + 0.5 + pan_x
            ny = (base_ny - 0.5) / zoom + 0.5 + pan_y
            cx, cy = nx - 0.5, (ny - 0.5) * (height / width)
            rad = np.sqrt(cx * cx + cy * cy) + 1e-5
            ang = np.arctan2(cy, cx)
            vignette = np.clip(1.10 - 0.45 * (rad ** 1.5), 0.52, 1.0)[:, :, None]

            img = np.zeros((height, width, 3), dtype=np.float32)

            if scene == "ocean_sunset":
                horizon = 0.48
                sky = ny < horizon
                clouds = fbm_noise(nx * 1.4, ny * 2.2, t * 0.5, octaves=4)
                img[:, :, 0] = np.where(sky, 45 + 210 * (ny / horizon) + 45 * clouds, 12)
                img[:, :, 1] = np.where(sky, 25 + 110 * (ny / horizon) + 25 * clouds, 52 + 24 * clouds)
                img[:, :, 2] = np.where(sky, 105 - 45 * (ny / horizon) + 20 * clouds, 125 + 35 * clouds)

                sun_x, sun_y = 0.5, horizon - 0.12
                sdist = np.sqrt((nx - sun_x) ** 2 + ((ny - sun_y) * (height / width)) ** 2)
                sun = np.exp(-(sdist ** 2) / 0.006)
                halo = np.exp(-(sdist ** 2) / 0.055) * 0.55
                img[:, :, 0] += 320 * (sun + halo)
                img[:, :, 1] += 220 * sun + 110 * halo
                img[:, :, 2] += 95 * sun + 35 * halo

                wave = fbm_noise(nx * 5.0, ny * 14.0 - t * 0.8, t * 1.6, octaves=3)
                water = ny >= horizon
                shimmer = np.exp(-((nx - sun_x) ** 2) / np.maximum(0.01, 0.01 + 0.025 * (ny - horizon))) * (wave ** 2)
                img[:, :, 0] += np.where(water, 260 * shimmer, 0)
                img[:, :, 1] += np.where(water, 155 * shimmer + 18 * wave, 0)
                img[:, :, 2] += np.where(water, 45 * wave, 0)

            elif scene == "space_orbit":
                neb = fbm_noise(nx * 1.5, ny * 1.5, t * 0.3, octaves=4)
                img[:, :, 0] = 8 + 55 * (neb ** 1.6)
                img[:, :, 1] = 10 + 25 * (neb ** 1.8)
                img[:, :, 2] = 28 + 95 * neb

                for sx, sy, sp, sz in zip(star_x, star_y, star_p, star_s):
                    ix, iy = int(sx + sec * 8.0) % width, int(sy) % height
                    b = 150 + 115 * np.sin(t * 2 + sp)
                    img[iy:min(height, iy + sz), ix:min(width, ix + sz)] = [b, b, min(280, b + 25)]

                px, py = 0.5 + 0.12 * np.cos(t), 0.5 + 0.04 * np.sin(t)
                pdx, pdy = nx - px, (ny - py) * (height / width)
                pdist = np.sqrt(pdx * pdx + pdy * pdy)
                ring_d = np.abs(pdx * 0.34 + pdy * 0.94)
                ring = (pdist > 0.14) & (pdist < 0.24) & (ring_d < 0.03)
                img[:, :, 0] = np.where(ring, 200, img[:, :, 0])
                img[:, :, 1] = np.where(ring, 170, img[:, :, 1])
                img[:, :, 2] = np.where(ring, 135, img[:, :, 2])

                planet = pdist < 0.125
                tex = fbm_noise(pdx * 6, pdy * 6, t * 0.2, octaves=3)
                shade = np.clip(0.3 + 0.95 * (pdx + 0.11) / 0.22, 0.12, 1.1)
                atmo = np.exp(-((pdist - 0.125) ** 2) / 0.00025) * 140
                img[:, :, 0] = np.where(planet, (190 + 60 * tex) * shade, img[:, :, 0] + atmo * 0.55)
                img[:, :, 1] = np.where(planet, (105 + 40 * tex) * shade, img[:, :, 1] + atmo * 0.85)
                img[:, :, 2] = np.where(planet, (80 + 30 * tex) * shade, img[:, :, 2] + atmo)

            elif scene == "neon_city":
                horizon = 0.55
                sky = ny < horizon
                img[:, :, 0] = np.where(sky, 16 + 40 * (ny / horizon), 10)
                img[:, :, 1] = np.where(sky, 10, 8)
                img[:, :, 2] = np.where(sky, 42 + 55 * (ny / horizon), 28)

                floor = ny >= horizon
                fy = np.maximum(ny - horizon, 0.01)
                gx = np.abs(np.sin((nx - 0.5) / fy * 4.5)) > 0.92
                gy = np.abs(np.sin(2.6 / fy + t * 3.0)) > 0.90
                grid_glow = floor & (gx | gy)
                img[:, :, 0] += np.where(grid_glow, 240, 0)
                img[:, :, 2] += np.where(grid_glow, 270, 0)

                for idx_b, (bx, bh) in enumerate(zip([0.12, 0.25, 0.39, 0.55, 0.71, 0.86], [0.34, 0.46, 0.28, 0.48, 0.38, 0.30])):
                    bmask = (np.abs(nx - bx) < 0.052) & (ny > (horizon - bh)) & sky
                    img[:, :, 0] = np.where(bmask, 18, img[:, :, 0])
                    img[:, :, 1] = np.where(bmask, 20, img[:, :, 1])
                    img[:, :, 2] = np.where(bmask, 36, img[:, :, 2])
                    win = bmask & ((xx.astype(int) % 9 < 4) & (yy.astype(int) % 11 < 5))
                    pulse = 0.5 + 0.5 * np.sin(t * 2.5 + idx_b)
                    img[:, :, 0] = np.where(win, 260 * pulse, img[:, :, 0])
                    img[:, :, 1] = np.where(win, 95 + 130 * (1 - pulse), img[:, :, 1])
                    img[:, :, 2] = np.where(win, 280, img[:, :, 2])

            elif scene == "rain_storm":
                flash = 160.0 if (0.55 < sec % 1.4 < 0.65) else 0.0
                cloud = fbm_noise(nx * 2.0, ny * 1.8, t * 0.7, octaves=4)
                img[:, :, 0] = 12 + 24 * cloud + flash * 0.8
                img[:, :, 1] = 18 + 28 * cloud + flash * 0.85
                img[:, :, 2] = 36 + 40 * cloud + flash
                if flash > 0:
                    bx = 0.48 + 0.04 * np.sin(ny * 30 + sec * 10)
                    bolt = np.exp(-((nx - bx) ** 2) / 0.0001) * (ny < 0.78)
                    img += bolt[:, :, None] * np.array([250, 260, 300], dtype=np.float32)
                for i in range(len(drop_x)):
                    dy = int((drop_y[i] + sec * drop_spd[i]) % height)
                    dx = int((drop_x[i] + sec * 35.0) % width)
                    img[dy:min(height, dy + 9), dx, :] = [160, 205, 255]

            elif scene == "fire_embers":
                turb = fbm_noise(nx * 4.0, ny * 3.0 - t * 1.4, t * 1.8, octaves=4) - 0.5
                base = np.exp(-(((nx - 0.5 + turb * 0.18) ** 2) / 0.07 + ((1.0 - ny) ** 2) / 0.30))
                core = np.exp(-(((nx - 0.5 + turb * 0.08) ** 2) / 0.02 + ((1.0 - ny) ** 2) / 0.14))
                img[:, :, 0] = 310 * base + 140 * core
                img[:, :, 1] = 140 * (base ** 1.35) + 210 * core
                img[:, :, 2] = 24 * (base ** 2.2) + 95 * core
                for i in range(len(ember_x)):
                    ey = int((ember_y[i] - sec * ember_spd[i]) % height)
                    ex = int((ember_x[i] + 12 * np.sin(t * 1.5 + i)) % width)
                    img[ey:min(height, ey + 2), ex:min(width, ex + 2)] = [280, 230, 100]

            elif scene == "matrix_code":
                img[:, :, 1] = 10
                for c in range(cols):
                    head_y = int((mat_y[c] + sec * mat_spd[c]) % height)
                    cx_pos = c * 8 + 2
                    for tail in range(18):
                        ty = (head_y - tail * 5) % height
                        bright = max(0, 270 - tail * 15)
                        img[ty:min(height, ty + 3), cx_pos:min(width, cx_pos + 4), 1] = bright
                        if tail == 0:
                            img[ty:min(height, ty + 3), cx_pos:min(width, cx_pos + 4)] = [220, 280, 220]

            elif scene == "aurora_borealis":
                img[:, :, 0], img[:, :, 1], img[:, :, 2] = 8, 14, 34
                for sx, sy, sp, _ in zip(star_x, star_y, star_p, star_s):
                    if sy < height * 0.72:
                        b = 130 + 100 * np.sin(t + sp)
                        img[int(sy), int(sx)] = [b, b, b]
                aur = fbm_noise(nx * 2.5, ny * 1.5, t * 0.8, octaves=4)
                wave_y = 0.34 + 0.08 * np.sin(nx * 6 + t)
                curtain = np.exp(-((ny - wave_y) ** 2) / 0.016) * (0.4 + 0.9 * aur)
                img[:, :, 0] += 60 * curtain
                img[:, :, 1] += 280 * curtain
                img[:, :, 2] += 190 * curtain
                mtn = ny > (0.76 - 0.13 * np.abs(np.sin(nx * 4.2)))
                img = np.where(mtn[:, :, None], np.array([10, 12, 18], dtype=np.float32), img)

            elif scene == "galaxy_spiral":
                img[:, :, 2] = 18
                gas = fbm_noise(nx * 3.0, ny * 3.0, t * 0.4, octaves=4)
                spiral = np.cos(2.0 * ang - 9.0 * rad + t * 2.0) * 0.5 + 0.5
                arm = (spiral ** 2.0) * np.exp(-rad * 3.5) * (0.5 + 0.8 * gas)
                core = np.exp(-(rad ** 2) / 0.012)
                img[:, :, 0] += 240 * arm + 300 * core
                img[:, :, 1] += 160 * arm + 250 * core
                img[:, :, 2] += 290 * arm + 200 * core
                for sx, sy, sp, _ in zip(star_x, star_y, star_p, star_s):
                    img[int(sy), int(sx)] += 130 + 90 * np.sin(t + sp)

            elif scene == "snow_winter":
                img[:, :, 0], img[:, :, 1], img[:, :, 2] = 14 + 12 * ny, 22 + 18 * ny, 48 + 26 * ny
                moon = np.exp(-(((nx - 0.78) ** 2 + ((ny - 0.22) * (height / width)) ** 2) / 0.004))
                img += moon[:, :, None] * np.array([260, 265, 280], dtype=np.float32)
                hill = ny > (0.78 + 0.05 * np.sin(nx * 6))
                img = np.where(hill[:, :, None], np.array([210, 222, 240], dtype=np.float32), img)
                for i in range(len(snow_x)):
                    sy = int((snow_y[i] + sec * snow_spd[i]) % height)
                    sx = int((snow_x[i] + 9 * np.sin(t + i)) % width)
                    sz = int(snow_sz[i])
                    img[sy:min(height, sy + sz), sx:min(width, sx + sz)] = [255, 260, 270]

            else:  # cyber_tunnel
                depth = 1.0 / (rad + 0.05)
                ring_wave = np.sin(depth * 2.4 - t * 4.0)
                spoke = np.cos(ang * 8.0 + t * 0.5)
                neon = np.clip((ring_wave > 0.65).astype(np.float32) + (spoke > 0.88).astype(np.float32) * 0.6, 0, 1.5)
                img[:, :, 0] = 18 + 230 * neon * (0.5 + 0.5 * np.sin(t))
                img[:, :, 1] = 14 + 200 * neon * (0.5 + 0.5 * np.cos(t))
                img[:, :, 2] = 36 + 270 * neon

            img[:, :, 0] *= mods["r_mult"] * mods["glow"]
            img[:, :, 1] *= mods["g_mult"] * mods["glow"]
            img[:, :, 2] *= mods["b_mult"] * mods["glow"]
            img = aces_filmic(img) * vignette
            grain = rng.normal(0.0, 2.0, img.shape).astype(np.float32)
            raw_frames.append(np.clip(img + grain, 0, 255))

        frames = []
        alpha = 0.88 if fps >= 50 else 0.82
        for i in range(len(raw_frames)):
            blended = raw_frames[0] if i == 0 else (alpha * raw_frames[i] + (1.0 - alpha) * raw_frames[i - 1])
            frames.append(np.clip(blended, 0, 255).astype(np.uint8))

        return frames, scene, camera, mods["speed"]

    def save(self, weights_path: str | Path, config_path: str | Path) -> None:
        np.savez(weights_path, **self.params)
        Path(config_path).write_text(json.dumps(self.config, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, weights_path: str | Path, config_path: str | Path) -> "VideoV1Model":
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        model = cls(**cfg)
        loaded = np.load(weights_path)
        for k in model.params:
            model.params[k] = loaded[k].astype(np.float32)
        return model


def save_video_file(
    frames: list[np.ndarray],
    out_path: Path,
    fps: int = 60,
    audio_pcm: np.ndarray | None = None,
    audio_file: Path | None = None,
    sample_rate: int = 44100,
) -> Path:
    """Save frames at exact FPS with optional stereo audio (H.264 + AAC MP4 via ffmpeg)."""
    suffix = out_path.suffix.lower()
    h, w, _ = frames[0].shape

    if suffix == ".mp4" and shutil.which("ffmpeg"):
        tmp_wav: Path | None = None
        try:
            audio_input: Path | None = None
            loop_audio = False
            if audio_file is not None and audio_file.exists():
                audio_input = audio_file
                loop_audio = True
            elif audio_pcm is not None:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tmp_wav = Path(tf.name)
                write_wav_file(audio_pcm, tmp_wav, sample_rate=sample_rate)
                audio_input = tmp_wav

            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
                "-i", "-",
            ]
            if audio_input is not None:
                if loop_audio:
                    cmd.extend(["-stream_loop", "-1"])
                cmd.extend(["-i", str(audio_input)])

            cmd.extend([
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "faststart",
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            ])
            if audio_input is not None:
                cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])

            cmd.append(str(out_path))

            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            assert proc.stdin is not None
            for fr in frames:
                proc.stdin.write(fr.tobytes())
            proc.stdin.close()
            proc.wait()
            if proc.returncode == 0:
                return out_path
        finally:
            if tmp_wav is not None and tmp_wav.exists():
                tmp_wav.unlink(missing_ok=True)

    if suffix in {".gif", ".mp4"}:
        try:
            from PIL import Image
            gif_path = out_path if suffix == ".gif" else out_path.with_suffix(".gif")
            pil_frames = [Image.fromarray(fr) for fr in frames]
            pil_frames[0].save(
                gif_path, save_all=True, append_images=pil_frames[1:], duration=max(10, int(1000 / max(fps, 1))), loop=0
            )
            return gif_path
        except ImportError:
            out_path = out_path.with_suffix(".avi")

    n = len(frames)
    frame_size = w * h * 3
    raw_frames = [fr[:, :, ::-1].tobytes() for fr in frames]
    movi_data = b"".join(b"00db" + struct.pack("<I", frame_size) + rf for rf in raw_frames)
    movi_list = b"LIST" + struct.pack("<I", 4 + len(movi_data)) + b"movi" + movi_data
    avih = struct.pack("<14I", int(1_000_000 / max(fps, 1)), w * h * 3 * fps, 0, 0x10, n, 0, 1, frame_size, w, h, 0, 0, 0, 0)
    avih_chunk = b"avih" + struct.pack("<I", len(avih)) + avih
    strh = struct.pack("<4s4sIHHIIIIII4I", b"vids", b"DIB ", 0, 0, 0, 0, 1, fps, 0, n, frame_size, 0, 0, 0, w, h)
    strh_chunk = b"strh" + struct.pack("<I", len(strh)) + strh
    strf = struct.pack("<IiiHHIIiiII", 40, w, -h, 1, 24, 0, frame_size, 0, 0, 0, 0)
    strf_chunk = b"strf" + struct.pack("<I", len(strf)) + strf
    strl_list = b"LIST" + struct.pack("<I", 4 + len(strh_chunk) + len(strf_chunk)) + b"strl" + strh_chunk + strf_chunk
    hdrl_list = b"LIST" + struct.pack("<I", 4 + len(avih_chunk) + len(strl_list)) + b"hdrl" + avih_chunk + strl_list
    riff_body = b"AVI " + hdrl_list + movi_list
    out_path.write_bytes(b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body)
    return out_path


def run_diffusers_backend(prompt: str, out_path: Path, n_frames: int, fps: int) -> None:
    try:
        import torch
        from diffusers import DiffusionPipeline
        from diffusers.utils import export_to_video
    except ImportError as exc:
        raise RuntimeError(
            "Diffusers mode requires `pip install torch diffusers transformers accelerate`. "
            "Run without `--mode diffusers` for zero-dependency NumPy mode."
        ) from exc

    pipe = DiffusionPipeline.from_pretrained("ali-vilab/text-to-video-ms-1.7b", torch_dtype=torch.float16, variant="fp16")
    pipe.enable_model_cpu_offload()
    video_frames = pipe(prompt, num_frames=n_frames).frames[0]
    export_to_video(video_frames, str(out_path), fps=fps)
    print(f"Generated Diffusion video -> {out_path}")


def get_or_train_video_model(model_dir: Path, steps: int = 600, force_train: bool = False) -> tuple[VideoV1Model, PromptTokenizer]:
    model_dir.mkdir(parents=True, exist_ok=True)
    weights_path = model_dir / "video_v1_weights.npz"
    config_path = model_dir / "video_v1_config.json"
    vocab_path = model_dir / "video_v1_vocab.json"

    if not force_train and weights_path.exists() and config_path.exists() and vocab_path.exists():
        return VideoV1Model.load(weights_path, config_path), PromptTokenizer.load(vocab_path)

    tokenizer = PromptTokenizer(texts=[t for t, _ in TRAINING_SCENES])
    model = VideoV1Model(vocab_size=tokenizer.vocab_size)
    print(f"Initializing Video v2.2 (vocab={tokenizer.vocab_size}, scenes={len(SCENE_NAMES)})...")
    model.train(tokenizer, TRAINING_SCENES, steps=steps)
    model.save(weights_path, config_path)
    tokenizer.save(vocab_path)
    print(f"Saved Video v2.2 checkpoint to: {model_dir}")
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Video v2.2 Local 60 FPS Audio-Visual AI Model")
    parser.add_argument("--model-dir", type=str, default="./video_v1_checkpoint", help="Directory for local weights")
    parser.add_argument("--mode", choices=["local", "diffusers"], default="local", help="Generation backend")
    parser.add_argument("--train", action="store_true", help="Train or retrain local model")
    parser.add_argument("--steps", type=int, default=600, help="Training steps")
    parser.add_argument("--prompt", type=str, default="Yomg'ir va tungi chaqmoq", help="Video prompt")
    parser.add_argument("--camera", choices=["zoom_in", "zoom_out", "pan_left", "pan_right", "static"], default=None)
    parser.add_argument("--fps", type=int, default=60, help="Frames per second (default: 60)")
    parser.add_argument("--duration", type=float, default=2.5, help="Video duration in seconds")
    parser.add_argument("--frames", type=int, default=None, help="Override total frame count")
    parser.add_argument("--hd", action="store_true", help="Use 1280x720 HD resolution")
    parser.add_argument("--width", type=int, default=640, help="Frame width")
    parser.add_argument("--height", type=int, default=360, help="Frame height")
    parser.add_argument("--audio-file", type=str, default=None, help="Optional external audio file (.mp3/.wav) to attach")
    parser.add_argument("--no-audio", action="store_true", help="Disable procedural stereo audio")
    parser.add_argument("--out", type=str, default="video_v2_audio_60fps.mp4", help="Output path (.mp4, .gif, .avi)")
    parser.add_argument("--demo", action="store_true", help="Generate sample 60 FPS audio-visual demos")
    args = parser.parse_args()

    width, height = (1280, 720) if args.hd else (args.width, args.height)
    n_frames = args.frames if args.frames is not None else max(1, int(round(args.duration * args.fps)))
    actual_duration = n_frames / max(args.fps, 1)

    if args.mode == "diffusers":
        run_diffusers_backend(args.prompt, Path(args.out), n_frames, args.fps)
        return

    model, tokenizer = get_or_train_video_model(Path(args.model_dir), steps=args.steps, force_train=args.train)

    prompts = (
        ["Yomg'ir va tungi chaqmoq", "Olov va uchayotgan uchqunlar", "Tungi shahar chiroqlari va neon"]
        if args.demo
        else [args.prompt]
    )

    ext_audio = Path(args.audio_file) if args.audio_file else None
    for idx, p in enumerate(prompts):
        frames, scene, cam, speed = model.synthesize_frames(
            tokenizer, p, width=width, height=height, n_frames=n_frames, fps=args.fps, camera_override=args.camera
        )
        audio_pcm = None
        if not args.no_audio and ext_audio is None:
            audio_pcm = synthesize_scene_audio(
                scene, actual_duration, sample_rate=44100, speed=speed, seed=abs(hash(p)) % (2**31)
            )
        out_name = f"video_v2_demo_{idx + 1}.mp4" if args.demo else args.out
        saved_path = save_video_file(frames, Path(out_name), fps=args.fps, audio_pcm=audio_pcm, audio_file=ext_audio)
        audio_tag = "ext-audio" if ext_audio else ("no-audio" if args.no_audio else "stereo-44.1kHz")
        print(f"Generated [{scene} | cam={cam} | {audio_tag}] -> {saved_path} ({len(frames)} frames, {width}x{height} @ {args.fps}fps)")


if __name__ == "__main__":
    main()