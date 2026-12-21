import argparse
import os
import sys
from pathlib import Path

from . import __version__
from .llm_client import ask_model, fetch_model_url

DENY_PATTERNS = ("..", "~", "/etc/passwd", "/etc/shadow", "rm -rf /")


def safe_path(base: Path, target: str) -> Path:
    """Ruxsat etilgan papkadan chiqib ketishni bloklaydi."""
    base = base.resolve()
    p = (base / target).resolve()
    if p != base and base not in p.parents:
        raise ValueError(f"Ruxsat etilmagan yo'l: {target}")
    for pat in DENY_PATTERNS:
        if pat in target:
            raise ValueError(f"Taqiqlangan naqsh: {pat}")
    return p


def check_environment() -> None:
    """Ishga tushishdan oldin muhitni tekshiradi."""
    if sys.version_info < (3, 10):
        print(
            f"Xato: Viero Python 3.10+ talab qiladi. Sizda: {sys.version.split()[0]}\n"
            "Yangilash: https://www.python.org/downloads/",
            file=sys.stderr,
        )
        sys.exit(1)

    # Kutubxonalar borligini tekshirish (pip ularni o'rnatgan bo'lishi kerak)
    missing = []
    for mod in ("httpx",):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        print(
            f"Xato: kerakli kutubxonalar topilmadi: {', '.join(missing)}\n"
            "Qayta o'rnatish: pip install --force-reinstall viero",
            file=sys.stderr,
        )
        sys.exit(1)


def main(argv: list[str] | None = None) -> None:
    check_environment()

    parser = argparse.ArgumentParser(
        prog="viero",
        description="Viero AI — o'zbek tilidagi CLI yordamchi",
    )
    parser.add_argument("prompt", nargs="*", help="Savol yoki buyruq matni")
    parser.add_argument("-m", "--model-url", action="store_true", help="Joriy model URL ini ko'rsatish")
    parser.add_argument("-v", "--version", action="store_true", help="Versiyani ko'rsatish")
    args = parser.parse_args(argv)

    if args.version:
        print(f"viero {__version__}")
        return

    direct_allowed = os.environ.get("VIERO_ALLOW_DIRECT_TUNNEL", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if not direct_allowed and not os.environ.get("VIERO_MODEL_URL", "").strip():
        print(
            "Viero CLI endi backend litsenziyasi orqali ishlaydi. "
            "Saytdan viero_cli.py ni yuklab oling: https://viero.uz/viero_cli.py",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.model_url:
        try:
            print(fetch_model_url(force=True))
        except Exception as e:
            print(f"Xato: {e}", file=sys.stderr)
            sys.exit(1)
        return

    text = " ".join(args.prompt).strip()

    if not text:
        # Interaktiv rejim
        print("Viero AI (chiqish: exit)\n")
        while True:
            try:
                line = input("Siz: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line or line.lower() in {"exit", "quit", "chiqish"}:
                break
            try:
                print(f"Viero: {ask_model(line)}\n")
            except Exception as e:
                print(f"Xato: {e}\n")
        return

    try:
        print(ask_model(text))
    except Exception as e:
        print(f"Xato: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
