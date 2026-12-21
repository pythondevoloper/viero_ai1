#!/usr/bin/env python3
"""
Viero CLI — Kompyuterning o'zidagi CMD / Terminal da ishlaydigan haqiqiy Agentic Harness.
Haqiqiy kompyuter fayllarini o'qiydi, tahrirlaydi, diff ko'rsatadi va shell buyruqlarini bajaradi.
Qo'shimcha kutubxonasiz (faqat Python standart kutubxonasi) ishlaydi.

Ishga tushirish:
    python viero_cli.py
"""
import difflib
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

if os.name == "nt":
    os.system("")  # Windows CMD da ANSI ranglarni yoqish

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
MAGENTA = "\033[95m"
DIM = "\033[90m"
BOLD = "\033[1m"
RESET = "\033[0m"

WORKSPACE_ROOT = Path(os.getcwd()).resolve()
SESSION_FILE = WORKSPACE_ROOT / ".viero_session.json"
DENY_PATTERNS = ["rm -rf /", "rm -rf ~", "mkfs", "format c:", "shutdown", "del /f /s /q c:\\"]
ALLOW_ALL_SESSION = False


def safe_path(rel_path: str) -> Path:
    target = (WORKSPACE_ROOT / rel_path).resolve()
    if WORKSPACE_ROOT not in target.parents and target != WORKSPACE_ROOT:
        raise PermissionError(f"Xavfsizlik: ishchi papkadan tashqariga ruxsat yo'q -> {target}")
    return target


def _project_files_trusted() -> bool:
    return os.environ.get("VIERO_TRUST_PROJECT_FILES", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _safe_workspace_file(path: Path) -> bool:
    try:
        if path.is_symlink() or not path.is_file():
            return False
        resolved = path.resolve()
    except OSError:
        return False
    return WORKSPACE_ROOT in resolved.parents and resolved.is_file()


def ask_permission(action: str, detail: str) -> bool:
    global ALLOW_ALL_SESSION
    if ALLOW_ALL_SESSION:
        return True
    print(f"{YELLOW}[RUXSAT KERAK]{RESET} {BOLD}{action}{RESET}: {detail}")
    ans = input(f"  Tasdiqlaysizmi? ({GREEN}y{RESET}=ha / {RED}n{RESET}=yo'q / {CYAN}a{RESET}=sessiya davomida doim): ").strip().lower()
    if ans == "a":
        ALLOW_ALL_SESSION = True
        return True
    return ans in ("y", "ha", "yes")


def tool_read_file(path: str) -> str:
    p = safe_path(path)
    if not p.is_file():
        return f"Xato: Fayl topilmadi: {path}"
    return p.read_text(encoding="utf-8", errors="replace")


def tool_write_file(path: str, content: str) -> str:
    p = safe_path(path)
    if not ask_permission("write_file", f"{path} ({len(content)} belgi)"):
        return "Foydalanuvchi ruxsat bermadi."
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"Fayl yozildi: {path}"


def tool_edit_file(path: str, old_str: str, new_str: str) -> str:
    p = safe_path(path)
    if not p.is_file():
        return f"Xato: Fayl topilmadi: {path}"
    old_text = p.read_text(encoding="utf-8", errors="replace")
    if old_str not in old_text:
        return f"Xato: '{old_str[:40]}' matni {path} ichida topilmadi."
    new_text = old_text.replace(old_str, new_str, 1)
    diff = list(difflib.unified_diff(
        old_text.splitlines(), new_text.splitlines(),
        fromfile=f"a/{path}", tofile=f"b/{path}", lineterm=""
    ))
    print(f"{DIM}--- Diff ko'rinishi ---{RESET}")
    for line in diff[:40]:
        if line.startswith("+") and not line.startswith("+++"):
            print(f"{GREEN}{line}{RESET}")
        elif line.startswith("-") and not line.startswith("---"):
            print(f"{RED}{line}{RESET}")
        else:
            print(f"{DIM}{line}{RESET}")
    if not ask_permission("edit_file", path):
        return "Foydalanuvchi tahrirlashni rad etdi."
    p.write_text(new_text, encoding="utf-8")
    return f"Tahrirlandi: {path}"


def tool_bash(command: str, timeout_sec: int = 30) -> str:
    low = command.lower()
    if any(bad in low for bad in DENY_PATTERNS):
        return f"Xavfsizlik qoidasi blokladi: {command}"
    if not ask_permission("bash", command):
        return "Foydalanuvchi buyruqni rad etdi."
    try:
        res = subprocess.run(
            command, shell=True, cwd=str(WORKSPACE_ROOT),
            timeout=timeout_sec, capture_output=True, text=True
        )
        out = (res.stdout or "") + (res.stderr or "")
        return f"[exit={res.returncode}]\n{out[:4000]}".strip()
    except subprocess.TimeoutExpired:
        return f"Xato: Buyruq {timeout_sec}s dan oshib to'xtatildi."


def tool_glob(pattern: str = "*") -> str:
    pat = Path(pattern)
    if pat.is_absolute() or ".." in pat.parts:
        return "Xato: glob pattern ishchi papkadan tashqariga chiqa olmaydi."
    matches = [
        str(p.relative_to(WORKSPACE_ROOT))
        for p in WORKSPACE_ROOT.rglob(pattern)
        if ".git" not in p.parts and "__pycache__" not in p.parts and not p.is_symlink()
    ]
    return "\n".join(sorted(matches)[:100]) or "Mos fayl topilmadi."


def tool_grep(query: str) -> str:
    hits = []
    for p in WORKSPACE_ROOT.rglob("*"):
        if (
            not _safe_workspace_file(p)
            or ".git" in p.parts
            or "__pycache__" in p.parts
            or p.stat().st_size > 512_000
        ):
            continue
        try:
            for idx, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if query.lower() in line.lower():
                    hits.append(f"{p.relative_to(WORKSPACE_ROOT)}:{idx}: {line.strip()}")
                    if len(hits) >= 60:
                        return "\n".join(hits)
        except OSError:
            continue
    return "\n".join(hits) or "Mos qator topilmadi."


TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from workspace",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace exact text in a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_str": {"type": "string"},
                    "new_str": {"type": "string"},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell/CMD command in workspace",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "List files matching glob pattern",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search text in workspace files",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]


def execute_tool(name: str, args: dict) -> str:
    if name == "read_file":
        return tool_read_file(args["path"])
    if name == "write_file":
        return tool_write_file(args["path"], args["content"])
    if name == "edit_file":
        return tool_edit_file(args["path"], args["old_str"], args["new_str"])
    if name == "bash":
        return tool_bash(args["command"])
    if name == "glob":
        return tool_glob(args.get("pattern", "*"))
    if name == "grep":
        return tool_grep(args["query"])
    return f"Noma'lum asbob: {name}"


def load_viero_md() -> str:
    if not _project_files_trusted():
        return ""
    for name in ("VIERO.md", "CLAUDE.md"):
        try:
            vmd = safe_path(name)
        except PermissionError:
            continue
        if _safe_workspace_file(vmd):
            return vmd.read_text(encoding="utf-8", errors="replace")
    return ""


def _parse_tool_args(raw: object) -> dict:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def call_viero_loop(
    messages: list,
    system_prompt: str,
    license_key: str,
    device_id: str,
) -> str:
    last_text = ""
    for _ in range(12):
        data = cli_api_post(
            "/api/cli/chat",
            {
                "license_key": license_key,
                "device_id": device_id,
                "messages": [{"role": "system", "content": system_prompt}, *messages],
                "tools": TOOLS_SPEC,
                "max_tokens": 4096,
                "temperature": 0.2,
            },
            timeout=float(os.environ.get("VIERO_CLI_TIMEOUT", "600")),
        )
        content = str(data.get("response") or "")
        tool_calls = data.get("tool_calls") if isinstance(data.get("tool_calls"), list) else []
        assistant_msg = {"role": "assistant", "content": content}
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        messages.append(assistant_msg)
        if content.strip():
            print(f"\n{CYAN}Viero:{RESET} {content}")
            last_text = content
        if not tool_calls:
            return last_text

        for call in tool_calls:
            fn = call.get("function") if isinstance(call, dict) else {}
            tname = str((fn or {}).get("name") or "")
            targs = _parse_tool_args((fn or {}).get("arguments"))
            call_id = str(call.get("id") or "call_0")
            print(f"{MAGENTA}● tool_use:{RESET} {tname}({json.dumps(targs, ensure_ascii=False)})")
            try:
                out = execute_tool(tname, targs)
            except Exception as exc:
                out = f"Xato: {exc}"
            print(f"{DIM}↳ tool_result: {out[:160]}{RESET}")
            messages.append(
                {"role": "tool", "tool_call_id": call_id, "content": out}
            )
    return last_text


LICENSE_FILE = Path.home() / ".viero_license"
CLI_API_URL = os.environ.get("VIERO_API_URL", "https://viero.uz").rstrip("/")


class CliApiError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def get_device_id() -> str:
    raw = f"{platform.system()}|{platform.machine()}|{platform.node()}|{uuid.getnode()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def cli_api_post(path: str, payload: dict, timeout: float = 20) -> dict:
    req = urllib.request.Request(
        f"{CLI_API_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = f"Server xatosi ({exc.code})"
        try:
            body = json.loads(exc.read().decode("utf-8"))
            detail = str(body.get("detail") or body.get("error") or detail)
        except Exception:
            pass
        raise CliApiError(detail, exc.code) from exc
    except urllib.error.URLError as exc:
        raise CliApiError(f"Server bilan aloqa yo'q: {exc.reason}") from exc
    except (TimeoutError, OSError) as exc:
        raise CliApiError(f"Server bilan aloqa yo'q: {exc}") from exc


def save_license_key(license_key: str) -> None:
    try:
        LICENSE_FILE.write_text(json.dumps({"license_key": license_key}), encoding="utf-8")
        try:
            LICENSE_FILE.chmod(0o600)
        except OSError:
            pass
    except OSError:
        pass


def load_license_key() -> str:
    env_key = os.environ.get("VIERO_LICENSE_KEY", "").strip()
    if env_key:
        return env_key
    if not LICENSE_FILE.is_file():
        return ""
    try:
        raw = LICENSE_FILE.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            return ""
        if raw.startswith("{"):
            data = json.loads(raw)
            return str(data.get("license_key") or "").strip()
        return ""
    except Exception:
        return ""


def verify_or_activate_license() -> str:
    device_id = get_device_id()
    license_key = load_license_key()
    if license_key:
        try:
            data = cli_api_post("/api/cli/verify", {"license_key": license_key, "device_id": device_id})
            if data.get("valid") is True:
                return str(data.get("plan_name") or data.get("plan_key") or "Max").upper()
            raise CliApiError("Litsenziya tasdiqlanmadi")
        except CliApiError as exc:
            if exc.status is None:
                print(f"{RED}Server tekshiruvi amalga oshmadi:{RESET} {exc}")
                print("Viero CLI faqat server litsenziyasini tasdiqlagandan keyin ishlaydi.")
                sys.exit(1)
            if os.environ.get("VIERO_LICENSE_KEY", "").strip():
                print(f"{RED}Litsenziya rad etildi:{RESET} {exc}")
                sys.exit(1)
            print(f"{YELLOW}Saqlangan litsenziya yaroqsiz:{RESET} {exc}")
            try:
                LICENSE_FILE.unlink()
            except OSError:
                pass

    if not sys.stdin.isatty():
        print(f"{RED}Litsenziya topilmadi.{RESET} VIERO_LICENSE_KEY yoki aktivatsiya kodini kiriting.")
        sys.exit(1)
    print(f"{YELLOW}Viero CLI faqat Max va Ultra tariflarida ishlaydi.{RESET}")
    code = input("Max yoki Ultra aktivatsiya kodini kiriting: ").strip().upper()
    if not code:
        print(f"{RED}Kirish rad etildi.{RESET} Aktivatsiya kodi kiritilmadi.")
        sys.exit(1)
    try:
        payload = {"code": code, "device_id": device_id}
        email = os.environ.get("VIERO_EMAIL", "").strip()
        if email:
            payload["email"] = email
        data = cli_api_post("/api/cli/activate", payload)
    except CliApiError as exc:
        print(f"{RED}Kirish rad etildi:{RESET} {exc}")
        sys.exit(1)
    new_key = str(data.get("license_key") or "").strip()
    if not new_key:
        print(f"{RED}Kirish rad etildi:{RESET} Server litsenziya kalitini qaytarmadi.")
        sys.exit(1)
    save_license_key(new_key)
    plan_name = str(data.get("plan_name") or data.get("plan_key") or "Max").upper()
    expires = data.get("expires_at") or ""
    print(f"{GREEN}? Litsenziya faollashtirildi: {plan_name}{RESET}" + (f" (amal qiladi: {expires[:10]})" if expires else ""))
    return plan_name


def _compact_history(messages: list) -> list:
    cleaned = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role in {"user", "system"} and isinstance(content, str):
            cleaned.append({"role": role, "content": content})
        elif role == "assistant" and not msg.get("tool_calls") and isinstance(content, str):
            cleaned.append({"role": "assistant", "content": content})
    return cleaned[-20:]


def main():
    plan_tier = verify_or_activate_license()
    license_key = load_license_key()
    device_id = get_device_id()
    if not license_key:
        print(f"{RED}Litsenziya kaliti topilmadi.{RESET}")
        sys.exit(1)
    print(f"{BOLD}{CYAN}Viero CLI v2.1 [{plan_tier}]{RESET} — Kompyuter fayllari bilan ishlovchi haqiqiy terminal agenti")
    print(f"{DIM}Ishchi papka: {WORKSPACE_ROOT}{RESET}")
    viero_md = load_viero_md()
    if viero_md:
        print(f"{GREEN}✓ VIERO.md yuklandi ({len(viero_md)} belgi){RESET}")
    elif (WORKSPACE_ROOT / "VIERO.md").is_file() and not _project_files_trusted():
        print(f"{YELLOW}Eslatma:{RESET} VIERO.md topildi, lekin xavfsizlik uchun yuklanmadi. Yuklash uchun VIERO_TRUST_PROJECT_FILES=1 qo'ying.")
    print(f"Yordam uchun {GREEN}/help{RESET} yozing. Chiqish: {RED}/exit{RESET} yoki Ctrl+C.\n")

    history = []
    if SESSION_FILE.is_file() and _project_files_trusted():
        try:
            loaded = json.loads(SESSION_FILE.read_text(encoding="utf-8"))
            history = _compact_history(loaded) if isinstance(loaded, list) else []
        except Exception:
            history = []

    system_prompt = (
        "Siz Viero CLI kodlash agentisiz. Ishchi papkadagi haqiqiy fayllarni "
        "read_file, edit_file, write_file, bash, glob, grep orqali boshqarasiz.\n" + viero_md
    )

    while True:
        try:
            raw = input(f"{BOLD}{RED}viero >{RESET} ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nXayr!")
            break
        if not raw:
            continue
        if raw in ("/exit", "exit", "quit"):
            break
        if raw == "/help":
            print(
                f"  {GREEN}/ls{RESET} [pattern]        — Papkadagi fayllarni ko'rish\n"
                f"  {GREEN}/cat{RESET} <fayl>           — Faylni o'qish\n"
                f"  {GREEN}/grep{RESET} <so'z>          — Fayllar ichidan qidirish\n"
                f"  {GREEN}/write{RESET} <fayl> <matn>  — Fayl yaratish/yozish (ruxsat bilan)\n"
                f"  {GREEN}/bash{RESET} <buyruq>        — CMD/Terminal buyrug'ini bajarish (ruxsat bilan)\n"
                f"  {GREEN}/compact{RESET}              — Suhbat tarixini qisqartirish\n"
                f"  {GREEN}Oddiy matn{RESET}            — Viero API orqali to'liq agent sikli"
            )
            continue
        if raw.startswith("/ls") or raw == "ls":
            pat = raw.split(maxsplit=1)[1] if len(raw.split(maxsplit=1)) > 1 else "*"
            print(tool_glob(pat))
            continue
        if raw.startswith("/cat ") or raw.startswith("cat "):
            print(tool_read_file(raw.split(maxsplit=1)[1]))
            continue
        if raw.startswith("/grep ") or raw.startswith("grep "):
            print(tool_grep(raw.split(maxsplit=1)[1]))
            continue
        if raw.startswith("/bash "):
            print(tool_bash(raw[6:]))
            continue
        if raw.startswith("/write "):
            parts = raw[7:].split(maxsplit=1)
            if len(parts) == 2:
                print(tool_write_file(parts[0], parts[1]))
            else:
                print("Ishlatish: /write fayl.txt matn")
            continue
        if raw == "/compact":
            history = history[-2:]
            SESSION_FILE.write_text(json.dumps(history, ensure_ascii=False), encoding="utf-8")
            print(f"{GREEN}✓ Kontekst qisqartirildi.{RESET}")
            continue

        history.append({"role": "user", "content": raw})
        snapshot = list(history)
        try:
            call_viero_loop(history, system_prompt, license_key, device_id)
            history[:] = _compact_history(history)
            SESSION_FILE.write_text(json.dumps(history, ensure_ascii=False), encoding="utf-8")
        except KeyboardInterrupt:
            history[:] = snapshot
            print(f"\n{RED}■ Sikl to'xtatildi (Ctrl+C).{RESET}")
        except CliApiError as exc:
            history[:] = snapshot
            print(f"{RED}API xatosi:{RESET} {exc}")
        except OSError as exc:
            history[:] = snapshot
            print(f"{RED}Fayl xatosi:{RESET} {exc}")


if __name__ == "__main__":
    main()