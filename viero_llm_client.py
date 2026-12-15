"""
GitHub Actions'dagi Ollama serveriga ulanish uchun klient.
- current_url.txt ni GitHub'dan o'qiydi
- har 5 soat 10 daqiqada manzilni yangilaydi
- model javob bermasa, manzilni darhol qayta o'qib, yana urinadi
Faqat standart kutubxona kerak (pip o'rnatish shart emas).
"""
import json
import os
import time
import urllib.request

# ---- SOZLAMALAR ----
OWNER = "pythondevoloper"
REPO = "viero_ai"
BRANCH = "main"
MODEL = "qwen2.5-coder:7b"
REFRESH_SECONDS = 5 * 3600 + 10 * 60      # 5 soat 10 daqiqa
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN")  # faqat private repo uchun kerak
# --------------------


class ModelClient:
    def __init__(self):
        self.url = None
        self.fetched_at = 0.0

    def refresh_url(self):
        """current_url.txt dan yangi manzilni o'qiydi."""
        api = (f"https://api.github.com/repos/{OWNER}/{REPO}"
               f"/contents/current_url.txt?ref={BRANCH}")
        headers = {"Accept": "application/vnd.github.raw"}
        if GITHUB_TOKEN:
            headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
        req = urllib.request.Request(api, headers=headers)
        with urllib.request.urlopen(req, timeout=20) as r:
            self.url = r.read().decode().strip().rstrip("/")
        self.fetched_at = time.time()
        print("Yangi manzil:", self.url)

    def _ensure_url(self):
        if not self.url or time.time() - self.fetched_at > REFRESH_SECONDS:
            self.refresh_url()

    def _post(self, prompt):
        req = urllib.request.Request(
            f"{self.url}/api/generate",
            data=json.dumps({"model": MODEL, "prompt": prompt, "stream": False}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)["response"]

    def ask(self, prompt, retries=5, wait=60):
        """Javob qaytaradi. Xato bo'lsa, manzilni qayta o'qib urinadi."""
        last_err = None
        for attempt in range(retries):
            try:
                self._ensure_url()
                return self._post(prompt)
            except Exception as e:
                last_err = e
                print(f"Xato ({attempt + 1}/{retries}): {e}")
                try:
                    self.refresh_url()   # model javob bermadi -> manzilni yangila
                except Exception as e2:
                    print("Manzilni o'qib bo'lmadi:", e2)
                time.sleep(wait)         # yangi run ko'tarilishini kutish
        raise RuntimeError(f"Model javob bermadi: {last_err}")


if __name__ == "__main__":
    client = ModelClient()
    print(client.ask("Salom! O'zingni qisqa tanishtir."))
