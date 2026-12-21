FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements_backend.txt .
RUN pip install --no-cache-dir -r requirements_backend.txt

RUN mkdir -p /app/data
COPY viero_backend.py .
COPY viero_cli.py .
COPY viero_schema.sql .
COPY telegram_tarif_bot.py .
COPY dev_v1_ai.html .
COPY viero_ai_studio.html .
COPY privacy.html .

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "viero_backend:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
