# syntax=docker/dockerfile:1.7
# Orchestrator image (Azure Container Apps). Python 3.12, non-root, ODBC 18 for Azure SQL.
FROM python:3.12-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# - msodbcsql18 + unixodbc: Azure SQL via aioodbc/pyodbc
# - libssl3, ca-certificates, libasound2, libuuid1: Azure Speech SDK native runtime on Linux
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl gnupg ca-certificates libssl3 libasound2 libuuid1 unixodbc \
 && curl -fsSL https://packages.microsoft.com/keys/microsoft.asc | gpg --dearmor -o /usr/share/keyrings/microsoft.gpg \
 && echo "deb [arch=amd64,arm64 signed-by=/usr/share/keyrings/microsoft.gpg] https://packages.microsoft.com/debian/12/prod bookworm main" \
      > /etc/apt/sources.list.d/mssql-release.list \
 && apt-get update \
 && ACCEPT_EULA=Y apt-get install -y --no-install-recommends msodbcsql18 \
 && apt-get purge -y gnupg curl && apt-get autoremove -y \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY alembic.ini .

RUN useradd --system --uid 10001 --home /srv appuser && mkdir -p /data && chown appuser /data
USER 10001

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=2).status == 200 else 1)"

# One process per container: Container Apps scales replicas; a single event loop owns each call's
# media stream. Graceful shutdown gives live calls time to finish on scale-in.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--ws", "websockets", \
     "--timeout-graceful-shutdown", "30", "--no-server-header", "--proxy-headers", "--forwarded-allow-ips", "*"]
