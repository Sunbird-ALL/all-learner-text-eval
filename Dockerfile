# Python 3.12 on Debian 13 (trixie). The previous base (python:3.10-slim-buster)
# is Debian 10, which is end of life and blocked the security upgrades.
FROM python:3.12-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# FFmpeg from the Debian archive (signed packages, includes the arnndn filter used
# for denoising). Replaces the unverified static download and the unused build toolchain.
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# All dependencies install from prebuilt wheels: no compilers needed.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code only (see .dockerignore)
COPY app.py configs.py metrics.py routes.py schemas.py utils.py validation_compat.py ./
COPY audio_model ./audio_model
COPY config ./config

# Run as an unprivileged user
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin app
USER app

# app.py listens on 5001
EXPOSE 5001

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:5001/ping', timeout=4).status == 200 else 1)"

CMD ["python", "app.py"]
