# syntax=docker/dockerfile:1

FROM python:3.12-slim AS base

COPY --from=ghcr.io/astral-sh/uv:0.6 /uv /uvx /usr/local/bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

ARG USERNAME=app
ARG USER_UID=1000
ARG USER_GID=$USER_UID

RUN groupadd --gid "$USER_GID" "$USERNAME" \
    && useradd --uid "$USER_UID" --gid "$USER_GID" --create-home --shell /usr/sbin/nologin "$USERNAME"


FROM base AS dev

ARG DEBIAN_FRONTEND=noninteractive
ARG USERNAME=app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        git \
        openssh-client \
        procps \
        zsh \
    && rm -rf /var/lib/apt/lists/* \
    && usermod --shell /bin/zsh "$USERNAME" \
    && mkdir -p /workspace \
    && chown "$USERNAME:$USERNAME" /workspace

USER $USERNAME
WORKDIR /workspace

ENV UV_PROJECT_ENVIRONMENT="/home/$USERNAME/.venv" \
    PATH="/home/$USERNAME/.local/bin:/home/$USERNAME/.venv/bin:$PATH"

COPY --chown=$USERNAME:$USERNAME pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --all-groups --no-install-project \
    && uv cache clean \
    && rm pyproject.toml uv.lock .python-version


FROM base AS production

ENV UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH" \
    PORT=8080

WORKDIR /app

# Install dependencies and package as root so /app and site-packages stay read-only to the non-root runtime user
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

COPY src/ ./src/
RUN uv sync --frozen --no-dev --no-editable --no-cache \
    && chmod -R go-w,a+rX /app

USER app

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, sys, urllib.request; port = os.environ.get('PORT', '8080'); resp = urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3); sys.exit(0 if resp.status == 200 else 1)"

CMD ["sh", "-c", "exec uvicorn portfolio_optimizer.main:app --host 0.0.0.0 --port \"${PORT:-8080}\""]
