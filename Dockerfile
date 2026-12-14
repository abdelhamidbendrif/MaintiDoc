FROM ghcr.io/astral-sh/uv:0.12.23 AS uv
FROM python:3.12-slim-bookworm

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --only-group deploy
COPY app/ app/
COPY web/ web/

RUN groupadd --gid 10001 maintidoc \
    && useradd --uid 10001 --gid 10001 --create-home maintidoc \
    && mkdir /state && chown maintidoc:maintidoc /state
USER maintidoc
EXPOSE 8000
CMD ["python", "-m", "app.main"]
