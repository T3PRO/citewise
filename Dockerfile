FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN uv sync --frozen --no-dev --all-extras
COPY examples ./examples
RUN useradd --create-home app && chown app /app
USER app
RUN .venv/bin/citewise index examples/library-handbook
EXPOSE 8000
CMD [".venv/bin/citewise", "serve", "--host", "0.0.0.0", "--provider", "extractive"]
