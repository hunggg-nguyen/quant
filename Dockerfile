# ── Stage 1: build C++ extension + install all Python deps ────────────────────
FROM python:3.14-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        cmake ninja-build build-essential && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml CMakeLists.txt requirements.lock ./
COPY cpp/   cpp/
COPY src/   src/

RUN pip install --no-cache-dir "nanobind>=3.0" "scikit-build-core>=1.0" && \
    pip install --no-cache-dir --no-build-isolation --prefix=/install -c requirements.lock .

# ── Stage 2: lean runtime image ───────────────────────────────────────────────
FROM python:3.14-slim AS runtime

# playwright / browser deps are dev-only; skip them here
COPY --from=builder /install/lib   /usr/local/lib
COPY --from=builder /install/bin   /usr/local/bin

WORKDIR /app
COPY configs/ configs/

# Non-root user for all services
RUN useradd -m -u 1000 lab && chown -R lab /app
USER lab

ENV PYTHONUNBUFFERED=1 \
    LAB_NATIVE=1

ENTRYPOINT ["lab"]
CMD ["--help"]
