# syntax=docker/dockerfile:1
#
# Ember v0.4.0 — Portable glibc-2.35 Builder + Minimal Runtime Image (~40 MB)
#
# Ember loads `libcuda.so.1` dynamically via the CUDA Driver API (`cudarc`), so
# neither the build nor the runtime image needs the NVIDIA CUDA Toolkit.
# At runtime, `nvidia-container-toolkit` injects the host driver libraries.
#
# Build image:
#   docker build -t ghcr.io/ember-inference-engine/ember:v0.4.0 .
#
# Run multi-GPU Dual-Catalog DP4-EP4 package (note --ipc=host and memlock):
#   docker run --rm --gpus all --ipc=host --ulimit memlock=-1 \
#     -p 8000:8000 \
#     -v /path/to/package-dir:/models:ro \
#     ghcr.io/ember-inference-engine/ember:v0.4.0 \
#     serve /models/model.safetensors \
#       --publisher /models/publisher.json \
#       --contract --bind 0.0.0.0 --port 8000

FROM ubuntu:22.04 AS builder

ARG RUST_VERSION=1.94.1
ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates curl pkg-config \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "${RUST_VERSION}"

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY vendor ./vendor
COPY trust ./trust
COPY fixtures ./fixtures

RUN cargo build --locked --release --features cuda --bin ember \
    && strip target/release/ember

FROM debian:bookworm-slim AS runtime

LABEL org.opencontainers.image.title="Ember Inference Engine" \
      org.opencontainers.image.description="Independent Apache-2.0 Rust serving runtime for signed Flare CUDA-graph packages" \
      org.opencontainers.image.source="https://github.com/ember-inference-engine/ember" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="0.4.0"

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/target/release/ember /usr/local/bin/ember
COPY LICENSE NOTICE CARGO-NOTICES.txt /usr/share/doc/ember/

EXPOSE 8000
ENTRYPOINT ["ember"]
CMD ["--help"]
