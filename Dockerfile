# Rust OpenAI-compatible TTS front (build context = openai-sdk-tts/).
FROM rust:1.86-slim AS builder
WORKDIR /app
COPY Cargo.toml ./
COPY src ./src
RUN cargo build --release

FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /app/target/release/tts-server /usr/local/bin/tts-server
EXPOSE 8080
ENTRYPOINT ["tts-server"]
