# The server with its page. Set VINA_API_KEY: the page asks for it.
FROM rust:1-bookworm AS build
WORKDIR /app
COPY . .
RUN cargo build --release -p vina-tts --bins
# The model is checked against its known hashes while it is downloaded.
RUN VINA_HOME=/model ./target/release/vina-tts pull && VINA_HOME=/model ./target/release/vina-tts languages add speech && VINA_HOME=/model ./target/release/vina-tts languages add voices && rm -rf /model/download

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=build /app/target/release/vina-tts /usr/local/bin/vina-tts
COPY --from=build /model /model
# The voices and words a user adds are kept in /model/voices: put a volume
# there to keep them.
RUN mkdir -p /model/voices
ENV VINA_HOME=/model/voices/home PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "mkdir -p $VINA_HOME && ln -sfn /model/speech.vina /model/clone.vina /model/langs.vina /model/mimic.vina /model/voices $VINA_HOME/ && exec vina-tts serve --host 0.0.0.0 --port $PORT --threads ${VINA_THREADS:-4}"]
