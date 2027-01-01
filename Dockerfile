# syntax=docker/dockerfile:1

FROM ubuntu:24.04 AS build
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl gcc libc6-dev git \
    && rm -rf /var/lib/apt/lists/*
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:${PATH}
# Minimal stable rustup toolchain: always satisfies the workspace `rust-version`
# without waiting on Docker Hub `rust:` tag updates.
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain stable
WORKDIR /src
COPY . .
RUN cargo build --release --locked -p fwe-operator \
    && mkdir -p /out \
    && install -m 0755 target/release/fwe-operator /out/fwe-operator

FROM ubuntu:24.04
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/fwe-operator /usr/local/bin/fwe-operator
USER 65532:65532
LABEL org.opencontainers.image.source=https://github.com/xerootg/fwe-operator \
      org.opencontainers.image.licenses=AGPL-3.0-only \
      org.opencontainers.image.description="Kubernetes operator for fwe-engine inference serving and placement"
EXPOSE 9090
ENTRYPOINT ["/usr/local/bin/fwe-operator"]
CMD ["run"]
