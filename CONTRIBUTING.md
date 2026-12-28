# Contributing / Đóng góp

Issues and pull requests are welcome in Vietnamese or English.

```sh
cargo test --workspace --profile quick          # no model needed
cargo clippy --workspace --all-targets --profile quick -- -D warnings
cargo fmt --all
```

`--profile quick` is optimised but skips link-time optimisation; use `--release`
to measure speed.

## Where things are

| Path | What it does |
|---|---|
| `crates/vina-g2p` | Text to phonemes: numbers, dates, units, abbreviations, English words |
| `crates/vina-engine` | The networks and signal processing, without any ML framework |
| `crates/vina-tts` | Model download, voices, podcasts, batching, subtitles, command line, MCP, server and its page |
| `install.sh`, `install.ps1` | Installing for one user, without administrator rights |
| `web`, `Dockerfile` | Putting the page and the server online |
| `tools` | Comparison with the original engine, licence list for releases |

## Changing the engine

Kernels exist for AVX-VNNI, AVX2, NEON and plain Rust. Run the tests with
`VINA_ISA=avx2` and `VINA_ISA=portable` too.

The networks must keep matching the reference implementation. The examples
`parity` and `parity_clone` in `crates/vina-engine` compare activations, codes
and samples with dumps from the Python version. In `f32` the greedy codes should
be identical and the codec should stay above 100 dB.

## Voices and recordings

Do not commit recordings or voices unless their owner has agreed to
Apache 2.0 terms. Audio files are ignored by default.

## Pronunciation mistakes

Run `vina-tts preview "the sentence"` and include its output in the issue.

## Releasing

Update `version` in `Cargo.toml` and the changelog, then push a tag such as
`v0.1.0`. Releases hold the source only: people compile it with the installer.

## Licence

Contributions are accepted under the Apache License 2.0.
Please follow the [code of conduct](CODE_OF_CONDUCT.md).
