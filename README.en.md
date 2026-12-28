# vina-tts

**Fast, light Vietnamese text-to-speech on your own computer.** Written entirely in Rust; no Python, no graphics card. [Tiếng Việt](README.md)

[![CI](https://github.com/musknguyen-dev/vina-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/musknguyen-dev/vina-tts/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

![The web page of vina-tts](docs/web.png)

Listen (Vietnamese): [a story](docs/samples/ke-chuyen.mp3) · [two people talking](docs/samples/hoi-thoai.mp3) · [a podcast](docs/samples/podcast.mp3)

## Compared with VieNeu-TTS

| | **vina-tts** | VieNeu v3 Turbo | VieNeu v4 |
|---|---|---|---|
| Making 54 s of speech | **4.4 s** | 27.7 s | not measured |
| Peak memory | **347 MB** | 972 MB | not on your computer |
| Opening the model | **0.01 s** | 5.7 s | not needed |
| Words misheard | 7.7% | 6.7% | not measured |
| Feelings in the text | not yet | **3 sounds** | **5 sounds** |
| Built-in voices | 25 | 25 | **over 700** |
| Voice from a recording | yes | yes | yes, on their website |
| Setup | one 19 MB program and the model | Python, packages and the model | none |
| Your text | stays on your computer | stays on your computer | is sent to their servers |
| Cost | free | free | 3,000 characters a day free, then paid |
| Source code | open | open | closed |

<sub>Measured on 27 December 2026 on a Core i5-14400, Windows 11, 8 threads, with `vieneu` 3.9.2 in int8. Words misheard: 40 sentences, 4 voices, each read twice, transcribed by Whisper large-v3; the difference is within chance. The two that run locally share one open model, so their voice quality is equal; they differ in the engine.</sub>

## Start

Windows, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.ps1 | iex
```

macOS and Linux:

```sh
curl -fsSL https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.sh | sh
```

This installs the program, downloads the model once (about 410 MB) and adds vina-tts to your applications. No administrator needed. Where there is no finished program for your computer it compiles one, which needs [Rust](https://rustup.rs) 1.89 or later.

```sh
vina-tts serve --open     # opens the web page on your computer
```

Or straight to a file:

```sh
vina-tts speak "Chào cả nhà, hôm nay là ngày 28/12/2026." -o hello.wav
```

## What it does

- **Podcasts:** voices that really talk with each other. Answers come sooner or later depending on the question, listeners say "dạ" or "ừ", people cut in.
- **Gets better by itself:** the model reads, is judged, and learns from its clearest takes; a new version is kept only if it beats the old one in an exam. [How](tools/improve/README.md)
- **Clone a voice** from 10 to 30 seconds of recording, or blend voices.
- **Speak live in another voice** whenever you pause, up to three at once.
- **Reads** numbers, dates, money, units, abbreviations and embedded English words correctly. Teach it once how to read any other word.
- **Subtitles** (SRT/VTT) in time with the speech, dubbing from subtitles, scripts with several voices.
- **Starts at once:** first sound after about 0.2 s, even for long texts.
- **MCP:** Claude, Cursor and other AI assistants can use it after `vina-tts mcp add`. [How](docs/guide.en.md#mcp)
- **OpenAI-compatible API**, and usable as a Rust library.

How to use each part: **[Guide](docs/guide.en.md)**

## Limits

- The model is an existing open one, not trained from scratch.
- It reads in a neutral tone: no feelings, laughter or whispering yet.
- Improving it needs an NVIDIA card with 6 GB. It mends pronunciation and adds no new voices.
- Vietnamese with embedded English words only. CPU only; ARM chips have not been tried on real hardware.
- When you speak into the microphone, the browser recognises your words: Chrome and Edge send the sound to their servers.

Clone only voices whose owners have agreed, and tell listeners that the voice is synthetic.

## Licence

[Apache 2.0](LICENSE), commercial use allowed. Third-party parts: [NOTICE](NOTICE).

[Contributing](CONTRIBUTING.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md) · [Changes](CHANGELOG.md)
