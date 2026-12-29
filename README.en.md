# vina-tts

**Fast, light Vietnamese text-to-speech with moods, on your own computer.** The new model, **vina-tts-micro**, takes only 96 MB. Written entirely in Rust; no Python, no graphics card. [Tiếng Việt](README.md)

[![CI](https://github.com/musknguyen-dev/vina-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/musknguyen-dev/vina-tts/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

![The web page of vina-tts](docs/web.png)

Listen (Vietnamese): [moods](docs/samples/cam-xuc.mp3) (micro) · [a story](docs/samples/ke-chuyen.mp3) · [two people talking](docs/samples/hoi-thoai.mp3) · [a podcast](docs/samples/podcast.mp3)

**[Try it on the web](https://vina-tts.stevenguyenbt.dev)**, nothing to install (the web page still runs 0.1.0, without moods).

## New: vina-tts-micro

The standard model since version 0.2.0: less than half the size, faster, and with moods.

| | 0.1.0 | **vina-tts-micro** |
|---|---|---|
| Download | 410 MB | **130 MB** |
| Model that speaks | 201 MB | **96 MB** |
| Model that learns voices | 115 MB | **34 MB** |
| Peak memory | 449 MB | **348 MB** |
| Making 54 s of speech | 2.5 s | **2.1 s** |
| A single sentence | 8.6 times faster than speech | **13.7 times faster** |
| Moods | none | **5** |

```text
[happy] Mẹ ơi, con đỗ rồi! [surprised] Con nói thật không đấy? [neutral] Mẹ ngồi xuống.
```

- **Small and still clear:** in an exam with 25 voices, 10.7% of the words were misheard, against 15.4% for the original model at the same size.
- **Large amounts** such as 1,000 or 1000000 are read correctly.
- **Have an older version?** Run the installer again, or `vina-tts pull` for the model alone. A model you trained yourself is kept.

Micro is made from the weights of VieNeu v3 Turbo, trained further and rounded to 4 bits.

## Compared with VieNeu-TTS

| | **vina-tts** | VieNeu v3 Turbo | VieNeu v4 |
|---|---|---|---|
| Making 54 s of speech | **2.1 s** | 27.7 s | not measured |
| Peak memory | **348 MB** | 972 MB | not on your computer |
| Opening the model | **0.01 s** | 5.7 s | not needed |
| Words misheard | 7.7% | 6.7% | not measured |
| Feelings in the text | 5 moods for whole sentences | **3 sounds** | **5 sounds** |
| Built-in voices | 25 | 25 | **over 700** |
| Voice from a recording | yes | yes | yes, on their website |
| Setup | one 19 MB program and the model | Python, packages and the model | none |
| Your text | stays on your computer | stays on your computer | is sent to their servers |
| Cost | free | free | 3,000 characters a day free, then paid |
| Source code | open | open | closed |

Measured with vina-tts-micro on an Intel Core i5-14400, except for the words misheard, which are from 0.1.0.

## Start

Windows, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.ps1 | iex
```

macOS and Linux:

```sh
curl -fsSL https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.sh | sh
```

One command: vina-tts is compiled on your own computer, the model is downloaded once (130 MB), and the web page opens. The first time takes a few minutes. No administrator, and on Windows nothing to install beforehand. Later, open vina-tts from your applications, or:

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
- **Moods:** put `[happy]`, `[sad]`, `[angry]`, `[surprised]` or `[gentle]` in front of a sentence. [How](docs/guide.en.md#moods)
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
- A mood colours whole sentences; single words cannot be stressed, and there is no laughter or whispering yet.
- Improving it needs an NVIDIA card with 6 GB. It mends pronunciation and adds no new voices.
- Vietnamese with embedded English words only. CPU only; ARM chips have not been tried on real hardware.
- When you speak into the microphone, the browser recognises your words: Chrome and Edge send the sound to their servers.

Clone only voices whose owners have agreed, and tell listeners that the voice is synthetic.

## Licence

[Apache 2.0](LICENSE), commercial use allowed. Third-party parts: [NOTICE](NOTICE).

[Contributing](CONTRIBUTING.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md) · [Changes](CHANGELOG.md)
