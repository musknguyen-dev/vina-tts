# vina-tts

**Fast, light Vietnamese text-to-speech with moods, on your own computer.** The new model, **vina-tts-micro**, takes only 96 MB. Written entirely in Rust; no Python, no graphics card. [Tiếng Việt](README.md)

[![CI](https://github.com/musknguyen-dev/vina-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/musknguyen-dev/vina-tts/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

![The web page of vina-tts](docs/web.png)

Listen (Vietnamese): [moods](docs/samples/cam-xuc.mp3) (micro) · [a story](docs/samples/ke-chuyen.mp3) · [two people talking](docs/samples/hoi-thoai.mp3) · [a podcast](docs/samples/podcast.mp3)

**[Try it on the web](https://vina-tts.stevenguyenbt.dev)**, nothing to install.

## New: vina-tts-micro

The standard model since version 0.2.0: less than half the size, faster, and with moods.

```text
[happy] Mẹ ơi, con đỗ rồi! [surprised] Con nói thật không đấy? [neutral] Mẹ ngồi xuống.
```

- **Smaller and clearer:** the model that speaks takes 96 MB instead of 201, the download 130 MB instead of 410, and the words misheard fall from 13.3% to 9.8%.
- **Large amounts** such as 1,000 or 1000000 are read correctly.
- **Have an older version?** Run the installer again, or `vina-tts pull` for the model alone. A model you trained yourself is kept.

Micro is made from the weights of VieNeu v3 Turbo, trained further and rounded to 4 bits.

## New: vina-tts-langs

Since version 0.3.0, vina-tts speaks 30 more languages with a model of their own, only 85 MB for all of them. Whoever needs only Vietnamese does not download it.

```sh
vina-tts speak "Hello! The train leaves at 9:30." -l en -o hello.wav
```

Listen: [12 languages](docs/samples/thu-tieng.mp3). The model is Supertonic 3 by Supertone, rounded to 6 bits and run by the Rust code of this project.

Since version 0.4.0, voices you have cloned and the 25 built-in ones speak English, German, Spanish, Italian and Korean as well (76 MB more on first use):

```sh
vina-tts clone "My voice" recording.wav
vina-tts speak "Now I speak English." -l en -v "My voice" -o english.wav
```

This uses MOSS-TTS-Nano rounded to 4 bits. It makes more mistakes than the voices F1 to M5; add `--check` to have bad sentences noticed and read again.

## Comparison

| | **vina-tts-micro** | **vina-tts-langs** | vina-tts 0.1.0 | VieNeu v3 Turbo |
|---|---|---|---|---|
| Languages | Vietnamese, with English words in it | **30**: English, Japanese, Korean, French, German... | Vietnamese, with English words in it | Vietnamese, English |
| Making 54 s of speech | **2.1 s** | same as micro (1) | 2.5 s | 27.7 s |
| Peak memory | **348 MB** | **220 MB** | 449 MB | 972 MB |
| Opening the model | **0.01 s** | 0.17 s | **0.01 s** | 5.7 s |
| Words misheard | **9.8%** | 1.5% (2) | 13.3% | 14.4% |
| Model that speaks | **96 MB** | **85 MB** | 201 MB | not measured |
| Feelings in the text | **5 moods for whole sentences** | none | none | 3 sounds |
| Built-in voices | 25 | 10 | 25 | 25 |
| Voice from a recording | yes | English, German, Spanish, Italian, Korean (76 MB more) | yes | yes |
| Setup | one 21 MB program and the model | one more file of 85 MB | one 17 MB program and the model | Python, packages and the model |
| Your text | stays on your computer | stays on your computer | stays on your computer | stays on your computer |
| Cost | free | free | free | free |
| Source code | open | open | open | open |

Measured on an Intel Core i5-14400, VieNeu in its int8 version. Words misheard, except langs: all three spoke the same 100 sentences, never used for training, with 25 voices and three times each, and Whisper large-v2 listened. Micro was trained with a recogniser of the same family, so to human ears the difference may be smaller.

(1) Measured in turns with micro on the same computer: both take the same time.

(2) Another test, so not to be compared with the other columns: 90 sentences in 30 languages, 10 voices, heard by tinyasr; without Japanese, which does not separate words. Best are English, German, Korean and Russian; weakest are Portuguese, Dutch and Japanese.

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

### Commands for setting up

| What | Command |
|---|---|
| Install, or update what you have | the command above |
| Update only the Vietnamese model (micro) | `vina-tts pull` |
| Download 30 languages for speaking beforehand (langs, 85 MB) | `vina-tts languages add speech` |
| Remove them | `vina-tts languages remove speech` |
| Download what lets your voices speak other languages (76 MB) | `vina-tts languages add voices` |
| Add languages for listening (30 to 40 MB a pack) | `vina-tts languages add vi en` |
| See what is on this computer | `vina-tts languages` |
| Use it in Claude or Cursor | `vina-tts mcp add` |
| Uninstall on Windows | `& ([scriptblock]::Create((irm https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.ps1))) -Uninstall` |
| Uninstall on macOS and Linux | `curl -fsSL https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.sh \| sh -s -- --uninstall` |

There is no need to download langs beforehand: using `-l en` once, or the button on the page, is enough.

## What it does

- **Podcasts:** voices that really talk with each other. Answers come sooner or later depending on the question, listeners say "dạ" or "ừ", people cut in.
- **Gets better by itself:** the model reads, is judged, and learns from its clearest takes; a new version is kept only if it beats the old one in an exam. [How](tools/improve/README.md)
- **Moods:** put `[happy]`, `[sad]`, `[angry]`, `[surprised]` or `[gentle]` in front of a sentence. [How](docs/guide.en.md#moods)
- **Clone a voice** from 10 to 30 seconds of recording, or blend voices.
- **Speak live in another voice** whenever you pause, up to three at once.
- **Speech to text** in 73 languages, on your computer: `vina-tts listen recording.mp3`. Each download is 30 to 40 MB, made only when you want it.
- **30 more languages** such as English, Japanese, Korean, French and German: `vina-tts speak "Hello" -l en -o a.wav`. [How](docs/guide.en.md#other-languages)
- **Listens to itself**: `--check` hears every sentence it has spoken and reads unclear ones again.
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
- No Chinese yet. The other languages have no moods, podcasts or cloned voices.
- CPU only; ARM chips have not been tried on real hardware.
- When you speak into the microphone and Vietnamese for listening is not downloaded, the browser recognises your words: Chrome and Edge send the sound to their servers. Press **Recognise it on this computer** to send nothing.

Clone only voices whose owners have agreed, and tell listeners that the voice is synthetic.

## Licence

[Apache 2.0](LICENSE), commercial use allowed. Third-party parts: [NOTICE](NOTICE).

[Contributing](CONTRIBUTING.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md) · [Changes](CHANGELOG.md)
