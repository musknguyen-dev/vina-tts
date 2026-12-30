# vina-tts guide

[Main page](../README.en.md) · [Tiếng Việt](huong-dan.md)

- [Installing](#installing)
- [Command line](#command-line)
- [Pauses](#pauses)
- [Moods](#moods)
- [Words](#words)
- [Podcasts](#podcasts)
- [Cloning a voice](#cloning-a-voice)
- [Getting better](#getting-better)
- [Speech to text](#speech-to-text)
- [Other languages](#other-languages)
- [MCP](#mcp)
- [API](#api)
- [In Rust](#in-rust)
- [Putting it online](#putting-it-online)

## Installing

| Computer | How |
|---|---|
| Windows 10, 11 | `irm https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.ps1 \| iex` |
| macOS (Apple and Intel) | `curl -fsSL https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.sh \| sh` |
| Linux x86-64, 64-bit ARM | as on macOS |
| Server, NAS | [Docker](#putting-it-online) |
| Phone, tablet | run vina-tts on a computer and open its page, see below |

The program is compiled on your own computer. Without [Rust](https://rustup.rs) 1.89 or later, the installer fetches a temporary copy and deletes it afterwards. macOS needs Apple's command line tools and Linux needs `gcc`; if they are missing the installer says how to get them.

Options: `--no-start` does not open it afterwards, `--no-model` leaves the model for later, `--uninstall` removes. On Windows they are `-NoStart`, `-NoModel` and `-Uninstall`:

```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/musknguyen-dev/vina-tts/main/install.ps1))) -Uninstall
```

Run the installer again to update the program and the model (`vina-tts pull` updates only the model). A model you trained yourself is not replaced. Removing the program keeps the model and your voices in `~/.vina-tts`.

From a phone in the same network: run `vina-tts serve --host 0.0.0.0 --api-key secret` and open `http://ADDRESS-OF-THE-COMPUTER:8088`. Browsers allow the microphone over HTTPS only, so recording does not work this way.

## Command line

```sh
vina-tts voices                                         # list the voices
vina-tts speak -f story.txt -v "Trúc Ly" -s 1.2 -o story.mp3 --srt story.srt
vina-tts srt film.srt -o dub.wav                        # dub from subtitles
vina-tts clone "My voice" recording.wav                 # learn a voice
vina-tts blend "New voice" "Trúc Ly:60" "Ngọc Huyền:40" # blend voices
vina-tts preview "Giá 1.250.000đ"                       # see how it will be read
vina-tts shrink small-model                             # copy the model at less than half the size
vina-tts --help
```

To use the smaller model, set `VINA_HOME` to that folder. Copy your own voices (the folder `voices`) there to keep them.

MP3, Opus, AAC and FLAC output need `ffmpeg`; WAV does not. A line that starts with `@Voice name:` is read by that voice.

## Pauses

`[pause 1.5s]` (also `[nghỉ 1.5s]` or `[ngắt 500ms]`) is a silence of up to 10 seconds; `[pause]` alone is half a second.

## Moods

A mood in square brackets goes in front of a sentence. It lasts until the next one or the end of the line.

```text
[happy] Mẹ ơi, con đỗ rồi! [surprised] Con nói thật không đấy?
[sad] Giá mà bố còn sống. [neutral] Hai mẹ con ngồi lặng một lúc.
```

There are `[happy]`, `[sad]`, `[angry]`, `[surprised]` and `[gentle]` (or `[vui]`, `[buồn]`, `[giận]`, `[ngạc nhiên]`, `[dịu dàng]`); `[neutral]` returns to the usual voice. For a whole text use `--mood happy`, or `"mood": "happy"` in the API. On the page, choose one under **Mood**.

A mood colours whole sentences, not single words, and the voice sounds slightly different from usual.

## Words

Names, abbreviations and symbols that should be read differently are taught once:

```sh
vina-tts teach "TP.HCM" "thành phố Hồ Chí Minh"
vina-tts words            # list them
vina-tts forget "TP.HCM"
```

On the page, open **How to read a word**.

## Podcasts

```text
@Hải Đăng: Nghe nói em vừa mở quán cà phê hả?
@Trúc Ly: Dạ đúng rồi anh. Cả ngày bán được hai ly, mà một ly là --
@Hải Đăng: Đừng nói là mẹ em mua nha?
@Trúc Ly: Đúng rồi, mẹ em mua thật!
@Hải Đăng: (trời ơi)
```

```sh
vina-tts podcast -f talk.txt -o talk.mp3
```

- How soon somebody answers depends on the words: "dạ" comes at once, an answer to a question soon, "để em nghĩ" later.
- `--` at the end of a line: the next one cuts in.
- A whole line in round brackets: said softly by a listener while the other one speaks.
- An empty line: a new subject, after a longer pause.
- During a long story, listeners react of their own accord; `--no-reactions` turns that off.

On the page, switch **Podcast** on. In the API, send `"podcast": true`, and `"reactions": false` for none. A podcast is sent when all of it is ready.

## Cloning a voice

Best is 10 to 30 seconds of one speaker in a quiet room; 3 seconds is the least. A clean recording takes about 4 seconds, a noisy one that has to be cleaned about 9.

The program picks the best part, removes noise when there is any and low rumble, evens out a boomy or dull sound, reads test sentences and rates the likeness. It tells you when the recording is noisy, distorted, too short or has other people in it.

With 9 sample recordings, 4 sentences each in 3 rounds, Whisper large-v3 misheard 6.3% of the words, on a par with the built-in voices. The first word of a sentence is the weakest spot: 14% wrong, down from 28% by adding silence after the reference.

## Getting better

When a sentence is badly read, select it on the page and press **Report a mistake**. It is kept on the computer that runs vina-tts and practised first in the next round. How to run one: [tools/improve](../tools/improve/README.md).

## Speech to text

```sh
vina-tts languages                      # 73 languages, and which are on this computer
vina-tts languages add vi en            # download Vietnamese and English, 30 to 40 MB a pack
vina-tts listen recording.mp3           # print what is said
vina-tts listen film.mp3 -o film.srt    # make subtitles, or .vtt, .txt
vina-tts listen talk.mp3 -l en          # name the language
vina-tts languages remove en
```

Nothing is downloaded until you add a language. Without `-l`, the language is found out among those you have. All of it runs on your computer; nothing is sent anywhere.

On the page, press **Recognise it on this computer** to have the microphone use this instead of the browser.

### Listening to itself

```sh
vina-tts speak -f story.txt --check -o story.mp3
```

Every sentence is heard after it is spoken. One that sounds different is read again, three times at most, and the clearest reading is kept. This takes about twice as long, and there is no sound until all is done. Rare names and foreign words may still be misheard though they are read well.

## Other languages

```sh
vina-tts speak "The train leaves at 9:30." -l en -o train.wav
vina-tts speak -f bonjour.txt -l fr -v M1 -o bonjour.mp3
vina-tts languages add speech           # download it beforehand, if you like
vina-tts languages remove speech
```

The first use downloads one file of 85 MB for all 30 languages: Arabic, Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hindi, Hungarian, Indonesian, Italian, Japanese, Korean, Latvian, Lithuanian, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish, Swedish, Turkish and Ukrainian. Nothing more is downloaded for Vietnamese alone.

There are 10 voices: F1 to F5 are women, M1 to M5 are men. Numbers, times, percentages, dollars and euros are read in words of the language. `--steps 4` is twice as fast and a little less clear. Moods, podcasts, pause marks, your own voices and `--check` are for Vietnamese only.

The model is Supertonic 3 by Supertone, rounded to 6 bits, under the OpenRAIL-M licence: do not use it to impersonate or deceive, and tell listeners that they hear a machine.

## MCP

AI assistants that know [MCP](https://modelcontextprotocol.io) can use vina-tts on your computer:

```sh
vina-tts mcp add       # adds it to Claude Desktop, Claude Code and Cursor, where found
vina-tts mcp config    # prints the settings for other assistants
vina-tts mcp remove
```

Restart the assistant and say, for example, "Read this with the voice Trúc Ly and play it".

| Tool | Purpose |
|---|---|
| `speak` | Read a text or podcast into a file, with subtitles, through the loudspeakers |
| `list_voices` | List voices |
| `dub_subtitles` | Dub from an `.srt` file |
| `clone_voice` | Learn a voice from a recording, once its owner has agreed |
| `transcribe` | Write down what is said in a recording |
| `teach_word` | Teach how to read a word |

Files go to the folder `vina-tts` in your home folder; existing files are never replaced. Speech is made on your computer, but what you write to an assistant still goes to that assistant.

## API

Point any client of OpenAI's speech API at `http://localhost:8088/v1`.

| Path | Purpose |
|---|---|
| `POST /v1/audio/speech` | `input`, `voice`, `speed`, `response_format`, `stream`; also `seed`, `temperature`, `pause`, `loudness`, `podcast`, `check`, `language`, `steps` |
| `POST /v1/audio/subtitled` | Audio with the time of every sentence |
| `POST /v1/audio/transcriptions` | Speech to text as in the OpenAI API: `file`, `language`, `response_format` (`json`, `verbose_json`, `text`, `srt`, `vtt`) |
| `GET /v1/languages` | The languages for listening and for speaking |
| `POST /v1/languages` | Download one more for listening: `language`; or 30 for speaking: `"speech": true` |
| `GET /v1/voices` | List voices; `?language=en` for other languages |
| `POST /v1/voices?name=NAME` | Learn a voice from the recording in the body |
| `DELETE /v1/voices/{id}` | Delete one of your voices |
| `GET /v1/words` | The words that were taught |
| `POST /v1/words` | Teach how to read a word: `word`, `text` |
| `DELETE /v1/words/{word}` | Forget a word |
| `POST /v1/mistakes` | Report a badly read sentence for practice: `text`, `voice` |

The server accepts connections from this computer only. To open it to a network, use `--host 0.0.0.0 --api-key ...`.

## In Rust

```rust
use vina_tts::{Options, Tts};

let tts = Tts::open(&vina_tts::home())?;
let speech = tts.speak("Xin chào Việt Nam!", &Options::default())?;
vina_tts::audio::write_wav("hello.wav".as_ref(), &speech.samples, speech.rate)?;
```

`Tts::stream` hands over the sound while it is being made.

## Putting it online

The `Dockerfile` packs the server; `web` holds a Cloudflare Worker with the page, which passes requests on to it. `VINA_API_KEY` makes the page ask for a password.

```sh
docker build -t vina-tts .
docker run -p 8080:8080 -e VINA_API_KEY=secret -v vina-voices:/model/voices vina-tts
```

For Cloudflare, copy `web/wrangler.jsonc` to `web/wrangler.local.jsonc`, fill in the address of the server and run `npx wrangler deploy -c wrangler.local.jsonc` in `web`.
