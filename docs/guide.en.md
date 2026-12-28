# vina-tts guide

[Main page](../README.en.md) · [Tiếng Việt](huong-dan.md)

- [Command line](#command-line)
- [Pauses and words](#pauses-and-words)
- [Podcasts](#podcasts)
- [Cloning a voice](#cloning-a-voice)
- [Getting better](#getting-better)
- [API](#api)
- [In Rust](#in-rust)
- [Putting it online](#putting-it-online)

## Command line

```sh
vina-tts voices                                         # list the voices
vina-tts speak -f story.txt -v "Trúc Ly" -s 1.2 -o story.mp3 --srt story.srt
vina-tts srt film.srt -o dub.wav                        # dub from subtitles
vina-tts clone "My voice" recording.wav                 # learn a voice
vina-tts blend "New voice" "Trúc Ly:60" "Ngọc Huyền:40" # blend voices
vina-tts preview "Giá 1.250.000đ"                       # see how it will be read
vina-tts --help
```

MP3, Opus, AAC and FLAC output need `ffmpeg`; WAV does not. A line that starts with `@Voice name:` is read by that voice.

## Pauses and words

`[pause 1.5s]` (also `[nghỉ 1.5s]` or `[ngắt 500ms]`) is a silence of up to 10 seconds; `[pause]` alone is half a second.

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

## API

Point any client of OpenAI's speech API at `http://localhost:8088/v1`.

| Path | Purpose |
|---|---|
| `POST /v1/audio/speech` | `input`, `voice`, `speed`, `response_format`, `stream`; also `seed`, `temperature`, `pause`, `loudness`, `podcast` |
| `POST /v1/audio/subtitled` | Audio with the time of every sentence |
| `GET /v1/voices` | List voices |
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
