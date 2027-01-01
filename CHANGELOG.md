# Changelog

Versions follow [Semantic Versioning](https://semver.org).

## 0.4.0 (2027-01-01)

- Cloned voices, and the built-in ones, speak English, German, Spanish, Italian and Korean:
  `vina-tts speak "Hello" -l en -v NAME`, and likewise in the API, on the page and for
  assistants. This takes one more download of 76 MB, made when it is first needed or with
  `vina-tts languages add voices`. The model is MOSS-TTS-Nano rounded to 4 bits, run by our
  own Rust code. It makes more mistakes than the voices F1 to M5; `--check` listens and
  reads bad sentences again.

## 0.3.0, "vina-tts-langs" (2026-12-30)

- vina-tts-langs: 30 more languages for speaking: `vina-tts speak "Hello" -l en`, `"language"` in the API, a
  list on the page and `language` for assistants. One file of 85 MB holds them all and is
  downloaded when you first use one. It is Supertonic 3 rounded to 6 bits, run by our own
  Rust code. Numbers, times and percentages are read in words of each language.
- `vina-tts listen` writes down what is said in a recording, as text or subtitles, in 73
  languages with tinyasr. It runs on your computer. A download is 30 to 40 MB and is made
  only when you add a language: `vina-tts languages add en`.
- `--check`, `"check"` in the API and a box on the page: every sentence is listened to and
  read again if it was not understood. Takes about twice as long.
- The page can recognise what you say into the microphone on the computer that runs
  vina-tts, instead of sending the sound to the maker of the browser.
- `/v1/audio/transcriptions` as in the OpenAI API, `/v1/languages`, and the tool
  `transcribe` for assistants.

## 0.2.0, "vina-tts-micro" (2026-12-29)

- The standard model is now vina-tts-micro: the official weights trained further and
  rounded to 4 bits. 130 MB to download instead of 410, ready to use, nothing to convert.
  `pull` and the installer replace the old standard model with it. A model trained on your
  computer is kept, and `pull --precision i8` still gives the official one.
- A download that arrives damaged is started anew on Windows too.
- Moods: `[vui]`, `[buồn]`, `[giận]`, `[ngạc nhiên]` and `[dịu dàng]` (or their English
  names) in front of a sentence, `--mood`, `"mood"` in the API and a list on the page. The
  network speaks them itself, the sound is not processed. Without a mark nothing changes.
- Faster, with the same sound to the last sample: long texts about 1.8 times, single
  sentences about 1.2 times, on an Intel Core i5-14400. Eight people can listen at
  once without gaps where there were some before. Long texts take a little more memory.
- `vina-tts shrink FOLDER` makes a copy of the model of less than half the size: the
  network that speaks in 4 bits, the files for learning voices in 8 bits. Single
  sentences are faster with it too.
- A first sound comes sooner: after three frames instead of five, and the prompts of
  others wait while somebody has heard nothing yet.
- `tools/improve/refine.py` learns from every practice take, not only the best and the
  worst of a sentence. One round: 12.0 to 10.9% of the words misheard.
- `tools/improve/compress.py` rounds weights to 4 bits with regard to what the network
  hears. `practice` takes `--temperature`. Voices of central Vietnam are no longer
  practised: the recogniser takes their accent for mistakes.
- Numbers: "1,000 người", "20,000" and "1000000 đồng" are read as amounts, not as
  "một", "hai mươi" or digit by digit; "0,125 m" and "0.125 m" as fractions, not as 125.
- `web`: a public trial with a check against robots and limits for every day.

## 0.1.0 (2026-12-28)

First version: speech engine, text normaliser, 25 voices, voice cloning and
blending, subtitles, command line, web page and OpenAI-compatible server.

- Pauses in the text: `[nghỉ 1.5s]`. Words can be taught how to be read.
- Podcasts: `vina-tts podcast`, `"podcast": true` and a switch on the page. How
  soon somebody answers depends on what is said; listeners react, people cut in.
- `tools/improve`: the model practises, learns from its clearest takes and sits
  an exam before a new version is used. Badly read sentences can be reported on
  the page.
- `vina-tts mcp`: AI assistants can speak, dub and learn voices; `vina-tts mcp add`
  sets up Claude Desktop, Claude Code and Cursor.
- One command sets it up on Windows, macOS and Linux: it compiles on the user's
  own computer, fetches the model and opens the page.
- A `Dockerfile` and a Cloudflare Worker in `web` to put the page online.
- Speak into the microphone and be heard in up to three voices on the page.
