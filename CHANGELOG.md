# Changelog

Versions follow [Semantic Versioning](https://semver.org).

## 0.1.0 (unreleased)

First version: speech engine, text normaliser, 25 voices, voice cloning and
blending, subtitles, command line, web page and OpenAI-compatible server.

- Pauses in the text: `[nghỉ 1.5s]`. Words can be taught how to be read.
- Podcasts: `vina-tts podcast`, `"podcast": true` and a switch on the page. How
  soon somebody answers depends on what is said; listeners react, people cut in.
- `tools/improve`: the model practises, learns from its clearest takes and sits
  an exam before a new version is used. Badly read sentences can be reported on
  the page.
- A `Dockerfile` and a Cloudflare Worker in `web` to put the page online.
- Speak into the microphone and be heard in up to three voices on the page.
