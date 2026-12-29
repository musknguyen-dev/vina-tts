//! Web page and HTTP API. `/v1/audio/speech` follows the OpenAI API, so
//! existing clients work by changing their base URL.

use std::io::Read;
use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::Arc;

use serde_json::{json, Value};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};
use vina_engine::dsp::Resampler;
use vina_tts::{audio, podcast, srt, voices, Denoise, Error, Options, Result, Speech, Tts};

const PAGE: &str = include_str!("page.html");
const MAX_TEXT: usize = 100_000;
const MAX_UPLOAD: u64 = 32 << 20;

struct Context {
    tts: Arc<Tts>,
    key: Option<String>,
    /// Bound to this computer only: refuse names other than its own, so that
    /// a web page cannot reach the server through a DNS trick.
    local: bool,
}

/// An answer that is an error, with its status.
struct Refusal(u16, String);

impl From<Error> for Refusal {
    fn from(e: Error) -> Self {
        Refusal(400, e.to_string())
    }
}

type Answer = std::result::Result<Response<Box<dyn Read + Send>>, Refusal>;

fn header(name: &str, value: &str) -> Header {
    // Header values are ASCII here; anything else would be a bug in this file.
    Header::from_bytes(name, value).unwrap_or_else(|_| Header::from_bytes("X-Error", "header").unwrap())
}

fn bytes(data: Vec<u8>, kind: &str) -> Response<Box<dyn Read + Send>> {
    let len = data.len();
    Response::new(
        StatusCode(200),
        vec![header("Content-Type", kind)],
        Box::new(std::io::Cursor::new(data)),
        Some(len),
        None,
    )
}

fn reply(v: Value) -> Response<Box<dyn Read + Send>> {
    bytes(v.to_string().into_bytes(), "application/json")
}

pub fn serve(tts: Tts, host: &str, port: u16, key: Option<String>, ready: impl FnOnce()) -> Result<()> {
    let server = Server::http((host, port)).map_err(|e| Error(format!("cannot listen on {host}:{port}: {e}")))?;
    let local = server.server_addr().to_ip().is_none_or(|a| a.ip().is_loopback());
    if !local && key.is_none() {
        eprintln!("warning: anyone who can reach {host}:{port} can use this server; consider --api-key");
    }
    println!("vina-tts is running at http://{}:{port}", if local { "localhost" } else { host });
    ready();
    let context = Arc::new(Context { tts: Arc::new(tts), key, local });
    let server = Arc::new(server);
    // The first sentence ever spoken loads tables and weights. Get it over
    // with, so that the first listener does not wait for it.
    let tts = context.tts.clone();
    std::thread::spawn(move || tts.speak("Xin chào các bạn.", &Options::default()));
    // Handlers mostly wait for the engine, which computes requests together.
    let handlers: Vec<_> = (0..16)
        .map(|_| {
            let (server, context) = (server.clone(), context.clone());
            std::thread::spawn(move || {
                while let Ok(request) = server.recv() {
                    handle(&context, request);
                }
            })
        })
        .collect();
    for h in handlers {
        let _ = h.join();
    }
    Ok(())
}

fn field<'a>(r: &'a Request, name: &'static str) -> Option<&'a str> {
    r.headers().iter().find(|h| h.field.equiv(name)).map(|h| h.value.as_str())
}

/// The host part of `host:port` or `http://host:port`.
fn host_of(s: &str) -> &str {
    let s = s.rsplit("://").next().unwrap_or(s);
    match s.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(v6),
        None => s.split(':').next().unwrap_or(s),
    }
}

fn same_text(a: &str, b: &str) -> bool {
    // Compare in constant time: the length is not a secret.
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0
}

fn check(c: &Context, r: &Request) -> std::result::Result<(), Refusal> {
    let host = field(r, "Host").unwrap_or_default();
    if c.local && !matches!(host_of(host), "localhost" | "127.0.0.1" | "::1") {
        return Err(Refusal(403, "unknown host name".into()));
    }
    // Browsers name the page a request comes from; other sites are refused.
    if field(r, "Origin").is_some_and(|o| o.rsplit("://").next() != Some(host)) {
        return Err(Refusal(403, "requests from other web sites are not allowed".into()));
    }
    let public = matches!(r.url().split('?').next(), Some("/" | "/health"));
    if let (Some(key), false) = (&c.key, public) {
        let given = field(r, "Authorization").and_then(|v| v.strip_prefix("Bearer ")).unwrap_or_default();
        if !same_text(given, key) {
            return Err(Refusal(401, "missing or wrong API key".into()));
        }
    }
    Ok(())
}

fn handle(c: &Context, mut r: Request) {
    let answer = check(c, &r).and_then(|()| route(c, &mut r));
    let response = answer.unwrap_or_else(|Refusal(code, message)| {
        reply(json!({ "error": { "message": message, "type": "invalid_request_error" } })).with_status_code(code)
    });
    // The client may have left; nothing to do about it.
    let _ = r.respond(response.with_header(header("X-Content-Type-Options", "nosniff")));
}

fn route(c: &Context, r: &mut Request) -> Answer {
    let url = r.url().to_string();
    let (path, query) = url.split_once('?').unwrap_or((&url, ""));
    let query =
        |name: &str| query.split('&').filter_map(|p| p.split_once('=')).find(|p| p.0 == name).map(|p| percent(p.1));
    match (r.method().clone(), path) {
        (Method::Get, "/") => Ok(bytes(PAGE.into(), "text/html; charset=utf-8")),
        (Method::Get, "/health") => Ok(reply(json!({ "status": "ok", "version": env!("CARGO_PKG_VERSION") }))),
        (Method::Get, "/v1/models") => Ok(reply(json!({
            "object": "list",
            "data": [{ "id": "vina-tts", "object": "model", "owned_by": "vina-tts" }],
        }))),
        (Method::Get, "/v1/voices" | "/v1/audio/voices") => {
            let list: Vec<Value> = c.tts.library().voices().iter().map(voices::VoiceInfo::summary).collect();
            Ok(reply(json!({ "voices": list })))
        }
        (Method::Post, "/v1/voices") => {
            let name = query("name").ok_or(Refusal(400, "give the voice a ?name=".into()))?;
            let (samples, rate) = audio::decode(body(r)?)?;
            let denoise = match query("denoise").as_deref() {
                Some("true") => Denoise::Always,
                Some("false") => Denoise::Never,
                _ => Denoise::Auto,
            };
            let (voice, r) = c.tts.clone_voice(&name, samples, rate, denoise)?;
            let mut summary = voice.summary();
            summary["report"] = json!({
                "likeness": r.likeness, "start": r.start, "seconds": r.seconds,
                "noisy": r.noisy, "denoised": r.denoised, "clipped": r.clipped, "mixed": r.mixed,
            });
            c.tts.update_library(|l| l.save(voice))?;
            Ok(reply(summary))
        }
        (Method::Delete, p) if p.starts_with("/v1/voices/") => {
            c.tts.update_library(|l| l.remove(&percent(&p["/v1/voices/".len()..])))?;
            Ok(reply(json!({ "deleted": true })))
        }
        // How the user wants certain words to be read.
        (Method::Get, "/v1/words") => Ok(reply(json!({ "words": c.tts.words().list() }))),
        (Method::Post, "/v1/words") => {
            let v = parse(r)?;
            let text = |k: &str| v[k].as_str().unwrap_or_default().to_string();
            c.tts.update_words(|w| w.teach(&text("word"), &text("text")))?;
            Ok(reply(json!({ "words": c.tts.words().list() })))
        }
        (Method::Delete, p) if p.starts_with("/v1/words/") => {
            c.tts.update_words(|w| w.forget(&percent(&p["/v1/words/".len()..])))?;
            Ok(reply(json!({ "words": c.tts.words().list() })))
        }
        // Something was spoken badly: material for `tools/improve`.
        (Method::Post, "/v1/mistakes") => {
            let v = parse(r)?;
            let text = v["text"].as_str().unwrap_or_default().trim();
            if text.is_empty() || text.chars().count() > 2000 {
                return Err(Refusal(400, "send the badly spoken \"text\", 2000 characters at most".into()));
            }
            let voice = c.tts.library().get(v["voice"].as_str().unwrap_or_default())?.name;
            Ok(reply(json!({ "added": c.tts.report_mistake(&voice, text)? })))
        }
        (Method::Post, "/v1/audio/speech") => speech(c, &parse(r)?),
        // Speech and its subtitles in one answer.
        (Method::Post, "/v1/audio/subtitled") => {
            let v = parse(r)?;
            let (text, o) = request(&v)?;
            let s = say(c, &text, &o, &v)?;
            Ok(reply(json!({
                "audio": base64(&audio::encode(&s.samples, s.rate, format(&v)?)?),
                "duration": s.seconds(),
                "srt": srt::write_srt(&s.segments),
                "segments": s.segments.iter().map(|s| json!({ "text": s.text, "start": s.start, "end": s.end })).collect::<Vec<_>>(),
            })))
        }
        _ => Err(Refusal(404, format!("there is nothing at {path}"))),
    }
}

fn body(r: &mut Request) -> std::result::Result<Vec<u8>, Refusal> {
    let mut data = Vec::new();
    r.as_reader().take(MAX_UPLOAD + 1).read_to_end(&mut data).map_err(|e| Refusal(400, e.to_string()))?;
    if data.len() as u64 > MAX_UPLOAD {
        return Err(Refusal(413, "the upload is larger than 32 MB".into()));
    }
    Ok(data)
}

fn parse(r: &mut Request) -> std::result::Result<Value, Refusal> {
    serde_json::from_slice(&body(r)?).map_err(|e| Refusal(400, format!("bad JSON: {e}")))
}

fn format(v: &Value) -> Result<&str> {
    let f = v["response_format"].as_str().unwrap_or("wav");
    if matches!(f, "wav" | "pcm") || audio::FFMPEG_FORMATS.contains(&f) {
        Ok(f)
    } else {
        Err(Error(format!("unknown response_format \"{f}\"")))
    }
}

/// The text and options of a request, in the terms of the OpenAI API plus
/// `seed`, `temperature`, `top_p`, `top_k`, `repetition_penalty`, `pause`,
/// `loudness`, `math`, `podcast`, `reactions` and `mood`.
fn request(v: &Value) -> std::result::Result<(String, Options), Refusal> {
    let text = v["input"].as_str().ok_or(Refusal(400, "\"input\" must be a string".into()))?;
    if text.len() > MAX_TEXT {
        return Err(Refusal(413, format!("\"input\" is longer than {MAX_TEXT} bytes")));
    }
    let mut o = Options { loudness: Some(-16.0), ..Default::default() };
    match &v["voice"] {
        Value::String(s) => o.voice = s.clone(),
        Value::Object(m) => o.voice = m.get("id").and_then(Value::as_str).unwrap_or_default().into(),
        _ => {}
    }
    o.mood = v["mood"].as_str().map(String::from);
    let number = |name: &str, to: &mut f32| {
        if let Some(n) = v[name].as_f64() {
            *to = n as f32;
        }
    };
    number("speed", &mut o.speed);
    number("temperature", &mut o.sampling.temperature);
    number("top_p", &mut o.sampling.top_p);
    number("repetition_penalty", &mut o.sampling.repetition_penalty);
    number("pause", &mut o.pause);
    if let Some(k) = v["top_k"].as_u64() {
        o.sampling.top_k = k as usize;
    }
    o.seed = v["seed"].as_u64().unwrap_or(0);
    if let Some(l) = v.get("loudness") {
        o.loudness = l.as_f64().map(|l| l as f32);
    }
    o.frontend.math = v["math"].as_bool().unwrap_or(false);
    Ok((text.to_string(), o))
}

/// `"podcast": true`: the people of the script talk with each other.
fn is_podcast(v: &Value) -> bool {
    v["podcast"].as_bool().unwrap_or(false)
}

fn say(c: &Context, text: &str, o: &Options, v: &Value) -> Result<Speech> {
    if is_podcast(v) {
        return podcast::speak(&c.tts, text, o, v["reactions"].as_bool().unwrap_or(true));
    }
    c.tts.speak(text, o)
}

fn speech(c: &Context, v: &Value) -> Answer {
    let (text, o) = request(v)?;
    let format = format(v)?;
    // OpenAI clients expect raw samples at 24 kHz.
    let rate = match v["sample_rate"].as_u64() {
        None => {
            if format == "pcm" {
                24_000
            } else {
                48_000
            }
        }
        Some(r @ (8_000 | 16_000 | 22_050 | 24_000 | 44_100 | 48_000)) => r as usize,
        Some(_) => return Err(Refusal(400, "sample_rate must be 8000, 16000, 22050, 24000, 44100 or 48000".into())),
    };
    let kind = match format {
        "wav" => "audio/wav",
        "pcm" => "audio/pcm",
        "mp3" => "audio/mpeg",
        "opus" => "audio/ogg",
        "aac" => "audio/aac",
        _ => "audio/flac",
    };
    let stream = (v["stream"].as_bool().unwrap_or(false) || v["stream_format"] == "audio") && !is_podcast(v);
    if !stream || !matches!(format, "wav" | "pcm") {
        let s = say(c, &text, &o, v)?;
        let samples = vina_engine::dsp::resample(&s.samples, s.rate, rate);
        return Ok(bytes(audio::encode(&samples, rate, format)?, kind));
    }

    // Find mistakes in the request while an error can still be reported.
    let script = c.tts.prepare(&text, &o)?;
    let (send, receive) = sync_channel::<Vec<u8>>(64);
    if format == "wav" {
        let _ = send.send(audio::wav_header(None, rate).to_vec());
    }
    let tts = c.tts.clone();
    std::thread::spawn(move || {
        let mut to = Resampler::new(48_000, rate);
        let done = tts.stream_prepared(script, &o, |x| send.send(audio::pcm16(&to.push(x))).is_ok());
        if done.is_ok() {
            let _ = send.send(audio::pcm16(&to.finish()));
        }
    });
    let body: Box<dyn Read + Send> = Box::new(Pieces { receive, now: std::io::Cursor::new(Vec::new()) });
    Ok(Response::new(StatusCode(200), vec![header("Content-Type", kind)], body, None, None).with_chunked_threshold(0))
}

/// Reads what another thread produces.
struct Pieces {
    receive: Receiver<Vec<u8>>,
    now: std::io::Cursor<Vec<u8>>,
}

impl Read for Pieces {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        loop {
            let n = self.now.read(buf)?;
            if n > 0 || buf.is_empty() {
                return Ok(n);
            }
            match self.receive.recv() {
                Ok(next) => self.now = std::io::Cursor::new(next),
                Err(_) => return Ok(0),
            }
        }
    }
}

fn percent(s: &str) -> String {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let code =
            b.get(i + 1..i + 3).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u8::from_str_radix(h, 16).ok());
        match (b[i], code) {
            (b'%', Some(c)) => {
                out.push(c);
                i += 2;
            }
            (b'+', _) => out.push(b' '),
            (c, _) => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn base64(data: &[u8]) -> String {
    const SET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let v = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            out.push(if i <= c.len() { SET[(v >> (18 - 6 * i)) as usize & 63] as char } else { '=' });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_codecs() {
        assert_eq!(base64(b"Ma"), "TWE=");
        assert_eq!(base64(b"Man"), "TWFu");
        assert_eq!(base64(b"M"), "TQ==");
        assert_eq!(percent("Tr%C3%BAc+Ly%2"), "Trúc Ly%2");
        assert_eq!(host_of("localhost:8088"), "localhost");
        assert_eq!(host_of("http://[::1]:80"), "::1");
        assert_eq!(host_of("evil.example"), "evil.example");
    }

    #[test]
    fn requests_are_read_like_openai_ones() {
        let v = json!({ "model": "tts-1", "input": "Xin chào", "voice": "Trúc Ly", "speed": 1.2, "seed": 7 });
        let (text, o) = request(&v).ok().unwrap();
        assert_eq!((text.as_str(), o.voice.as_str(), o.speed, o.seed), ("Xin chào", "Trúc Ly", 1.2, 7));
        assert!(request(&json!({})).is_err());
        assert!(super::format(&json!({ "response_format": "exe" })).is_err());
    }
}
