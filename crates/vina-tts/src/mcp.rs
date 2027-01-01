//! A Model Context Protocol server: AI assistants on this computer can speak
//! Vietnamese, learn voices and dub subtitles through it.
//!
//! One JSON message per line on standard input and output, nothing else may be
//! printed there. Clients of the 2026-07-28 version send their version with
//! every request; older ones open with `initialize`. Both are answered.

use std::collections::HashSet;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};
use vina_tts::{
    audio, langs, listen, model, podcast, srt, voices, Denoise, Error, Library, Options, Result, Speech, Tts, Words,
};

const MODERN: &str = "2026-07-28";
const LEGACY: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const VERSION_KEY: &str = "io.modelcontextprotocol/protocolVersion";
const INSTRUCTIONS: &str = "Reads text aloud on this computer, offline: Vietnamese, and 30 other languages if \
    language is given. Call list_voices to choose a \
    voice. Numbers, dates and abbreviations are read correctly as they are, so do not spell them out. [nghỉ 1s] in \
    the text is a pause; [vui], [buồn], [giận], [ngạc nhiên] and [dịu dàng] make what follows in the line happy, sad, \
    angry, surprised or gentle. In a script, a line that starts with @Voice name: is read by that voice.";
const BAD_REQUEST: i64 = -32600;
const NO_METHOD: i64 = -32601;
const BAD_PARAMS: i64 = -32602;
const BAD_VERSION: i64 = -32022;
const MAX_TEXT: usize = 100_000;

enum Download {
    None,
    Running(String),
    Failed(String),
}

struct Server {
    home: PathBuf,
    threads: usize,
    tts: Mutex<Option<Arc<Tts>>>,
    /// For other languages than Vietnamese.
    speaker: Mutex<Option<Arc<langs::Speaker>>>,
    download: Arc<Mutex<Download>>,
    ear: listen::Ear,
    /// Requests that are being worked on and have not been cancelled.
    active: Mutex<HashSet<String>>,
}

fn hold<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn fail<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error(msg.into()))
}

fn send(v: Value) {
    let mut out = std::io::stdout().lock();
    // A client that is gone also closes our input, which ends the program.
    let _ = writeln!(out, "{v}").and_then(|_| out.flush());
}

/// Serve until the client closes the input.
pub fn serve(home: PathBuf, threads: usize) -> Result<()> {
    let server = Arc::new(Server {
        ear: listen::Ear::new(&home),
        home,
        threads,
        tts: Mutex::default(),
        speaker: Mutex::default(),
        download: Arc::new(Mutex::new(Download::None)),
        active: Mutex::default(),
    });
    let mut line = Vec::new();
    let mut input = std::io::stdin().lock();
    loop {
        line.clear();
        if input.read_until(b'\n', &mut line)? == 0 {
            return Ok(());
        }
        if line.trim_ascii().is_empty() {
            continue;
        }
        match serde_json::from_slice(&line) {
            Ok(message) => server.receive(message),
            Err(e) => send(error(&Value::Null, -32700, &format!("bad JSON: {e}"), None)),
        }
    }
}

fn error(id: &Value, code: i64, message: &str, data: Option<Value>) -> Value {
    let mut e = json!({ "code": code, "message": message });
    if let Some(data) = data {
        e["data"] = data;
    }
    json!({ "jsonrpc": "2.0", "id": id, "error": e })
}

impl Server {
    fn receive(self: &Arc<Self>, message: Value) {
        let method = message["method"].as_str().unwrap_or_default().to_string();
        let params = message.get("params").cloned().unwrap_or_default();
        let Some(id) = message.get("id").filter(|i| i.is_string() || i.is_number()).cloned() else {
            if method == "notifications/cancelled" {
                hold(&self.active).remove(&params["requestId"].to_string());
            } else if !method.starts_with("notifications/") {
                send(error(&Value::Null, BAD_REQUEST, "not a request", None));
            }
            return;
        };
        if method.is_empty() {
            // An answer to something we never asked.
            return;
        }
        if method == "tools/call" && check_version(&params).is_ok() {
            let server = self.clone();
            hold(&self.active).insert(id.to_string());
            std::thread::spawn(move || {
                let answer = server.call(&params);
                if hold(&server.active).remove(&id.to_string()) {
                    send(finish(&id, answer));
                }
            });
            return;
        }
        send(finish(&id, answer(&method, &params)));
    }

    /// Run a tool. Mistakes in its use are results, which the assistant reads.
    fn call(&self, params: &Value) -> Answer {
        let name = params["name"].as_str().unwrap_or_default();
        if !tools().iter().any(|t| t["name"] == name) {
            return Err((BAD_PARAMS, format!("Unknown tool: {name}"), None));
        }
        let empty = Map::new();
        let args = params["arguments"].as_object().unwrap_or(&empty);
        let token = params["_meta"].get("progressToken").filter(|t| t.is_string() || t.is_number());
        let done = with_progress(token, || match name {
            "speak" => self.speak(args),
            "list_voices" => self.list_voices(),
            "clone_voice" => self.clone_voice(args),
            "transcribe" => self.transcribe(args),
            "dub_subtitles" => self.dub(args),
            _ => self.teach(args),
        });
        let (value, failed) = match done {
            Ok(v) => (v, false),
            Err(e) => (Value::String(e.to_string()), true),
        };
        let text = value.as_str().map_or_else(|| value.to_string(), str::to_string);
        Ok(json!({ "resultType": "complete", "content": [{ "type": "text", "text": text }], "isError": failed }))
    }

    /// The engine. The first use of all downloads the model, which takes
    /// longer than clients wait, so that goes on in the background.
    fn start(&self) -> Result<Arc<Tts>> {
        let mut slot = hold(&self.tts);
        if let Some(tts) = &*slot {
            return Ok(tts.clone());
        }
        if model::is_ready(&self.home) {
            let tts = Arc::new(Tts::with_threads(&self.home, self.threads)?);
            *slot = Some(tts.clone());
            return Ok(tts);
        }
        let mut state = hold(&self.download);
        match std::mem::replace(&mut *state, Download::Running("starting".into())) {
            Download::Running(at) => {
                let news = format!("{WAIT} So far: {at}.");
                *state = Download::Running(at);
                return fail(news);
            }
            Download::Failed(why) => {
                *state = Download::None;
                return fail(format!("The download of the speech model failed: {why}. Calling again starts it anew."));
            }
            Download::None => {}
        }
        let (home, state) = (self.home.clone(), self.download.clone());
        std::thread::spawn(move || {
            let done = model::pull(&home, None, &mut |name, have, size| {
                let at = match size {
                    0 => "converting".into(),
                    _ => format!("{name} {}%", have * 100 / size),
                };
                *hold(&state) = Download::Running(at);
            });
            *hold(&state) = done.map_or_else(|e| Download::Failed(e.to_string()), |_| Download::None);
        });
        fail(WAIT)
    }

    fn speak(&self, a: &Map<String, Value>) -> Result<Value> {
        let text = need(a, "text")?;
        if text.len() > MAX_TEXT {
            return fail(format!("the text is longer than {MAX_TEXT} bytes; speak it in parts"));
        }
        let o = options(a);
        let path = output(a, &voices::slug(&text.chars().take(40).collect::<String>()))?;
        let foreign = |l: &&str| !l.to_lowercase().starts_with("vi");
        if let Some(language) = a.get("language").and_then(Value::as_str).filter(foreign) {
            let mut o = o;
            if a.get("voice").and_then(Value::as_str).is_none_or(|v| v.trim().is_empty()) {
                o.voice = langs::VOICES[0].into();
            }
            let own = langs::own_voice(&o.voice).is_some();
            if own && !langs::is_ready(&self.home) {
                let mb = langs::SIZE / 1_000_000;
                return fail(format!(
                    "other languages are a download of {mb} MB; ask the user to run: vina-tts languages add speech"
                ));
            }
            if !own && !langs::can_mimic(&self.home) {
                let mb = langs::MIMIC_SIZE / 1_000_000;
                return fail(format!(
                    "for other languages in this voice, ask the user to run (a download of {mb} MB): \
                     vina-tts languages add voices"
                ));
            }
            let mut now = hold(&self.speaker);
            if now.is_none() {
                *now = Some(Arc::new(langs::Speaker::open(&self.home, self.threads)?));
            }
            let speaker = now.clone().ok_or(Error("no speaker".into()))?;
            drop(now);
            return save(a, &path, &speaker.speak(text, language, langs::STEPS, &o)?);
        }
        let tts = self.start()?;
        let speech = if a.get("podcast").and_then(Value::as_bool).unwrap_or(false) {
            podcast::speak(&tts, text, &o, true)?
        } else {
            tts.speak(text, &o)?
        };
        save(a, &path, &speech)
    }

    fn dub(&self, a: &Map<String, Value>) -> Result<Value> {
        let file = resolve(need(a, "subtitles_file")?);
        let data = std::fs::read(&file).map_err(|e| Error(format!("{}: {e}", file.display())))?;
        let cues = srt::parse(&String::from_utf8_lossy(&data))?;
        let stem = file.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let path = output(a, &voices::slug(&stem))?;
        let speech = srt::speak(&*self.start()?, &cues, &options(a), |_| {})?;
        save(a, &path, &speech)
    }

    fn transcribe(&self, a: &Map<String, Value>) -> Result<Value> {
        let language = a.get("language").and_then(Value::as_str);
        let (samples, rate) = audio::read(&resolve(need(a, "recording")?))?;
        let heard = self.ear.hear(&samples, rate, language)?;
        let mut answer = json!({ "text": heard.text, "language": heard.language });
        if a.get("times").and_then(Value::as_bool).unwrap_or(false) {
            answer["srt"] = srt::write_srt(&heard.lines()).into();
        }
        Ok(answer)
    }

    fn list_voices(&self) -> Result<Value> {
        Ok(Library::open(&self.home).voices().iter().map(voices::VoiceInfo::summary).collect())
    }

    fn clone_voice(&self, a: &Map<String, Value>) -> Result<Value> {
        let (name, file) = (need(a, "name")?, resolve(need(a, "recording")?));
        if a.get("owner_agreed") != Some(&Value::Bool(true)) {
            return fail("ask the user whether the owner of this voice has agreed, then set owner_agreed to true");
        }
        if Library::open(&self.home).find(name).is_some() {
            return fail(format!("there is already a voice called \"{name}\"; choose another name"));
        }
        let (samples, rate) = audio::read(&file)?;
        let tts = self.start()?;
        let (voice, r) = tts.clone_voice(name, samples, rate, Denoise::Auto)?;
        tts.update_library(|l| l.save(voice))?;
        Ok(json!({
            "voice": name,
            "likeness": (r.likeness as f64 * 100.0).round() / 100.0,
            "likeness_scale": "0.7 and up is good, below 0.55 record again",
            "noisy": r.noisy, "distorted": r.clipped, "several_speakers": r.mixed, "too_short": r.seconds < 3.0,
        }))
    }

    fn teach(&self, a: &Map<String, Value>) -> Result<Value> {
        let (word, text) = (need(a, "word")?, need(a, "read_as")?);
        // An engine that is open keeps its own list.
        match &*hold(&self.tts) {
            Some(tts) => tts.update_words(|w| w.teach(word, text))?,
            None => Words::open(&self.home).teach(word, text)?,
        }
        Ok(format!("\"{word}\" is read as \"{text}\" from now on").into())
    }
}

const WAIT: &str = "The speech model (130 MB) is being downloaded, once. Tell the user, and try again in a minute.";

type Answer = std::result::Result<Value, (i64, String, Option<Value>)>;

fn finish(id: &Value, a: Answer) -> Value {
    match a {
        Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
        Err((code, message, data)) => error(id, code, &message, data),
    }
}

/// Requests of the stateless protocol say which version they speak.
fn check_version(params: &Value) -> std::result::Result<bool, (i64, String, Option<Value>)> {
    let Some(asked) = params["_meta"].get(VERSION_KEY) else { return Ok(false) };
    if asked != MODERN {
        let mut supported = vec![MODERN];
        supported.extend(LEGACY);
        let data = json!({ "supported": supported, "requested": asked });
        return Err((BAD_VERSION, "Unsupported protocol version".into(), Some(data)));
    }
    if !params["_meta"]["io.modelcontextprotocol/clientCapabilities"].is_object() {
        return Err((BAD_PARAMS, "io.modelcontextprotocol/clientCapabilities is missing".into(), None));
    }
    Ok(true)
}

/// Everything but `tools/call`.
fn answer(method: &str, params: &Value) -> Answer {
    let modern = check_version(params)?;
    let me = json!({ "name": "vina-tts", "title": "vina-tts", "version": env!("CARGO_PKG_VERSION") });
    match method {
        "initialize" => {
            let asked = params["protocolVersion"].as_str().unwrap_or_default();
            let version = LEGACY.iter().find(|v| **v == asked).unwrap_or(&LEGACY[0]);
            Ok(json!({
                "protocolVersion": version, "capabilities": { "tools": {} }, "serverInfo": me, "instructions": INSTRUCTIONS,
            }))
        }
        "server/discover" if !modern => Err((BAD_PARAMS, format!("{VERSION_KEY} is missing"), None)),
        "server/discover" => Ok(json!({
            "resultType": "complete", "supportedVersions": [MODERN], "capabilities": { "tools": {} },
            "_meta": { "io.modelcontextprotocol/serverInfo": me }, "instructions": INSTRUCTIONS,
            "ttlMs": 3_600_000, "cacheScope": "public",
        })),
        "tools/list" => {
            Ok(json!({ "resultType": "complete", "tools": tools(), "ttlMs": 3_600_000, "cacheScope": "public" }))
        }
        "ping" if !modern => Ok(json!({})),
        _ => Err((NO_METHOD, format!("Method not found: {method}"), None)),
    }
}

fn tools() -> Vec<Value> {
    let text = |about: &str| json!({ "type": "string", "description": about });
    let voice = text("Name of a voice from list_voices. Default: Hải Đăng, a man from the north");
    let speed = json!({ "type": "number", "minimum": 0.5, "maximum": 2.5, "description": "Tempo, 1 is normal" });
    let path = text(
        "Where to save it: a name ending in .wav, or .mp3 .opus .aac .flac if ffmpeg is installed. Existing files are \
         never replaced. Default: a new .wav in the folder vina-tts of the user",
    );
    let play = json!({ "type": "boolean", "description": "Also play it through the loudspeakers of this computer" });
    let subtitles = json!({ "type": "boolean", "description": "Also save subtitles (.srt) next to the sound" });
    let tool = |name: &str, title: &str, about: &str, properties: Value, required: Value, reads: bool| {
        json!({
            "name": name, "title": title, "description": about,
            "inputSchema": {
                "type": "object", "properties": properties, "required": required, "additionalProperties": false,
            },
            "annotations": {
                "title": title, "readOnlyHint": reads, "destructiveHint": false, "openWorldHint": false,
            },
        })
    };
    vec![
        tool(
            "speak",
            "Read aloud",
            "Turn text into speech and save it as a sound file on this computer. Returns the path and length.",
            json!({
                "text": text("What to say. Lines starting with @Voice name: are read by that voice"),
                "voice": voice, "speed": speed, "output": path, "play": play, "subtitles": subtitles,
                "language": text(&format!(
                    "Of the text, if it is not Vietnamese: {}. The voices are then {}; for {} all others as well",
                    langs::LANGUAGES.join(" "), langs::VOICES.join(" "), langs::MIMIC_LANGUAGES.join(" "),
                )),
                "podcast": {
                    "type": "boolean",
                    "description": "For a script of several people: let them answer each other at a natural pace",
                },
            }),
            json!(["text"]),
            false,
        ),
        tool(
            "list_voices",
            "List voices",
            "The voices that can speak, with gender, region and style.",
            json!({}),
            json!([]),
            true,
        ),
        tool(
            "dub_subtitles",
            "Dub from subtitles",
            "Read an .srt file aloud so that every line is heard at its time. Returns the path and length.",
            json!({
                "subtitles_file": text("Path of the .srt file"), "voice": voice, "speed": speed, "output": path,
                "play": play,
            }),
            json!(["subtitles_file"]),
            false,
        ),
        tool(
            "clone_voice",
            "Learn a voice",
            "Learn a new voice from a recording of one person, best 10 to 30 seconds in a quiet room. Only with the \
             agreement of the person who is heard.",
            json!({
                "name": text("Name of the new voice"),
                "recording": text("Path of the recording: wav, mp3, m4a, flac or ogg"),
                "owner_agreed": { "type": "boolean", "description": "The user has confirmed that the owner agreed" },
            }),
            json!(["name", "recording", "owner_agreed"]),
            false,
        ),
        tool(
            "transcribe",
            "Write down speech",
            "Write down what is said in a recording, offline. A language has to be downloaded once by the user, about \
             39 MB; the error says how.",
            json!({
                "recording": text("Path of the recording: wav, mp3, m4a, flac or ogg"),
                "language": text("Code such as vi or en. Default: found out among the downloaded languages"),
                "times": { "type": "boolean", "description": "Also return subtitles with times" },
            }),
            json!(["recording"]),
            true,
        ),
        tool(
            "teach_word",
            "Teach how to read a word",
            "From now on, read a name, abbreviation or symbol in a certain way.",
            json!({ "word": text("For example TP.HCM"), "read_as": text("For example thành phố Hồ Chí Minh") }),
            json!(["word", "read_as"]),
            false,
        ),
    ]
}

/// Tell the client every few seconds that the work goes on.
fn with_progress<T>(token: Option<&Value>, work: impl FnOnce() -> T) -> T {
    let Some(token) = token.cloned() else { return work() };
    let (done, wait) = channel::<()>();
    let start = Instant::now();
    std::thread::scope(|s| {
        s.spawn(move || {
            while wait.recv_timeout(Duration::from_secs(3)) == Err(RecvTimeoutError::Timeout) {
                let progress = start.elapsed().as_secs_f32();
                let params = json!({ "progressToken": token, "progress": progress, "message": "Working" });
                send(json!({ "jsonrpc": "2.0", "method": "notifications/progress", "params": params }));
            }
        });
        let out = work();
        drop(done);
        out
    })
}

fn need<'a>(a: &'a Map<String, Value>, key: &str) -> Result<&'a str> {
    match a.get(key).and_then(Value::as_str).map(str::trim) {
        Some(s) if !s.is_empty() => Ok(s),
        _ => fail(format!("\"{key}\" is missing")),
    }
}

fn options(a: &Map<String, Value>) -> Options {
    let mut o = Options { loudness: Some(-16.0), ..Default::default() };
    if let Some(v) = a.get("voice").and_then(Value::as_str).filter(|v| !v.trim().is_empty()) {
        o.voice = v.to_string();
    }
    if let Some(s) = a.get("speed").and_then(Value::as_f64) {
        o.speed = s as f32;
    }
    o
}

fn user() -> PathBuf {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    var("USERPROFILE").filter(|_| cfg!(windows)).or_else(|| var("HOME")).unwrap_or_default()
}

/// A path as people write it. The folder a client starts us in means nothing.
fn resolve(path: &str) -> PathBuf {
    let path = match path.strip_prefix("~/").or_else(|| path.strip_prefix("~\\")) {
        Some(rest) => user().join(rest),
        None => user().join("vina-tts").join(path),
    };
    // With the separators of this system only.
    path.components().collect()
}

/// Where the sound goes. An assistant can be talked into things by what it
/// reads, so nothing but new sound files is ever written.
fn output(a: &Map<String, Value>, name: &str) -> Result<PathBuf> {
    let path = match a.get("output").and_then(Value::as_str).filter(|p| !p.trim().is_empty()) {
        Some(p) => {
            let p = resolve(p.trim());
            super::format_of(&p)?;
            if p.exists() {
                return fail(format!("{} exists already; choose another name", p.display()));
            }
            p
        }
        None => {
            let folder = user().join("vina-tts");
            let name = if name.is_empty() { "speech" } else { name };
            let free = |i: usize| folder.join(if i == 1 { format!("{name}.wav") } else { format!("{name}-{i}.wav") });
            (1..).map(free).find(|p| !p.exists()).unwrap_or_default()
        }
    };
    if let Some(folder) = path.parent() {
        std::fs::create_dir_all(folder).map_err(|e| Error(format!("{}: {e}", folder.display())))?;
    }
    Ok(path)
}

/// Write a file that must not be there yet.
fn write_new(path: &Path, data: &[u8]) -> Result<()> {
    let mut f = std::fs::File::create_new(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    Ok(f.write_all(data)?)
}

fn save(a: &Map<String, Value>, path: &Path, speech: &Speech) -> Result<Value> {
    let yes = |k: &str| a.get(k).and_then(Value::as_bool).unwrap_or(false);
    let format = super::format_of(path)?;
    write_new(path, &audio::encode(&speech.samples, speech.rate, &format)?)?;
    let mut out = json!({ "file": path.display().to_string(), "seconds": (speech.seconds() * 10.0).round() / 10.0 });
    if yes("subtitles") {
        let srt = path.with_extension("srt");
        write_new(&srt, srt::write_srt(&speech.segments).as_bytes())?;
        out["subtitles"] = srt.display().to_string().into();
    }
    if yes("play") {
        out["playing"] = play(path, &format, speech).into();
    }
    Ok(out)
}

/// Start playing, and do not wait for the end.
fn play(path: &Path, format: &str, speech: &Speech) -> bool {
    let temporary =
        (format != "wav").then(|| std::env::temp_dir().join(format!("vina-tts-{}.wav", std::process::id())));
    if let Some(t) = &temporary {
        if audio::write_wav(t, &speech.samples, speech.rate).is_err() {
            return false;
        }
    }
    let file = temporary.as_deref().unwrap_or(path);
    let players: &[(&str, &[&str])] = if cfg!(windows) {
        &[(
            "powershell",
            &["-NoProfile", "-NonInteractive", "-Command", "(New-Object Media.SoundPlayer $env:VINA_PLAY).PlaySync()"],
        )]
    } else if cfg!(target_os = "macos") {
        &[("afplay", &[])]
    } else {
        &[("paplay", &[]), ("pw-play", &[]), ("aplay", &["-q"]), ("ffplay", &["-nodisp", "-autoexit", "-v", "error"])]
    };
    for (program, args) in players {
        let mut c = Command::new(program);
        c.args(*args).env("VINA_PLAY", file);
        c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        #[cfg(windows)]
        std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0000); // no window
        #[cfg(not(windows))]
        c.arg(file);
        if let Ok(mut child) = c.spawn() {
            std::thread::spawn(move || child.wait());
            return true;
        }
    }
    false
}

// ------------------------------------------------ telling assistants about it

/// Configuration files of assistants found on this computer.
fn clients() -> Vec<(&'static str, PathBuf)> {
    let home = user();
    let mut out = Vec::new();
    let mut desktop = Vec::new();
    if cfg!(windows) {
        let var = |k: &str| std::env::var_os(k).map(PathBuf::from).unwrap_or_default();
        desktop.push(var("APPDATA").join("Claude"));
        // The version from the Microsoft Store keeps its files elsewhere.
        let packages = std::fs::read_dir(var("LOCALAPPDATA").join("Packages"));
        for p in packages.into_iter().flatten().flatten() {
            if p.file_name().to_string_lossy().starts_with("Claude_") {
                desktop.push(p.path().join("LocalCache").join("Roaming").join("Claude"));
            }
        }
    } else if cfg!(target_os = "macos") {
        desktop.push(home.join("Library/Application Support/Claude"));
    } else {
        desktop.push(home.join(".config/Claude"));
    }
    out.extend(desktop.into_iter().map(|d| ("Claude Desktop", d.join("claude_desktop_config.json"))));
    out.push(("Cursor", home.join(".cursor").join("mcp.json")));
    out.retain(|(_, p)| p.parent().is_some_and(Path::is_dir));
    out
}

fn entry() -> Result<Value> {
    let program = std::env::current_exe()?;
    let mut e = json!({ "command": program.display().to_string(), "args": ["mcp"] });
    if let Some(home) = std::env::var_os("VINA_HOME").filter(|v| !v.is_empty()) {
        e["env"] = json!({ "VINA_HOME": home.to_string_lossy() });
    }
    Ok(e)
}

/// The settings with our entry put in or taken out, or `None` if that changes
/// nothing. Everything else stays as it is.
fn edit(old: &str, entry: Option<&Value>) -> Result<Option<String>> {
    let blank = old.trim().is_empty();
    let mut v: Value = if blank { json!({}) } else { serde_json::from_str(old).map_err(|e| Error(e.to_string()))? };
    let Some(root) = v.as_object_mut() else { return fail("it is not a JSON object") };
    if entry.is_none() && !root.contains_key("mcpServers") {
        return Ok(None);
    }
    let Some(servers) = root.entry("mcpServers").or_insert_with(|| json!({})).as_object_mut() else {
        return fail("mcpServers is not a JSON object");
    };
    let before = servers.get("vina-tts").cloned();
    match entry {
        Some(e) => servers.insert("vina-tts".into(), e.clone()),
        None => servers.shift_remove("vina-tts"),
    };
    if servers.get("vina-tts") == before.as_ref() {
        return Ok(None);
    }
    Ok(Some(serde_json::to_string_pretty(&v).map_err(|e| Error(e.to_string()))? + "\n"))
}

fn change(path: &Path, entry: Option<&Value>) -> Result<bool> {
    let old = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e.into()),
    };
    let Some(new) = edit(old.trim_start_matches('\u{feff}'), entry)? else { return Ok(false) };
    if !old.is_empty() {
        std::fs::write(path.with_extension("json.bak"), &old)?;
    }
    let part = path.with_extension("json.part");
    std::fs::write(&part, new)?;
    std::fs::rename(&part, path)?;
    Ok(true)
}

/// Claude Code has a command for it.
fn claude_code(add: bool) -> Option<bool> {
    let run = |args: &[&str]| {
        let try_with = |program: &str| {
            Command::new(program).args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status()
        };
        try_with("claude").or_else(|_| try_with("claude.cmd")).ok().map(|s| s.success())
    };
    let removed = run(&["mcp", "remove", "--scope", "user", "vina-tts"])?;
    if !add {
        return Some(removed);
    }
    let program = std::env::current_exe().ok()?.display().to_string();
    run(&["mcp", "add", "--scope", "user", "vina-tts", "--", &program, "mcp"])
}

/// `vina-tts mcp add`, `remove` and `config`.
pub fn setup(what: &str) -> Result<()> {
    let e = entry()?;
    let example = json!({ "mcpServers": { "vina-tts": e } });
    let add = match what {
        "add" => true,
        "remove" => false,
        "config" => {
            println!("{example:#}");
            return Ok(());
        }
        _ => return fail("usage: vina-tts mcp, or vina-tts mcp add | remove | config"),
    };
    let mut found = false;
    for (name, path) in clients() {
        found = true;
        match change(&path, add.then_some(&e)) {
            Ok(true) => println!("{name}: {}. Restart it. ({})", if add { "added" } else { "removed" }, path.display()),
            Ok(false) => println!("{name}: nothing to change"),
            Err(e) => println!("{name}: left alone, {} cannot be read: {e}", path.display()),
        }
    }
    if let Some(ok) = claude_code(add) {
        found = true;
        println!(
            "Claude Code: {}",
            if ok {
                if add {
                    "added"
                } else {
                    "removed"
                }
            } else {
                "nothing changed"
            }
        );
    }
    if add {
        if !found {
            println!("No assistant was found.");
        }
        println!("\nFor any other assistant that knows MCP:\n{example:#}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_generations_are_answered() {
        let old = answer("initialize", &json!({ "protocolVersion": "2025-06-18" })).unwrap();
        assert_eq!(old["protocolVersion"], "2025-06-18");
        assert_eq!(answer("initialize", &json!({ "protocolVersion": "1" })).unwrap()["protocolVersion"], LEGACY[0]);
        assert!(answer("ping", &Value::Null).is_ok());

        let meta = |v: &str| json!({ "_meta": { "io.modelcontextprotocol/protocolVersion": v, "io.modelcontextprotocol/clientCapabilities": {} } });
        let new = answer("server/discover", &meta(MODERN)).unwrap();
        assert_eq!((&new["resultType"], &new["supportedVersions"][0]), (&json!("complete"), &json!(MODERN)));
        assert_eq!(answer("server/discover", &meta("1900-01-01")).unwrap_err().0, BAD_VERSION);
        assert_eq!(answer("ping", &meta(MODERN)).unwrap_err().0, NO_METHOD);
        assert_eq!(answer("server/discover", &json!({})).unwrap_err().0, BAD_PARAMS);
        for t in tools() {
            let known = t["inputSchema"]["properties"].as_object().unwrap();
            assert!(t["inputSchema"]["required"]
                .as_array()
                .unwrap()
                .iter()
                .all(|k| known.contains_key(k.as_str().unwrap())));
        }
    }

    #[test]
    fn other_settings_are_kept() {
        let e = json!({ "command": "x", "args": ["mcp"] });
        let old = r#"{"theme": "dark", "mcpServers": {"other": {"command": "y"}}, "z": 1}"#;
        let new = edit(old, Some(&e)).unwrap().unwrap();
        assert!(new.contains("\"theme\": \"dark\"") && new.contains("\"other\"") && new.contains("\"vina-tts\""));
        assert_eq!(edit(&new, Some(&e)).unwrap(), None, "the second time changes nothing");
        let back: Value = serde_json::from_str(&edit(&new, None).unwrap().unwrap()).unwrap();
        assert_eq!(back, serde_json::from_str::<Value>(old).unwrap());
        assert_eq!(edit("{}", None).unwrap(), None);
        assert!(edit("", Some(&e)).unwrap().is_some());
        assert!(edit("{ // comment\n}", Some(&e)).is_err() && edit("[]", Some(&e)).is_err());
    }

    #[test]
    fn only_new_sound_files_are_written() {
        let folder = std::env::temp_dir().join(format!("vina-mcp-{}", std::process::id()));
        let there = folder.join("a.wav");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(&there, "x").unwrap();
        let to = |p: &Path| output(json!({ "output": p.to_str().unwrap() }).as_object().unwrap(), "");
        assert!(to(&there).is_err() && to(&folder.join("a.bat")).is_err() && to(&folder.join("b.wav")).is_ok());
        assert!(write_new(&there, b"y").is_err());
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
