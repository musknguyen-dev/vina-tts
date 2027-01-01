//! The `vina-tts` command.

mod mcp;
mod server;

use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use lexopt::prelude::*;
use vina_engine::linear::Precision;
use vina_tts::{audio, langs, listen, model, srt, voices, Denoise, Error, Options, Result, Speech, Tts, Words};

const HELP: &str = "\
vina-tts - Vietnamese text-to-speech, offline, in pure Rust. Also speaks 30 other languages.

USAGE
  vina-tts pull                          download the model (130 MB), or bring it up to date
  vina-tts speak \"Xin chao\" -o out.wav   read text aloud into a file
  vina-tts speak -f story.txt -o out.wav
  vina-tts speak \"Hello\" -l en -o a.wav another language (first use downloads 85 MB)
  vina-tts speak \"Hello\" -l en -v NAME  the same in a voice of yours (76 MB more)
  vina-tts podcast -f talk.txt -o a.mp3  let the people of a script talk
  vina-tts srt film.srt -o dub.wav       read subtitles at their times
  vina-tts serve                         web page and OpenAI-compatible API
  vina-tts mcp add                       let Claude, Cursor and others use it
  vina-tts voices                        list voices
  vina-tts clone NAME recording.wav      learn a voice from 3 seconds or more
  vina-tts blend NAME VOICE:60 VOICE:40  mix voices into a new one
  vina-tts remove NAME                   delete one of your own voices
  vina-tts preview \"text\"                show how text will be pronounced
  vina-tts teach WORD \"read as\"         how to read a word or a symbol
  vina-tts words                         list the words that were taught
  vina-tts forget WORD                   forget one of them
  vina-tts shrink FOLDER                 a copy of the model of less than half the size
  vina-tts listen talk.mp3 -o talk.srt   write down what is said, in 73 languages
  vina-tts languages                     languages for listening, and which are here
  vina-tts languages add vi en           download some of them (30 to 40 MB each)
  vina-tts languages remove en
  vina-tts languages add speech          30 more languages for speaking (85 MB in all)
  vina-tts languages add voices          your voices and the built-in ones speak en de es it ko (76 MB)
  vina-tts bench                         measure the speed of this computer

SPEECH OPTIONS
  -o, --output FILE      .wav; .mp3 .opus .aac .flac need ffmpeg; - for stdout
  -v, --voice NAME       voice to use (default: Hải Đăng)
      --mood NAME        vui, buồn, giận, ngạc nhiên or dịu dàng
  -s, --speed N          0.5 to 2.5, same pitch (default: 1)
  -l, --language CODE    of the text: vi (default), ar bg cs da de el en es et fi fr hi hr
                         hu id it ja ko lt lv nl pl pt ro ru sk sl sv tr uk; their voices
                         are F1 to F5 (women) and M1 to M5 (men), moods are not for them;
                         en de es it ko can be spoken by all other voices as well
      --steps N          for these languages: 4 is faster, 16 finer (default: 8)
      --srt FILE         also write subtitles (.srt or .vtt)
      --lufs N           loudness, e.g. -14 for video platforms (default: -16)
      --no-lufs          leave the loudness as generated
      --pause N          scale the pauses between sentences (default: 1)
      --seed N           another seed gives another reading (default: 0)
      --temperature N    lower is steadier, higher livelier (default: 0.8)
      --check            listen to every sentence, read badly spoken ones again
                         (needs: vina-tts languages add vi)
      --no-reactions     in a podcast, listeners say only what is written
      --math             read formulas

LISTENING OPTIONS
  -l, --language CODE    vi, en, zh ...; found out by itself if not given
  -o, --output FILE      .txt, .srt or .vtt; without it the text is printed

SERVER OPTIONS
      --open             show the page in the browser
      --host ADDRESS     default 127.0.0.1, this computer only
      --port N           default 8088
      --api-key KEY      require this key (or set VINA_API_KEY)

GENERAL
      --threads N        default: chosen for this computer
      --precision P      for pull: the official model in i4, i8 or f32 instead of vina-tts-micro (410 MB)
      --no-denoise       for clone: do not clean a noisy recording

In a script, a line that starts with @Name: is read by that voice.
[nghỉ 1.5s] is a pause.
[vui], [buồn], [giận], [ngạc nhiên], [dịu dàng] set the mood up to the next
mark or the end of the line; [bình thường] ends it.
The model and your voices are kept in ~/.vina-tts, or in $VINA_HOME.
";

#[derive(Default)]
struct Args {
    words: Vec<String>,
    file: Option<PathBuf>,
    output: Option<PathBuf>,
    subtitles: Option<PathBuf>,
    options: Options,
    host: String,
    port: u16,
    api_key: Option<String>,
    open: bool,
    threads: usize,
    precision: Option<Precision>,
    keep_noise: bool,
    no_reactions: bool,
    takes: usize,
    language: Option<String>,
    voice: Option<String>,
    steps: Option<usize>,
}

fn fail<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error(msg.into()))
}

fn parse() -> std::result::Result<Option<(String, Args)>, lexopt::Error> {
    let mut a = Args {
        host: "127.0.0.1".into(),
        port: 8088,
        api_key: std::env::var("VINA_API_KEY").ok().filter(|k| !k.is_empty()),
        ..Default::default()
    };
    a.options.loudness = Some(-16.0);
    let mut command = None;
    let mut p = lexopt::Parser::from_env();
    while let Some(arg) = p.next()? {
        match arg {
            Short('h') | Long("help") => return Ok(None),
            Short('V') | Long("version") => {
                println!("vina-tts {} (vina-tts-micro)", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            Value(v) if command.is_none() => command = Some(v.string()?),
            Value(v) => a.words.push(v.string()?),
            Short('f') | Long("file") => a.file = Some(p.value()?.into()),
            Short('o') | Long("output") => a.output = Some(p.value()?.into()),
            Short('v') | Long("voice") => {
                a.options.voice = p.value()?.string()?;
                a.voice = Some(a.options.voice.clone());
            }
            Long("mood") => a.options.mood = Some(p.value()?.string()?),
            Short('s') | Long("speed") => a.options.speed = p.value()?.parse()?,
            Long("srt") => a.subtitles = Some(p.value()?.into()),
            Long("lufs") => a.options.loudness = Some(p.value()?.parse()?),
            Long("no-lufs") => a.options.loudness = None,
            Long("pause") => a.options.pause = p.value()?.parse()?,
            Long("seed") => a.options.seed = p.value()?.parse()?,
            Long("temperature") => a.options.sampling.temperature = p.value()?.parse()?,
            Long("check") => a.options.check = true,
            Short('l') | Long("language") => a.language = Some(p.value()?.string()?),
            Long("steps") => a.steps = Some(p.value()?.parse()?),
            Long("math") => a.options.frontend.math = true,
            Long("host") => a.host = p.value()?.string()?,
            Long("port") => a.port = p.value()?.parse()?,
            Long("open") => a.open = true,
            Long("api-key") => a.api_key = Some(p.value()?.string()?),
            Long("takes") => a.takes = p.value()?.parse()?,
            Long("threads") => a.threads = p.value()?.parse()?,
            Long("precision") => {
                a.precision = Some(match Precision::from_name(&p.value()?.string()?) {
                    Some(p) => p,
                    None => return Err("--precision is i4, i8 or f32".into()),
                })
            }
            Long("no-reactions") => a.no_reactions = true,
            Long("no-denoise") => a.keep_noise = true,
            _ => return Err(arg.unexpected()),
        }
    }
    Ok(command.map(|c| (c, a)))
}

fn main() {
    let result = match parse() {
        Ok(None) => {
            print!("{HELP}");
            Ok(())
        }
        Ok(Some((command, args))) => run(&command, args),
        Err(e) => fail(format!("{e}\nTry `vina-tts --help`.")),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(command: &str, a: Args) -> Result<()> {
    let home = vina_tts::home();
    let open = || Tts::with_threads(&home, a.threads);
    match command {
        "pull" if a.precision.is_none() && model::is_ready(&home) && !model::is_outdated(&home) => {
            eprintln!("The model is already in {}", home.display());
            Ok(())
        }
        "pull" => pull(&home, a.precision, true),
        "speak" | "say" => {
            let text = text(&a)?;
            let output = a.output.clone().unwrap_or_else(|| "speech.wav".into());
            check_output(&output)?;
            if let Some(language) = a.language.as_deref().filter(|l| !is_vietnamese(l)) {
                let voice = a.voice.as_deref().unwrap_or(langs::VOICES[0]);
                if langs::own_voice(voice).is_some() && langs::code(language).is_some() {
                    ensure_langs(&home)?;
                } else if langs::code(language).is_some_and(|l| langs::MIMIC_LANGUAGES.contains(&l)) {
                    voices::Library::open(&home).get(voice)?;
                    ensure(&home)?;
                    ensure_mimic(&home)?;
                }
                let options = Options { voice: voice.into(), ..a.options.clone() };
                let speaker = langs::Speaker::open(&home, a.threads)?;
                let start = Instant::now();
                let speech = speaker.speak(&text, language, a.steps.unwrap_or(langs::STEPS), &options)?;
                return finish(&a, &output, &speech, start);
            }
            ensure(&home)?;
            let tts = open()?;
            let start = Instant::now();
            let speech = tts.speak(&text, &a.options)?;
            finish(&a, &output, &speech, start)
        }
        "podcast" | "talk" => {
            let text = text(&a)?;
            let output = a.output.clone().unwrap_or_else(|| "speech.wav".into());
            check_output(&output)?;
            ensure(&home)?;
            let tts = open()?;
            let start = Instant::now();
            let speech = vina_tts::podcast::speak(&tts, &text, &a.options, !a.no_reactions)?;
            finish(&a, &output, &speech, start)
        }
        "srt" | "dub" => {
            let [input] = &a.words[..] else { return fail("usage: vina-tts srt film.srt -o dub.wav") };
            let cues = srt::parse(&String::from_utf8_lossy(&read_file(Path::new(input))?))?;
            let output = a.output.clone().unwrap_or_else(|| "speech.wav".into());
            check_output(&output)?;
            ensure(&home)?;
            let tts = open()?;
            let start = Instant::now();
            let shown = std::io::stderr().is_terminal();
            let speech = srt::speak(&tts, &cues, &a.options, |n| {
                if shown {
                    eprint!("\r{n}/{}", cues.len());
                }
            })?;
            if shown {
                eprintln!();
            }
            finish(&a, &output, &speech, start)
        }
        "voices" => {
            for v in voices::Library::open(&home).voices() {
                let notes: Vec<&str> = [describe(&v.gender), describe(&v.region), describe(&v.style)]
                    .into_iter()
                    .chain(v.custom.then_some("của bạn"))
                    .filter(|s| !s.is_empty())
                    .collect();
                println!("{:<16} {}", v.name, notes.join(" · "));
            }
            Ok(())
        }
        // For `tools/improve`, which trains the model.
        "practice" => {
            let [input, out] = &a.words[..] else { return fail("usage: vina-tts practice LINES.tsv FOLDER") };
            let lines = std::fs::read_to_string(input)?;
            let library = voices::Library::open(&home);
            let start = Instant::now();
            let find = |name: &str| library.get(name);
            let n = vina_tts::practice::make(
                &home,
                a.threads,
                &lines,
                &find,
                a.takes.max(1),
                a.options.seed,
                &a.options.sampling,
                Path::new(out),
            )?;
            println!("{n} takes in {:.0} s", start.elapsed().as_secs_f32());
            Ok(())
        }
        "pack" => {
            let [weights, out] = &a.words[..] else { return fail("usage: vina-tts pack WEIGHTS.safetensors NEW.vina") };
            Ok(model::renew(&home.join(model::SPEECH_FILE), Path::new(weights), weights, a.precision, Path::new(out))?)
        }
        "shrink" => {
            let [to] = &a.words[..] else { return fail("usage: vina-tts shrink FOLDER") };
            Ok(model::shrink(&home, Path::new(to))?)
        }
        "clone" => {
            let [name, input] = &a.words[..] else { return fail("usage: vina-tts clone NAME recording.wav") };
            let (samples, rate) = audio::read(Path::new(input))?;
            ensure(&home)?;
            let tts = open()?;
            let start = Instant::now();
            let denoise = if a.keep_noise { Denoise::Never } else { Denoise::Auto };
            let (voice, r) = tts.clone_voice(name, samples, rate, denoise)?;
            let path = tts.update_library(|l| l.save(voice))?;
            println!("{name}: {}", path.display());
            println!(
                "learned from {:.1} s of the recording in {:.1} s, likeness {:.2} (0.7 and up is good)",
                r.seconds,
                start.elapsed().as_secs_f32(),
                r.likeness
            );
            for (found, advice) in [
                (r.noisy, "the recording is noisy; a quiet room gives a better copy"),
                (r.clipped, "the recording is too loud and distorted; move away from the microphone"),
                (r.mixed, "more than one person seems to speak; the one heard most was used"),
                (r.seconds < 3.0, "the recording is short; 5 to 30 seconds work better"),
            ] {
                if found {
                    println!("note: {advice}");
                }
            }
            println!("Only clone voices whose owners have agreed to it.");
            Ok(())
        }
        "blend" => {
            let Some((name, parts)) = a.words.split_first() else {
                return fail("usage: vina-tts blend NAME VOICE:60 VOICE:40");
            };
            let mut library = voices::Library::open(&home);
            let parts = parts
                .iter()
                .map(|p| {
                    let (voice, weight) = p.rsplit_once(':').unwrap_or((p, "1"));
                    let weight = weight.parse().map_err(|_| Error(format!("bad weight in \"{p}\"")))?;
                    Ok((library.get(voice)?, weight))
                })
                .collect::<Result<Vec<_>>>()?;
            let path = library.save(voices::blend(name, &parts)?)?;
            println!("{name}: {}", path.display());
            Ok(())
        }
        "remove" => {
            let [name] = &a.words[..] else { return fail("usage: vina-tts remove NAME") };
            voices::Library::open(&home).remove(name)
        }
        "preview" => {
            let frontend = vina_tts::Frontend::new();
            let script = Words::open(&home).replace(&text(&a)?);
            let script = vina_tts::moods::without_marks(&script);
            for c in frontend.chunks(&script, &a.options.frontend).map_err(Error)? {
                println!("{}\n  {}\n  {}", c.source, c.text, c.phonemes);
            }
            Ok(())
        }
        "listen" | "hear" => {
            let [input] = &a.words[..] else { return fail("usage: vina-tts listen recording.mp3 [-o text.srt]") };
            let ending = a.output.as_ref().map(|o| o.extension().unwrap_or_default().to_string_lossy().to_lowercase());
            if ending.as_deref().is_some_and(|e| !matches!(e, "txt" | "srt" | "vtt")) {
                return fail("the name should end in .txt, .srt or .vtt");
            }
            let (samples, rate) = audio::read(Path::new(input))?;
            let start = Instant::now();
            let heard = listen::Ear::new(&home).hear(&samples, rate, a.language.as_deref())?;
            let text = match ending.as_deref() {
                Some("srt") => srt::write_srt(&heard.lines()),
                Some("vtt") => srt::write_vtt(&heard.lines()),
                _ => format!("{}\n", heard.text),
            };
            match &a.output {
                Some(o) => std::fs::write(o, text).map_err(|e| Error(format!("{}: {e}", o.display())))?,
                None => print!("{text}"),
            }
            let (s, took) = (samples.len() as f64 / rate as f64, start.elapsed().as_secs_f64());
            eprintln!("{}: {s:.1} s of speech heard in {took:.1} s", heard.language);
            Ok(())
        }
        "languages" => match a.words.split_first() {
            None => {
                for p in &listen::PACKS {
                    let codes = p.languages().collect::<Vec<_>>().join(" ");
                    let note = if p.is_here(&home) { "on this computer" } else { "" };
                    println!("{codes:<22} {:>3} MB  {note}", p.size.div_ceil(1_000_000));
                }
                let note = if langs::is_ready(&home) { "on this computer" } else { "" };
                let codes = langs::LANGUAGES.join(" ");
                println!(
                    "\nFor speaking (add speech), besides Vietnamese:\n{codes}\n{:<22} {:>3} MB  {note}",
                    "",
                    langs::SIZE / 1_000_000
                );
                let note = if langs::can_mimic(&home) { "on this computer" } else { "" };
                let codes = langs::MIMIC_LANGUAGES.join(" ");
                let size = langs::MIMIC_SIZE / 1_000_000;
                println!("\nFor speaking in any of your voices (add voices):\n{codes:<22} {size:>3} MB  {note}");
                Ok(())
            }
            Some((what, codes)) if what == "add" && codes == ["speech"] => ensure_langs(&home),
            Some((what, codes)) if what == "add" && codes == ["voices"] => {
                ensure(&home)?;
                ensure_mimic(&home)
            }
            Some((what, codes)) if what == "remove" && (codes == ["speech"] || codes == ["voices"]) => {
                let file = if codes == ["speech"] { langs::FILE } else { langs::MIMIC_FILE };
                Ok(std::fs::remove_file(home.join(file)).or_else(|e| match e.kind() {
                    std::io::ErrorKind::NotFound => Ok(()),
                    _ => Err(e),
                })?)
            }
            Some((what, codes)) if !codes.is_empty() && what == "add" => {
                let total = codes.iter().map(|c| listen::size(&home, c)).sum::<Result<u64>>()?;
                if total == 0 {
                    eprintln!("Already on this computer.");
                    return Ok(());
                }
                eprintln!("Downloading to {}", home.display());
                let mut show = show_progress();
                codes.iter().try_for_each(|c| listen::pull(&home, c, &mut show))?;
                eprintln!("\nReady.");
                Ok(())
            }
            Some((what, codes)) if !codes.is_empty() && what == "remove" => {
                codes.iter().try_for_each(|c| listen::remove(&home, c))
            }
            _ => fail("usage: vina-tts languages [add|remove CODE ... or speech]"),
        },
        "words" => {
            for (word, text) in Words::open(&home).list() {
                println!("{word} = {}", text.as_str().unwrap_or_default());
            }
            Ok(())
        }
        "teach" => {
            let [word, text] = &a.words[..] else { return fail("usage: vina-tts teach WORD \"read as\"") };
            Words::open(&home).teach(word, text)
        }
        "forget" => {
            let [word] = &a.words[..] else { return fail("usage: vina-tts forget WORD") };
            Words::open(&home).forget(word)
        }
        "serve" => {
            let page = format!("http://localhost:{}", a.port);
            if a.open && is_running(a.port) {
                show(&page);
                return Ok(());
            }
            ensure(&home)?;
            let tts = open()?;
            server::serve(tts, &home, &a.host, a.port, a.api_key, a.threads, || {
                if a.open {
                    show(&page);
                }
            })
        }
        // An assistant starts this one and talks to it.
        "mcp" => match &a.words[..] {
            [] => mcp::serve(home, a.threads),
            [what] => mcp::setup(what),
            _ => mcp::setup(""),
        },
        "bench" => {
            ensure(&home)?;
            bench(&home, &a)
        }
        "help" => {
            print!("{HELP}");
            Ok(())
        }
        other => fail(format!("unknown command \"{other}\"\nTry `vina-tts --help`.")),
    }
}

/// Is it vina-tts that answers there?
fn is_running(port: u16) -> bool {
    use std::io::{Read, Write};
    let ask = || -> std::io::Result<String> {
        let wait = std::time::Duration::from_secs(2);
        let mut to = std::net::TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), wait)?;
        to.set_read_timeout(Some(wait))?;
        to.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")?;
        let mut answer = String::new();
        to.take(4096).read_to_string(&mut answer)?;
        Ok(answer)
    };
    ask().is_ok_and(|a| a.contains("\"status\":\"ok\""))
}

/// Open the page in the browser.
fn show(page: &str) {
    let (program, args): (&str, &[&str]) = if cfg!(windows) {
        ("rundll32", &["url.dll,FileProtocolHandler"])
    } else if cfg!(target_os = "macos") {
        ("open", &[])
    } else {
        ("xdg-open", &[])
    };
    if std::process::Command::new(program).args(args).arg(page).spawn().is_err() {
        eprintln!("Open {page} in your browser.");
    }
}

fn describe(id: &str) -> &str {
    match id {
        "male" => "nam",
        "female" => "nữ",
        "north" => "miền Bắc",
        "central" => "miền Trung",
        "south" => "miền Nam",
        "natural" => "tự nhiên",
        "story" => "kể chuyện",
        "news" => "tin tức",
        other => other,
    }
}

fn read_file(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))
}

fn text(a: &Args) -> Result<String> {
    let data = match (&a.file, a.words.is_empty()) {
        (Some(f), true) => read_file(f)?,
        (Some(_), false) => return fail("give either text or --file, not both"),
        (None, false) => return Ok(a.words.join(" ")),
        (None, true) if std::io::stdin().is_terminal() => return fail("no text; see `vina-tts --help`"),
        (None, true) => {
            let mut data = Vec::new();
            std::io::stdin().read_to_end(&mut data)?;
            data
        }
    };
    match String::from_utf8(data) {
        Ok(s) => Ok(s.trim_start_matches('\u{feff}').to_string()),
        Err(_) => fail("the text is not UTF-8"),
    }
}

/// The audio format an output name asks for.
fn format_of(path: &Path) -> Result<String> {
    if path.as_os_str() == "-" {
        return Ok("wav".into());
    }
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    if ext == "wav" || audio::FFMPEG_FORMATS.contains(&ext.as_str()) {
        return Ok(ext);
    }
    fail(format!("{}: the name should end in .wav, .mp3, .opus, .aac or .flac", path.display()))
}

/// Find out about a bad output before doing the work.
fn check_output(path: &Path) -> Result<()> {
    format_of(path)?;
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() && !p.is_dir() => fail(format!("{} is not a folder", p.display())),
        _ => Ok(()),
    }
}

fn finish(a: &Args, output: &Path, speech: &Speech, start: Instant) -> Result<()> {
    let took = start.elapsed().as_secs_f64();
    let data = audio::encode(&speech.samples, speech.rate, &format_of(output)?)?;
    if output.as_os_str() == "-" {
        std::io::stdout().write_all(&data)?;
    } else {
        std::fs::write(output, data).map_err(|e| Error(format!("{}: {e}", output.display())))?;
    }
    if let Some(path) = &a.subtitles {
        let vtt = path.extension().is_some_and(|e| e == "vtt");
        let text = if vtt { srt::write_vtt(&speech.segments) } else { srt::write_srt(&speech.segments) };
        std::fs::write(path, text).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    }
    let s = speech.seconds();
    eprintln!("{}: {s:.1} s of speech in {took:.1} s ({:.1}x real time)", output.display(), s / took);
    Ok(())
}

fn ensure(home: &Path) -> Result<()> {
    if model::is_ready(home) {
        Ok(())
    } else {
        pull(home, None, false)
    }
}

fn is_vietnamese(language: &str) -> bool {
    language.split(['-', '_']).next().is_some_and(|l| l.eq_ignore_ascii_case("vi"))
}

fn ensure_langs(home: &Path) -> Result<()> {
    if langs::is_ready(home) {
        return Ok(());
    }
    eprintln!("First use: downloading 30 more languages ({} MB) to {}", langs::SIZE / 1_000_000, home.display());
    langs::pull(home, &mut show_progress())?;
    eprintln!("\nReady.");
    Ok(())
}

fn ensure_mimic(home: &Path) -> Result<()> {
    if langs::can_mimic(home) {
        return Ok(());
    }
    let size = langs::MIMIC_SIZE / 1_000_000;
    eprintln!("First use: downloading what lets any voice speak other languages ({size} MB) to {}", home.display());
    langs::pull_mimic(home, &mut show_progress())?;
    eprintln!("\nReady.");
    Ok(())
}

fn pull(home: &Path, precision: Option<Precision>, asked: bool) -> Result<()> {
    if asked {
        eprintln!("Downloading to {}", home.display());
    } else {
        eprintln!("First use: downloading the model (130 MB) to {}", home.display());
    }
    model::pull(home, precision, &mut show_progress())?;
    eprintln!("\nReady. A vina-tts that is running uses it after a restart.");
    Ok(())
}

fn show_progress() -> impl FnMut(&str, u64, u64) {
    let live = std::io::stderr().is_terminal();
    let mut shown = String::new();
    move |name, have, size| {
        let line = match size {
            0 => "converting".to_string(),
            _ => format!("{name} {}%", have * 100 / size),
        };
        if line != shown && (live || size == 0 || have == size) {
            eprint!("{}{line:<40}{}", if live { "\r" } else { "" }, if live { "" } else { "\n" });
            shown = line;
        }
    }
}

fn bench(home: &Path, a: &Args) -> Result<()> {
    const TEXT: &str = "Hôm nay trời Hà Nội se lạnh, phố phường tấp nập người qua lại. \
        Quán cà phê nhỏ đầu ngõ đã mở cửa từ sáu giờ sáng, mùi bánh mì nóng lan khắp con phố. \
        Chị bán hoa vừa sắp lại những bó cúc vàng vừa trò chuyện với khách quen. \
        Tiếng chuông nhà thờ vang lên, báo hiệu một ngày mới bắt đầu. \
        Mấy cậu học trò đạp xe qua hồ, cười nói rộn ràng dưới hàng cây. \
        Ông cụ ngồi đọc báo bên hiên nhà, thỉnh thoảng ngước nhìn dòng người vội vã. \
        Xa xa, chuyến tàu sớm kéo một hồi còi dài rồi từ từ rời ga. \
        Cuộc sống cứ thế trôi, bình dị mà ấm áp vô cùng.";
    let t = Instant::now();
    let tts = Tts::with_threads(home, a.threads)?;
    println!("processor     {} threads, {}", tts.threads(), vina_engine::simd::Isa::detect().name());
    println!("load          {:.2} s", t.elapsed().as_secs_f64());
    tts.speak("Xin chào.", &a.options)?;
    let one = TEXT.split_inclusive('.').next().unwrap_or(TEXT);
    for (label, text) in [("one sentence", one), ("eight", TEXT)] {
        let mut best = f64::MAX;
        let mut length = 0.0;
        for _ in 0..3 {
            let t = Instant::now();
            length = tts.speak(text, &a.options)?.seconds();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("{label:<13} {length:.1} s of speech in {best:.2} s: {:.1}x real time", length / best);
    }
    let mut first = f64::MAX;
    for _ in 0..3 {
        let t = Instant::now();
        let mut heard = None;
        tts.stream(TEXT, &a.options, |_| {
            heard.get_or_insert(t.elapsed().as_secs_f64());
            false
        })?;
        first = first.min(heard.unwrap_or(f64::MAX));
    }
    println!("first sound   {:.0} ms when streaming", first * 1000.0);
    Ok(())
}
