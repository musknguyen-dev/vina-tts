//! The model files on disk.
//!
//! The official checkpoints are repacked once into two files that are mapped
//! into memory as they are: `speech.vina` (everything needed to speak) and
//! `clone.vina` (the extra networks needed to learn a new voice).

use std::path::Path;

use serde_json::{json, Value};
use vina_engine::codec::Decoder;
use vina_engine::enroll::{Enroller, Graphs};
use vina_engine::linear::Precision;
use vina_engine::speech::SpeechModel;
use vina_engine::store::{Raw, Store};
use vina_engine::tokens::Tokens;

use crate::{Error, Result};

pub const SPEECH_FILE: &str = "speech.vina";
pub const CLONE_FILE: &str = "clone.vina";

/// One official file, pinned to a revision and a checksum.
pub struct Source {
    pub repo: &'static str,
    pub revision: &'static str,
    pub path: &'static str,
    pub sha256: &'static str,
    pub size: u64,
    /// Name used while converting.
    pub local: &'static str,
}

const VIENEU: (&str, &str) = ("pnnbao-ump/VieNeu-TTS-v3-Turbo", "b5daee790bf7f94da74232259b4d8388dd2b80a7");
const MOSS: (&str, &str) = ("OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano", "6aa02b01e445cc585582cf0ba480bc3ea6c8dd68");

const fn source(
    (repo, revision): (&'static str, &'static str),
    path: &'static str,
    local: &'static str,
    size: u64,
    sha256: &'static str,
) -> Source {
    Source { repo, revision, path, sha256, size, local }
}

pub const SOURCES: [Source; 5] = [
    source(
        VIENEU,
        "update/model.safetensors",
        "speech.safetensors",
        247_974_928,
        "119003a9e121760d1c3b9b50bd675bfde8d5f3de2b12641cf97a17d3883a5da7",
    ),
    source(
        VIENEU,
        "update/tokenizer.json",
        "tokenizer.json",
        22_320,
        "6cc6bcbe380b8c37bd9f2514e37c5dfa3e00e122c6e3125dae5c4afe48e39158",
    ),
    source(
        MOSS,
        "model-00001-of-00001.safetensors",
        "codec.safetensors",
        87_922_568,
        "34d9880d805eecb21bde975202b1c256dbd0eb98c8680b9d3aeffd2bc6ac2f67",
    ),
    source(
        VIENEU,
        "speaker_encoder.onnx",
        "speaker.onnx",
        28_303_423,
        "a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73",
    ),
    source(
        VIENEU,
        "denoiser.onnx",
        "denoiser.onnx",
        42_661_414,
        "b7621953291cfe05e695a9c0ff4255aa2f93239fc17c26627e18b7b6b8f72f0b",
    ),
];

pub struct SpeechNet {
    pub model: SpeechModel,
    pub codec: Decoder,
    pub tokens: Tokens,
    pub precision: Precision,
}

/// What the network that turns codes into sound is kept in. Inputs rounded to
/// 8 bits would leave a hiss in pauses, so it never gets smaller than 16 bits.
fn sound(precision: Precision) -> Precision {
    if precision == Precision::I4 {
        Precision::F16
    } else {
        Precision::F32
    }
}

fn assemble(store: &mut Store) -> Result<SpeechNet> {
    let precision = Precision::from_name(store.meta["precision"].as_str().unwrap_or_default()).unwrap_or(Precision::I8);
    Ok(SpeechNet {
        tokens: Tokens::from_json(&store.meta["tokenizer"])?,
        model: SpeechModel::load(store, precision)?,
        codec: Decoder::load(store, sound(precision))?,
        precision,
    })
}

/// Build the packed files in `home` from the official ones in `raw`.
pub fn convert(raw: &Path, home: &Path, precision: Precision) -> Result<()> {
    let read = |name: &str| std::fs::read(raw.join(name)).map_err(|e| Error(format!("{name}: {e}")));
    let (speech, codec) = (raw.join("speech.safetensors"), raw.join("codec.safetensors"));
    let tokenizer: Value =
        serde_json::from_slice(&read("tokenizer.json")?).map_err(|e| Error(format!("tokenizer.json: {e}")))?;
    let meta = json!({
        "precision": precision.name(),
        "sources": SOURCES.iter().map(|s| format!("{}@{}/{}", s.repo, s.revision, s.path)).collect::<Vec<_>>(),
        "license": "Apache-2.0",
        "tokenizer": tokenizer,
    });
    let mut store = Store::from_raw(Raw::open(&[("tts.", &speech), ("codec.", &codec)])?, meta);
    assemble(&mut store)?;
    store.save(&home.join(SPEECH_FILE))?;

    let graphs = Graphs { speaker: read("speaker.onnx")?, denoiser: read("denoiser.onnx")? };
    let mut store = Store::from_raw(Raw::open(&[("codec.", &codec)])?, json!({ "license": "Apache-2.0" }));
    Enroller::load(&mut store, Some(graphs), precision == Precision::I4)?;
    store.save(&home.join(CLONE_FILE))
}

/// Put trained weights, in the layout of the official ones, in place of those
/// in the model file `from`; the rest stays, unless another `precision` is asked
/// for. `note` says where they come from.
pub fn renew(from: &Path, weights: &Path, note: &str, precision: Option<Precision>, to: &Path) -> Result<()> {
    let mut store = Store::open(from)?;
    if let Some(p) = precision {
        store.meta["precision"] = json!(p.name());
        store.recast();
    }
    store.meta["learned"] = json!(note);
    store.renew("tts.", Raw::open(&[("tts.", weights)])?);
    assemble(&mut store)?;
    store.save(to)
}

/// Copy the files in `home` to the folder `to`, at less than half the size.
pub fn shrink(home: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    if home.canonicalize()? == to.canonicalize()? {
        return Err(Error("the smaller copy needs a folder of its own".into()));
    }
    let mut store = Store::open(&home.join(SPEECH_FILE))?;
    store.meta["precision"] = json!(Precision::I4.name());
    store.recast();
    assemble(&mut store)?;
    store.save(&to.join(SPEECH_FILE))?;
    let mut store = Store::open(&home.join(CLONE_FILE))?;
    store.recast();
    Enroller::load(&mut store, None, true)?;
    store.save(&to.join(CLONE_FILE))?;
    Ok(())
}

fn hint(e: Error) -> Error {
    Error(format!("{e}\nRun `vina-tts pull` to download the model."))
}

pub fn open_speech(home: &Path) -> Result<SpeechNet> {
    Store::open(&home.join(SPEECH_FILE)).and_then(|mut s| assemble(&mut s)).map_err(hint)
}

pub fn open_enroller(home: &Path) -> Result<Enroller> {
    Store::open(&home.join(CLONE_FILE)).and_then(|mut s| Enroller::load(&mut s, None, false)).map_err(hint)
}

/// Whether both files are there and of the current format.
pub fn is_ready(home: &Path) -> bool {
    [SPEECH_FILE, CLONE_FILE].iter().all(|f| Store::open(&home.join(f)).is_ok())
}

/// Download the official files, check them and convert them.
#[cfg(feature = "cli")]
pub fn pull(home: &Path, precision: Precision, progress: &mut dyn FnMut(&str, u64, u64)) -> Result<()> {
    use sha2::Digest;
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};

    let io = |e: std::io::Error| Error(e.to_string());
    let raw = home.join("download");
    std::fs::create_dir_all(&raw)?;
    let mirror = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into());
    for s in &SOURCES {
        let to = raw.join(s.local);
        if to.metadata().is_ok_and(|m| m.len() == s.size) {
            continue; // Only complete, checked files carry this name.
        }
        let url = format!("{}/{}/resolve/{}/{}", mirror.trim_end_matches('/'), s.repo, s.revision, s.path);
        let part = raw.join(format!("{}.part", s.local));
        let mut tries = 0;
        loop {
            let attempt = (|| -> Result<()> {
                // Continue a partial file; its bytes still count for the hash.
                let mut file = std::fs::OpenOptions::new().create(true).read(true).append(true).open(&part)?;
                let mut hash = sha2::Sha256::new();
                let mut have = 0u64;
                let mut buf = vec![0u8; 1 << 18];
                loop {
                    let n = file.read(&mut buf).map_err(io)?;
                    if n == 0 {
                        break;
                    }
                    hash.update(&buf[..n]);
                    have += n as u64;
                }
                if have < s.size {
                    // Windows, macOS and nearly every Linux bring curl along. Using
                    // it keeps a whole HTTPS library out of the program.
                    let mut curl = Command::new("curl")
                        .args(["-fsSL", "--connect-timeout", "20", "--speed-limit", "1", "--speed-time", "60"])
                        .args(["-A", concat!("vina-tts/", env!("CARGO_PKG_VERSION")), "-r", &format!("{have}-"), &url])
                        .stdin(Stdio::null())
                        .stdout(Stdio::piped())
                        .stderr(Stdio::piped())
                        .spawn()
                        .map_err(|e| Error(format!("downloading needs the program curl: {e}")))?;
                    let mut body = curl.stdout.take().unwrap();
                    // More than expected (a server that cannot resume) fails the check below.
                    while have <= s.size {
                        let n = body.read(&mut buf).map_err(io)?;
                        if n == 0 {
                            break;
                        }
                        file.write_all(&buf[..n])?;
                        hash.update(&buf[..n]);
                        have += n as u64;
                        progress(s.local, have.min(s.size), s.size);
                    }
                    drop(body);
                    let end = curl.wait_with_output().map_err(io)?;
                    if have < s.size && !end.status.success() {
                        return Err(Error(format!("{url}: {}", String::from_utf8_lossy(&end.stderr).trim())));
                    }
                }
                if have < s.size {
                    return Err(Error("the connection was cut".into()));
                }
                let got: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
                if have != s.size || got != s.sha256 {
                    file.set_len(0)?;
                    return Err(Error(format!("{}: checksum mismatch", s.path)));
                }
                Ok(())
            })();
            match attempt {
                Ok(()) => break,
                Err(e) if tries == 4 => return Err(e),
                Err(_) => {
                    tries += 1;
                    std::thread::sleep(std::time::Duration::from_secs(tries));
                }
            }
        }
        std::fs::rename(&part, &to)?;
    }
    progress("convert", 0, 0);
    convert(&raw, home, precision)?;
    // Only remove what was downloaded here.
    for s in &SOURCES {
        let _ = std::fs::remove_file(raw.join(s.local));
    }
    let _ = std::fs::remove_dir(&raw);
    Ok(())
}
