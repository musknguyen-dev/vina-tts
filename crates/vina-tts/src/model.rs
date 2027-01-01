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

/// vina-tts-micro: the official weights trained further and rounded to 4 bits,
/// packed and ready. The file that speaks comes last: with it the model is new.
#[cfg(feature = "cli")]
const MICRO: &str = "https://github.com/musknguyen-dev/vina-tts/releases/download/v0.2.0";
#[cfg(feature = "cli")]
const MICRO_FILES: [(&str, u64, &str); 2] = [
    (CLONE_FILE, 33_695_104, "184733c9395c1d8f4beb6040b3565b5085699ed5f7c0a9d9d99ad596cb779ae1"),
    (SPEECH_FILE, 96_272_512, "bdc56bfc140705abae6137d903bd43f0b4a4cc586c0aa5401bfd93dbe0404c3c"),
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

/// Only what turns codes into sound.
pub(crate) fn open_codec(home: &Path) -> Result<Decoder> {
    Store::open(&home.join(SPEECH_FILE)).and_then(|mut s| Decoder::load(&mut s, Precision::F16)).map_err(hint)
}

pub fn open_enroller(home: &Path) -> Result<Enroller> {
    Store::open(&home.join(CLONE_FILE)).and_then(|mut s| Enroller::load(&mut s, None, false)).map_err(hint)
}

/// Whether both files are there and of the current format.
pub fn is_ready(home: &Path) -> bool {
    [SPEECH_FILE, CLONE_FILE].iter().all(|f| Store::open(&home.join(f)).is_ok())
}

/// Whether the model is what `pull` used to give: the official weights in 8 bits.
/// One that was trained here, or asked for in another precision, is left alone.
pub fn is_outdated(home: &Path) -> bool {
    Store::open(&home.join(SPEECH_FILE)).is_ok_and(|s| s.meta["precision"] == "i8" && s.meta["learned"].is_null())
}

/// Download vina-tts-micro, or with a `precision` the official files, which are
/// then converted. Everything is checked against its known hash.
#[cfg(feature = "cli")]
pub fn pull(home: &Path, precision: Option<Precision>, progress: &mut dyn FnMut(&str, u64, u64)) -> Result<()> {
    let raw = home.join("download");
    std::fs::create_dir_all(&raw)?;
    let base =
        |name: &str, or: &str| std::env::var(name).unwrap_or_else(|_| or.into()).trim_end_matches('/').to_string();
    if let Some(precision) = precision {
        let mirror = base("HF_ENDPOINT", "https://huggingface.co");
        for s in &SOURCES {
            let url = format!("{mirror}/{}/resolve/{}/{}", s.repo, s.revision, s.path);
            fetch(&url, &raw.join(s.local), s.size, Known::Sha256(s.sha256), s.local, progress)?;
        }
        progress("convert", 0, 0);
        let new = raw.join("new");
        std::fs::create_dir_all(&new)?;
        convert(&raw, &new, precision)?;
        for file in [CLONE_FILE, SPEECH_FILE] {
            replace(&new.join(file), &home.join(file))?;
        }
        // Only remove what was downloaded here.
        for s in &SOURCES {
            let _ = std::fs::remove_file(raw.join(s.local));
        }
        let _ = std::fs::remove_dir(&new);
    } else {
        let mirror = base("VINA_MODEL_URL", MICRO);
        for (file, size, sha256) in MICRO_FILES {
            fetch(&format!("{mirror}/{file}"), &raw.join(file), size, Known::Sha256(sha256), file, progress)?;
        }
        for (file, ..) in MICRO_FILES {
            replace(&raw.join(file), &home.join(file))?;
        }
    }
    let _ = std::fs::remove_dir(&raw);
    Ok(())
}

/// Put `new` in the place of `to`, also while a program is speaking with it:
/// Windows lets such a file be renamed, but not replaced or deleted.
#[cfg(feature = "cli")]
fn replace(new: &Path, to: &Path) -> Result<()> {
    let old = to.with_extension("vina.old");
    let _ = std::fs::remove_file(&old);
    if std::fs::rename(new, to).is_err() {
        std::fs::rename(to, &old)?;
        if let Err(e) = std::fs::rename(new, to) {
            let _ = std::fs::rename(&old, to);
            return Err(e.into());
        }
        let _ = std::fs::remove_file(&old);
    }
    Ok(())
}

/// What a file is recognised by.
#[cfg(feature = "cli")]
#[derive(Clone, Copy)]
pub(crate) enum Known {
    Sha256(&'static str),
    /// The name git gives to a file: the SHA-1 of its size and contents.
    Git(&'static str),
}

/// Download one file, going on where an earlier try has stopped.
#[cfg(feature = "cli")]
pub(crate) fn fetch(
    url: &str,
    to: &Path,
    size: u64,
    known: Known,
    name: &str,
    progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<()> {
    use sha2::digest::{Digest, DynDigest};
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};

    if to.metadata().is_ok_and(|m| m.len() == size) {
        return Ok(()); // Only complete, checked files carry this name.
    }
    let io = |e: std::io::Error| Error(e.to_string());
    let part = to.with_file_name(format!("{name}.part"));
    let mut tries = 0;
    loop {
        let attempt = (|| -> Result<()> {
            // Continue a partial file; its bytes still count for the hash.
            let mut file = std::fs::OpenOptions::new().create(true).read(true).append(true).open(&part)?;
            let (mut hash, right): (Box<dyn DynDigest>, _) = match known {
                Known::Sha256(right) => (Box::new(sha2::Sha256::new()), right),
                Known::Git(right) => (Box::new(sha1::Sha1::new_with_prefix(format!("blob {size}\0"))), right),
            };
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
            if have < size {
                // Windows, macOS and nearly every Linux bring curl along. Using
                // it keeps a whole HTTPS library out of the program.
                let mut curl = Command::new("curl")
                    .args(["-fsSL", "--connect-timeout", "20", "--speed-limit", "1", "--speed-time", "60"])
                    .args(["-A", concat!("vina-tts/", env!("CARGO_PKG_VERSION")), "-r", &format!("{have}-"), url])
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .map_err(|e| Error(format!("downloading needs the program curl: {e}")))?;
                let mut body = curl.stdout.take().unwrap();
                // More than expected (a server that cannot resume) fails the check below.
                while have <= size {
                    let n = body.read(&mut buf).map_err(io)?;
                    if n == 0 {
                        break;
                    }
                    file.write_all(&buf[..n])?;
                    hash.update(&buf[..n]);
                    have += n as u64;
                    progress(name, have.min(size), size);
                }
                drop(body);
                let end = curl.wait_with_output().map_err(io)?;
                if have < size && !end.status.success() {
                    return Err(Error(format!("{url}: {}", String::from_utf8_lossy(&end.stderr).trim())));
                }
            }
            if have < size {
                return Err(Error("the connection was cut".into()));
            }
            let got: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
            if have != size || got != right {
                drop(file);
                std::fs::remove_file(&part)?;
                return Err(Error(format!("{name}: checksum mismatch")));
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
    std::fs::rename(&part, to)?;
    Ok(())
}
