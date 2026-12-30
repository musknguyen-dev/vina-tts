//! Fast, light, offline Vietnamese text-to-speech.
//!
//! ```no_run
//! use vina_tts::{Options, Tts};
//!
//! # fn main() -> vina_tts::Result<()> {
//! let tts = Tts::open(&vina_tts::home())?;
//! let speech = tts.speak("Xin chào Việt Nam!", &Options::default())?;
//! vina_tts::audio::write_wav("chao.wav".as_ref(), &speech.samples, speech.rate)?;
//! # Ok(())
//! # }
//! ```

pub mod audio;
mod engine;
pub mod langs;
#[cfg(feature = "listen")]
pub mod listen;
pub mod model;
pub mod moods;
mod numbers;
pub mod podcast;
pub mod practice;
#[cfg(feature = "listen")]
mod proof;
pub mod srt;
mod tts;
pub mod voices;
pub mod words;

pub use tts::{Options, Prepared, Segment, Speech, Tts};
pub use vina_engine::enroll::{Denoise, Report};
pub use vina_engine::sample::Sampling;
pub use vina_engine::store::{Error, Result};
pub use vina_g2p::{Chunk, Frontend, FrontendOptions};
pub use voices::{Library, VoiceInfo};
pub use words::Words;

/// Where the model and your own voices live: `$VINA_HOME`, or `.vina-tts` in
/// the home directory.
pub fn home() -> std::path::PathBuf {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    var("VINA_HOME").unwrap_or_else(|| var("HOME").or_else(|| var("USERPROFILE")).unwrap_or_default().join(".vina-tts"))
}

pub(crate) fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error(msg.into()))
}
