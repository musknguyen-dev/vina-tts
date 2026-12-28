//! Vietnamese text normalisation and grapheme-to-phoneme conversion, with
//! English code-switching. Pure Rust, dictionary included.
//!
//! The normaliser, the G2P engine and the pronunciation data are derived from
//! [sea-g2p](https://github.com/pnnbao97/sea-g2p) (Apache-2.0, Pham Nguyen
//! Ngoc Bao). What changed here: the Python and C bindings and the Thai and
//! Indonesian pipelines are gone, the dictionary is a 10 MB compressed table
//! the sentence splitting, chunking and pauses a TTS engine needs.

// Style of the original project, kept so that its fixes stay easy to port.
#![allow(clippy::needless_range_loop, clippy::type_complexity, clippy::collapsible_str_replace)]

pub mod core;
pub mod g2p;
pub mod lang;
pub mod punc;
pub mod script;

pub use script::{Boundary, Chunk, Frontend, FrontendOptions};
