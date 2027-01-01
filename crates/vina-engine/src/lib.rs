//! Pure Rust CPU inference for the VieNeu-TTS v3 Turbo network and the MOSS
//! audio codec: no Python, no ONNX Runtime, no BLAS.

pub mod bytes;
pub mod codec;
pub mod dsp;
pub mod enroll;
pub mod flow;
pub mod linear;
pub mod math;
pub mod mimic;
pub mod net;
pub mod onnx;
pub mod pool;
pub mod sample;
pub mod simd;
pub mod speech;
pub mod store;
pub mod tokens;
pub mod tone;
