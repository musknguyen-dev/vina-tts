//! Compare voice enrolment with the original: `parity_clone <models> <dir>`.
use std::path::Path;
use std::time::Instant;
use vina_engine::{codec::Decoder, enroll::*, linear::Precision, pool::Pool, store::*};
fn floats(p: &Path) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}
fn cos(a: &[f32], b: &[f32]) -> f32 {
    let d = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    d(a, b) / (d(a, a) * d(b, b)).sqrt()
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (m, g) = (Path::new(&a[1]), Path::new(&a[2]));
    let pool = Pool::new(0);
    let raw = Raw::open(&[("codec.", &m.join("moss/model.safetensors"))]).unwrap();
    let mut s = Store::from_raw(raw, serde_json::Value::Null);
    let dec = Decoder::load(&mut s, Precision::F32).unwrap();
    let graphs = Graphs {
        speaker: std::fs::read(m.join("vieneu/speaker_encoder.onnx")).unwrap(),
        denoiser: std::fs::read(m.join("vieneu/denoiser.onnx")).unwrap(),
    };
    let e = Enroller::load(&mut s, Some(graphs), false).unwrap();
    let x = floats(&g.join("clone_in.f32"));
    let t = Instant::now();
    println!(
        "speaker cos {:.6} {:?}",
        cos(&e.speaker(&pool, &x, 48000).unwrap(), &floats(&g.join("clone_spk.f32"))),
        t.elapsed()
    );
    let t = Instant::now();
    let d = e.denoise(&pool, &x, 48000).unwrap();
    let want = floats(&g.join("clone_den.f32"));
    println!(
        "denoise cos {:.6} len {} {} {:?}",
        cos(&d[..want.len().min(d.len())], &want),
        d.len(),
        want.len(),
        t.elapsed()
    );
    let t = Instant::now();
    let codes = e.encode(&pool, &dec, &x);
    let want = floats(&g.join("clone_codes.f32"));
    let same = codes.concat().iter().zip(&want).filter(|(a, b)| **a as f32 == **b).count();
    println!("codes {same}/{} equal {:?}", want.len(), t.elapsed());
}
