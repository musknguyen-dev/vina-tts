//! What smaller weights do to everything but the network that speaks:
//! `smaller <folder> <folder with smaller files> <folder with takes>`.
use std::path::Path;
use std::time::Instant;
use vina_engine::{codec::*, dsp::*, enroll::*, linear::Precision, pool::Pool, speech::Frame, store::*};

fn wav(p: &Path) -> Vec<f32> {
    let b = std::fs::read(p).unwrap();
    b[44..].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect()
}
fn snr(a: &[f32], b: &[f32]) -> f32 {
    let (s, e) = a.iter().zip(b).fold((0.0, 0.0), |(s, e), (a, b)| (s + a * a, e + (a - b) * (a - b)));
    10.0 * (s / e).log10()
}
/// Mean distance of the loudness of 80 bands, in dB.
fn bands(a: &[f32], b: &[f32]) -> f32 {
    let f = |x: &[f32]| speaker_features(&resample(x, 48_000, 16_000)).concat();
    let (a, b) = (f(a), f(b));
    a.iter().zip(&b).map(|(a, b)| (a - b).abs()).sum::<f32>() / a.len() as f32 * 4.343
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let pool = Pool::new(4);
    let open = |dir: &str| {
        let mut s = Store::open(&Path::new(dir).join("speech.vina")).unwrap();
        let mut c = Store::open(&Path::new(dir).join("clone.vina")).unwrap();
        if dir == a[2] && std::env::var("FLOAT").is_ok() {
            s.recast();
        }
        (Decoder::load(&mut s, Precision::F32).unwrap(), Enroller::load(&mut c, None, false).unwrap())
    };
    let (old, new) = (open(&a[1]), open(&a[2]));
    let takes = std::fs::read_to_string(Path::new(&a[3]).join("takes.jsonl")).unwrap();
    let mut sum = [0f32; 9];
    let mut worst = [1f32; 2];
    let mut n = 0.0;
    let mut time = [0f64; 4];
    for line in takes.lines().take(5) {
        let t: serde_json::Value = serde_json::from_str(line).unwrap();
        let frames: Vec<Frame> = serde_json::from_value(t["codes"].clone()).unwrap();
        let mut clock = Instant::now();
        let mut lap = |i: usize| {
            time[i] += clock.elapsed().as_secs_f64();
            clock = Instant::now();
        };
        let x = old.0.decode(&pool, &mut old.0.start(), &frames);
        lap(0);
        let y = new.0.decode(&pool, &mut new.0.start(), &frames);
        lap(1);
        let (p, q) = (old.1.encode(&pool, &old.0, &x), new.1.encode(&pool, &new.0, &x));
        lap(3);
        let same = |k: usize| p.iter().zip(&q).filter(|(p, q)| p[..k] == q[..k]).count() as f32 / p.len() as f32;
        // Coded and decoded again: does the smaller encoder lose more?
        let (u, v) = (old.0.decode(&pool, &mut old.0.start(), &p), old.0.decode(&pool, &mut old.0.start(), &q));
        let noisy: Vec<f32> =
            x.iter().enumerate().map(|(i, v)| v + ((i * 7919 % 2000) as f32 / 1000.0 - 1.0) * 0.01).collect();
        let (c, d) = (old.1.denoise(&pool, &noisy, 48_000).unwrap(), new.1.denoise(&pool, &noisy, 48_000).unwrap());
        let (e, f) = (old.1.speaker(&pool, &x, 48_000).unwrap(), new.1.speaker(&pool, &x, 48_000).unwrap());
        let g = new.1.speaker(&pool, &wav(&Path::new(&a[3]).join(format!("{}_0.wav", t["line"]))), 16_000).unwrap();
        let cos = cosine(&e, &f);
        worst = [worst[0].min(cos), worst[1].min(cosine(&e, &g))];
        for (s, v) in sum.iter_mut().zip([
            snr(&x, &y),
            bands(&x, &y),
            cos,
            snr(&c, &d),
            same(1),
            same(4),
            bands(&x, &u),
            bands(&x, &v),
            0.0,
        ]) {
            *s += v;
        }
        n += 1.0;
    }
    let s = sum.map(|v| v / n);
    println!(
        "decoder: {:.1} dB above the difference, bands differ by {:.2} dB; {:.2} s against {:.2} s",
        s[0], s[1], time[1], time[0]
    );
    println!("speaker: likeness {:.5}, worst {:.5}", s[2], worst[0]);
    println!("denoiser: {:.1} dB above the difference", s[3]);
    println!("encoder: first code the same in {:.1}% of frames, first four {:.1}%; away from the original by {:.3} dB before, {:.3} dB now", 100.0 * s[4], 100.0 * s[5], s[6], s[7]);
}
