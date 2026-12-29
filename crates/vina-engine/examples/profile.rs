//! Time per frame of each network: `profile <speech.vina> [threads]`.
use std::time::Instant;
use vina_engine::{codec::Decoder, linear::Precision, pool::Pool, sample::Sampling, speech::*, store::*};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let pool = Pool::new(a.get(2).map_or(0, |v| v.parse().unwrap()));
    let mut s = Store::open(a[1].as_ref()).unwrap();
    let (tts, dec) =
        (SpeechModel::load(&mut s, Precision::I8).unwrap(), Decoder::load(&mut s, Precision::F32).unwrap());
    let voice = Voice { speaker: vec![0.1; 192], reference: vec![[5; 16]; 60], lean: Vec::new() };
    let ids: Vec<u32> = (0..120).map(|i| 50 + i % 300).collect();
    for n in [1, 2, 4, 8, 16] {
        let mut u: Vec<_> = (0..n).map(|i| tts.start(&ids, &voice, Sampling::default(), 60, i)).collect();
        let t = Instant::now();
        tts.step(&pool, &mut u.iter_mut().collect::<Vec<_>>(), usize::MAX);
        let first = t.elapsed();
        let t = Instant::now();
        let mut k = 0;
        for _ in 0..40 {
            k += u.iter().filter(|u| !u.finished()).count();
            tts.step(&pool, &mut u.iter_mut().collect::<Vec<_>>(), usize::MAX);
        }
        println!(
            "batch {n}: prompt {first:?}, {:.2} ms per frame ({k} frames)",
            t.elapsed().as_secs_f64() * 1e3 / k as f64
        );
    }
    let frames = vec![[7u16; 16]; 50];
    for step in [5, 25] {
        let t = Instant::now();
        let mut st = dec.start();
        frames.chunks(step).for_each(|c| drop(dec.decode(&pool, &mut st, c)));
        println!("codec, {step} at a time: {:.2} ms per frame", t.elapsed().as_secs_f64() * 1e3 / 50.0);
    }
}
