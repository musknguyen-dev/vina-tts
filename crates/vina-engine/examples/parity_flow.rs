//! Compare the networks for other languages with the original ones.
//! `parity_flow langs.vina FOLDER [f32]`, where the folder holds the inputs
//! and outputs of the original written by `tools/langs/check.py`.

use std::time::Instant;

use vina_engine::{flow::Flow, linear::Precision, pool::Pool};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let read = |n: &str| -> Vec<f32> {
        let b = std::fs::read(format!("{}/{n}", a[1])).unwrap();
        b.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect()
    };
    let pool = Pool::new(0);
    let t = Instant::now();
    let precision = a.get(2).and_then(|p| Precision::from_name(p)).unwrap_or(Precision::I8);
    let f = Flow::open(a[0].as_ref(), &pool, precision).unwrap();
    println!("opened in {:.0} ms", t.elapsed().as_secs_f32() * 1e3);
    let near = |name: &str, x: &[f32], y: &[f32]| {
        assert_eq!(x.len(), y.len(), "{name}");
        let e: f64 = x.iter().zip(y).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
        let s: f64 = y.iter().map(|y| (*y as f64).powi(2)).sum();
        println!("{name}: {:.1} dB below", 10.0 * (s / e.max(1e-30)).log10());
    };
    let text = f.tokens(&std::fs::read_to_string(format!("{}/text", a[1])).unwrap());
    let voice = f.voice("F1").unwrap();
    println!("seconds {} instead of {}", f.seconds(&pool, &text, voice), read("seconds")[0]);
    near("text", &f.read(&pool, &text, voice), &read("read"));
    near("one step", &f.sound(&pool, &text, voice, read("noise"), 1), &read("one"));
    near("four steps", &f.sound(&pool, &text, voice, read("noise"), 4), &read("four"));
    near("samples", &f.samples(&pool, &read("four")), &read("wav"));
    for threads in [1, 4, 0] {
        let pool = Pool::new(threads);
        let mut best = [f32::INFINITY; 2];
        for _ in 0..5 {
            let t = Instant::now();
            let x = f.sound(&pool, &text, voice, read("noise"), 4);
            best[0] = best[0].min(t.elapsed().as_secs_f32());
            let t = Instant::now();
            f.samples(&pool, &x);
            best[1] = best[1].min(t.elapsed().as_secs_f32());
        }
        let long = read("wav").len() as f32 / 44100.0;
        println!(
            "{} threads: {:.0} + {:.0} ms for {long:.1} s, {:.0}x",
            pool.threads(),
            best[0] * 1e3,
            best[1] * 1e3,
            long / (best[0] + best[1])
        );
    }
}
