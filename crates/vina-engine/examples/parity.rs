//! Compare with activations, codes and audio dumped from the original ONNX
//! engine: `parity <models dir> <reference dir> [f32|i8]`.
use std::path::Path;
use std::time::Instant;
use vina_engine::{
    codec::Decoder, linear::Precision, pool::Pool, sample::Sampling, speech::*, store::*, tokens::Tokens,
};

fn floats(p: &Path) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}
fn snr(want: &[f32], got: &[f32]) -> f32 {
    let e: f32 = want.iter().zip(got).map(|(a, b)| (a - b).powi(2)).sum();
    10.0 * (want.iter().map(|v| v * v).sum::<f32>() / e.max(1e-20)).log10()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (m, g) = (Path::new(&a[1]), Path::new(&a[2]));
    let p = if a.get(3).is_some_and(|v| v == "i8") { Precision::I8 } else { Precision::F32 };
    let pc = if a.get(4).is_some_and(|v| v == "i8") { Precision::I8 } else { Precision::F32 };
    let pool = Pool::new(0);
    let t = Instant::now();
    let raw =
        Raw::open(&[("tts.", &m.join("vieneu/model.safetensors")), ("codec.", &m.join("moss/model.safetensors"))])
            .unwrap();
    let mut s = Store::from_raw(raw, serde_json::Value::Null);
    let tts = SpeechModel::load(&mut s, p).unwrap();
    let dec = Decoder::load(&mut s, pc).unwrap();
    println!("built in {:?}, {} threads", t.elapsed(), pool.threads());
    let tok =
        Tokens::from_json(&serde_json::from_slice(&std::fs::read(m.join("vieneu/tokenizer.json")).unwrap()).unwrap())
            .unwrap();
    let gold: serde_json::Value = serde_json::from_slice(&std::fs::read(g.join("gold.json")).unwrap()).unwrap();
    let voices: serde_json::Value = serde_json::from_slice(&std::fs::read(g.join("voices.json")).unwrap()).unwrap();
    let v = &voices["presets"]["Hải Đăng"];
    let frame = |f: &serde_json::Value| -> Frame { std::array::from_fn(|i| f[i].as_u64().unwrap() as u16) };
    let voice = Voice {
        speaker: v["speaker_emb"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect(),
        reference: v["codes"].as_array().unwrap().iter().map(frame).collect(),
        lean: Vec::new(),
    };
    let greedy = Sampling { temperature: 0.0, ..Default::default() };
    for (i, item) in gold.as_array().unwrap().iter().enumerate() {
        let ids = tok.encode(item["phonemes"].as_str().unwrap());
        let want: Vec<u32> = item["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        assert_eq!(ids, want[2..2 + ids.len()], "token ids");
        let codes: Vec<Frame> = item["codes"].as_array().unwrap().iter().map(frame).collect();
        if i == 0 {
            let mut u = tts.start(&ids, &voice, greedy, 300, 0);
            let got = tts.prompt_states(&pool, &mut u);
            println!("prompt states: {:.1} dB", snr(&floats(&g.join("hid0.f32")), &got));
            let t = Instant::now();
            let wav = dec.decode(&pool, &mut dec.start(), &codes);
            println!(
                "codec: {:.1} dB, {:?} for {:.2} s",
                snr(&floats(&g.join("wav0.f32")), &wav),
                t.elapsed(),
                wav.len() as f32 / 48e3
            );
            let mut st = dec.start();
            let parts: Vec<f32> = codes.chunks(3).flat_map(|c| dec.decode(&pool, &mut st, c)).collect();
            println!("streamed vs whole: {:.1} dB", snr(&wav, &parts));
        }
        let t = Instant::now();
        let mut u = tts.start(&ids, &voice, greedy, 300, 0);
        tts.step(&pool, &mut [&mut u], usize::MAX);
        let first = t.elapsed();
        while !u.finished() {
            tts.step(&pool, &mut [&mut u], usize::MAX);
        }
        let same = u.frames.iter().zip(&codes).take_while(|(a, b)| a == b).count();
        let total = t.elapsed();
        for k in same..(same + 2).min(u.frames.len()) {
            println!("  frame {k}\n    want {:?}\n    got  {:?}", codes[k], u.frames[k]);
        }
        println!(
            "greedy {i}: {same}/{} frames equal, {} made, first {first:?}, all {total:?}, RTF {:.3}",
            codes.len(),
            u.frames.len(),
            total.as_secs_f32() / (u.frames.len() as f32 * 0.08)
        );
    }
}
