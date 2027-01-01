//! Say lines in other languages like given voices, for listening and timing:
//! `mimic FOLDER_OF_MODELS LINES.tsv OUT [threads]`, with lines of a name, the
//! codes of a voice as JSON, and a text.
use std::path::Path;
use std::time::Instant;
use vina_engine::{codec::*, linear::Precision, mimic::Mimic, pool::Pool, sample::Sampling, speech::Frame, store::*};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let pool = Pool::new(a.get(3).map_or(0, |t| t.parse().unwrap()));
    let home = Path::new(&a[0]);
    let t = Instant::now();
    let net = Mimic::open(&home.join("mimic.vina")).unwrap();
    println!("opened in {:.0} ms", t.elapsed().as_secs_f32() * 1e3);
    let codec = Decoder::load(&mut Store::open(&home.join("speech.vina")).unwrap(), Precision::F16).unwrap();
    let text = std::fs::read_to_string(&a[1]).unwrap();
    let jobs: Vec<(&str, Vec<Frame>, &str)> = text
        .lines()
        .map(|l| {
            let mut c = l.split('\t');
            (c.next().unwrap(), serde_json::from_str(c.next().unwrap()).unwrap(), c.next().unwrap())
        })
        .collect();
    let batch: usize = std::env::var("BATCH").map_or(8, |b| b.parse().unwrap());
    let seed: u64 = std::env::var("SEED").map_or(1, |b| b.parse().unwrap());
    let (mut net_s, mut codec_s, mut said) = (0.0, 0.0, 0.0);
    for jobs in jobs.chunks(batch) {
        let t = Instant::now();
        let mut talks: Vec<_> = jobs
            .iter()
            .zip(0..)
            .map(|(j, i)| net.start(j.2, &j.1, Sampling::default(), 150, seed * 1000 + i))
            .collect();
        while talks.iter().any(|t| !t.finished()) {
            net.step(&pool, &mut talks);
        }
        net_s += t.elapsed().as_secs_f32();
        let t = Instant::now();
        for (j, talk) in jobs.iter().zip(&talks) {
            let x = codec.decode(&pool, &mut codec.start(), &talk.frames);
            said += x.len() as f32 / SAMPLE_RATE as f32;
            let mut b = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x80\xbb\0\0\0\x77\x01\0\x02\0\x10\0data".to_vec();
            b.extend((x.len() as u32 * 2).to_le_bytes());
            b.extend(x.iter().flat_map(|v| ((v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()));
            let size = (b.len() as u32 - 8).to_le_bytes();
            b[4..8].copy_from_slice(&size);
            std::fs::write(format!("{}/{}.wav", a[2], j.0), b).unwrap();
        }
        codec_s += t.elapsed().as_secs_f32();
    }
    println!("{said:.1} s of speech; codes {net_s:.1} s, sound {codec_s:.1} s: {:.1}x", said / (net_s + codec_s));
}
