//! Material for making the model better: many takes of every sentence of a
//! list, with everything a trainer has to know about each. See `tools/improve`.

use std::io::Write;
use std::path::Path;

use serde_json::json;
use vina_engine::codec::SAMPLE_RATE;
use vina_engine::dsp::resample;
use vina_engine::enroll::cosine;
use vina_engine::pool::Pool;
use vina_engine::sample::Sampling;
use vina_engine::speech::Utterance;
use vina_g2p::{Frontend, FrontendOptions};

use crate::engine::frame_limit;
use crate::voices::VoiceInfo;
use crate::{audio, err, model, Error, Result};

/// Sentences somebody found badly spoken, in the form [`make`] reads.
pub const MISTAKES: &str = "mistakes.tsv";
/// Enough to learn from; keeps strangers from filling the disk.
const MOST: u64 = 1 << 20;

/// Remember that `voice` spoke `text` badly. Returns the number of sentences
/// that will be practised.
pub fn report(home: &Path, frontend: &Frontend, voice: &str, text: &str) -> Result<usize> {
    let path = home.join(MISTAKES);
    if path.metadata().is_ok_and(|m| m.len() > MOST) {
        return err("there are enough sentences to practise already");
    }
    let old = std::fs::read_to_string(&path).unwrap_or_default();
    let mut new = String::new();
    let mut count = 0;
    let text = crate::moods::without_marks(text);
    for chunk in frontend.chunks(&text, &FrontendOptions::default()).map_err(Error)? {
        let line = format!("{voice}\t{}\n", chunk.source.split_whitespace().collect::<Vec<_>>().join(" "));
        if !old.contains(&line) && !new.contains(&line) {
            new.push_str(&line);
            count += 1;
        }
    }
    std::fs::OpenOptions::new().create(true).append(true).open(path)?.write_all(new.as_bytes())?;
    Ok(count)
}

/// Sentences generated at the same time.
const BATCH: usize = 24;
/// What speech recognition listens to.
const RATE: usize = 16_000;

struct Take<'a> {
    line: usize,
    take: usize,
    voice: &'a VoiceInfo,
    text: &'a str,
    ids: Vec<u32>,
    limit: usize,
}

/// Speak every line `takes` times. A line is `voice<tab>text`; `find` gives
/// the voice. Writes `LINE_TAKE.wav` and, for the trainer, `takes.jsonl` and
/// `voices.json` to `out`. The takes of a line depend on nothing but `seed` and `sampling`.
#[allow(clippy::too_many_arguments)]
pub fn make(
    home: &Path,
    threads: usize,
    lines: &str,
    find: &dyn Fn(&str) -> Result<VoiceInfo>,
    takes: usize,
    seed: u64,
    sampling: &Sampling,
    out: &Path,
) -> Result<usize> {
    let (net, pool) = (model::open_speech(home)?, Pool::new(threads));
    let ear = model::open_enroller(home)?;
    let frontend = Frontend::new();
    std::fs::create_dir_all(out)?;
    let mut voices: Vec<(String, VoiceInfo)> = Vec::new();
    let mut parts = Vec::new();
    for (i, line) in lines.lines().filter(|l| !l.trim().is_empty()).enumerate() {
        let Some((name, text)) = line.split_once('\t') else { return err(format!("line {}: voice<tab>text", i + 1)) };
        if !voices.iter().any(|v| v.0 == name) {
            voices.push((name.into(), find(name)?));
        }
        let chunks = frontend.chunks(text, &FrontendOptions::default()).map_err(Error)?;
        let [chunk] = &chunks[..] else { return err(format!("line {}: one sentence only: {text}", i + 1)) };
        parts.push((name, text, net.tokens.encode(&chunk.phonemes), frame_limit(&chunk.phonemes)));
    }
    let voice = |name: &str| &voices.iter().find(|v| v.0 == name).unwrap().1;
    let mut waiting: Vec<Take> = (0..parts.len() * takes)
        .rev()
        .map(|n| {
            let (line, take) = (n / takes, n % takes);
            let (name, text, ids, limit) = &parts[line];
            Take { line, take, voice: voice(name), text, ids: ids.clone(), limit: *limit }
        })
        .collect();
    let of: serde_json::Map<_, _> = voices
        .iter()
        .map(|(_, v)| (v.name.clone(), json!({ "speaker": v.voice.speaker, "reference": v.voice.reference })))
        .collect();
    std::fs::write(out.join("voices.json"), serde_json::Value::from(of).to_string())?;
    let mut list = std::io::BufWriter::new(std::fs::File::create(out.join("takes.jsonl"))?);
    let mut live: Vec<(Take, Utterance)> = Vec::new();
    let mut made = 0;
    while !(waiting.is_empty() && live.is_empty()) {
        while live.len() < BATCH {
            let Some(t) = waiting.pop() else { break };
            let own = seed ^ ((t.line as u64) << 24 | t.take as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let u = net.model.start(&t.ids, &t.voice.voice, *sampling, t.limit, own);
            live.push((t, u));
        }
        net.model.step(&pool, &mut live.iter_mut().map(|l| &mut l.1).collect::<Vec<_>>(), usize::MAX);
        let mut i = 0;
        while i < live.len() {
            if !live[i].1.finished() {
                i += 1;
                continue;
            }
            let (t, u) = live.swap_remove(i);
            let x = net.codec.decode(&pool, &mut net.codec.start(), &u.frames);
            let like = cosine(&ear.speaker(&pool, &x, SAMPLE_RATE)?, &t.voice.voice.speaker);
            let x = resample(&x, SAMPLE_RATE, RATE);
            audio::write_wav(&out.join(format!("{}_{}.wav", t.line, t.take)), &x, RATE)?;
            let line = json!({ "line": t.line, "take": t.take, "voice": t.voice.name, "text": t.text,
                "ids": t.ids, "codes": u.frames, "stopped": u.stopped, "like": like });
            writeln!(list, "{line}")?;
            made += 1;
        }
    }
    list.flush()?;
    Ok(made)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mistakes_are_remembered_once() {
        let home = std::env::temp_dir().join(format!("vina-mistakes-{}", std::process::id()));
        std::fs::create_dir_all(&home).unwrap();
        let f = Frontend::new();
        assert_eq!(report(&home, &f, "Trúc Ly", "Sáng nay trời mưa rất to, nước ngập cả con đường trước cửa nhà tôi.\nMấy đứa nhỏ hàng xóm xắn quần lội nước đi học mà vẫn cười nói vui vẻ.").unwrap(), 2);
        assert_eq!(
            report(&home, &f, "Trúc Ly", "Sáng nay trời mưa  rất to, nước ngập cả con đường trước cửa nhà tôi.")
                .unwrap(),
            0
        );
        let kept = std::fs::read_to_string(home.join(MISTAKES)).unwrap();
        std::fs::remove_dir_all(&home).unwrap();
        assert_eq!(kept, "Trúc Ly\tSáng nay trời mưa rất to, nước ngập cả con đường trước cửa nhà tôi.\nTrúc Ly\tMấy đứa nhỏ hàng xóm xắn quần lội nước đi học mà vẫn cười nói vui vẻ.\n");
    }
}
