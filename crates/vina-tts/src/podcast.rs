//! People talking with each other, as opposed to taking turns at reading.
//!
//! The script is the usual one, a line `@Name: text` for everybody who speaks.
//! What makes it a conversation is the timing: a question is answered sooner
//! than a statement, a "dạ" comes at once, somebody may cut in, and whoever
//! listens to a long story says "ừ" now and then without stopping it.

use vina_engine::dsp::{edge_silence, set_loudness};

use crate::{err, Options, Result, Segment, Speech, Tts};

/// Everybody is brought to the same loudness before they are put together.
const LEVEL: f32 = -18.0;
/// Listeners speak this much more quietly, in dB.
const ASIDE: f32 = -7.0;
/// Below this counts as silence at the ends of a turn, in dB.
const SILENCE: f32 = -45.0;
/// A story of this many seconds gets a reaction, and so does each further one.
const STORY: f64 = 6.0;

#[derive(Clone, Copy, Debug, PartialEq)]
enum How {
    /// Waits for the other one to finish.
    Turn,
    /// Starts a new subject, after an empty line.
    Subject,
    /// Said by a listener while the other one goes on: `@Name: (dạ)`.
    Aside,
}

#[derive(Clone, Debug, PartialEq)]
struct Turn {
    voice: String,
    text: String,
    how: How,
    /// Ends in a dash: the next one cuts in.
    cut: bool,
}

/// Who says what. `find` gives the full name of a voice.
fn turns(script: &str, main: &str, find: impl Fn(&str) -> Option<String>) -> Vec<Turn> {
    let mut out: Vec<Turn> = Vec::new();
    let mut voice = main.to_string();
    let (mut fresh, mut empty) = (true, false);
    for line in script.lines() {
        let mut text = line.trim();
        if text.is_empty() {
            empty = true;
            continue;
        }
        if let Some((name, rest)) = text.strip_prefix('@').and_then(|l| l.split_once(':')) {
            if let Some(name) = find(name.trim()) {
                (voice, text, fresh) = (name, rest.trim(), true);
            }
        }
        if text.is_empty() {
            continue;
        }
        let inner = text.strip_prefix('(').and_then(|t| t.strip_suffix(')')).filter(|t| !t.contains(['(', ')']));
        let how = match inner {
            Some(_) if !out.is_empty() => How::Aside,
            _ if empty && !out.is_empty() => How::Subject,
            _ => How::Turn,
        };
        let text = inner.unwrap_or(text).trim();
        let whole = text.trim_end_matches(['—', '–']).trim_end_matches("--").trim_end();
        let cut = whole.len() < text.len();
        if whole.is_empty() {
            continue;
        }
        match out.last_mut() {
            Some(last) if !fresh && how == How::Turn && last.how != How::Aside => {
                last.text.push('\n');
                last.text.push_str(whole);
                last.cut = cut;
            }
            _ => out.push(Turn { voice: voice.clone(), text: whole.into(), how, cut }),
        }
        (fresh, empty) = (false, false);
    }
    out
}

/// The words of a text in lower case, without what stands in brackets.
fn words(text: &str) -> Vec<String> {
    let mut depth = 0;
    let bare: String = text
        .chars()
        .map(|c| {
            depth += (c == '[') as i32;
            let out = if depth > 0 { ' ' } else { c };
            depth -= (c == ']') as i32;
            out
        })
        .collect();
    let word = |w: &str| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
    bare.split_whitespace().map(word).filter(|w| !w.is_empty()).collect()
}

/// Said at once, before thinking.
const QUICK: &[&str] = &[
    "ừ", "ừm", "dạ", "vâng", "ồ", "ơ", "á", "ủa", "đúng", "chuẩn", "thật", "trời", "ôi", "haha", "hả", "không", "có",
    "ok", "rồi",
];
/// Said by somebody who has to think first.
const SLOW: &[&str] = &["à", "thì", "để", "hmm", "ờ", "nói", "thực"];

/// Seconds between the end of a turn and the start of the next; below zero,
/// both speak at the same time. `chance` is between -1 and 1.
fn gap(before: &Turn, next: &Turn, chance: f32) -> f32 {
    let first = words(&next.text).into_iter().next().unwrap_or_default();
    let usual = match () {
        _ if before.cut => return -0.22 + 0.05 * chance,
        _ if next.how == How::Subject => 0.75,
        // The same person goes on after somebody else has said "ừ".
        _ if before.voice == next.voice => 0.40,
        _ if QUICK.contains(&first.as_str()) => 0.08,
        _ if SLOW.contains(&first.as_str()) => 0.36,
        _ if before.text.trim_end().ends_with('?') => 0.17,
        _ => 0.26,
    };
    usual + 0.06 * chance
}

/// What a listener says: whoever is polite in the script stays polite.
fn reactions(script: &[Turn], voice: &str) -> [&'static str; 3] {
    let polite =
        script.iter().filter(|t| t.voice == voice).any(|t| words(&t.text).iter().any(|w| w == "dạ" || w == "ạ"));
    if polite {
        ["Dạ.", "Vâng.", "Dạ vâng."]
    } else {
        ["Ừ.", "Ừ, ừ.", "Ừ."]
    }
}

/// A number between -1 and 1 that depends on the seed and the place only.
fn chance(seed: u64, place: usize) -> f32 {
    let mut x = seed ^ (place as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) >> 40) as f32 / (1u64 << 23) as f32 - 1.0
}

/// One voice without the silence around it, at the common loudness.
fn trim(mut s: Speech, level: f32) -> Speech {
    set_loudness(&mut s.samples, s.rate, level);
    let (lead, tail) = edge_silence(&s.samples, s.rate, SILENCE);
    let end = (s.samples.len() - tail.min(s.samples.len())).max(lead);
    // A little of the decay stays, or the last sound seems cut off.
    let end = (end + s.rate / 20).min(s.samples.len());
    s.samples = s.samples[lead..end].to_vec();
    let n = (s.rate / 100).min(s.samples.len());
    s.samples.iter_mut().rev().take(n).enumerate().for_each(|(i, v)| *v *= i as f32 / n as f32);
    let (from, most) = (lead as f64 / s.rate as f64, s.samples.len() as f64 / s.rate as f64);
    for g in &mut s.segments {
        (g.start, g.end) = ((g.start - from).clamp(0.0, most), (g.end - from).clamp(0.0, most));
    }
    s
}

/// Where a speaker takes a breath: start and end in seconds.
fn pauses(x: &[f32], rate: usize) -> Vec<(f64, f64)> {
    let window = rate / 100;
    let limit = 10f32.powf(-42.0 / 10.0);
    let mut out = Vec::new();
    let mut quiet = 0;
    for (i, w) in x.chunks(window).enumerate() {
        if w.iter().map(|v| v * v).sum::<f32>() / (w.len() as f32) < limit {
            quiet += 1;
            continue;
        }
        if quiet >= 18 {
            out.push(((i - quiet) as f64 / 100.0, i as f64 / 100.0));
        }
        quiet = 0;
    }
    out
}

fn add(out: &mut Vec<f32>, x: &[f32], at: usize) {
    out.resize(out.len().max(at + x.len()), 0.0);
    out[at..].iter_mut().zip(x).for_each(|(o, v)| *o += v);
}

/// Let the people of a script talk. With `reactions`, listeners say "ừ" or
/// "dạ" of their own accord during long stories.
pub fn speak(tts: &Tts, script: &str, o: &Options, reactions_on: bool) -> Result<Speech> {
    let library = tts.library();
    let main = library.get(&o.voice)?.name;
    let turns = turns(script, &main, |n| library.find(n).map(|v| v.name.clone()));
    if turns.is_empty() {
        return err("there is nothing to read in this text");
    }
    // Every turn is a request of its own; requests are computed together.
    let say = |list: &[(String, String)]| -> Result<Vec<Speech>> {
        let mut out = Vec::with_capacity(list.len());
        for group in list.chunks(8) {
            let made: Vec<Result<Speech>> = std::thread::scope(|s| {
                let run: Vec<_> = group
                    .iter()
                    .map(|(voice, text)| {
                        // People talking pause less than people reading.
                        let own = Options { voice: voice.clone(), loudness: None, pause: o.pause * 0.75, ..o.clone() };
                        s.spawn(move || tts.speak(text, &own))
                    })
                    .collect();
                run.into_iter().map(|h| h.join().unwrap_or_else(|_| err("a turn could not be spoken"))).collect()
            });
            for m in made {
                out.push(m?);
            }
        }
        Ok(out)
    };
    let list: Vec<_> = turns.iter().map(|t| (t.voice.clone(), t.text.clone())).collect();
    let level = |t: &Turn| if t.how == How::Aside { LEVEL + ASIDE } else { LEVEL };
    let spoken: Vec<Speech> = say(&list)?.into_iter().zip(&turns).map(|(s, t)| trim(s, level(t))).collect();

    // Where listeners react: between two sentences of a long turn.
    let mut asides: Vec<(usize, f64, String, String)> = Vec::new();
    for (i, (turn, speech)) in turns.iter().zip(&spoken).enumerate().filter(|_| reactions_on) {
        let other = |t: &&Turn| t.voice != turn.voice;
        let near = turns[i + 1..].iter().find(other).or_else(|| turns[..i].iter().rev().find(other));
        let written = turns.get(i + 1).is_some_and(|t| t.how == How::Aside);
        let Some(listener) = near.filter(|_| turn.how != How::Aside) else { continue };
        let words = reactions(&turns, &listener.voice);
        let mut last = 0.0;
        for (end, next) in pauses(&speech.samples, speech.rate) {
            let left = speech.seconds() - next;
            if end - last > STORY && left > if written { STORY } else { 1.5 } {
                let pick = (chance(o.seed ^ 77, asides.len()) + 1.0) * 1.5;
                asides.push((i, end, listener.voice.clone(), words[(pick as usize).min(2)].to_string()));
                last = end;
            }
        }
    }
    let list: Vec<_> = asides.iter().map(|a| (a.2.clone(), a.3.clone())).collect();
    let said: Vec<Speech> = say(&list)?.into_iter().map(|s| trim(s, LEVEL + ASIDE)).collect();

    let rate = spoken[0].rate;
    let place = |seconds: f64| (seconds.max(0.0) * rate as f64) as usize;
    let mut out = Speech { rate, ..Default::default() };
    let mut end = 0.0;
    let mut before: Option<&Turn> = None;
    for (i, (turn, speech)) in turns.iter().zip(&spoken).enumerate() {
        let start = match before {
            None => 0.0,
            Some(_) if turn.how == How::Aside => end - 0.12,
            Some(b) => end + (gap(b, turn, chance(o.seed, i)) * o.pause / o.speed) as f64,
        }
        .max(0.0);
        let mut put = |s: &Speech, at: f64| {
            add(&mut out.samples, &s.samples, place(at));
            let moved = |g: &Segment| Segment { text: g.text.clone(), start: g.start + at, end: g.end + at };
            out.segments.extend(s.segments.iter().map(moved));
        };
        put(speech, start);
        for (a, s) in asides.iter().zip(&said).filter(|(a, _)| a.0 == i) {
            put(s, start + a.1 + 0.05);
        }
        if turn.how != How::Aside {
            end = start + speech.seconds();
            before = Some(turn);
        }
    }
    out.segments.sort_by(|a, b| a.start.total_cmp(&b.start));
    set_loudness(&mut out.samples, rate, o.loudness.unwrap_or(LEVEL));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCRIPT: &str = "@an: Hôm qua mình đi Huế.\nMưa suốt.\n@binh: (ừ)\n@an: Mà vui lắm --\n@binh: Khoan, đi mấy ngày?\n\n@an: Chuyện khác nhé.";

    fn read() -> Vec<Turn> {
        turns(SCRIPT, "Main", |n| ["An", "Binh"].iter().find(|v| v.to_lowercase() == n).map(|v| v.to_string()))
    }

    #[test]
    fn scripts_are_understood() {
        let t = read();
        let shown: Vec<_> = t.iter().map(|t| (t.voice.as_str(), t.text.as_str(), t.how, t.cut)).collect();
        assert_eq!(
            shown,
            [
                ("An", "Hôm qua mình đi Huế.\nMưa suốt.", How::Turn, false),
                ("Binh", "ừ", How::Aside, false),
                ("An", "Mà vui lắm", How::Turn, true),
                ("Binh", "Khoan, đi mấy ngày?", How::Turn, false),
                ("An", "Chuyện khác nhé.", How::Subject, false),
            ]
        );
        assert_eq!(turns("Chỉ một người (thôi).", "Main", |_| None)[0].text, "Chỉ một người (thôi).");
    }

    #[test]
    fn breaths_are_found() {
        let mut x = vec![0.3f32; 48_000];
        x[12_000..24_000].fill(0.0);
        x[36_000..38_000].fill(0.0);
        assert_eq!(pauses(&x, 48_000), [(0.25, 0.5)]);
    }

    #[test]
    fn answers_come_when_they_should() {
        let t = |text: &str, cut| Turn { voice: text.into(), text: text.into(), how: How::Turn, cut };
        let after = |a: Turn, b: &str| gap(&a, &t(b, false), 0.0);
        assert!(after(t("Nhưng mà", true), "Khoan đã.") < 0.0);
        let answer = after(t("Đi đâu vậy?", false), "Mình đi chợ.");
        assert!(after(t("Đi đâu vậy?", false), "[nghỉ] Dạ, em đi chợ.") < answer);
        assert!(answer < after(t("Mưa rồi.", false), "Mình đi chợ."));
        assert!((0..100).all(|i| (-1.0..=1.0).contains(&chance(3, i))));
    }
}
