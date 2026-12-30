//! Speech in 30 other languages. Vietnamese has a model of its own; this one
//! is a separate download of 85 MB, made when another language is first asked
//! for. It knows all of them, so there is nothing to choose.

use std::path::Path;

use unicode_normalization::UnicodeNormalization;
use vina_engine::dsp::set_loudness;
use vina_engine::flow::{Flow, SAMPLE_RATE};
use vina_engine::linear::Precision;
use vina_engine::pool::Pool;

use crate::{err, Options, Result, Segment, Speech};

pub const FILE: &str = "langs.vina";
/// Bytes to download.
pub const SIZE: u64 = 85_118_464;
#[cfg(feature = "cli")]
const SHA256: &str = "faf9fb91b234fea37101a5ddd5e867c15270f9e1b25518b44df46ea53964f6e8";
#[cfg(feature = "cli")]
const FROM: &str = "https://github.com/musknguyen-dev/vina-tts/releases/download/langs-1";

/// The codes of the languages.
pub const LANGUAGES: [&str; 30] = [
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu", "id", "it", "lt",
    "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk",
];
/// Women, then men.
pub const VOICES: [&str; 10] = ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"];
/// Rounds from noise to speech.
pub const STEPS: usize = 8;

/// The network speaks a little slowly on its own.
const PACE: f32 = 1.05;
/// Seconds between sentences and between paragraphs.
const PAUSE: [f32; 2] = [0.3, 0.6];
/// Samples over which the edges of a sentence fade.
const FADE: usize = SAMPLE_RATE / 200;

/// The code as listed above for one like `en-US`, if it is one of them.
pub fn code(language: &str) -> Option<&'static str> {
    let language = language.trim().split(['-', '_']).next()?;
    LANGUAGES.into_iter().find(|l| l.eq_ignore_ascii_case(language))
}

pub fn is_ready(home: &Path) -> bool {
    home.join(FILE).is_file()
}

/// Download the model.
#[cfg(feature = "cli")]
pub fn pull(home: &Path, progress: &mut dyn FnMut(&str, u64, u64)) -> Result<()> {
    use crate::model::{fetch, Known};
    std::fs::create_dir_all(home)?;
    let from = std::env::var("VINA_LANGS_URL").unwrap_or_else(|_| FROM.into());
    let url = format!("{}/{FILE}", from.trim_end_matches('/'));
    fetch(&url, &home.join(FILE), SIZE, Known::Sha256(SHA256), FILE, progress)
}

/// A text that was found fit to be read.
pub struct Reading {
    parts: Vec<Part>,
    language: &'static str,
    voice: String,
}

pub struct Speaker {
    pool: Pool,
    net: Flow,
}

impl Speaker {
    /// `threads` of 0 picks a number for this computer.
    pub fn open(home: &Path, threads: usize) -> Result<Self> {
        let pool = Pool::new(threads);
        Ok(Self { net: Flow::open(&home.join(FILE), &pool, Precision::I8)?, pool })
    }

    /// Of the options, those about voices, speed, pauses, loudness and the seed
    /// count. Voices are those in [`VOICES`].
    /// The first piece is short, so that [`Speaker::stream`] is soon heard.
    pub fn prepare(&self, text: &str, language: &str, o: &Options) -> Result<Reading> {
        self.read(text, language, o, true)
    }

    fn read(&self, text: &str, language: &str, o: &Options, soon: bool) -> Result<Reading> {
        let Some(language) = code(language) else {
            return err(format!(
                "the language \"{language}\" cannot be spoken; it is one of vi {}",
                LANGUAGES.join(" ")
            ));
        };
        o.check()?;
        if o.check || o.mood.is_some() {
            return err("moods and listening again are for Vietnamese only");
        }
        let name = if o.voice == Options::default().voice { VOICES[0] } else { &o.voice };
        let voice = name.to_uppercase();
        if self.net.voice(&voice).is_none() {
            return err(format!("the voice \"{name}\" speaks Vietnamese only; here it is one of {}", VOICES.join(" ")));
        }
        let parts = parts(text, language, soon);
        if parts.is_empty() {
            return err("there is nothing to read");
        }
        Ok(Reading { parts, language, voice })
    }

    /// The sound of some of the parts.
    fn say(&self, r: &Reading, which: std::ops::Range<usize>, steps: usize, o: &Options) -> Result<Vec<Vec<f32>>> {
        let language = r.language;
        let Some(voice) = self.net.voice(&r.voice) else { return err("this voice is gone") };
        let one = |i: usize| {
            let tokens = self.net.tokens(&format!("<{language}>{}</{language}>", spoken(&r.parts[i].text, language)));
            let seconds = self.net.seconds(&self.pool, &tokens, voice) / PACE / o.speed;
            let mut x =
                self.net.speak(&self.pool, &tokens, voice, seconds, steps.clamp(1, 32), o.seed.wrapping_add(i as u64));
            let n = x.len();
            for k in 0..FADE.min(n / 2) {
                let f = k as f32 / FADE as f32;
                x[k] *= f;
                x[n - 1 - k] *= f;
            }
            x
        };
        let mut said: Vec<std::sync::OnceLock<Vec<f32>>> = Vec::new();
        said.resize_with(which.len(), Default::default);
        if which.len() * 2 > self.pool.threads() {
            // A core for every sentence is the least work in total.
            self.pool.run(which.len(), |i| drop(said[i].set(one(which.start + i))));
        } else {
            said.iter().enumerate().for_each(|(i, s)| drop(s.set(one(which.start + i))));
        }
        Ok(said.into_iter().map(|s| s.into_inner().unwrap_or_default()).collect())
    }

    /// Hand out the sound piece by piece until `each` returns false. The first
    /// comes after one part of the text, later ones after more.
    pub fn stream(&self, r: &Reading, steps: usize, o: &Options, mut each: impl FnMut(&[f32]) -> bool) -> Result<()> {
        let (mut at, mut many) = (0, 1);
        while at < r.parts.len() {
            let end = (at + many).min(r.parts.len());
            for (i, mut x) in (at..end).zip(self.say(r, at..end, steps, o)?) {
                if let Some(l) = o.loudness {
                    set_loudness(&mut x, SAMPLE_RATE, l);
                }
                if i > 0 {
                    x.splice(..0, std::iter::repeat_n(0.0, pause(&r.parts[i], o)));
                }
                if !each(&x) {
                    return Ok(());
                }
            }
            (at, many) = (end, (many * 2).min(self.pool.threads()));
        }
        Ok(())
    }

    pub fn speak(&self, text: &str, language: &str, steps: usize, o: &Options) -> Result<Speech> {
        let r = self.read(text, language, o, false)?;
        let said = self.say(&r, 0..r.parts.len(), steps, o)?;
        let mut samples = Vec::new();
        let mut segments = Vec::new();
        for (i, (part, x)) in r.parts.into_iter().zip(said).enumerate() {
            if i > 0 {
                samples.resize(samples.len() + pause(&part, o), 0.0);
            }
            let start = samples.len() as f64 / SAMPLE_RATE as f64;
            samples.extend(x);
            segments.push(Segment { text: part.text, start, end: samples.len() as f64 / SAMPLE_RATE as f64 });
        }
        if let Some(l) = o.loudness {
            set_loudness(&mut samples, SAMPLE_RATE, l);
        }
        Ok(Speech { samples, rate: SAMPLE_RATE, segments })
    }
}

/// What is read in one go.
#[derive(Debug, PartialEq)]
struct Part {
    text: String,
    /// It starts a paragraph.
    new: bool,
}

/// Samples of silence before a part.
fn pause(part: &Part, o: &Options) -> usize {
    (PAUSE[part.new as usize] * o.pause / o.speed * SAMPLE_RATE as f32) as usize
}

/// Full stops after these do not end a sentence.
const SHORT: [&str; 38] = [
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "ph.d", "inc", "ltd", "co", "corp",
    "ave", "no", "z.b", "bzw", "nr", "usw", "ca", "sra", "srta", "ud", "p.ej", "dott", "sig", "ing", "mme", "mlle",
    "г", "ул", "т.е", "т.д", "tzv",
];

/// Whether a sentence ends between `text` and a space that follows.
fn ends(text: &str) -> bool {
    let bare = text.trim_end_matches(['"', '\'', ')', ']', '”', '’', '»', '“']);
    if !bare.ends_with('.') {
        return bare.ends_with(['!', '?', '…', '؟', '।', '۔']);
    }
    let word = bare.trim_end_matches('.').rsplit(char::is_whitespace).next().unwrap_or_default();
    let word = word.trim_start_matches(|c: char| !c.is_alphanumeric());
    let one = word.chars().count() == 1 && word.chars().all(char::is_uppercase);
    // "14. März" goes on.
    let day = word.len() <= 2 && !word.is_empty() && word.bytes().all(|b| b.is_ascii_digit());
    !one && !day && !SHORT.contains(&word.to_lowercase().as_str())
}

/// Cut into pieces that the network can say at a time. Short sentences stay
/// together, which gives them a common melody.
fn parts(text: &str, language: &str, soon: bool) -> Vec<Part> {
    // A character says more in these.
    let most = if matches!(language, "ko" | "ja") { 100 } else { 200 };
    let mut out = Vec::new();
    let mut now = String::new();
    let mut new = true;
    let mut first = true;
    let mut flush = |now: &mut String, new: &mut bool| {
        if now.chars().any(char::is_alphanumeric) {
            out.push(Part { text: std::mem::take(now), new: *new });
            *new = false;
        }
        now.clear();
    };
    let text = text.replace("\r\n", "\n");
    for paragraph in text.split("\n\n") {
        let mut sentence = String::new();
        let mut sentences = Vec::new();
        for word in paragraph.split_whitespace() {
            if !sentence.is_empty() {
                sentence.push(' ');
            }
            // Chinese full stops need no space after them.
            for piece in word.split_inclusive(['。', '！', '？']) {
                sentence.push_str(piece);
                if piece.ends_with(['。', '！', '？']) || ends(piece) {
                    sentences.push(std::mem::take(&mut sentence));
                }
            }
        }
        sentences.push(sentence);
        for s in sentences.iter().flat_map(|s| shorten(s, most)) {
            let most = if soon && first { most / 5 } else { most };
            if !now.is_empty() && now.chars().count() + s.chars().count() >= most {
                flush(&mut now, &mut new);
                first = false;
            }
            if !now.is_empty() {
                now.push(' ');
            }
            now.push_str(s);
        }
        flush(&mut now, &mut new);
        new = true;
    }
    out
}

/// Cut a very long sentence at commas, else between words, else anywhere.
fn shorten(sentence: &str, most: usize) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = sentence.trim();
    // Some more than usual is better than a break in the wrong place.
    while rest.chars().count() > most * 3 / 2 {
        let end = rest.char_indices().nth(most).map_or(rest.len(), |c| c.0);
        let head = &rest[..end];
        let after = |marks: &[char]| head.rfind(marks).map(|i| i + head[i..].chars().next().map_or(1, char::len_utf8));
        let marks = [',', ';', ':', '、', '，', '،', '；'];
        let cut = after(&marks).filter(|i| *i > end / 3).or_else(|| after(&[' '])).unwrap_or(end);
        out.push(rest[..cut].trim());
        rest = rest[cut..].trim();
    }
    out.push(rest);
    out.retain(|s| !s.is_empty());
    out
}

/// The text as the network knows it: as in the program it was published with.
fn spoken(text: &str, language: &str) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    for c in crate::numbers::spell(text, language).nfkd() {
        let c = match c {
            '\u{2600}'..='\u{27bf}' | '\u{1f000}'..='\u{1faff}' | '\u{fe0f}' | '\u{200d}' | '©' | '\\' => continue,
            '–' | '‑' | '—' | '−' | '\u{2010}' => '-',
            '“' | '”' | '„' | '«' | '»' => '"',
            '‘' | '’' | '´' | '`' | '\u{2032}' => '\'',
            '_' | '[' | ']' | '|' | '/' | '#' | '→' | '←' => ' ',
            '@' if language == "en" => {
                out.push_str(" at ");
                continue;
            }
            c => c,
        };
        let c = if c.is_whitespace() { ' ' } else { c };
        // No space twice or before a mark, no quote twice.
        if out.ends_with(' ') && matches!(c, ' ' | ',' | '.' | '!' | '?' | ';' | ':' | '\'') {
            out.pop();
        }
        if !(matches!(c, '"' | '\'') && out.ends_with(c)) {
            out.push(c);
        }
    }
    let end = out.trim().len();
    let start = out.len() - out.trim_start().len();
    let mut out = out[start..start + end].to_string();
    if !out.ends_with(['.', '!', '?', ';', ':', ',', '\'', '"', ')', ']', '}', '。', '」', '』', '】', '〉', '》', '›'])
    {
        out.push('.');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cut(text: &str, language: &str) -> Vec<String> {
        parts(text, language, false).into_iter().map(|p| p.text).collect()
    }

    #[test]
    fn text_is_cut_where_sentences_end() {
        let long = "word ".repeat(30);
        assert_eq!(cut("Hi. How are you?", "en"), ["Hi. How are you?"]);
        assert_eq!(cut(&format!("{long}end. Next one."), "en").len(), 1);
        assert_eq!(cut(&format!("{long}end. {long}. Dr. Who is here."), "en").len(), 2);
        assert_eq!(cut("One.\n\n\n\nTwo.", "en"), ["One.", "Two."]);
        assert!(parts("One.\n\nTwo.", "en", false)[1].new);
        let text = "One two three. Then comes four. ".repeat(6);
        assert!(parts(&text, "en", true)[0].text.len() < 60 && parts(&text, "en", false).len() == 1);
        assert!(cut("\n\n ... \n", "en").is_empty());
        let ja = "今朝は市場が早く開いて、みんなが新鮮な野菜を買っていました。".repeat(8);
        let cuts = cut(&ja, "ja");
        assert!(cuts.len() > 1 && cuts.iter().all(|c| c.ends_with('。') && c.chars().count() <= 105), "{cuts:?}");
        assert!(cut(&"a".repeat(1000), "en").iter().all(|c| c.len() <= 300));
        assert!(!ends("14.") && !ends("Mr.") && !ends("J.") && ends("1990.") && ends("end.\"") && ends("क्या।"));
    }

    #[test]
    fn text_is_cleaned() {
        assert_eq!(spoken("Hello , “world” 😀", "en"), "Hello, \"world\"");
        assert_eq!(spoken("me@home", "en"), "me at home.");
        assert_eq!(spoken("Größe", "de"), "Gro\u{308}ße.");
        assert_eq!(code("en-US"), Some("en"));
        assert_eq!(code("vi"), None);
    }
}
