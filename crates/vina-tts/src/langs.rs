//! Speech in 30 other languages. Vietnamese has a model of its own; this one
//! is a separate download of 85 MB, made when another language is first asked
//! for. It knows all of them, so there is nothing to choose.
//!
//! It has ten voices of its own. The voices of the library, built in or cloned
//! from a recording, speak some of these languages with another model, a
//! download of 76 MB more.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use unicode_normalization::UnicodeNormalization;
use vina_engine::codec::{self, Decoder};
use vina_engine::dsp::{change_speed, edge_silence, set_loudness};
use vina_engine::flow::{self, Flow};
use vina_engine::linear::Precision;
use vina_engine::mimic::{Mimic, Talk};
use vina_engine::pool::Pool;
use vina_engine::tone::Finish;

use crate::voices::{Library, VoiceInfo};
use crate::{err, Options, Result, Segment, Speech};

pub const FILE: &str = "langs.vina";
/// Bytes to download.
pub const SIZE: u64 = 85_118_464;
#[cfg(feature = "cli")]
const SHA256: &str = "faf9fb91b234fea37101a5ddd5e867c15270f9e1b25518b44df46ea53964f6e8";
#[cfg(feature = "cli")]
const FROM: &str = "https://github.com/musknguyen-dev/vina-tts/releases/download/v0.3.0";

/// The model with which the voices of the library speak other languages.
pub const MIMIC_FILE: &str = "mimic.vina";
pub const MIMIC_SIZE: u64 = 75_670_464;
#[cfg(feature = "cli")]
const MIMIC_SHA256: &str = "9aeb4a79bc210c8e174e5a6c53bfd374458c3e1c176a66431be4eb621bfd11a8";
#[cfg(feature = "cli")]
const MIMIC_FROM: &str = "https://github.com/musknguyen-dev/vina-tts/releases/download/v0.4.0";
/// The languages it reads well.
pub const MIMIC_LANGUAGES: [&str; 5] = ["en", "de", "es", "it", "ko"];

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
/// Part of a second over which the edges of a sentence fade.
const FADE: usize = 200;
/// Seconds of silence left at the edges by [`MIMIC_FILE`], and what counts as
/// silence, in dB.
const EDGE: f32 = 0.05;
const SILENCE: f32 = -45.0;
/// The longest speech in one go, in frames.
const MOST_FRAMES: usize = 300;
/// Sentences that are said together.
const TOGETHER: usize = 8;
/// Readings of one sentence, all in all. Once in a while the network leaves
/// words out or goes on without end.
const READINGS: u64 = 3;

/// The code as listed above for one like `en-US`, if it is one of them.
pub fn code(language: &str) -> Option<&'static str> {
    let language = language.trim().split(['-', '_']).next()?;
    LANGUAGES.into_iter().find(|l| l.eq_ignore_ascii_case(language))
}

pub fn is_ready(home: &Path) -> bool {
    home.join(FILE).is_file()
}

/// Whether the voices of the library can speak other languages.
pub fn can_mimic(home: &Path) -> bool {
    home.join(MIMIC_FILE).is_file()
}

/// Download the model.
#[cfg(feature = "cli")]
pub fn pull(home: &Path, progress: &mut dyn FnMut(&str, u64, u64)) -> Result<()> {
    get(home, FILE, SIZE, SHA256, FROM, progress)
}

/// Download the model for the voices of the library.
#[cfg(feature = "cli")]
pub fn pull_mimic(home: &Path, progress: &mut dyn FnMut(&str, u64, u64)) -> Result<()> {
    get(home, MIMIC_FILE, MIMIC_SIZE, MIMIC_SHA256, MIMIC_FROM, progress)
}

#[cfg(feature = "cli")]
fn get(
    home: &Path,
    file: &str,
    size: u64,
    sha256: &'static str,
    from: &str,
    progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<()> {
    use crate::model::{fetch, Known};
    std::fs::create_dir_all(home)?;
    let from = std::env::var("VINA_LANGS_URL").unwrap_or_else(|_| from.into());
    let url = format!("{}/{file}", from.trim_end_matches('/'));
    fetch(&url, &home.join(file), size, Known::Sha256(sha256), file, progress)
}

/// A text that was found fit to be read.
pub struct Reading {
    parts: Vec<Part>,
    language: &'static str,
    who: Who,
}

enum Who {
    /// One of [`VOICES`].
    Own(String),
    /// A voice of the library.
    Copy(VoiceInfo, Arc<Copier>),
}

impl Reading {
    /// Samples per second of what will be heard.
    pub fn rate(&self) -> usize {
        match self.who {
            Who::Own(_) => flow::SAMPLE_RATE,
            Who::Copy(..) => codec::SAMPLE_RATE,
        }
    }

    /// Samples of silence before a part.
    fn pause(&self, i: usize, o: &Options) -> usize {
        (PAUSE[self.parts[i].new as usize] * o.pause / o.speed * self.rate() as f32) as usize
    }
}

/// What voices of the library need to speak other languages.
struct Copier {
    net: Mimic,
    codec: Decoder,
}

pub struct Speaker {
    pool: Pool,
    home: PathBuf,
    own: Mutex<Option<Arc<Flow>>>,
    copier: Mutex<Option<Arc<Copier>>>,
    #[cfg(feature = "listen")]
    ear: crate::listen::Ear,
}

/// What is in `place`, or what `open` gives the first time.
fn once<T>(place: &Mutex<Option<Arc<T>>>, open: impl FnOnce() -> Result<T>) -> Result<Arc<T>> {
    let mut place = place.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = &*place {
        return Ok(t.clone());
    }
    let t = Arc::new(open()?);
    *place = Some(t.clone());
    Ok(t)
}

impl Speaker {
    /// `threads` of 0 picks a number for this computer. Models are loaded when
    /// a voice needs them.
    pub fn open(home: &Path, threads: usize) -> Result<Self> {
        Ok(Self {
            pool: Pool::new(threads),
            home: home.into(),
            own: Mutex::default(),
            copier: Mutex::default(),
            #[cfg(feature = "listen")]
            ear: crate::listen::Ear::new(home),
        })
    }

    /// Of the options, those about voices, speed, pauses, loudness and the seed
    /// count. Voices are those in [`VOICES`], or for [`MIMIC_LANGUAGES`] any in
    /// the library.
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
        if o.mood.is_some() {
            return err("moods are for Vietnamese only");
        }
        let who = match own_voice(&o.voice) {
            Some(_) if o.check => return err("F1 to M5 read well enough; listening again is for the other voices"),
            Some(voice) => Who::Own(voice.into()),
            None => {
                let voice = Library::open(&self.home).get(&o.voice)?;
                if !MIMIC_LANGUAGES.contains(&language) {
                    return err(format!(
                        "{} speaks vi {}; for \"{language}\" the voices are {}",
                        voice.name,
                        MIMIC_LANGUAGES.join(" "),
                        VOICES.join(" ")
                    ));
                }
                Who::Copy(voice, once(&self.copier, || Copier::open(&self.home))?)
            }
        };
        let parts = parts(text, language, soon);
        if parts.is_empty() {
            return err("there is nothing to read");
        }
        Ok(Reading { parts, language, who })
    }

    /// The sound of some of the parts.
    fn say(&self, r: &Reading, which: std::ops::Range<usize>, steps: usize, o: &Options) -> Result<Vec<Vec<f32>>> {
        let mut said = match &r.who {
            Who::Own(voice) => self.say_own(r, voice, which, steps, o)?,
            Who::Copy(voice, copier) => self.say_copy(r, voice, copier, which, o)?,
        };
        let fade = r.rate() / FADE;
        for x in &mut said {
            let n = x.len();
            for k in 0..fade.min(n / 2) {
                let f = k as f32 / fade as f32;
                x[k] *= f;
                x[n - 1 - k] *= f;
            }
        }
        Ok(said)
    }

    fn say_own(
        &self,
        r: &Reading,
        voice: &str,
        which: std::ops::Range<usize>,
        steps: usize,
        o: &Options,
    ) -> Result<Vec<Vec<f32>>> {
        let language = r.language;
        let net = once(&self.own, || Flow::open(&self.home.join(FILE), &self.pool, Precision::I8))?;
        let Some(voice) = net.voice(voice) else { return err("this voice is gone") };
        let one = |i: usize| {
            let tokens = net.tokens(&format!("<{language}>{}</{language}>", spoken(&r.parts[i].text, language)));
            let seconds = net.seconds(&self.pool, &tokens, voice) / PACE / o.speed;
            net.speak(&self.pool, &tokens, voice, seconds, steps.clamp(1, 32), o.seed.wrapping_add(i as u64))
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
        // A short first piece of a copied voice would be over before the next is
        // ready; two together take little longer than one.
        let (mut at, mut many) = (0, if matches!(r.who, Who::Copy(..)) { 2 } else { 1 });
        while at < r.parts.len() {
            let end = (at + many).min(r.parts.len());
            for (i, mut x) in (at..end).zip(self.say(r, at..end, steps, o)?) {
                if let Some(l) = o.loudness {
                    set_loudness(&mut x, r.rate(), l);
                }
                if i > 0 {
                    x.splice(..0, std::iter::repeat_n(0.0, r.pause(i, o)));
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
        let rate = r.rate();
        let mut samples = Vec::new();
        let mut segments = Vec::new();
        for (i, x) in said.into_iter().enumerate() {
            if i > 0 {
                samples.resize(samples.len() + r.pause(i, o), 0.0);
            }
            let start = samples.len() as f64 / rate as f64;
            samples.extend(x);
            let text = r.parts[i].text.clone();
            segments.push(Segment { text, start, end: samples.len() as f64 / rate as f64 });
        }
        if let Some(l) = o.loudness {
            set_loudness(&mut samples, rate, l);
        }
        Ok(Speech { samples, rate, segments })
    }
}

impl Copier {
    fn open(home: &Path) -> Result<Self> {
        if !home.join(MIMIC_FILE).is_file() {
            return err("voices of the library need one more model for other languages");
        }
        Ok(Self { net: Mimic::open(&home.join(MIMIC_FILE))?, codec: crate::model::open_codec(home)? })
    }
}

/// One sentence in the voice of somebody, and how it went.
struct Take {
    sound: Vec<f32>,
    wrong: usize,
    heard: String,
}

impl Speaker {
    fn say_copy(
        &self,
        r: &Reading,
        voice: &VoiceInfo,
        copier: &Copier,
        which: std::ops::Range<usize>,
        o: &Options,
    ) -> Result<Vec<Vec<f32>>> {
        let first = which.start;
        let texts: Vec<String> = r.parts[which].iter().map(|p| spoken(&p.text, r.language).nfkc().collect()).collect();
        let mut best: Vec<Option<Take>> = texts.iter().map(|_| None).collect();
        let mut left: Vec<usize> = (0..texts.len()).collect();
        for reading in 0..READINGS {
            let mut again = Vec::new();
            for some in left.chunks(TOGETHER) {
                let mut talks: Vec<Talk> = some
                    .iter()
                    .map(|i| {
                        let seed = o.seed.wrapping_add((first + i) as u64).wrapping_add(reading << 32);
                        copier.net.start(&texts[*i], &voice.voice.reference, o.sampling, most_frames(&texts[*i]), seed)
                    })
                    .collect();
                while talks.iter().any(|t| !t.finished()) {
                    copier.net.step(&self.pool, &mut talks);
                }
                for (i, talk) in some.iter().zip(&talks) {
                    let sound = copier.codec.decode(&self.pool, &mut copier.codec.start(), &talk.frames);
                    let (wrong, heard) = match strange(&texts[*i], talk.frames.len(), talk.stopped) {
                        true => (usize::MAX, String::new()),
                        false if o.check => self.misheard(&texts[*i], r.language, &sound)?,
                        false => (0, String::new()),
                    };
                    // Heard in the same way twice: it is the text that is unusual.
                    let same = !heard.is_empty() && best[*i].as_ref().is_some_and(|b| b.heard == heard);
                    if wrong > 0 && !same {
                        again.push(*i);
                    }
                    if best[*i].as_ref().is_none_or(|b| wrong < b.wrong) {
                        best[*i] = Some(Take { sound, wrong, heard });
                    }
                }
            }
            left = again;
        }
        Ok(best.into_iter().flatten().map(|t| finish(t.sound, voice, o.speed)).collect())
    }

    /// Letters that were not heard as they are written, and what was heard.
    #[cfg(feature = "listen")]
    fn misheard(&self, text: &str, language: &str, sound: &[f32]) -> Result<(usize, String)> {
        let heard = self.ear.hear(sound, codec::SAMPLE_RATE, Some(language))?.text;
        let (a, b) = (letters(text), letters(&spoken(&heard, language)));
        let wrong = crate::listen::changes(&a, &b);
        // The ear makes mistakes of its own.
        Ok((if wrong * 25 <= a.len() { 0 } else { wrong }, heard))
    }

    #[cfg(not(feature = "listen"))]
    fn misheard(&self, _: &str, _: &str, _: &[f32]) -> Result<(usize, String)> {
        err("this program was made without listening")
    }
}

/// Without the silence around it, in the tone and at the speed that is wanted.
fn finish(mut x: Vec<f32>, voice: &VoiceInfo, speed: f32) -> Vec<f32> {
    let rate = codec::SAMPLE_RATE;
    let (a, b) = edge_silence(&x, rate, SILENCE);
    let keep = (EDGE * rate as f32) as usize;
    x.truncate(x.len() - b.saturating_sub(keep).min(x.len()));
    x.drain(..a.saturating_sub(keep).min(x.len()));
    if let Some(tone) = &voice.tone {
        x = Finish::new(tone, rate).push(&x, true);
    }
    change_speed(&x, rate, speed)
}

/// What counts when a text is compared with what was heard.
#[cfg(feature = "listen")]
fn letters(text: &str) -> Vec<char> {
    text.nfkc().flat_map(char::to_lowercase).filter(|c| c.is_alphanumeric()).collect()
}

/// Letters in a text; a character of Korean says as much as three.
fn length(text: &str) -> usize {
    text.chars().filter(|c| c.is_alphanumeric()).map(|c| if c as u32 > 0x1100 { 3 } else { 1 }).sum()
}

/// Whether a reading is far too long or too short for its text.
fn strange(text: &str, frames: usize, stopped: bool) -> bool {
    let n = length(text);
    !stopped || frames > 16 + 2 * n || frames * 2 + 4 < n
}

/// Far more than a text takes.
fn most_frames(text: &str) -> usize {
    (24 + length(text) * 2).min(MOST_FRAMES)
}

/// The name in [`VOICES`], if this is one of them.
pub fn own_voice(name: &str) -> Option<&'static str> {
    VOICES.into_iter().find(|v| v.eq_ignore_ascii_case(name.trim()))
}

/// What is read in one go.
#[derive(Debug, PartialEq)]
struct Part {
    text: String,
    /// It starts a paragraph.
    new: bool,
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

    #[test]
    fn readings_that_go_wrong_are_noticed() {
        let text = "Please close the window before it starts to rain.";
        assert!(!strange(text, 45, true) && !strange("Hi.", 14, true));
        assert!(strange(text, 45, false) && strange(text, 5, true) && strange(text, 120, true));
        assert_eq!(length("창문을 닫으세요."), 21);
        assert!(most_frames(text) > 90 && most_frames(&text.repeat(20)) == MOST_FRAMES);
    }

    #[test]
    fn other_voices_speak_some_languages() {
        assert_eq!(own_voice(" f1 "), Some("F1"));
        assert_eq!(own_voice("Trúc Ly"), None);
        assert!(MIMIC_LANGUAGES.iter().all(|l| LANGUAGES.contains(l)));
        let s = Speaker::open(Path::new("nowhere"), 1).unwrap();
        let ask = |voice: &str, l| {
            s.prepare("Hello.", l, &Options { voice: voice.into(), ..Default::default() }).err().unwrap().to_string()
        };
        assert!(ask("Trúc Ly", "en").contains("one more model"), "{}", ask("Trúc Ly", "en"));
        assert!(ask("Trúc Ly", "fr").contains("speaks vi en de es it ko"));
        assert!(ask("Nobody", "en").contains("no voice called"));
    }
}
