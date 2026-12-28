//! From a raw script to phoneme chunks ready for synthesis.
//!
//! The order matters. Sentences are split on the *raw* text, because the
//! normaliser removes quotes and brackets and with them the only way to tell a
//! question mark that ends a sentence from one inside a quotation. Each
//! sentence is then normalised and the chunks are packed by their normalised
//! length, so `100$` cannot blow a chunk up after the fact.
//!
//! The chunking rules follow VieNeu-TTS (Apache-2.0), whose model was tuned
//! around them. New here: every chunk also remembers the raw text it came
//! from, which is what subtitles need.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use fancy_regex::Regex as FancyRegex;
use once_cell::sync::Lazy;
use regex::Regex;
use unicode_normalization::UnicodeNormalization;

use crate::g2p::G2PEngine;
use crate::lang::vi::math::normalize_math_text;
use crate::lang::vi::Normalizer;
use crate::punc::apply_punc_norm;

/// What separates a chunk from the next one; decides the pause between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    Paragraph,
    Sentence,
    /// A comma, or a forced cut inside a long sentence.
    Minor,
}

#[derive(Clone, Debug)]
pub struct Chunk {
    /// The raw text this chunk was made from, for subtitles.
    pub source: String,
    /// Normalised text: numbers, dates and units spelled out.
    pub text: String,
    pub phonemes: String,
    /// Silence asked for with `[nghỉ 2s]` before and after, in seconds.
    pub rest: (f32, f32),
    pub after: Boundary,
}

#[derive(Clone, Debug)]
pub struct FrontendOptions {
    /// Soft limit on the normalised length of a chunk, in characters.
    pub max_chars: usize,
    /// Chunks shorter than this are merged into a neighbour: one or two words
    /// alone give the model too little context and it tends to babble.
    pub min_chars: usize,
    /// How specific tokens are read, before normalisation: `BTC` -> `bitcoin`.
    /// Case-sensitive, whole tokens only.
    pub replace: Vec<(String, String)>,
    /// Phonemes for specific words, after normalisation. Case-insensitive.
    pub phonemes: Vec<(String, String)>,
    /// Read formulas marked with `$...$`, `\(...\)` or `<math>`.
    pub math: bool,
}

impl Default for FrontendOptions {
    fn default() -> Self {
        Self { max_chars: 256, min_chars: 20, replace: Vec::new(), phonemes: Vec::new(), math: false }
    }
}

pub struct Frontend {
    normalizer: Normalizer,
    g2p: G2PEngine,
    replacers: Mutex<HashMap<Vec<(String, String)>, Arc<FancyRegex>>>,
}

impl Default for Frontend {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------- pauses

static MARKUP: Lazy<Regex> = Lazy::new(|| Regex::new(r"</?en>").unwrap());
static TOKEN_KEEP_EN: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?is)<en>.*?</en>|\S+").unwrap());
/// `[nghỉ]`, `[nghỉ 1.5s]`, `[ngắt 200ms]`, `[pause 2]`.
static PAUSE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)\[\s*(?:ngắt|nghỉ|dừng|pause)(?:\s+(\d+(?:[.,]\d+)?)\s*(ms|s|giây)?)?\s*\]").unwrap()
});
/// In seconds.
const LONGEST_PAUSE: f32 = 10.0;

/// A paragraph cut at its pauses: every piece with the seconds before it.
fn at_pauses(text: &str) -> Vec<(f32, &str)> {
    let (mut out, mut wait, mut pos) = (Vec::new(), 0.0, 0);
    for c in PAUSE.captures_iter(text) {
        let m = c.get(0).unwrap();
        out.push((wait, &text[pos..m.start()]));
        pos = m.end();
        let number = c.get(1).map_or(0.5, |n| n.as_str().replace(',', ".").parse().unwrap_or(0.5));
        let ms = c.get(2).is_some_and(|u| u.as_str().eq_ignore_ascii_case("ms"));
        wait = f32::min(if ms { number / 1000.0 } else { number }, LONGEST_PAUSE);
    }
    out.push((wait, &text[pos..]));
    out
}

fn attaches(c: char) -> bool {
    ".,!?;:…)]}\"'’”".contains(c)
}

fn append(out: &mut String, piece: &str) {
    if let Some(first) = piece.chars().next() {
        if !out.is_empty() && !attaches(first) {
            out.push(' ');
        }
        out.push_str(piece);
    }
}

// ---------------------------------------------------------------- sentences

fn is_sentence_end(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…')
}

fn scan_sentences(text: &str, quotes: bool) -> (Vec<String>, bool) {
    const OPEN: &str = "([{“‘«‹「『";
    const CLOSE: &str = ")]}”’»›」』";
    let c: Vec<char> = text.chars().collect();
    let (mut out, mut start, mut i, mut depth, mut in_quote) = (Vec::new(), 0, 0, 0usize, false);
    while i < c.len() {
        let ch = c[i];
        if quotes && ch == '"' {
            in_quote = !in_quote;
        } else if quotes && OPEN.contains(ch) {
            depth += 1;
        } else if quotes && CLOSE.contains(ch) {
            depth = depth.saturating_sub(1);
        } else if is_sentence_end(ch) && depth == 0 && !in_quote {
            let mut j = i + 1;
            while j < c.len() && is_sentence_end(c[j]) {
                j += 1;
            }
            while j < c.len() && (CLOSE.contains(c[j]) || c[j] == '"' || c[j] == '\'') {
                j += 1;
            }
            // "3.5 triệu" and "8.30 sáng" are not sentence ends.
            if j >= c.len() || c[j].is_whitespace() {
                out.push(c[start..j].iter().collect::<String>());
                start = j;
            }
            i = j;
            continue;
        }
        i += 1;
    }
    if start < c.len() {
        out.push(c[start..].iter().collect());
    }
    let out = out.into_iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    (out, depth == 0 && !in_quote)
}

/// Split into sentences without cutting inside brackets or quotations. With
/// unbalanced quotes the text is rescanned ignoring them, so one stray mark
/// cannot swallow the rest of the document.
pub fn split_sentences(text: &str) -> Vec<String> {
    match scan_sentences(text, true) {
        (s, true) => s,
        _ => scan_sentences(text, false).0,
    }
}

// ---------------------------------------------------------------- packing

fn chars(s: &str) -> usize {
    s.chars().count()
}

/// A remainder this short is kept with the chunk before it even past the limit.
fn slack(max: usize) -> usize {
    (max / 8).min(15)
}

fn fits(current: usize, add: usize, max: usize) -> bool {
    let total = if current > 0 { current + 1 + add } else { add };
    total <= max || (add <= slack(max) && total <= max + slack(max))
}

/// Split after `, ; : - – —` followed by whitespace.
fn split_minor(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut start, mut after_mark) = (0, false);
    let mut it = s.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        if after_mark && c.is_whitespace() {
            out.push(&s[start..i]);
            while it.peek().is_some_and(|(_, c)| c.is_whitespace()) {
                it.next();
            }
            start = it.peek().map_or(s.len(), |(i, _)| *i);
            after_mark = false;
        } else {
            after_mark = matches!(c, ',' | ';' | ':' | '-' | '–' | '—');
        }
    }
    out.push(&s[start..]);
    out.into_iter().map(str::trim).filter(|p| !p.is_empty()).collect()
}

static CONNECTIVES: Lazy<HashSet<&str>> =
    Lazy::new(|| "và nhưng hoặc song rồi nên vì nếu khi để do bởi".split(' ').collect());
static CONNECTIVE_PAIRS: Lazy<HashSet<(&str, &str)>> = Lazy::new(|| {
    [
        "sau khi",
        "trước khi",
        "trong khi",
        "mỗi khi",
        "đến khi",
        "tới khi",
        "cho nên",
        "cho đến",
        "bởi vì",
        "nếu như",
        "tuy nhiên",
        "thế nhưng",
        "vì vậy",
        "vì thế",
        "do đó",
        "sau đó",
    ]
    .iter()
    .map(|p| p.split_once(' ').unwrap())
    .collect()
});
static NUMBER_WORDS: Lazy<HashSet<&str>> = Lazy::new(|| {
    "không một mốt hai ba bốn tư năm lăm sáu bảy tám chín mười mươi trăm nghìn ngàn triệu tỷ tỉ linh lẻ phẩy chấm"
        .split(' ')
        .collect()
});

fn key(token: &str) -> String {
    token.trim_matches(|c| "\"'“”‘’()[]«»…".contains(c)).to_lowercase()
}

fn is_number(k: &str) -> bool {
    NUMBER_WORDS.contains(k) || (!k.is_empty() && k.chars().all(|c| c.is_ascii_digit()))
}

/// Cut a clause with no punctuation left into even pieces, preferring to cut
/// before a connective and never inside a number or a connective pair.
fn split_long(part: &str, max: usize) -> Vec<String> {
    let words: Vec<&str> = TOKEN_KEEP_EN.find_iter(part).map(|m| m.as_str()).collect();
    let keys: Vec<String> = words.iter().map(|w| key(w)).collect();
    let mut prefix = vec![0usize];
    for w in &words {
        prefix.push(prefix.last().unwrap() + chars(w) + 1);
    }
    let span = |a: usize, b: usize| (prefix[b] - prefix[a]).saturating_sub(1);
    let pair = |a: usize| CONNECTIVE_PAIRS.contains(&(keys[a].as_str(), keys[a + 1].as_str()));
    let (n, mut start, mut out) = (words.len(), 0, Vec::new());
    while start < n {
        let rest = span(start, n);
        let mut full = start + 1;
        while full < n && span(start, full + 1) <= max {
            full += 1;
        }
        if rest <= max || fits(span(start, full), span(full, n), max) {
            out.push(words[start..].join(" "));
            break;
        }
        let target = rest as f64 / rest.div_ceil(max) as f64;
        let (mut natural, mut plain) = (None::<(f64, usize)>, None::<(f64, usize)>);
        let mut end = start + 1;
        for j in start + 1..n {
            let left = span(start, j);
            if left > max {
                break;
            }
            end = j;
            let d = (left as f64 - target).abs();
            let inside_pair = pair(j - 1);
            let is_natural = (CONNECTIVES.contains(keys[j].as_str()) || (j + 1 < n && pair(j)))
                && !CONNECTIVES.contains(keys[j - 1].as_str());
            if is_natural && !inside_pair && left >= max / 3 && natural.is_none_or(|b| d < b.0) {
                natural = Some((d, j));
            }
            if !inside_pair && !(is_number(&keys[j - 1]) && is_number(&keys[j])) && plain.is_none_or(|b| d < b.0) {
                plain = Some((d, j));
            }
        }
        let cut = match natural.or(plain) {
            Some((_, j)) => j,
            None => {
                while end > start + 1 && pair(end - 1) {
                    end -= 1;
                }
                end
            }
        };
        out.push(words[start..cut].join(" "));
        start = cut;
    }
    out
}

/// Pieces of normalised text, each tagged with the sentence it came from.
#[derive(Default, Clone)]
struct Pack {
    parts: Vec<(usize, String)>,
    len: usize,
}

impl Pack {
    fn push(&mut self, sentence: usize, text: &str) {
        self.len += chars(text) + usize::from(!self.parts.is_empty());
        self.parts.push((sentence, text.to_string()));
    }

    fn text(&self) -> String {
        self.parts.iter().map(|p| p.1.as_str()).collect::<Vec<_>>().join(" ")
    }
}

fn pack(sentences: &[String], max: usize) -> Vec<Pack> {
    let mut out: Vec<Pack> = Vec::new();
    let mut buf = Pack::default();
    fn flush(buf: &mut Pack, out: &mut Vec<Pack>) {
        if !buf.parts.is_empty() {
            out.push(std::mem::take(buf));
        }
    }
    for (i, s) in sentences.iter().enumerate() {
        let s = s.trim();
        if s.is_empty() {
            continue;
        }
        if chars(s) <= max {
            if !fits(buf.len, chars(s), max) {
                flush(&mut buf, &mut out);
            }
            buf.push(i, s);
            continue;
        }
        flush(&mut buf, &mut out);
        for part in split_minor(s) {
            if fits(buf.len, chars(part), max) {
                buf.push(i, part);
                continue;
            }
            flush(&mut buf, &mut out);
            if chars(part) <= max {
                buf.push(i, part);
                continue;
            }
            for piece in split_long(part, max) {
                flush(&mut buf, &mut out);
                buf.push(i, &piece);
            }
        }
    }
    flush(&mut buf, &mut out);
    out
}

/// Hand every pack its share of the raw sentences. Whole sentences map
/// exactly; a sentence spread over several packs is divided by word count.
fn sources(packs: &[Pack], raw: &[String], normalized: &[String]) -> Vec<String> {
    let words = |s: &str| s.split_whitespace().count();
    let mut used = vec![0usize; raw.len()];
    packs
        .iter()
        .map(|p| {
            let mut out: Vec<String> = Vec::new();
            for (i, part) in &p.parts {
                let total = words(&normalized[*i]).max(1);
                let raw_words: Vec<&str> = raw[*i].split_whitespace().collect();
                let at = |used: usize| (used.min(total) * raw_words.len() + total / 2) / total;
                let from = at(used[*i]);
                used[*i] += words(part);
                out.push(raw_words[from..at(used[*i])].join(" "));
            }
            out.retain(|s| !s.is_empty());
            out.join(" ")
        })
        .collect()
}

struct Draft {
    source: String,
    text: String,
    after: Boundary,
    rest: (f32, f32),
}

/// Merge chunks that are too short, but never across a pause.
fn merge_short(chunks: &mut Vec<Draft>, min: usize) {
    loop {
        let joined = |i: usize| i + 1 < chunks.len() && chunks[i].rest.1 == 0.0 && chunks[i + 1].rest.0 == 0.0;
        let Some(i) = (0..chunks.len())
            .filter(|&i| chars(&chunks[i].text) < min && (joined(i) || (i > 0 && joined(i - 1))))
            .min_by_key(|&i| chars(&chunks[i].text))
        else {
            break;
        };
        // Prefer not to cross a paragraph, then the shorter neighbour, then
        // the right one: a heading belongs to what follows it.
        let rank = |boundary: Boundary, len: usize| (boundary != Boundary::Paragraph, -(len as i64));
        let right = joined(i).then(|| rank(chunks[i].after, chars(&chunks[i + 1].text)));
        let left = (i > 0 && joined(i - 1)).then(|| rank(chunks[i - 1].after, chars(&chunks[i - 1].text)));
        let a = if right >= left { i } else { i - 1 };
        let b = chunks.remove(a + 1);
        let c = &mut chunks[a];
        c.text = format!("{} {}", c.text, b.text);
        c.source = format!("{} {}", c.source, b.source);
        c.after = b.after;
        c.rest.1 = b.rest.1;
    }
}

impl Frontend {
    pub fn new() -> Self {
        Self { normalizer: Normalizer::new(), g2p: G2PEngine::new(), replacers: Mutex::default() }
    }

    /// Spell out numbers, dates, units, abbreviations and symbols.
    pub fn normalize(&self, text: &str) -> String {
        self.normalizer.normalize(text, false)
    }

    /// Symbols in `text` that would be dropped without being read aloud.
    pub fn unreadable(&self, text: &str) -> Vec<String> {
        self.normalizer.audit(text)
    }

    /// Normalise and phonemise a short text.
    pub fn phonemize(&self, text: &str) -> String {
        self.phonemize_with(text, None)
    }

    fn phonemize_with(&self, text: &str, custom: Option<&CustomPhonemes>) -> String {
        self.to_phonemes(&self.normalizer.normalize(text, true), custom)
    }

    fn to_phonemes(&self, normalized: &str, custom: Option<&CustomPhonemes>) -> String {
        // The hint only affects an isolated word both languages share ("An.").
        // This is a Vietnamese voice, so it reads that word as Vietnamese.
        let g2p = |s: &str| self.g2p.phonemize_with_vi_hint(s, true);
        let Some(custom) = custom else { return g2p(normalized) };
        let text: String = normalized.nfc().collect();
        let (mut out, mut pos) = (String::new(), 0);
        for m in custom.pattern.captures_iter(&text).flatten() {
            let Some(word) = m.get(2) else { continue };
            let Some(ph) = custom.entries.get(&fold_key(word.as_str())) else { continue };
            append(&mut out, &g2p(&text[pos..word.start()]));
            append(&mut out, ph);
            pos = word.end();
        }
        append(&mut out, &g2p(&text[pos..]));
        out
    }

    fn replace_tokens(&self, text: &str, table: &[(String, String)]) -> Result<String, String> {
        if table.is_empty() {
            return Ok(text.to_string());
        }
        let text: String = text.nfc().collect();
        let mut keys: Vec<(String, String)> =
            table.iter().map(|(k, v)| (k.nfc().collect::<String>().trim().to_string(), v.clone())).collect();
        if keys.iter().any(|k| k.0.is_empty()) {
            return Err("a replacement needs a word to replace".into());
        }
        // Longest first, so "TT-BTC" wins over "BTC".
        keys.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.cmp(b)));
        let pattern = {
            let mut cache = self.replacers.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = cache.get(&keys) {
                p.clone()
            } else {
                let alts = keys.iter().map(|k| regex::escape(&k.0)).collect::<Vec<_>>().join("|");
                let p = FancyRegex::new(&format!(
                    r"(?s)(<en>.*?</en>|<math>.*?</math>)|(?<!\w)(?<!\w[-.@])({alts})(?!\w)(?![-.@]\w)"
                ))
                .map_err(|e| e.to_string())?;
                if cache.len() >= 16 {
                    cache.clear();
                }
                cache.entry(keys.clone()).or_insert(Arc::new(p)).clone()
            }
        };
        let (mut out, mut pos) = (String::new(), 0);
        for m in pattern.captures_iter(&text).flatten() {
            let Some(word) = m.get(2) else { continue };
            let reading = keys.iter().find(|k| k.0 == word.as_str()).map(|k| k.1.as_str()).unwrap_or(word.as_str());
            out.push_str(&text[pos..word.start()]);
            out.push_str(reading);
            pos = word.end();
        }
        out.push_str(&text[pos..]);
        Ok(out)
    }

    /// Turn a script into chunks. Errors only on input the options reject: an
    /// unsupported formula with `math` on, or an empty replacement key.
    pub fn chunks(&self, script: &str, opt: &FrontendOptions) -> Result<Vec<Chunk>, String> {
        let custom = CustomPhonemes::new(&opt.phonemes)?;
        let max = opt.max_chars.max(20);
        let script =
            if opt.math { normalize_math_text(script).map_err(|e| e.to_string())? } else { script.to_string() };
        let mut drafts: Vec<Draft> = Vec::new();
        // A pause that belongs to no words yet.
        let mut wait = 0f32;
        for para in script.split(['\r', '\n']).filter(|p| !p.trim().is_empty()) {
            let first = drafts.len();
            for (rest, piece) in at_pauses(para) {
                match drafts.last_mut() {
                    Some(d) => d.rest.1 = d.rest.1.max(rest),
                    None => wait = wait.max(rest),
                }
                let raw = split_sentences(piece);
                let mut normalized = Vec::with_capacity(raw.len());
                for s in &raw {
                    normalized.push(self.normalizer.normalize(&self.replace_tokens(s, &opt.replace)?, false));
                }
                let packs = pack(&normalized, max);
                let sources = sources(&packs, &raw, &normalized);
                for (p, source) in packs.iter().zip(sources) {
                    let text = apply_punc_norm(&p.text());
                    if !text.chars().any(char::is_alphanumeric) {
                        // Nothing to say: "***", "—".
                        continue;
                    }
                    let after = if text.ends_with(['.', '!', '?']) { Boundary::Sentence } else { Boundary::Minor };
                    drafts.push(Draft { source, text, after, rest: (std::mem::take(&mut wait), 0.0) });
                }
            }
            if drafts.len() > first {
                drafts.last_mut().unwrap().after = Boundary::Paragraph;
            }
        }
        merge_short(&mut drafts, opt.min_chars);
        Ok(drafts
            .into_iter()
            .filter_map(|d| {
                let phonemes = self.phonemize_with(&d.text, custom.as_ref());
                let said = phonemes.split_whitespace().next().is_some();
                said.then_some(Chunk { source: d.source, text: d.text, phonemes, rest: d.rest, after: d.after })
            })
            .collect())
    }
}

// ---------------------------------------------------------------- custom phonemes

struct CustomPhonemes {
    pattern: FancyRegex,
    entries: HashMap<String, String>,
}

fn fold_key(s: &str) -> String {
    s.nfc().collect::<String>().to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ")
}

impl CustomPhonemes {
    fn new(table: &[(String, String)]) -> Result<Option<Self>, String> {
        let entries: HashMap<String, String> = table
            .iter()
            .map(|(k, v)| (fold_key(k), v.trim().to_string()))
            .filter(|(k, v)| !k.is_empty() && !v.is_empty())
            .collect();
        if entries.is_empty() {
            return Ok(None);
        }
        let mut keys: Vec<&String> = entries.keys().collect();
        keys.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        let alts = keys
            .iter()
            .map(|k| k.split(' ').map(|w| regex::escape(w).to_string()).collect::<Vec<_>>().join(r"\s+"))
            .collect::<Vec<_>>()
            .join("|");
        let pattern = FancyRegex::new(&format!(r"(?i)(<en>.*?</en>)|(?<!\w)(?<!\w['’])({alts})(?!['’]?\w)"))
            .map_err(|e| e.to_string())?;
        Ok(Some(Self { pattern, entries }))
    }
}

// ---------------------------------------------------------------- phoneme metrics

/// Phoneme characters that take time to say: markup removed.
pub fn spoken_len(phonemes: &str) -> usize {
    chars(&MARKUP.replace_all(phonemes, ""))
}

/// Estimated syllable count. A Vietnamese word is one syllable; an English one
/// is counted by its vowel groups, with a stress mark starting a new group.
pub fn syllables(phonemes: &str) -> usize {
    const VOWELS: &str = "aeiouyæɐɑɒɔəɘɛɜɤɯɵøœʉʊʌɪɨɚɝᵻᵿ";
    let mut total = 0;
    for tok in MARKUP.replace_all(phonemes, "").split_whitespace() {
        let (mut groups, mut in_vowel, mut consonant) = (0usize, false, true);
        for c in tok.chars() {
            if VOWELS.contains(c) {
                if !in_vowel && consonant {
                    groups += 1;
                }
                (in_vowel, consonant) = (true, false);
            } else if "ˈˌ".contains(c) && groups > 0 {
                (in_vowel, consonant) = (false, true);
            } else if "ːˈˌ".contains(c) || c.is_numeric() {
                in_vowel = false;
            } else {
                (in_vowel, consonant) = (false, true);
            }
        }
        if tok.chars().any(char::is_alphabetic) {
            total += groups.max(1);
        }
    }
    total
}
