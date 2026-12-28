//! How the user wants certain words to be read: names, abbreviations, symbols.
//! Kept as `words.json` in the folder of the model.

use std::path::{Path, PathBuf};

use regex::{NoExpand, Regex, RegexBuilder};
use serde_json::{Map, Value};

use crate::{err, Error, Result};

const MOST: usize = 500;

#[derive(Clone, Debug)]
struct Entry {
    word: String,
    text: String,
    pattern: Regex,
}

#[derive(Clone, Default)]
pub struct Words {
    entries: Vec<Entry>,
    home: PathBuf,
}

/// A pattern for a word that is not part of a longer one.
fn pattern(word: &str) -> Result<Regex> {
    let edge = |c: Option<char>| if c.is_some_and(char::is_alphanumeric) { r"\b" } else { "" };
    let spaced = word.split_whitespace().map(regex::escape).collect::<Vec<_>>().join(r"\s+");
    let p = format!("{}{spaced}{}", edge(word.chars().next()), edge(word.chars().last()));
    RegexBuilder::new(&p).case_insensitive(true).build().map_err(|e| Error(e.to_string()))
}

impl Words {
    /// What is saved under `home`; entries that cannot be read are left out.
    pub fn open(home: &Path) -> Self {
        let mut out = Self { entries: Vec::new(), home: home.to_path_buf() };
        let list: Map<String, Value> =
            std::fs::read(out.file()).ok().and_then(|d| serde_json::from_slice(&d).ok()).unwrap_or_default();
        for (word, text) in list.into_iter().take(MOST) {
            if let (Some(text), Ok(pattern)) = (text.as_str(), pattern(&word)) {
                out.entries.push(Entry { text: text.into(), word, pattern });
            }
        }
        out
    }

    fn file(&self) -> PathBuf {
        self.home.join("words.json")
    }

    fn write(&self) -> Result<()> {
        std::fs::create_dir_all(&self.home)?;
        let tmp = self.home.join("words.part");
        std::fs::write(&tmp, serde_json::to_string_pretty(&self.list()).map_err(|e| Error(e.to_string()))?)?;
        Ok(std::fs::rename(&tmp, self.file())?)
    }

    /// Every word with how it is read.
    pub fn list(&self) -> Map<String, Value> {
        self.entries.iter().map(|e| (e.word.clone(), e.text.clone().into())).collect()
    }

    /// Read `text` wherever `word` stands. The word can be anything, `&` too.
    pub fn teach(&mut self, word: &str, text: &str) -> Result<()> {
        let word = word.split_whitespace().collect::<Vec<_>>().join(" ");
        let text = text.trim();
        if word.is_empty() || word.chars().count() > 60 || word.contains(['[', ']', '<', '>']) {
            return err("a word needs 1 to 60 characters and no brackets");
        }
        if text.is_empty() || text.chars().count() > 500 || text.contains('\n') {
            return err("say in 1 to 500 characters on one line how the word is read");
        }
        let same = |e: &Entry| e.word.to_lowercase() == word.to_lowercase();
        if self.entries.len() >= MOST && !self.entries.iter().any(same) {
            return err(format!("no more than {MOST} words can be taught"));
        }
        let new = Entry { pattern: pattern(&word)?, text: text.into(), word: word.clone() };
        let old = self.entries.clone();
        self.entries.retain(|e| !same(e));
        self.entries.push(new);
        self.write().inspect_err(|_| self.entries = old)
    }

    pub fn forget(&mut self, word: &str) -> Result<()> {
        let want = word.trim().to_lowercase();
        let Some(i) = self.entries.iter().position(|e| e.word.to_lowercase() == want) else {
            return err(format!("the word \"{word}\" has not been taught"));
        };
        let old = self.entries.remove(i);
        self.write().inspect_err(|_| self.entries.insert(i, old))
    }

    /// Put in what the words are read as, longer ones first.
    pub fn replace(&self, script: &str) -> String {
        let mut words: Vec<&Entry> = self.entries.iter().collect();
        words.sort_by_key(|e| std::cmp::Reverse(e.word.len()));
        // In two steps, so that a word inside of a replacement is left alone.
        let mut out = script.to_string();
        let hole = |i: usize| format!("\u{e000}{}\u{e001}", char::from_u32(0xe100 + i as u32).unwrap_or('\u{e100}'));
        for (i, e) in words.iter().enumerate() {
            out = e.pattern.replace_all(&out, NoExpand(&hole(i))).into_owned();
        }
        for (i, e) in words.iter().enumerate() {
            out = out.replace(&hole(i), &e.text);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_are_kept() {
        let home = std::env::temp_dir().join(format!("vina-words-{}", std::process::id()));
        let mut w = Words::open(&home);
        assert!(w.list().is_empty());
        w.teach("TP.HCM", "thành phố Hồ Chí Minh").unwrap();
        w.teach("ét o ét", "ét ô ét").unwrap();
        w.teach("ét", "ách").unwrap();
        w.teach("&", "và").unwrap();
        assert!(w.teach("a\nb", "").is_err() && w.teach("[x]", "y").is_err());

        let mut again = Words::open(&home);
        assert_eq!(again.list(), w.list());
        assert_eq!(again.list().len(), 4);
        assert_eq!(again.replace("Ét  O ét! mét, ét & tp.hcm"), "ét ô ét! mét, ách và thành phố Hồ Chí Minh");
        again.forget("ÉT").unwrap();
        assert!(again.forget("ét").is_err());
        assert_eq!(Words::open(&home).list().len(), 3);
        std::fs::remove_dir_all(&home).unwrap();
    }
}
