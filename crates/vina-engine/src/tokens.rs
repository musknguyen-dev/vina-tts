//! Phoneme string -> token ids.
//!
//! The checkpoint ships a byte-level BPE whose merges only ever join the bytes
//! of one character, optionally with the space in front of it. Each such unit
//! is therefore encoded on its own and remembered.

use std::collections::HashMap;
use std::sync::Mutex;

use serde_json::Value;

use crate::store::{err, Result};

pub struct Tokens {
    vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
    unknown: u32,
    memo: Mutex<HashMap<(bool, char), Vec<u32>>>,
}

/// The printable stand-in GPT-2 style tokenizers use for a byte.
fn byte_char(b: u8) -> char {
    let plain = |b: u8| matches!(b, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff);
    if plain(b) {
        b as char
    } else {
        char::from_u32(256 + (0..b).filter(|b| !plain(*b)).count() as u32).unwrap()
    }
}

impl Tokens {
    /// From a Hugging Face `tokenizer.json`.
    pub fn from_json(json: &Value) -> Result<Self> {
        let model = &json["model"];
        let (Some(vocab), Some(merges)) = (model["vocab"].as_object(), model["merges"].as_array()) else {
            return err("the tokenizer has no BPE model");
        };
        let vocab: HashMap<String, u32> =
            vocab.iter().filter_map(|(k, v)| Some((k.clone(), v.as_u64()? as u32))).collect();
        let ranks = merges
            .iter()
            .enumerate()
            .filter_map(|(i, m)| Some(((m[0].as_str()?.to_string(), m[1].as_str()?.to_string()), i)))
            .collect();
        let Some(&unknown) = vocab.get("<|unk|>") else { return err("the tokenizer has no <|unk|> token") };
        Ok(Self { vocab, ranks, unknown, memo: Mutex::default() })
    }

    fn unit(&self, space: bool, c: char) -> Vec<u32> {
        let mut buf = [0u8; 4];
        let bytes = space.then_some(b' ').into_iter().chain(c.encode_utf8(&mut buf).bytes());
        let mut parts: Vec<String> = bytes.map(|b| byte_char(b).to_string()).collect();
        loop {
            let best = (0..parts.len().saturating_sub(1))
                .filter_map(|i| Some((self.ranks.get(&(parts[i].clone(), parts[i + 1].clone()))?, i)))
                .min();
            let Some((_, i)) = best else { break };
            let right = parts.remove(i + 1);
            parts[i].push_str(&right);
        }
        parts.iter().map(|p| self.vocab.get(p).copied().unwrap_or(self.unknown)).collect()
    }

    pub fn encode(&self, phonemes: &str) -> Vec<u32> {
        let mut memo = self.memo.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(phonemes.len());
        let mut space = false;
        let mut rest = phonemes;
        while let Some(c) = rest.chars().next() {
            rest = &rest[c.len_utf8()..];
            if c == ' ' {
                if std::mem::replace(&mut space, true) {
                    out.extend(self.vocab.get("Ġ"));
                }
                continue;
            }
            // A digit never joins the space before it.
            if space && c.is_numeric() {
                out.extend(self.vocab.get("Ġ"));
                space = false;
            }
            out.extend(memo.entry((space, c)).or_insert_with(|| self.unit(space, c)).iter());
            space = false;
        }
        if space {
            out.extend(self.vocab.get("Ġ"));
        }
        out
    }
}
