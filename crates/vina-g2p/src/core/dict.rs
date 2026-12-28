//! Compressed phoneme dictionary ("VDIC"), small enough to embed in the binary.
//!
//! The upstream sea-g2p dictionary is a 62 MB memory-mapped file. This format
//! keeps only the Vietnamese and English tables, front-codes the sorted keys
//! and deflates them in blocks, which brings 1.16 million entries down to
//! about 10 MB. A block is inflated the first time a word that falls inside it
//! is looked up and is then kept, so start-up costs nothing and memory only
//! grows with the vocabulary actually spoken.
//!
//! ```text
//! magic "VDIC" | version u32 | table count u32 (= 2: merged, common)
//! per table:  entry count u32 | block count u32 | index length u32 | data length u32
//! per table:  index = for each block: varint key length, key bytes,
//!                      varint compressed length, varint raw length
//!             data  = deflate blocks back to back
//! raw block:  per entry: varint shared prefix, varint suffix length, suffix,
//!             then per value: varint length, bytes
//! ```
//!
//! - **merged**: word -> one phoneme string (`<en>` marks an English reading);
//! - **common**: word -> (Vietnamese, English) pair, for words both languages
//!   claim. Sentence context picks a side at G2P time.

use std::io;
use std::sync::OnceLock;

const MAGIC: &[u8; 4] = b"VDIC";
const VERSION: u32 = 1;
const ENTRIES_PER_BLOCK: usize = 768;

static EMBEDDED: &[u8] = include_bytes!("../../data/vi_en.vdic");

struct Block {
    first_key: &'static [u8],
    packed: &'static [u8],
    raw_len: usize,
    raw: OnceLock<Vec<u8>>,
}

struct Table {
    values: usize,
    count: usize,
    blocks: Vec<Block>,
}

pub struct PhonemeDict {
    merged: Table,
    common: Table,
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("phoneme dictionary: {msg}"))
}

fn take<'a>(b: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
    if b.len() < n {
        return None;
    }
    let (a, rest) = b.split_at(n);
    *b = rest;
    Some(a)
}

fn varint(b: &mut &[u8]) -> Option<usize> {
    let mut v = 0usize;
    let mut shift = 0;
    loop {
        let byte = take(b, 1)?[0];
        v |= ((byte & 0x7f) as usize) << shift;
        if byte & 0x80 == 0 {
            return Some(v);
        }
        shift += 7;
        if shift > 28 {
            return None;
        }
    }
}

fn u32le(b: &mut &[u8]) -> Option<usize> {
    take(b, 4).map(|s| u32::from_le_bytes(s.try_into().unwrap()) as usize)
}

impl Block {
    fn raw(&self) -> &[u8] {
        self.raw.get_or_init(|| {
            miniz_oxide::inflate::decompress_to_vec_with_limit(self.packed, self.raw_len).unwrap_or_default()
        })
    }
}

impl Table {
    fn parse(
        values: usize,
        count: usize,
        blocks: usize,
        mut index: &'static [u8],
        mut data: &'static [u8],
    ) -> Option<Self> {
        let mut out = Vec::with_capacity(blocks);
        for _ in 0..blocks {
            let n = varint(&mut index)?;
            let first_key = take(&mut index, n)?;
            let packed_len = varint(&mut index)?;
            let raw_len = varint(&mut index)?;
            out.push(Block { first_key, packed: take(&mut data, packed_len)?, raw_len, raw: OnceLock::new() });
        }
        Some(Self { values, count, blocks: out })
    }

    /// The values stored for `word`, borrowed from the inflated block.
    fn lookup(&self, word: &str) -> Option<[&str; 2]> {
        let word = word.as_bytes();
        let i = self.blocks.partition_point(|b| b.first_key <= word);
        let mut raw = self.blocks[i.checked_sub(1)?].raw();
        let mut key: Vec<u8> = Vec::with_capacity(64);
        while !raw.is_empty() {
            let shared = varint(&mut raw)?;
            let n = varint(&mut raw)?;
            key.truncate(shared);
            key.extend_from_slice(take(&mut raw, n)?);
            let hit = key.as_slice().cmp(word);
            let mut vals = [""; 2];
            for v in vals.iter_mut().take(self.values) {
                let n = varint(&mut raw)?;
                let bytes = take(&mut raw, n)?;
                if hit.is_eq() {
                    *v = std::str::from_utf8(bytes).ok()?;
                }
            }
            match hit {
                std::cmp::Ordering::Less => {}
                std::cmp::Ordering::Equal => return Some(vals),
                std::cmp::Ordering::Greater => return None,
            }
        }
        None
    }
}

impl PhonemeDict {
    /// The dictionary compiled into this crate.
    pub fn embedded() -> &'static PhonemeDict {
        static DICT: OnceLock<PhonemeDict> = OnceLock::new();
        DICT.get_or_init(|| Self::parse(EMBEDDED).expect("embedded phoneme dictionary is valid"))
    }

    pub fn parse(mut b: &'static [u8]) -> io::Result<Self> {
        if take(&mut b, 4) != Some(MAGIC) {
            return Err(bad("wrong magic"));
        }
        if u32le(&mut b) != Some(VERSION as usize) || u32le(&mut b) != Some(2) {
            return Err(bad("unsupported version"));
        }
        let mut head = [[0usize; 4]; 2];
        for v in head.iter_mut().flatten() {
            *v = u32le(&mut b).ok_or_else(|| bad("truncated header"))?;
        }
        let mut table = |i: usize| -> Option<Table> {
            let [count, blocks, index_len, data_len] = head[i];
            let index = take(&mut b, index_len)?;
            let data = take(&mut b, data_len)?;
            Table::parse(i + 1, count, blocks, index, data)
        };
        let merged = table(0).ok_or_else(|| bad("truncated merged table"))?;
        let common = table(1).ok_or_else(|| bad("truncated common table"))?;
        Ok(Self { merged, common })
    }

    /// Number of (merged, common) entries.
    pub fn len(&self) -> (usize, usize) {
        (self.merged.count, self.common.count)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == (0, 0)
    }

    pub fn lookup_merged(&self, word: &str) -> Option<&str> {
        self.merged.lookup(word).map(|v| v[0])
    }

    pub fn lookup_common(&self, word: &str) -> Option<(&str, &str)> {
        self.common.lookup(word).map(|v| (v[0], v[1]))
    }

    /// Does the English side of the dictionary actually contain `word`?
    /// A membership test: the G2P engine always returns *something* for an
    /// unknown string, so it cannot answer this question.
    pub fn has_english(&self, word: &str) -> bool {
        self.lookup_merged(word).is_some_and(|p| p.starts_with("<en>")) || self.lookup_common(word).is_some()
    }
}

/// Serialise sorted tables into the VDIC format (used by `examples/pack_dict.rs`).
pub fn pack(merged: &[(String, [String; 1])], common: &[(String, [String; 2])]) -> Vec<u8> {
    fn put(o: &mut Vec<u8>, mut v: usize) {
        while v >= 0x80 {
            o.push(v as u8 | 0x80);
            v >>= 7;
        }
        o.push(v as u8);
    }
    fn table<const N: usize>(rows: &[(String, [String; N])]) -> ([usize; 2], Vec<u8>, Vec<u8>) {
        assert!(rows.windows(2).all(|w| w[0].0.as_bytes() < w[1].0.as_bytes()), "rows must be sorted and unique");
        let (mut index, mut data) = (Vec::new(), Vec::new());
        for chunk in rows.chunks(ENTRIES_PER_BLOCK) {
            let mut raw = Vec::new();
            let mut prev: &[u8] = b"";
            for (word, values) in chunk {
                let w = word.as_bytes();
                let shared = prev.iter().zip(w).take_while(|(a, b)| a == b).count();
                put(&mut raw, shared);
                put(&mut raw, w.len() - shared);
                raw.extend_from_slice(&w[shared..]);
                for v in values {
                    put(&mut raw, v.len());
                    raw.extend_from_slice(v.as_bytes());
                }
                prev = w;
            }
            let packed = miniz_oxide::deflate::compress_to_vec(&raw, 9);
            put(&mut index, chunk[0].0.len());
            index.extend_from_slice(chunk[0].0.as_bytes());
            put(&mut index, packed.len());
            put(&mut index, raw.len());
            data.extend_from_slice(&packed);
        }
        ([rows.len(), rows.len().div_ceil(ENTRIES_PER_BLOCK)], index, data)
    }
    let tables = [table(merged), table(common)];
    let mut out = MAGIC.to_vec();
    for v in [VERSION as usize, 2] {
        out.extend_from_slice(&(v as u32).to_le_bytes());
    }
    for (counts, index, data) in &tables {
        for v in [counts[0], counts[1], index.len(), data.len()] {
            out.extend_from_slice(&(v as u32).to_le_bytes());
        }
    }
    for (_, index, data) in &tables {
        out.extend_from_slice(index);
        out.extend_from_slice(data);
    }
    out
}
