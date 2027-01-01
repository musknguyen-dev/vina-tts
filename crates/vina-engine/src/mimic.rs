//! The network that speaks other languages in the voice of a recording:
//! MOSS-TTS-Nano. Like the one for Vietnamese it has a backbone that advances
//! one frame (80 ms) per step and a small network that spells out the 16 codes
//! of the frame, and the codes are of the same audio codec. So a voice learnt
//! for Vietnamese needs nothing more to be used here.

use std::collections::HashMap;
use std::path::Path;

use crate::bytes::Bytes;
use crate::codec::{CODEBOOKS, CODEBOOK_SIZE};
use crate::linear::{Linear, Precision};
use crate::net::{rows, Cache, Ffn, Layer, Norm, Rope, Slot, Stack};
use crate::pool::{Pool, Shared2};
use crate::sample::{Sampler, Sampling};
use crate::speech::Frame;
use crate::store::{err, Raw, Result, Rows, Store};

const HIDDEN: usize = 768;
const VOCAB: usize = 16384;
/// Pieces of text with a number below this have a meaning to the network.
const SPECIAL: usize = 271;

const AUDIO_START: u32 = 6;
const AUDIO_END: u32 = 7;
/// Goes with each frame of the recording, and of the speech.
const HEARD: u32 = 8;
const SPOKEN: u32 = 9;

/// Everything a frame of speech is made from, one after the other: the state of
/// the backbone, the sign to go on, and the codes but the last.
const SPELL: usize = CODEBOOKS + 1;

/// Splits text into the pieces the network knows.
pub struct Pieces {
    ids: HashMap<String, u32>,
    /// Of the first byte.
    bytes: u32,
}

impl Pieces {
    /// `list` has a piece per line.
    fn new(list: &str) -> Result<Self> {
        let ids: HashMap<String, u32> = list.split('\n').zip(0..).map(|(p, i)| (p.to_string(), i)).collect();
        match ids.get("<0x00>") {
            Some(&bytes) if ids.len() == VOCAB => Ok(Self { ids, bytes }),
            _ => err("the list of pieces is not usable"),
        }
    }

    fn rank(&self, a: &str, b: &str, both: &mut String) -> Option<u32> {
        both.clear();
        both.push_str(a);
        both.push_str(b);
        self.ids.get(both.as_str()).copied().filter(|i| *i as usize >= SPECIAL)
    }

    /// The text should be in the normal form NFKC. Names of signs in it, like
    /// `<|im_end|>`, are read as any other text.
    pub fn split(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut both = String::new();
        // Nearly no piece goes past the end of a word.
        for word in text.split_whitespace() {
            let word = format!("▁{word}");
            let mut parts: Vec<&str> = word.split_inclusive(|_| true).collect();
            // The pieces were learnt in this order, and are joined in it.
            while let Some((_, i)) =
                (1..parts.len()).filter_map(|i| Some((self.rank(parts[i - 1], parts[i], &mut both)?, i))).min()
            {
                let start = parts[i - 1].as_ptr() as usize - word.as_ptr() as usize;
                parts[i - 1] = &word[start..start + parts[i - 1].len() + parts[i].len()];
                parts.remove(i);
            }
            for p in parts {
                match self.ids.get(p).filter(|i| **i as usize >= SPECIAL) {
                    Some(i) => out.push(*i),
                    None => out.extend(p.bytes().map(|b| self.bytes + b as u32)),
                }
            }
        }
        out
    }
}

pub struct Mimic {
    pub pieces: Pieces,
    /// What comes before the recording, between it and the text, and after.
    frame: [Vec<u16>; 3],
    text: Rows,
    backbone: Stack,
    backbone_norm: Norm,
    speller: Stack,
    speller_norm: Norm,
    /// Two rows: to go on, and to stop.
    go: Vec<f32>,
    /// They serve as the table of codes as well.
    heads: Vec<Linear>,
}

fn stack(s: &mut Store, name: &str, layers: usize, p: Precision) -> Result<(Stack, Norm)> {
    let norm = |s: &mut Store, at: String| -> Result<Norm> {
        let mut get = |part: &str| {
            let name = format!("{at}.{part}");
            s.floats(&name, HIDDEN, |r| r.get(&name, HIDDEN))
        };
        Ok(Norm::Layer { w: get("weight")?, b: get("bias")? })
    };
    let matrix = |s: &mut Store, at: String, outputs: usize, inputs: usize| -> Result<(Linear, Vec<f32>)> {
        let (w, b) = (format!("{at}.weight"), format!("{at}.bias"));
        Ok((
            s.linear(&w, (outputs, inputs), p, |r| r.get(&w, outputs * inputs))?,
            s.floats(&b, outputs, |r| r.get(&b, outputs))?,
        ))
    };
    let mut all = Vec::new();
    for i in 0..layers {
        let l = format!("{name}.h.{i}");
        let (qkv, a) = matrix(s, format!("{l}.attn.c_attn"), 3 * HIDDEN, HIDDEN)?;
        let (out, b) = matrix(s, format!("{l}.attn.c_proj"), HIDDEN, HIDDEN)?;
        let (up, c) = matrix(s, format!("{l}.mlp.fc_in"), 4 * HIDDEN, HIDDEN)?;
        let (down, d) = matrix(s, format!("{l}.mlp.fc_out"), HIDDEN, 4 * HIDDEN)?;
        all.push(Layer {
            norm1: norm(s, format!("{l}.ln_1"))?,
            qkv,
            qk_norm: None,
            out,
            norm2: norm(s, format!("{l}.ln_2"))?,
            ffn: Ffn::Gelu { up, down },
            bias: Some([a, b, c, d]),
        });
    }
    let stack = Stack {
        layers: all,
        hidden: HIDDEN,
        heads: 12,
        kv_heads: 12,
        head_dim: 64,
        rope: Rope::Pairs(10_000.0),
        window: usize::MAX,
    };
    Ok((stack, norm(s, format!("{name}.ln_f"))?))
}

impl Mimic {
    /// Make the packed file from the published weights, as safetensors, and the
    /// list of pieces with the numbers of those around the recording and text.
    pub fn pack(weights: &Path, pieces: &str, frame: [Vec<u16>; 3], meta: serde_json::Value, to: &Path) -> Result<()> {
        let mut s = Store::from_raw(Raw::open(&[("", weights)])?, meta);
        Self::load(&mut s, Some((pieces, frame)))?;
        s.save(to)
    }

    pub fn open(path: &Path) -> Result<Self> {
        Self::load(&mut Store::open(path)?, None)
    }

    fn load(s: &mut Store, given: Option<(&str, [Vec<u16>; 3])>) -> Result<Self> {
        let missing = || err("the model file is not complete");
        let (list, parts) = given.unzip();
        let list = s.bytes("pieces", || list.map_or_else(missing, |l| Ok(Bytes::from_slice(l.as_bytes()))))?;
        let Ok(list) = std::str::from_utf8(list.as_slice()) else { return err("the list of pieces is not text") };
        let pieces = Pieces::new(list)?;
        let mut frame: [Vec<u16>; 3] = Default::default();
        for (i, f) in frame.iter_mut().enumerate() {
            *f = s
                .bytes(&format!("frame.{i}"), || parts.as_ref().map_or_else(missing, |p| Ok(Bytes::from_slice(&p[i]))))?
                .as_slice::<u16>()
                .to_vec();
            if f.iter().any(|i| *i as usize >= VOCAB) {
                return err("the model file is not usable");
            }
        }
        const TEXT: &str = "transformer.wte.weight";
        let text = s.rows("text", (VOCAB, HIDDEN), true, |r| r.get(TEXT, VOCAB * HIDDEN))?;
        let (backbone, backbone_norm) = stack(s, "transformer", 12, Precision::I4)?;
        // It runs 17 times per frame from the cache: fewer bits gain little.
        let (speller, speller_norm) = stack(s, "local_transformer", 1, Precision::I8)?;
        let go = s.floats("go", 2 * HIDDEN, |r| {
            let all = r.get("text_lm_head.weight", VOCAB * HIDDEN)?;
            Ok([SPOKEN, AUDIO_END].iter().flat_map(|i| &all[*i as usize * HIDDEN..][..HIDDEN]).copied().collect())
        })?;
        let heads = (0..CODEBOOKS)
            .map(|i| {
                let name = format!("audio_lm_heads.{i}.weight");
                s.linear(&name, (CODEBOOK_SIZE, HIDDEN), Precision::I4, |r| r.get(&name, CODEBOOK_SIZE * HIDDEN))
            })
            .collect::<Result<_>>()?;
        Ok(Self { pieces, frame, text, backbone, backbone_norm, speller, speller_norm, go, heads })
    }

    /// Prepare to say `text`, in the normal form NFKC, like `reference`.
    pub fn start(&self, text: &str, reference: &[Frame], sampling: Sampling, max_frames: usize, seed: u64) -> Talk {
        let [before, between, after] = &self.frame;
        let text = self.pieces.split(text);
        let n = before.len() + reference.len() + between.len() + text.len() + after.len() + 3;
        let mut pending = vec![0f32; n * HIDDEN];
        let sign = |id: u32| [(id, None)];
        let all = (before.iter().map(|i| (*i as u32, None)))
            .chain(sign(AUDIO_START))
            .chain(reference.iter().map(|f| (HEARD, Some(f))))
            .chain(sign(AUDIO_END))
            .chain(between.iter().map(|i| (*i as u32, None)))
            .chain(text.iter().map(|i| (*i, None)))
            .chain(after.iter().map(|i| (*i as u32, None)))
            .chain(sign(AUDIO_START));
        pending.chunks_mut(HIDDEN).zip(all).for_each(|(y, (id, f))| self.embed(y, id, f));
        Talk {
            cache: self.backbone.cache(n + max_frames, 0),
            local: self.speller.cache(SPELL, 0),
            pending,
            pos: 0,
            hidden: vec![0.0; HIDDEN],
            sampler: Sampler::new(sampling, seed),
            frames: Vec::with_capacity(max_frames),
            max_frames,
            stopped: false,
        }
    }

    /// Add one row of the prompt or of the speech.
    fn embed(&self, y: &mut [f32], id: u32, frame: Option<&Frame>) {
        self.text.add(y, id as usize);
        for (head, code) in self.heads.iter().zip(frame.into_iter().flatten()) {
            head.add_row(y, *code as usize % CODEBOOK_SIZE);
        }
    }

    /// Generate one more frame for each of those that are not finished.
    pub fn step(&self, pool: &Pool, batch: &mut [Talk]) {
        let mut live: Vec<&mut Talk> = batch.iter_mut().filter(|t| !t.finished()).collect();
        let (mut x, mut slots) = (Vec::new(), Vec::new());
        for (cache, t) in live.iter_mut().enumerate() {
            let n = t.pending.len() / HIDDEN;
            slots.extend((t.pos..t.pos + n).map(|pos| Slot { cache, pos }));
            x.append(&mut t.pending);
            t.pos += n;
        }
        if slots.is_empty() {
            return;
        }
        {
            let ends: Vec<usize> = live.iter().map(|t| t.pos).collect();
            let mut caches: Vec<&mut Cache> = live.iter_mut().map(|t| &mut t.cache).collect();
            self.backbone.forward(pool, &mut x, &slots, &mut caches, |r| slots[r].pos + 1 == ends[slots[r].cache]);
        }
        for (x, s) in x.chunks(HIDDEN).zip(&slots) {
            let t = &mut live[s.cache];
            if s.pos + 1 == t.pos {
                self.backbone_norm.apply(&mut t.hidden, x);
            }
        }

        let mut normed = vec![0f32; live.len() * HIDDEN];
        let spell = |x: &mut [f32], live: &mut [&mut Talk], pos: usize, normed: &mut [f32]| {
            let slots: Vec<Slot> = (0..live.len()).map(|cache| Slot { cache, pos }).collect();
            let mut caches: Vec<&mut Cache> = live.iter_mut().map(|t| &mut t.local).collect();
            self.speller.forward(pool, x, &slots, &mut caches, |_| true);
            normed.chunks_mut(HIDDEN).zip(x.chunks(HIDDEN)).for_each(|(y, x)| self.speller_norm.apply(y, x));
        };
        let mut x: Vec<f32> = live.iter().flat_map(|t| &t.hidden).copied().collect();
        spell(&mut x, &mut live, 0, &mut normed);
        for (t, x) in live.iter_mut().zip(normed.chunks(HIDDEN)) {
            let score = |row: &[f32]| row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
            let (go, stop) = self.go.split_at(HIDDEN);
            t.stopped = score(stop) > score(go);
            if t.stopped {
                // It may have to wait for its sound for a while.
                t.cache.free();
            }
        }
        live.retain(|t| !t.stopped);
        let n = live.len();
        if n == 0 {
            return;
        }
        let mut frames = vec![[0u16; CODEBOOKS]; n];
        let mut logits = vec![0f32; n * CODEBOOK_SIZE];
        x.truncate(n * HIDDEN);
        normed.truncate(n * HIDDEN);
        for book in 0..CODEBOOKS {
            x.fill(0.0);
            for (x, f) in x.chunks_mut(HIDDEN).zip(&frames) {
                match book.checked_sub(1) {
                    None => self.text.add(x, SPOKEN as usize),
                    Some(last) => self.heads[last].add_row(x, f[last] as usize),
                }
            }
            spell(&mut x, &mut live, book + 1, &mut normed);
            self.heads[book].forward(pool, &normed, &mut logits);
            let (ts, fs, ls) = (Shared2::new(&mut live), Shared2::new(&mut frames), Shared2::new(&mut logits));
            rows(pool, n, 12_000, |i| {
                // SAFETY: each is handled by one task.
                let (t, f, l) = unsafe {
                    (&mut ts.slice(i, 1)[0], &mut fs.slice(i, 1)[0], ls.slice(i * CODEBOOK_SIZE, CODEBOOK_SIZE))
                };
                f[book] = t.sampler.sample(book, l);
            });
        }
        for (t, f) in live.into_iter().zip(&frames) {
            t.frames.push(*f);
            if t.finished() {
                t.cache.free();
            } else {
                t.pending = vec![0.0; HIDDEN];
                self.embed(&mut t.pending, SPOKEN, Some(f));
            }
        }
    }
}

/// A piece of text being said.
pub struct Talk {
    cache: Cache,
    local: Cache,
    /// Rows the backbone has not seen.
    pending: Vec<f32>,
    pos: usize,
    hidden: Vec<f32>,
    sampler: Sampler,
    pub frames: Vec<Frame>,
    max_frames: usize,
    /// The network said it was done, as opposed to running into the limit.
    pub stopped: bool,
}

impl Talk {
    pub fn finished(&self) -> bool {
        self.stopped || self.frames.len() >= self.max_frames
    }
}
