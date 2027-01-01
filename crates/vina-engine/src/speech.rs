//! The speech network: a 12-layer language backbone that advances one audio
//! frame (80 ms) per step, and a one-layer acoustic decoder that spells out
//! the 16 codes of that frame.

use crate::codec::{CODEBOOKS, CODEBOOK_SIZE};
use crate::linear::{Linear, Precision};
use crate::math::argmax;
use crate::net::{rows, Cache, Ffn, Layer, Norm, Rope, Slot, Stack};
use crate::pool::{Pool, Shared2};
use crate::sample::{Sampler, Sampling};
use crate::store::{Raw, Result, Rows, Store};

pub const HIDDEN: usize = 768;
pub const SPEAKER_DIM: usize = 192;
const TEXT_VOCAB: usize = 419;
const EPS: f32 = 1e-6;

const PROMPT_START: u32 = 3;
const PROMPT_END: u32 = 4;
const SPEECH_START: u32 = 5;
const SPEECH_END: usize = 6;
const REFERENCE: u32 = 7;
const STYLE: u32 = 16;
pub type Frame = [u16; CODEBOOKS];

/// What the model imitates: a speaker embedding and a few seconds of codes.
#[derive(Clone, Debug, PartialEq)]
pub struct Voice {
    pub speaker: Vec<f32>,
    pub reference: Vec<Frame>,
    /// Added to what the network makes of the speaker: a mood. May be empty.
    pub lean: Vec<f32>,
}

pub struct SpeechModel {
    text: Rows,
    /// The table of codes; with 4 bits the heads, which are the same numbers,
    /// serve as that as well.
    audio: Option<Rows>,
    slots: Vec<f32>,
    speaker_w: Vec<f32>,
    speaker_b: Vec<f32>,
    speaker_norm: Norm,
    backbone: Stack,
    backbone_norm: Norm,
    acoustic: Stack,
    acoustic_norm: Norm,
    stop_head: Linear,
    heads: Vec<Linear>,
}

fn gated(s: &mut Store, name: &str, width: usize, p: Precision, gate: String, up: String, down: String) -> Result<Ffn> {
    Ok(Ffn::Gated {
        gate_up: s.linear(&format!("{name}.gate_up"), (2 * width, HIDDEN), p, |r| {
            let mut w = r.get(&gate, width * HIDDEN)?;
            w.extend(r.get(&up, width * HIDDEN)?);
            Ok(w)
        })?,
        down: s.linear(&format!("{name}.down"), (HIDDEN, width), p, |r| r.get(&down, width * HIDDEN))?,
    })
}

impl SpeechModel {
    pub fn load(s: &mut Store, p: Precision) -> Result<Self> {
        fn floats(s: &mut Store, name: &str, len: usize) -> Result<Vec<f32>> {
            s.floats(name, len, |r| r.get(name, len))
        }
        fn rms(s: &mut Store, name: String, len: usize) -> Result<Norm> {
            Ok(Norm::Rms { w: floats(s, &name, len)?, eps: EPS })
        }
        // The acoustic decoder runs 16 times per frame from the cache: fewer bits
        // would gain little there, and it suffers from them more than the rest.
        let fine = if p == Precision::I4 { Precision::I8 } else { p };
        let audio_weight = |i: usize| format!("tts.audio_embeddings.{i}.weight");
        let small = p == Precision::I4;
        let text = s.rows("tts.text", (TEXT_VOCAB, HIDDEN), small, |r| {
            r.get("tts.text_embeddings.weight", TEXT_VOCAB * HIDDEN)
        })?;
        let audio = if small {
            None
        } else {
            Some(s.rows("tts.audio", (CODEBOOKS * CODEBOOK_SIZE, HIDDEN), false, |r| {
                let mut out = Vec::new();
                for i in 0..CODEBOOKS {
                    out.extend(r.get(&audio_weight(i), CODEBOOK_SIZE * HIDDEN)?);
                }
                Ok(out)
            })?)
        };

        let mut layers = Vec::new();
        for i in 0..12 {
            let l = format!("tts.semantic_backbone.layers.{i}");
            let a = format!("{l}.self_attn");
            layers.push(Layer {
                norm1: rms(s, format!("{l}.input_layernorm.weight"), HIDDEN)?,
                qkv: s.linear(&format!("{l}.qkv"), (768 + 256 + 256, HIDDEN), p, |r: &Raw| {
                    let mut w = r.get(&format!("{a}.q_proj.weight"), 768 * HIDDEN)?;
                    w.extend(r.get(&format!("{a}.k_proj.weight"), 256 * HIDDEN)?);
                    w.extend(r.get(&format!("{a}.v_proj.weight"), 256 * HIDDEN)?);
                    Ok(w)
                })?,
                qk_norm: Some((
                    floats(s, &format!("{a}.q_norm.weight"), 64)?,
                    floats(s, &format!("{a}.k_norm.weight"), 64)?,
                )),
                out: s.linear(&format!("{l}.out"), (HIDDEN, HIDDEN), p, |r| {
                    r.get(&format!("{a}.o_proj.weight"), HIDDEN * HIDDEN)
                })?,
                norm2: rms(s, format!("{l}.post_attention_layernorm.weight"), HIDDEN)?,
                ffn: gated(
                    s,
                    &l,
                    3072,
                    p,
                    format!("{l}.mlp.gate_proj.weight"),
                    format!("{l}.mlp.up_proj.weight"),
                    format!("{l}.mlp.down_proj.weight"),
                )?,
                bias: None,
            });
        }
        let backbone = Stack {
            layers,
            hidden: HIDDEN,
            heads: 12,
            kv_heads: 4,
            head_dim: 64,
            rope: Rope::Halves(10_000.0),
            window: usize::MAX,
        };

        let l = "tts.acoustic_decoder.layers.0";
        let layer = Layer {
            norm1: rms(s, format!("{l}.norm1.weight"), HIDDEN)?,
            qkv: s.linear(&format!("{l}.qkv"), (3 * HIDDEN, HIDDEN), fine, |r| {
                r.get(&format!("{l}.attn.qkv.weight"), 3 * HIDDEN * HIDDEN)
            })?,
            qk_norm: Some((
                floats(s, &format!("{l}.attn.q_norm.weight"), 96)?,
                floats(s, &format!("{l}.attn.k_norm.weight"), 96)?,
            )),
            out: s.linear(&format!("{l}.out"), (HIDDEN, HIDDEN), fine, |r| {
                r.get(&format!("{l}.attn.o_proj.weight"), HIDDEN * HIDDEN)
            })?,
            norm2: rms(s, format!("{l}.norm2.weight"), HIDDEN)?,
            ffn: gated(
                s,
                l,
                2048,
                fine,
                format!("{l}.ff_gate.weight"),
                format!("{l}.ff_up.weight"),
                format!("{l}.ff_down.weight"),
            )?,
            bias: None,
        };
        let acoustic = Stack {
            layers: vec![layer],
            hidden: HIDDEN,
            heads: 8,
            kv_heads: 8,
            head_dim: 96,
            rope: Rope::None,
            window: usize::MAX,
        };

        let heads = (0..CODEBOOKS)
            .map(|i| {
                s.linear(&format!("tts.heads.{i}"), (CODEBOOK_SIZE, HIDDEN), p, |r| {
                    r.get(&audio_weight(i), CODEBOOK_SIZE * HIDDEN)
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            text,
            audio,
            slots: floats(s, "tts.acoustic_decoder.slot_pos_emb.weight", (CODEBOOKS + 1) * HIDDEN)?,
            speaker_w: floats(s, "tts.xvec_proj.0.weight", HIDDEN * SPEAKER_DIM)?,
            speaker_b: floats(s, "tts.xvec_proj.0.bias", HIDDEN)?,
            speaker_norm: Norm::Layer {
                w: floats(s, "tts.xvec_proj.1.weight", HIDDEN)?,
                b: floats(s, "tts.xvec_proj.1.bias", HIDDEN)?,
            },
            backbone,
            backbone_norm: rms(s, "tts.semantic_backbone.norm.weight".into(), HIDDEN)?,
            acoustic,
            acoustic_norm: rms(s, "tts.acoustic_decoder.norm.weight".into(), HIDDEN)?,
            stop_head: s.linear("tts.stop_head", (TEXT_VOCAB, HIDDEN), fine, |r| {
                r.get("tts.text_embeddings.weight", TEXT_VOCAB * HIDDEN)
            })?,
            heads,
        })
    }

    fn add_text(&self, y: &mut [f32], id: u32) {
        self.text.add(y, id as usize);
    }

    fn add_code(&self, y: &mut [f32], book: usize, code: u16) {
        let code = code as usize % CODEBOOK_SIZE;
        match &self.audio {
            Some(table) => table.add(y, book * CODEBOOK_SIZE + code),
            None => self.heads[book].add_row(y, code),
        }
    }

    /// Embed one row of the prompt or of the generated speech.
    fn embed(&self, y: &mut [f32], text: u32, frame: Option<&Frame>, speaker: &[f32]) {
        y.copy_from_slice(speaker);
        self.add_text(y, text);
        for (book, code) in frame.into_iter().flatten().enumerate() {
            self.add_code(y, book, *code);
        }
    }

    fn speaker_vector(&self, voice: &Voice) -> Vec<f32> {
        let x: Vec<f32> = self
            .speaker_w
            .chunks(SPEAKER_DIM)
            .zip(&self.speaker_b)
            .map(|(w, b)| w.iter().zip(&voice.speaker).map(|(w, v)| w * v).sum::<f32>() + b)
            .collect();
        let mut y = vec![0f32; HIDDEN];
        self.speaker_norm.apply(&mut y, &x);
        y.iter_mut().zip(&voice.lean).for_each(|(y, l)| *y += l);
        y
    }

    /// Prepare an utterance: `ids` are the phoneme tokens.
    pub fn start(&self, ids: &[u32], voice: &Voice, sampling: Sampling, max_frames: usize, seed: u64) -> Utterance {
        let speaker = self.speaker_vector(voice);
        let text: Vec<u32> = [STYLE, PROMPT_START].into_iter().chain(ids.iter().copied()).chain([PROMPT_END]).collect();
        let n = text.len() + voice.reference.len();
        let mut pending = vec![0f32; n * HIDDEN];
        let (a, b) = pending.split_at_mut(text.len() * HIDDEN);
        a.chunks_mut(HIDDEN).zip(&text).for_each(|(y, id)| self.embed(y, *id, None, &speaker));
        b.chunks_mut(HIDDEN).zip(&voice.reference).for_each(|(y, f)| self.embed(y, REFERENCE, Some(f), &speaker));
        Utterance {
            cache: self.backbone.cache(n + max_frames, 0),
            local: self.acoustic.cache(CODEBOOKS + 1, 0),
            pending,
            pos: 0,
            hidden: vec![0.0; HIDDEN],
            speaker,
            sampler: Sampler::new(sampling, seed),
            frames: Vec::with_capacity(max_frames),
            max_frames,
            stopped: false,
        }
    }

    /// Generate one more frame for every unfinished utterance. Utterances in
    /// any state can share a step. Of the prompts of new ones, `prompt_rows`
    /// rows are read, first come first served: a whole prompt costs as much as
    /// several frames, and those who listen already should not wait for it.
    pub fn step(&self, pool: &Pool, batch: &mut [&mut Utterance], prompt_rows: usize) {
        let mut live: Vec<&mut Utterance> = batch.iter_mut().filter(|u| !u.finished()).map(|u| &mut **u).collect();
        if live.is_empty() {
            return;
        }
        // ---- backbone: one row per utterance, or its whole prompt
        let mut slots = Vec::new();
        let mut x = Vec::new();
        let mut budget = prompt_rows;
        for (i, u) in live.iter_mut().enumerate() {
            let left = u.pending.len() / HIDDEN;
            let now = if u.frames.is_empty() { left.min(budget) } else { left };
            if u.frames.is_empty() {
                budget -= now;
            }
            slots.extend((0..now).map(|k| Slot { cache: i, pos: u.pos + k }));
            u.pos += now;
            x.extend(u.pending.drain(..now * HIDDEN));
        }
        if slots.is_empty() {
            return;
        }
        {
            let ends: Vec<usize> = live.iter().map(|u| u.pos).collect();
            let mut caches: Vec<&mut Cache> = live.iter_mut().map(|u| &mut u.cache).collect();
            let last = |r: usize| slots[r].pos + 1 == ends[slots[r].cache];
            self.backbone.forward(pool, &mut x, &slots, &mut caches, last);
        }
        for (r, s) in slots.iter().enumerate() {
            let u = &mut live[s.cache];
            if s.pos + 1 == u.pos {
                self.backbone_norm.apply(&mut u.hidden, &x[r * HIDDEN..][..HIDDEN]);
            }
        }

        // ---- acoustic decoder: two conditioning tokens, then 15 single steps
        live.retain(|u| u.pending.is_empty());
        let n = live.len();
        if n == 0 {
            return;
        }
        let mut logits = vec![0f32; n * CODEBOOK_SIZE];
        let mut normed = vec![0f32; n * HIDDEN];
        let mut stop = vec![0f32; n * TEXT_VOCAB];
        let mut frames = vec![[0u16; CODEBOOKS]; n];
        for book in 0..CODEBOOKS {
            let first = book == 0;
            let per = if first { 2 } else { 1 };
            let mut x = vec![0f32; n * per * HIDDEN];
            let mut slots = Vec::with_capacity(n * per);
            for (i, x) in x.chunks_mut(per * HIDDEN).enumerate() {
                if first {
                    let (a, b) = x.split_at_mut(HIDDEN);
                    a.copy_from_slice(&live[i].hidden);
                    self.add_text(b, SPEECH_START);
                    slots.extend([Slot { cache: i, pos: 0 }, Slot { cache: i, pos: 1 }]);
                } else {
                    self.add_code(x, book - 1, frames[i][book - 1]);
                    slots.push(Slot { cache: i, pos: book + 1 });
                }
            }
            for (x, s) in x.chunks_mut(HIDDEN).zip(&slots) {
                x.iter_mut().zip(&self.slots[s.pos * HIDDEN..]).for_each(|(x, p)| *x += p);
            }
            {
                let mut caches: Vec<&mut Cache> = live.iter_mut().map(|u| &mut u.local).collect();
                self.acoustic.forward(pool, &mut x, &slots, &mut caches, |_| true);
            }
            if first {
                normed
                    .chunks_mut(HIDDEN)
                    .zip(x.chunks(2 * HIDDEN))
                    .for_each(|(y, x)| self.acoustic_norm.apply(y, &x[..HIDDEN]));
                self.stop_head.forward(pool, &normed, &mut stop);
            }
            normed
                .chunks_mut(HIDDEN)
                .zip(x.chunks(per * HIDDEN))
                .for_each(|(y, x)| self.acoustic_norm.apply(y, &x[(per - 1) * HIDDEN..]));
            self.heads[book].forward(pool, &normed, &mut logits);
            let (us, fs, ls) = (Shared2::new(&mut live), Shared2::new(&mut frames), Shared2::new(&mut logits));
            rows(pool, n, 12_000, |i| {
                // SAFETY: one utterance per task.
                let (u, f, l) = unsafe {
                    (&mut us.slice(i, 1)[0], &mut fs.slice(i, 1)[0], ls.slice(i * CODEBOOK_SIZE, CODEBOOK_SIZE))
                };
                f[book] = u.sampler.sample(book, l);
            });
        }
        for (i, u) in live.into_iter().enumerate() {
            u.frames.push(frames[i]);
            u.stopped = argmax(&stop[i * TEXT_VOCAB..][..TEXT_VOCAB]) == SPEECH_END;
            if !u.finished() {
                u.pending = vec![0.0; HIDDEN];
                self.embed(&mut u.pending, SPEECH_START, Some(&frames[i]), &u.speaker);
            } else {
                // It may have to wait for its sound for a while.
                u.cache.free();
            }
        }
    }

    /// Final hidden states of a prompt, for comparison with the reference
    /// implementation.
    pub fn prompt_states(&self, pool: &Pool, u: &mut Utterance) -> Vec<f32> {
        let n = u.pending.len() / HIDDEN;
        let mut x = u.pending.clone();
        let slots: Vec<Slot> = (0..n).map(|pos| Slot { cache: 0, pos }).collect();
        self.backbone.forward(pool, &mut x, &slots, &mut [&mut u.cache], |_| true);
        let mut y = vec![0f32; x.len()];
        y.chunks_mut(HIDDEN).zip(x.chunks(HIDDEN)).for_each(|(y, x)| self.backbone_norm.apply(y, x));
        y
    }
}

/// One chunk of text being spoken.
pub struct Utterance {
    cache: Cache,
    local: Cache,
    /// Embedded rows not yet seen by the backbone.
    pending: Vec<f32>,
    pos: usize,
    hidden: Vec<f32>,
    speaker: Vec<f32>,
    sampler: Sampler,
    pub frames: Vec<Frame>,
    pub max_frames: usize,
    /// The model said it was done (as opposed to running into `max_frames`).
    pub stopped: bool,
}

impl Utterance {
    /// Its prompt has been read and there is a first frame.
    pub fn started(&self) -> bool {
        !self.frames.is_empty() || self.stopped
    }

    pub fn finished(&self) -> bool {
        self.stopped || self.frames.len() >= self.max_frames
    }
}
