//! Supertonic 3: speech in 31 languages from written characters, without a
//! dictionary. The weights come from a file made by `tools/langs/pack.py`.
//!
//! Four networks run after each other. One says how long the sentence takes,
//! one reads the characters, one turns noise into the 144 numbers that
//! describe 70 ms of sound in a few steps (flow matching), and one makes
//! samples of 44.1 kHz of them.
//!
//! All arrays are `time x channels`. Work is cut into short stretches of time
//! that each go through a whole block on one core, so they stay in its cache.

use std::path::Path;

use crate::linear::{Linear, Precision};
use crate::math::{axpy, dot, gelu, layer_norm, softmax};
use crate::pool::{Pool, Shared2};
use crate::sample::Rng;
use crate::simd::{multiversion, V8};
use crate::store::{err, Result, Rows, Store};

pub const SAMPLE_RATE: usize = 44_100;
/// Samples per frame of the vocoder, and its frames per step of the latent.
const HOP: usize = 512;
const SQUEEZE: usize = 6;
/// Samples per latent frame.
pub const FRAME: usize = HOP * SQUEEZE;
/// Numbers per latent frame.
pub const LATENT: usize = CHANNELS * SQUEEZE;
const CHANNELS: usize = 24;
/// Longest text and speech in one go. The network was not trained on more.
pub const MAX_CHARACTERS: usize = 1000;
const MAX_FRAMES: usize = 60 * SAMPLE_RATE / FRAME;

const CHARACTERS: usize = 8322;
/// Vectors that describe a voice, to the text and sound networks.
const STYLE: usize = 50;
const TEXT: usize = 256;
const WIDTH: usize = 512;
const TIME: usize = 64;
/// How much the text and voice pull against what would be said without.
const GUIDANCE: f32 = 3.0;
const EPS: f32 = 1e-6;
/// Rows that one core takes through a block at a time.
const ROWS: usize = 24;

/// Loads parts whose names start with `at`.
struct Load<'a> {
    store: &'a mut Store,
    pool: &'a Pool,
    precision: Precision,
    at: String,
}

impl Load<'_> {
    fn inside(&mut self, at: impl std::fmt::Display) -> Load<'_> {
        Load { store: self.store, pool: self.pool, precision: self.precision, at: format!("{}{at}", self.at) }
    }
    fn numbers(&mut self, name: &str, len: usize) -> Result<Vec<f32>> {
        self.store.numbers(&format!("{}{name}", self.at), len)
    }
    fn matrix(&mut self, name: &str, outputs: usize, inputs: usize) -> Result<Linear> {
        self.store.grouped(self.pool, &format!("{}{name}.weight", self.at), (outputs, inputs), self.precision)
    }
    /// Products with 8-bit numbers are heard in the first and last layers of a
    /// network, so those are computed more exactly. They are small.
    fn exact(&mut self) -> Load<'_> {
        let mut l = self.inside("");
        if l.precision == Precision::I8 {
            l.precision = Precision::F16;
        }
        l
    }
    /// With a bias.
    fn dense(&mut self, name: &str, outputs: usize, inputs: usize) -> Result<Dense> {
        Ok(Dense { w: self.matrix(name, outputs, inputs)?, b: self.numbers(&format!("{name}.bias"), outputs)? })
    }
    fn norm(&mut self, name: &str, width: usize) -> Result<Norm> {
        let mut part = |p: &str| self.numbers(&format!("{name}.norm.{p}"), width);
        Ok(Norm { w: part("weight")?, b: part("bias")? })
    }
}

struct Dense {
    w: Linear,
    b: Vec<f32>,
}

impl Dense {
    fn run(&self, pool: &Pool, x: &[f32]) -> Vec<f32> {
        let mut y = matrix(pool, &self.w, x);
        add_bias(&mut y, &self.b);
        y
    }
}

fn matrix(pool: &Pool, w: &Linear, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0f32; x.len() / w.inputs * w.outputs];
    w.forward(pool, x, &mut y);
    y
}

fn add_bias(y: &mut [f32], b: &[f32]) {
    y.chunks_exact_mut(b.len()).for_each(|y| y.iter_mut().zip(b).for_each(|(y, b)| *y += b));
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Norm {
    /// `x = norm(x + y)`
    fn after(&self, x: &mut [f32], y: &[f32]) {
        let mut row = vec![0f32; self.w.len()];
        for (x, y) in x.chunks_exact_mut(row.len()).zip(y.chunks_exact(self.w.len())) {
            row.iter_mut().zip(x.iter().zip(y)).for_each(|(r, (x, y))| *r = x + y);
            layer_norm(x, &row, &self.w, &self.b, EPS);
        }
    }
}

#[inline(always)]
unsafe fn taps_imp<V: V8>(y: &mut [f32], b: &[f32], w: &[f32], x: &[&[f32]]) {
    let n = y.len();
    assert!(b.len() == n && w.len() == n * x.len() && x.iter().all(|x| x.len() == n) && n % 8 == 0);
    for i in (0..n).step_by(8) {
        let mut s = V::load(b.as_ptr().add(i));
        for (k, x) in x.iter().enumerate() {
            s = V::load(x.as_ptr().add(i)).mul_add(V::load(w.as_ptr().add(k * n + i)), s);
        }
        s.store(y.as_mut_ptr().add(i));
    }
}
multiversion! {
    /// `y = b + sum of w[k] * x[k]`, number by number.
    fn taps(y: &mut [f32], b: &[f32], w: &[f32], x: &[&[f32]]) = taps_imp;
}

/// A ConvNeXt block: a look at neighbours in time channel by channel, then a
/// small network for every moment on its own.
struct Conv {
    /// `taps x width`
    w: Vec<f32>,
    b: Vec<f32>,
    taps: usize,
    dilation: usize,
    /// Only looks back.
    causal: bool,
    norm: Norm,
    up: Dense,
    down: Dense,
}

impl Conv {
    fn load(mut l: Load, sizes: (usize, usize), taps: usize, dilation: usize, causal: bool) -> Result<Self> {
        let ((width, hidden), net) = (sizes, if causal { "dwconv.net" } else { "dwconv" });
        Ok(Self {
            w: l.numbers(&format!("{net}.weight"), taps * width)?,
            b: l.numbers(&format!("{net}.bias"), width)?,
            taps,
            dilation,
            causal,
            norm: l.norm("norm", width)?,
            up: l.dense("pwconv1", hidden, width)?,
            down: l.dense("pwconv2", width, hidden)?,
        })
    }

    /// `x` holds `batch` recordings of the same length after each other.
    fn run(&self, pool: &Pool, x: &mut Vec<f32>, batch: usize) {
        let width = self.b.len();
        let (all, n) = (x.len() / width, x.len() / width / batch);
        let mut out = x.clone();
        let (from, to) = (&*x, Shared2::new(&mut out));
        let back = if self.causal { self.taps - 1 } else { self.taps / 2 };
        pool.run(all.div_ceil(ROWS), |part| {
            let rows = part * ROWS..all.min((part + 1) * ROWS);
            let mut h = vec![0f32; rows.len() * width];
            let mut seen = vec![0f32; width];
            let mut near: Vec<&[f32]> = Vec::with_capacity(self.taps);
            for (h, t) in h.chunks_exact_mut(width).zip(rows.clone()) {
                let (first, t) = (t / n * n, t % n);
                near.clear();
                near.extend((0..self.taps).map(|k| {
                    let at = first + (t + k * self.dilation).saturating_sub(back * self.dilation).min(n - 1);
                    &from[at * width..][..width]
                }));
                taps(&mut seen, &self.b, &self.w, &near);
                layer_norm(h, &seen, &self.norm.w, &self.norm.b, EPS);
            }
            // The pool is busy with these stretches, so this stays on this core.
            let mut wide = self.up.run(pool, &h);
            gelu(&mut wide);
            let y = self.down.run(pool, &wide);
            // SAFETY: stretches do not overlap.
            axpy(unsafe { to.slice(rows.start * width, y.len()) }, 1.0, &y);
        });
        *x = out;
    }
}

/// Attention to what is near, with vectors for distances of up to 4.
struct Relative {
    q: Dense,
    k: Dense,
    v: Dense,
    out: Dense,
    near_k: Vec<f32>,
    near_v: Vec<f32>,
    norm1: Norm,
    up: Dense,
    down: Dense,
    norm2: Norm,
    heads: usize,
}

const NEAR: usize = 4;

impl Relative {
    fn load(mut l: Load, i: usize, width: usize, heads: usize) -> Result<Self> {
        let mut a = l.inside(format!("attn_layers.{i}."));
        let near = (2 * NEAR + 1) * width / heads;
        Ok(Self {
            q: a.dense("conv_q", width, width)?,
            k: a.dense("conv_k", width, width)?,
            v: a.dense("conv_v", width, width)?,
            out: a.dense("conv_o", width, width)?,
            near_k: a.numbers("emb_rel_k", near)?,
            near_v: a.numbers("emb_rel_v", near)?,
            norm1: l.norm(&format!("norm_layers_1.{i}"), width)?,
            up: l.dense(&format!("ffn_layers.{i}.conv_1"), 4 * width, width)?,
            down: l.dense(&format!("ffn_layers.{i}.conv_2"), width, 4 * width)?,
            norm2: l.norm(&format!("norm_layers_2.{i}"), width)?,
            heads,
        })
    }

    fn run(&self, pool: &Pool, x: &mut [f32]) {
        let (q, k, v) = (self.q.run(pool, x), self.k.run(pool, x), self.v.run(pool, x));
        let width = self.q.b.len();
        let (n, d) = (x.len() / width, width / self.heads);
        let mut y = vec![0f32; x.len()];
        let out = Shared2::new(&mut y);
        pool.run(n, |t| {
            // SAFETY: every moment is written by one task.
            let y = unsafe { out.slice(t * width, width) };
            let near = t.saturating_sub(NEAR)..n.min(t + NEAR + 1);
            let mut score = vec![0f32; n];
            for h in 0..self.heads {
                let part = |x: &'_ [f32], t: usize| -> std::ops::Range<usize> {
                    debug_assert!(x.len() >= (t + 1) * width);
                    t * width + h * d..t * width + h * d + d
                };
                let q = &q[part(&q, t)];
                for (s, score) in score.iter_mut().enumerate() {
                    *score = dot(q, &k[part(&k, s)]);
                }
                for s in near.clone() {
                    score[s] += dot(q, &self.near_k[(s + NEAR - t) * d..][..d]);
                }
                let scale = 1.0 / (d as f32).sqrt();
                score.iter_mut().for_each(|s| *s *= scale);
                softmax(&mut score);
                let y = &mut y[h * d..][..d];
                for (s, a) in score.iter().enumerate() {
                    axpy(y, *a, &v[part(&v, s)]);
                }
                for s in near.clone() {
                    axpy(y, score[s], &self.near_v[(s + NEAR - t) * d..][..d]);
                }
            }
        });
        self.norm1.after(x, &self.out.run(pool, &y));
        let mut h = self.up.run(pool, x);
        h.iter_mut().for_each(|v| *v = v.max(0.0));
        self.norm2.after(x, &self.down.run(pool, &h));
    }
}

/// Keys and values of `heads` heads, ready to be asked.
struct Memory {
    k: Vec<f32>,
    v: Vec<f32>,
    /// Entries.
    n: usize,
}

/// Attention to something else: the text or the voice.
struct Cross {
    q: Dense,
    k: Dense,
    v: Dense,
    out: Dense,
    heads: usize,
}

impl Cross {
    /// `from` is what asks, `to` what is asked, `width` the numbers in between.
    fn load(mut l: Load, from: usize, to: usize, width: usize, heads: usize) -> Result<Self> {
        Ok(Self {
            q: l.dense("W_query.linear", width, from)?,
            k: l.dense("W_key.linear", width, to)?,
            v: l.dense("W_value.linear", width, to)?,
            out: l.dense("out_fc.linear", from, width)?,
            heads,
        })
    }

    /// The voice: 50 keys that belong to the network and the values of a voice.
    fn voice(&self, pool: &Pool, keys: &[f32], values: &[f32]) -> Memory {
        let mut k = self.k.run(pool, keys);
        k.iter_mut().for_each(|v| *v = v.tanh());
        Memory { k, v: self.v.run(pool, values), n: STYLE }
    }

    /// `turn` prepares the questions of a moment.
    fn run(&self, pool: &Pool, x: &[f32], to: &[&Memory], turn: impl Fn(&mut [f32], usize) + Sync) -> Vec<f32> {
        let mut q = self.q.run(pool, x);
        let width = self.q.b.len();
        let (all, d) = (q.len() / width, width / self.heads);
        let n = all / to.len();
        let mut y = vec![0f32; q.len()];
        let (out, ask) = (Shared2::new(&mut y), Shared2::new(&mut q));
        pool.run(all, |t| {
            let m = to[t / n];
            // SAFETY: every moment is used by one task.
            let (y, q) = unsafe { (out.slice(t * width, width), ask.slice(t * width, width)) };
            q.chunks_exact_mut(d).for_each(|q| turn(q, t % n));
            let mut score = vec![0f32; m.n];
            for (h, (y, q)) in y.chunks_exact_mut(d).zip(q.chunks_exact(d)).enumerate() {
                for (s, k) in score.iter_mut().zip(m.k.chunks_exact(width)) {
                    // The networks divide by 16 whatever the width of a head.
                    *s = dot(q, &k[h * d..][..d]) / 16.0;
                }
                softmax(&mut score);
                for (a, v) in score.iter().zip(m.v.chunks_exact(width)) {
                    axpy(y, *a, &v[h * d..][..d]);
                }
            }
        });
        self.out.run(pool, &y)
    }
}

/// Turn the two halves of a vector against each other, further with time.
fn turn(x: &mut [f32], angles: &[(f32, f32)]) {
    let (a, b) = x.split_at_mut(angles.len());
    for ((a, b), (sin, cos)) in a.iter_mut().zip(b).zip(angles) {
        (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
    }
}

fn mish(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v *= (v.max(0.0) + (-v.abs()).exp().ln_1p()).tanh());
}

/// How long a sentence takes.
struct Length {
    table: Rows,
    whole: Vec<f32>,
    conv: Vec<Conv>,
    attention: Vec<Relative>,
    out: Linear,
    first: Dense,
    last: Dense,
    slope: f32,
}

impl Length {
    fn run(&self, pool: &Pool, text: &[u16], voice: &[f32]) -> f32 {
        let mut x = self.whole.clone();
        x.resize((text.len() + 1) * TIME, 0.0);
        x[TIME..].chunks_exact_mut(TIME).zip(text).for_each(|(x, c)| self.table.add(x, *c as usize));
        self.conv.iter().for_each(|c| c.run(pool, &mut x, 1));
        let seen = x.clone();
        self.attention.iter().for_each(|a| a.run(pool, &mut x));
        x.truncate(TIME);
        axpy(&mut x, 1.0, &seen[..TIME]);
        let mut h = matrix(pool, &self.out, &x);
        h.extend(voice);
        let mut h = self.first.run(pool, &h);
        h.iter_mut().filter(|v| **v < 0.0).for_each(|v| *v *= self.slope);
        self.last.run(pool, &h)[0].exp()
    }
}

struct Reader {
    table: Rows,
    conv: Vec<Conv>,
    attention: Vec<Relative>,
    keys: Vec<f32>,
    voice: [Cross; 2],
    norm: Norm,
}

impl Reader {
    fn run(&self, pool: &Pool, text: &[u16], voice: &[f32]) -> Vec<f32> {
        let mut x = vec![0f32; text.len() * TEXT];
        x.chunks_exact_mut(TEXT).zip(text).for_each(|(x, c)| self.table.add(x, *c as usize));
        self.conv.iter().for_each(|c| c.run(pool, &mut x, 1));
        let seen = x.clone();
        self.attention.iter().for_each(|a| a.run(pool, &mut x));
        axpy(&mut x, 1.0, &seen);
        let ask = |a: &Cross, q: &[f32]| a.run(pool, q, &[&a.voice(pool, &self.keys, voice)], |_, _| ());
        let mut h = ask(&self.voice[0], &x);
        axpy(&mut h, 1.0, &x);
        self.norm.after(&mut x, &ask(&self.voice[1], &h));
        x
    }
}

struct Block {
    many: Vec<Conv>,
    time: Dense,
    before: Conv,
    text: Cross,
    text_norm: Norm,
    between: Conv,
    voice: Cross,
    voice_norm: Norm,
}

/// From noise to sound, step by step.
struct Field {
    input: Linear,
    time: [Dense; 2],
    blocks: Vec<Block>,
    last: Vec<Conv>,
    output: Linear,
    theta: Vec<f32>,
    keys: Vec<f32>,
    /// What stands for no text and no voice.
    no_text: Vec<f32>,
    no_keys: Vec<f32>,
    no_values: Vec<f32>,
}

/// What a block remembers of the text and voice during all steps.
struct Known {
    text: [Memory; 2],
    voice: [Memory; 2],
}

impl Field {
    fn angles(&self, n: usize) -> Vec<Vec<(f32, f32)>> {
        (0..n).map(|t| self.theta.iter().map(|w| (t as f32 / n as f32 * w).sin_cos()).collect()).collect()
    }

    fn know(&self, pool: &Pool, text: &[f32], voice: &[f32]) -> Vec<Known> {
        let n = text.len() / TEXT;
        let angles = self.angles(n);
        let read = |b: &Block, x: &[f32], n: usize| {
            let mut k = b.text.k.run(pool, x);
            for (k, a) in k.chunks_exact_mut(WIDTH).zip(&angles) {
                k.chunks_exact_mut(2 * a.len()).for_each(|k| turn(k, a));
            }
            Memory { k, v: b.text.v.run(pool, x), n }
        };
        let known = |b: &Block| Known {
            // Without text every character says the same, so one will do.
            text: [read(b, text, n), read(b, &self.no_text, 1)],
            voice: [b.voice.voice(pool, &self.keys, voice), b.voice.voice(pool, &self.no_keys, &self.no_values)],
        };
        self.blocks.iter().map(known).collect()
    }

    /// The direction to go from `x` at `time` in `0..1`.
    fn run(&self, pool: &Pool, x: &[f32], time: f32, known: &[Known], angles: &[Vec<(f32, f32)>]) -> Vec<f32> {
        let mut t = vec![0f32; TIME];
        for (i, k) in (0..TIME / 2).enumerate() {
            let w = (-(1e4f32.ln()) / (TIME / 2 - 1) as f32 * k as f32).exp();
            (t[i], t[i + TIME / 2]) = (time * 1000.0 * w).sin_cos();
        }
        let mut t = self.time[0].run(pool, &t);
        mish(&mut t);
        let t = self.time[1].run(pool, &t);
        // With text and voice first, then without.
        let mut h = matrix(pool, &self.input, x);
        h.extend_from_within(..);
        for (b, known) in self.blocks.iter().zip(known) {
            b.many.iter().for_each(|c| c.run(pool, &mut h, 2));
            add_bias(&mut h, &b.time.run(pool, &t));
            b.before.run(pool, &mut h, 2);
            let y = b.text.run(pool, &h, &[&known.text[0], &known.text[1]], |q, t| turn(q, &angles[t]));
            b.text_norm.after(&mut h, &y);
            b.between.run(pool, &mut h, 2);
            let y = b.voice.run(pool, &h, &[&known.voice[0], &known.voice[1]], |_, _| ());
            b.voice_norm.after(&mut h, &y);
        }
        self.last.iter().for_each(|c| c.run(pool, &mut h, 2));
        let mut y = matrix(pool, &self.output, &h);
        let (with, without) = y.split_at_mut(x.len());
        with.iter_mut().zip(without).for_each(|(a, b)| *a = (1.0 + GUIDANCE) * *a - GUIDANCE * *b);
        y.truncate(x.len());
        y
    }
}

/// From the latent to samples. Looks back only.
struct Vocoder {
    mean: Vec<f32>,
    deviation: Vec<f32>,
    input: Dense,
    conv: Vec<Conv>,
    scale: Vec<f32>,
    shift: Vec<f32>,
    wide: Dense,
    slope: f32,
    output: Linear,
}

/// Every row together with the `k - 1` before it, the first one repeated.
fn with_past(x: &[f32], width: usize, k: usize, rows: std::ops::Range<usize>) -> Vec<f32> {
    let mut y = Vec::with_capacity(rows.len() * width * k);
    for t in rows {
        (0..k).for_each(|i| y.extend_from_slice(&x[(t + i).saturating_sub(k - 1) * width..][..width]));
    }
    y
}

impl Vocoder {
    fn run(&self, pool: &Pool, latent: &[f32]) -> Vec<f32> {
        let mut x = vec![0f32; latent.len()];
        for (x, l) in x.chunks_exact_mut(LATENT).zip(latent.chunks_exact(LATENT)) {
            for (i, x) in x.iter_mut().enumerate() {
                let c = i % CHANNELS;
                *x = l[c * SQUEEZE + i / CHANNELS] / 0.25 * self.deviation[c] + self.mean[c];
            }
        }
        let n = x.len() / CHANNELS;
        let mut x = self.input.run(pool, &with_past(&x, CHANNELS, 7, 0..n));
        self.conv.iter().for_each(|c| c.run(pool, &mut x, 1));
        for x in x.chunks_exact_mut(WIDTH) {
            x.iter_mut().zip(self.scale.iter().zip(&self.shift)).for_each(|(x, (s, b))| *x = *x * s + b);
        }
        let mut wav = vec![0f32; n * HOP];
        let out = Shared2::new(&mut wav);
        pool.run(n.div_ceil(ROWS), |part| {
            let rows = part * ROWS..n.min((part + 1) * ROWS);
            let mut h = self.wide.run(pool, &with_past(&x, WIDTH, 3, rows.clone()));
            h.iter_mut().for_each(|v| *v = v.max(0.0) + v.min(0.0) * self.slope);
            // SAFETY: stretches do not overlap.
            self.output.forward(pool, &h, unsafe { out.slice(rows.start * HOP, rows.len() * HOP) });
        });
        wav
    }
}

/// How a voice sounds, to the network.
#[derive(Clone)]
pub struct Voice {
    sound: Vec<f32>,
    pace: Vec<f32>,
}

pub struct Flow {
    characters: Vec<u16>,
    voices: Vec<(String, Voice)>,
    length: Length,
    reader: Reader,
    field: Field,
    vocoder: Vocoder,
}

fn convs(l: &mut Load, sizes: (usize, usize), dilations: &[usize]) -> Result<Vec<Conv>> {
    dilations
        .iter()
        .enumerate()
        .map(|(i, d)| Conv::load(l.inside(format!("convnext.{i}.")), sizes, 5, *d, false))
        .collect()
}

impl Flow {
    pub fn open(path: &Path, pool: &Pool, precision: Precision) -> Result<Self> {
        let mut store = Store::open(path)?;
        let characters: Vec<u16> = store.bytes("characters", || err("no table of characters"))?.as_slice().to_vec();
        if characters.len() != 1 << 16 || characters.iter().any(|c| *c != u16::MAX && *c as usize >= CHARACTERS) {
            return err("the table of characters is damaged");
        }
        let names: Vec<String> =
            store.meta["voices"].as_array().into_iter().flatten().filter_map(|v| Some(v.as_str()?.into())).collect();
        let mut voices = Vec::new();
        for name in names {
            let sound = store.halves(&format!("voice.{name}.ttl"), STYLE * TEXT)?;
            voices.push((name.clone(), Voice { sound, pace: store.halves(&format!("voice.{name}.dp"), 128)? }));
        }
        let mut table = |name: &str, width| store.rows(name, (CHARACTERS, width), true, |_| err("no characters"));
        let tables = (
            table("dp.sentence_encoder.text_embedder.char_embedder.weight", TIME)?,
            table("te.text_encoder.text_embedder.char_embedder.weight", TEXT)?,
        );
        let mut l = Load { store: &mut store, pool, precision, at: String::new() };

        let slope = l.numbers("dp.slope", 1)?[0];
        let mut s = l.inside("dp.sentence_encoder.");
        let attention =
            (0..2).map(|i| Relative::load(s.inside("attn_encoder."), i, TIME, 2)).collect::<Result<Vec<_>>>()?;
        let length = Length {
            table: tables.0,
            whole: s.numbers("sentence_token", TIME)?,
            conv: convs(&mut s.inside("convnext."), (TIME, 4 * TIME), &[1; 6])?,
            attention,
            out: s.matrix("proj_out.net", TIME, TIME)?,
            first: l.dense("dp.predictor.layers.0", 128, TIME + 128)?,
            last: l.dense("dp.predictor.layers.1", 1, 128)?,
            slope,
        };

        let mut s = l.inside("te.text_encoder.");
        let conv = convs(&mut s.inside("convnext."), (TEXT, 4 * TEXT), &[1, 1, 2, 2, 4, 4])?;
        let attention =
            (0..4).map(|i| Relative::load(s.inside("attn_encoder."), i, TEXT, 4)).collect::<Result<Vec<_>>>()?;
        let mut s = l.inside("te.speech_prompted_text_encoder.");
        let mut voice = |i: usize| Cross::load(s.inside(format!("attention{i}.")), TEXT, TEXT, TEXT, 2);
        let voice = [voice(1)?, voice(2)?];
        let norm = s.norm("norm", TEXT)?;
        let keys = l.numbers("te.style_encoder.style_token_layer.style_key", STYLE * TEXT)?;
        let reader = Reader { table: tables.1, conv, attention, keys, voice, norm };

        let sizes = (WIDTH, 4 * WIDTH);
        let mut f = l.inside("ve.vector_field.");
        let mut blocks = Vec::new();
        for i in 0..4 {
            let at = |k: usize| format!("main_blocks.{}.", i * 6 + k);
            let one = |mut l: Load| convs(&mut l, sizes, &[1]).map(|mut v| v.remove(0));
            blocks.push(Block {
                many: convs(&mut f.inside(at(0)), sizes, &[1, 2, 4, 8])?,
                time: f.inside(at(1)).dense("linear.linear", WIDTH, TIME)?,
                before: one(f.inside(at(2)))?,
                text: Cross::load(f.inside(at(3) + "attn."), WIDTH, TEXT, WIDTH, 8)?,
                text_norm: f.inside(at(3)).norm("norm", WIDTH)?,
                between: one(f.inside(at(4)))?,
                voice: Cross::load(f.inside(at(5) + "attention."), WIDTH, TEXT, TEXT, 2)?,
                voice_norm: f.inside(at(5)).norm("norm", WIDTH)?,
            });
        }
        let field = Field {
            input: f.exact().matrix("proj_in.net", WIDTH, LATENT)?,
            time: [f.dense("time_encoder.mlp.0.linear", 256, TIME)?, f.dense("time_encoder.mlp.2.linear", TIME, 256)?],
            blocks,
            last: convs(&mut f.inside("last_convnext."), sizes, &[1; 4])?,
            output: f.exact().matrix("proj_out.net", LATENT, WIDTH)?,
            theta: f.numbers("main_blocks.3.attn.theta", 32)?,
            keys: l.numbers("ve.style_key", STYLE * TEXT)?,
            no_text: l.numbers("ve.uncond_masker.text_special_token", TEXT)?,
            no_keys: l.numbers("ve.uncond_masker.style_key_special_token", STYLE * TEXT)?,
            no_values: l.numbers("ve.uncond_masker.style_value_special_token", STYLE * TEXT)?,
        };

        let mut a = l.inside("ae.");
        let mut conv = Vec::new();
        for (i, d) in [1, 2, 4, 1, 2, 4, 1, 1, 1, 1].into_iter().enumerate() {
            let mut l = a.inside(format!("decoder.convnext.{i}."));
            let mut c = Conv::load(l.inside(""), sizes, 7, d, true)?;
            if i == 9 {
                c.down = l.exact().dense("pwconv2", sizes.0, sizes.1)?;
            }
            conv.push(c);
        }
        let vocoder = Vocoder {
            mean: a.numbers("latent_mean", CHANNELS)?,
            deviation: a.numbers("latent_std", CHANNELS)?,
            input: a.exact().dense("decoder.embed.net", WIDTH, 7 * CHANNELS)?,
            conv,
            scale: a.numbers("final.scale", WIDTH)?,
            shift: a.numbers("final.shift", WIDTH)?,
            wide: a.dense("decoder.head.layer1.net", 4 * WIDTH, 3 * WIDTH)?,
            slope: a.numbers("slope", 1)?[0],
            output: a.exact().matrix("decoder.head.layer2", HOP, 4 * WIDTH)?,
        };
        Ok(Self { characters, voices, length, reader, field, vocoder })
    }

    pub fn voices(&self) -> impl Iterator<Item = &str> {
        self.voices.iter().map(|v| v.0.as_str())
    }

    pub fn voice(&self, name: &str) -> Option<&Voice> {
        self.voices.iter().find(|v| v.0.eq_ignore_ascii_case(name)).map(|v| &v.1)
    }

    /// The numbers of the characters. Those the network has not seen are left out.
    pub fn tokens(&self, text: &str) -> Vec<u16> {
        let find = |c: char| self.characters.get(c as usize).copied().filter(|v| *v != u16::MAX);
        text.chars().filter_map(find).take(MAX_CHARACTERS).collect()
    }

    /// Seconds the text takes at the pace of the voice.
    pub fn seconds(&self, pool: &Pool, text: &[u16], voice: &Voice) -> f32 {
        self.length.run(pool, text, &voice.pace)
    }

    /// Latent frames for that many seconds.
    pub fn frames(seconds: f32) -> usize {
        ((seconds * SAMPLE_RATE as f32) as usize).div_ceil(FRAME).clamp(1, MAX_FRAMES)
    }

    /// Speak within `seconds`. More `steps` sound cleaner and take longer; 4 to
    /// 8 are sensible. The same `seed` gives the same recording.
    pub fn speak(&self, pool: &Pool, text: &[u16], voice: &Voice, seconds: f32, steps: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed);
        let n = Self::frames(seconds) * LATENT;
        let mut noise = Vec::with_capacity(n + 1);
        while noise.len() < n {
            let (r, a) = ((-2.0 * (1.0 - rng.uniform()).ln()).sqrt(), std::f32::consts::TAU * rng.uniform());
            noise.extend([r * a.cos(), r * a.sin()]);
        }
        noise.truncate(n);
        let latent = self.sound(pool, text, voice, noise, steps);
        let mut wav = self.vocoder.run(pool, &latent);
        wav.truncate((seconds * SAMPLE_RATE as f32) as usize);
        wav
    }

    /// The latent made from `noise` of `frames x 144`.
    pub fn sound(&self, pool: &Pool, text: &[u16], voice: &Voice, noise: Vec<f32>, steps: usize) -> Vec<f32> {
        if text.is_empty() {
            return vec![0.0; noise.len()];
        }
        let read = self.reader.run(pool, text, &voice.sound);
        let known = self.field.know(pool, &read, &voice.sound);
        let angles = self.field.angles(noise.len() / LATENT);
        let mut x = noise;
        for i in 0..steps.max(1) {
            let way = self.field.run(pool, &x, i as f32 / steps as f32, &known, &angles);
            axpy(&mut x, 1.0 / steps as f32, &way);
        }
        x
    }

    /// Samples of a latent.
    pub fn samples(&self, pool: &Pool, latent: &[f32]) -> Vec<f32> {
        self.vocoder.run(pool, latent)
    }

    /// What the text network makes of the text, for comparisons.
    pub fn read(&self, pool: &Pool, text: &[u16], voice: &Voice) -> Vec<f32> {
        self.reader.run(pool, text, &voice.sound)
    }
}
