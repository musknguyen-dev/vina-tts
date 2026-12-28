//! One transformer block implementation shared by the three networks in use:
//! the language backbone, the acoustic decoder and the audio codec.

use crate::linear::Linear;
use crate::math::{axpy, exp_minus, gelu, layer_norm, max, rms_norm, silu_gate};
use crate::pool::{Pool, Shared2};
use crate::simd::{multiversion, V8};

pub enum Norm {
    Rms { w: Vec<f32>, eps: f32 },
    Layer { w: Vec<f32>, b: Vec<f32> },
}

impl Norm {
    pub fn apply(&self, out: &mut [f32], x: &[f32]) {
        match self {
            Norm::Rms { w, eps } => rms_norm(out, x, w, *eps),
            Norm::Layer { w, b } => layer_norm(out, x, w, b, 1e-5),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Rope {
    None,
    /// Rotates `(x[i], x[i + d/2])`, as in Llama and Qwen.
    Halves(f32),
    /// Rotates `(x[2i], x[2i + 1])`.
    Pairs(f32),
}

pub enum Ffn {
    /// `down(silu(gate x) * up x)`; gate and up are stacked in one matrix.
    Gated {
        gate_up: Linear,
        down: Linear,
    },
    Gelu {
        up: Linear,
        down: Linear,
    },
}

pub struct Layer {
    pub norm1: Norm,
    /// Query, key and value projections stacked in one matrix.
    pub qkv: Linear,
    /// RMS norm weights applied per head to queries and keys.
    pub qk_norm: Option<(Vec<f32>, Vec<f32>)>,
    pub out: Linear,
    pub norm2: Norm,
    pub ffn: Ffn,
}

pub struct Stack {
    pub layers: Vec<Layer>,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope: Rope,
    /// How many positions back a token can see, itself included.
    pub window: usize,
}

/// Keys and values of one sequence, a ring of `cap` positions per layer.
///
/// Keys are stored transposed in groups of 16 positions, so that a query is
/// scored against 16 keys at a time without horizontal sums.
pub struct Cache {
    cap: usize,
    k: Vec<f32>,
    v: Vec<f32>,
}

/// Where a row of the batch belongs.
#[derive(Clone, Copy, Debug)]
pub struct Slot {
    pub cache: usize,
    pub pos: usize,
}

/// Rows of one sequence that attend together.
const RUN: usize = 16;

/// Split `n` rows over the pool when there is enough to do.
pub(crate) fn rows(pool: &Pool, n: usize, cost: usize, f: impl Fn(usize) + Sync) {
    let tasks = (n * cost / 24_000).clamp(1, pool.threads() * 3).min(n.max(1));
    pool.run(tasks, |t| (n * t / tasks..n * (t + 1) / tasks).for_each(&f));
}

impl Stack {
    /// A cache for sequences of up to `positions` tokens, or, for a windowed
    /// stack, for any length fed in steps of at most `step` tokens.
    pub fn cache(&self, positions: usize, step: usize) -> Cache {
        let cap = positions.min(self.window.saturating_add(step)).next_multiple_of(16);
        let size = self.layers.len() * self.kv_heads * cap * self.head_dim;
        Cache { cap, k: vec![0.0; size], v: vec![0.0; size] }
    }

    /// Advance: `x` holds one `hidden`-sized row per slot and is replaced by
    /// the output. Rows of the same sequence must have consecutive positions.
    pub fn forward(&self, pool: &Pool, x: &mut [f32], slots: &[Slot], caches: &mut [&mut Cache]) {
        let (n, h, d) = (slots.len(), self.hidden, self.head_dim);
        assert_eq!(x.len(), n * h);
        assert!(slots.iter().all(|s| s.cache < caches.len()));
        let half = d / 2;
        let mut angles = vec![(0f32, 0f32); if self.rope == Rope::None { 0 } else { n * half }];
        if let Rope::Halves(base) | Rope::Pairs(base) = self.rope {
            let freq: Vec<f32> = (0..half).map(|i| (-(base.ln()) * 2.0 * i as f32 / d as f32).exp()).collect();
            for (row, s) in angles.chunks_mut(half).zip(slots) {
                for (a, f) in row.iter_mut().zip(&freq) {
                    let (sin, cos) = (s.pos as f32 * f).sin_cos();
                    *a = (cos, sin);
                }
            }
        }
        let (qn, kn) = (self.heads * d, self.kv_heads * d);
        let ffn_width = self.layers.first().map_or(0, |l| match &l.ffn {
            Ffn::Gated { gate_up, .. } => gate_up.outputs,
            Ffn::Gelu { up, .. } => up.outputs,
        });
        let mut normed = vec![0f32; n * h];
        let mut qkv = vec![0f32; n * (qn + 2 * kn)];
        let mut mixed = vec![0f32; n * qn];
        let mut wide = vec![0f32; n * ffn_width];
        let mut gated = Vec::new();
        let mut add = vec![0f32; n * h];
        // Neighbouring rows of a sequence look at almost the same keys.
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for (r, s) in slots.iter().enumerate() {
            match runs.last_mut() {
                Some((first, len))
                    if *len < RUN && slots[*first].cache == s.cache && slots[*first].pos + *len == s.pos =>
                {
                    *len += 1
                }
                _ => runs.push((r, 1)),
            }
        }
        let caps: Vec<usize> = caches.iter().map(|c| c.cap).collect();
        let stores: Vec<(Shared2<f32>, Shared2<f32>)> =
            caches.iter_mut().map(|c| (Shared2::new(&mut c.k), Shared2::new(&mut c.v))).collect();

        for (li, layer) in self.layers.iter().enumerate() {
            // ---- attention
            {
                let (x, normed) = (&*x, Shared2::new(&mut normed));
                // SAFETY (here and below): each row is handled by one task.
                rows(pool, n, h, |r| layer.norm1.apply(unsafe { normed.slice(r * h, h) }, &x[r * h..][..h]));
            }
            layer.qkv.forward(pool, &normed, &mut qkv);
            let width = qn + 2 * kn;
            {
                let qkv = Shared2::new(&mut qkv);
                rows(pool, n, width * 2, |r| {
                    let row = unsafe { qkv.slice(r * width, width) };
                    let (q, rest) = row.split_at_mut(qn);
                    let (k, v) = rest.split_at_mut(kn);
                    if let Some((qw, kw)) = &layer.qk_norm {
                        q.chunks_mut(d).for_each(|q| rms_norm_in_place(q, qw));
                        k.chunks_mut(d).for_each(|k| rms_norm_in_place(k, kw));
                    }
                    if self.rope != Rope::None {
                        let a = &angles[r * half..][..half];
                        q.chunks_mut(d).chain(k.chunks_mut(d)).for_each(|x| rotate(x, a, self.rope));
                    }
                    let s = slots[r];
                    let cap = caps[s.cache];
                    assert!(self.window < usize::MAX || s.pos < cap, "sequence is longer than its cache");
                    let at = s.pos % cap;
                    for head in 0..self.kv_heads {
                        let base = (li * self.kv_heads + head) * cap * d;
                        // SAFETY: one row per position, and rings are sized so
                        // that a step never wraps onto itself.
                        unsafe {
                            let col = stores[s.cache].0.at(base + at / 16 * 16 * d + at % 16);
                            for (i, k) in k[head * d..][..d].iter().enumerate() {
                                *col.add(i * 16) = *k;
                            }
                            stores[s.cache].1.slice(base + at * d, d).copy_from_slice(&v[head * d..][..d]);
                        }
                    }
                });
            }
            {
                let (qkv, out) = (&qkv, Shared2::new(&mut mixed));
                let seen = slots.iter().map(|s| (s.pos + 1).min(self.window)).max().unwrap_or(0);
                rows(pool, runs.len() * self.heads, seen * d * n / runs.len().max(1), |i| {
                    let ((first, len), head) = (runs[i / self.heads], i % self.heads);
                    let cache = slots[first].cache;
                    let cap = caps[cache];
                    let base = (li * self.kv_heads + head * self.kv_heads / self.heads) * cap * d;
                    // SAFETY: all keys and values of this layer were written
                    // before this region started and are only read here; each
                    // row and head is written by one task.
                    unsafe {
                        let k = std::slice::from_raw_parts(stores[cache].0.at(base), cap * d);
                        let v = std::slice::from_raw_parts(stores[cache].1.at(base), cap * d);
                        let q = |r: usize| &qkv[(first + r) * width + head * d..][..d];
                        let out = |r: usize| out.slice((first + r) * qn + head * d, d);
                        attend(len, slots[first].pos, self.window, cap, q, k, v, out);
                    }
                });
            }
            layer.out.forward(pool, &mixed, &mut add);
            add_rows(x, &add);

            // ---- feed-forward
            {
                let (x, normed) = (&*x, Shared2::new(&mut normed));
                rows(pool, n, h, |r| layer.norm2.apply(unsafe { normed.slice(r * h, h) }, &x[r * h..][..h]));
            }
            match &layer.ffn {
                Ffn::Gelu { up, down } => {
                    up.forward(pool, &normed, &mut wide);
                    let w = Shared2::new(&mut wide);
                    rows(pool, n, ffn_width * 4, |r| gelu(unsafe { w.slice(r * ffn_width, ffn_width) }));
                    down.forward(pool, &wide, &mut add);
                }
                Ffn::Gated { gate_up, down } => {
                    gate_up.forward(pool, &normed, &mut wide);
                    let f = ffn_width / 2;
                    gated.resize(n * f, 0f32);
                    {
                        let (wide, up) = (&wide, Shared2::new(&mut gated));
                        rows(pool, n, f * 4, |r| {
                            let (gate, u) = wide[r * ffn_width..][..ffn_width].split_at(f);
                            let out = unsafe { up.slice(r * f, f) };
                            out.copy_from_slice(u);
                            silu_gate(out, gate);
                        });
                    }
                    down.forward(pool, &gated, &mut add);
                }
            }
            add_rows(x, &add);
        }
    }
}

fn add_rows(x: &mut [f32], add: &[f32]) {
    x.iter_mut().zip(add).for_each(|(x, a)| *x += a);
}

fn rms_norm_in_place(x: &mut [f32], w: &[f32]) {
    let s = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-6).sqrt();
    x.iter_mut().zip(w).for_each(|(x, w)| *x *= w * s);
}

fn rotate(x: &mut [f32], angles: &[(f32, f32)], rope: Rope) {
    let half = angles.len();
    if rope_is_halves(rope) {
        let (a, b) = x.split_at_mut(half);
        for ((a, b), (cos, sin)) in a.iter_mut().zip(b).zip(angles) {
            (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
        }
    } else {
        for (p, (cos, sin)) in x.chunks_exact_mut(2).zip(angles) {
            (p[0], p[1]) = (p[0] * cos - p[1] * sin, p[0] * sin + p[1] * cos);
        }
    }
}

fn rope_is_halves(r: Rope) -> bool {
    matches!(r, Rope::Halves(_))
}

/// Attention of `n` consecutive queries, the first at position `pos`, each
/// over itself and the `window - 1` positions before it.
///
/// Keys and values are visited in blocks that fit the L1 cache, all queries
/// taking their turn on a block before the next one is touched.
#[allow(clippy::too_many_arguments)]
fn attend<'a>(
    n: usize,
    pos: usize,
    window: usize,
    cap: usize,
    q: impl Fn(usize) -> &'a [f32],
    k: &[f32],
    v: &[f32],
    out: impl Fn(usize) -> &'a mut [f32],
) {
    thread_local! {
        static SCORES: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    const BLOCK: usize = 64;
    let d = q(0).len();
    let range = |r: usize| ((pos + r + 1).saturating_sub(window), pos + r + 1);
    let lo = range(0).0 / 16 * 16;
    let hi = (pos + n).next_multiple_of(16);
    debug_assert!(pos + n - range(0).0 <= cap);
    // Whole groups of 16 that are contiguous in the ring.
    let blocks = |f: &mut dyn FnMut(usize, usize)| {
        let mut p = lo;
        while p < hi {
            let len = BLOCK.min(hi - p).min(cap - p % cap);
            f(p, len);
            p += len;
        }
    };
    let span = hi - lo;
    SCORES.with_borrow_mut(|scores| {
        if scores.len() < n * span {
            scores.resize(n * span, 0.0);
        }
        let scale = 1.0 / (d as f32).sqrt();
        blocks(&mut |p, len| {
            let k = &k[p % cap * d..][..len * d];
            for r in 0..n {
                score(&mut scores[r * span + p - lo..][..len], q(r), k, scale);
            }
        });
        let mut norm = [0f32; RUN];
        for (r, norm) in norm.iter_mut().enumerate().take(n) {
            let (from, to) = range(r);
            let s = &mut scores[r * span + from - lo..r * span + to - lo];
            let top = max(s);
            *norm = 1.0 / exp_minus(s, top);
            out(r).fill(0.0);
        }
        blocks(&mut |p, len| {
            for (r, norm) in norm.iter().enumerate().take(n) {
                let (from, to) = range(r);
                let (a, b) = (from.max(p), to.min(p + len));
                if a < b {
                    let at = p % cap + a - p;
                    blend(out(r), &scores[r * span + a - lo..r * span + b - lo], &v[at * d..(at + b - a) * d], *norm);
                }
            }
        });
    });
}

/// `out[p] = scale * q . k[p]` over whole groups of 16 transposed keys.
#[inline(always)]
unsafe fn score_imp<V: V8>(out: &mut [f32], q: &[f32], k: &[f32], scale: f32) {
    #[inline(always)]
    unsafe fn groups<V: V8, const G: usize>(out: *mut f32, q: &[f32], k: *const f32, scale: V) {
        let d = q.len();
        let mut acc = [[V::splat(0.0); 2]; G];
        for (i, q) in q.iter().enumerate() {
            let q = V::splat(*q);
            for (g, acc) in acc.iter_mut().enumerate() {
                let k = k.add((g * d + i) * 16);
                acc[0] = q.mul_add(V::load(k), acc[0]);
                acc[1] = q.mul_add(V::load(k.add(8)), acc[1]);
            }
        }
        for (g, acc) in acc.iter().enumerate() {
            acc[0].mul(scale).store(out.add(g * 16));
            acc[1].mul(scale).store(out.add(g * 16 + 8));
        }
    }
    let (d, n) = (q.len(), out.len() / 16);
    assert!(k.len() >= n * 16 * d);
    let (out, k, scale) = (out.as_mut_ptr(), k.as_ptr(), V::splat(scale));
    let mut g = 0;
    while g + 4 <= n {
        groups::<V, 4>(out.add(g * 16), q, k.add(g * 16 * d), scale);
        g += 4;
    }
    while g < n {
        groups::<V, 1>(out.add(g * 16), q, k.add(g * 16 * d), scale);
        g += 1;
    }
}
multiversion! { fn score(out: &mut [f32], q: &[f32], k: &[f32], scale: f32) = score_imp; }

/// `out += scale * sum(w[t] * v[t])`
#[inline(always)]
unsafe fn blend_imp<V: V8>(out: &mut [f32], w: &[f32], v: &[f32], scale: f32) {
    let d = out.len();
    assert!(d % 8 == 0 && v.len() == w.len() * d);
    let mut at = 0;
    while at < d {
        let lanes = ((d - at) / 8).min(8);
        let mut acc = [V::splat(0.0); 8];
        for (t, w) in w.iter().enumerate() {
            let w = V::splat(*w);
            let row = v.as_ptr().add(t * d + at);
            for (i, acc) in acc.iter_mut().enumerate().take(lanes) {
                *acc = w.mul_add(V::load(row.add(i * 8)), *acc);
            }
        }
        for (i, acc) in acc.iter().enumerate().take(lanes) {
            let p = out.as_mut_ptr().add(at + i * 8);
            acc.mul_add(V::splat(scale), V::load(p)).store(p);
        }
        at += lanes * 8;
    }
}
multiversion! { fn blend(out: &mut [f32], w: &[f32], v: &[f32], scale: f32) = blend_imp; }

/// `y = sum of x[i] * column i`, for the small dense products of the codec.
pub fn combine(y: &mut [f32], x: &[f32], columns: &[f32]) {
    let n = y.len();
    for (x, c) in x.iter().zip(columns.chunks_exact(n)) {
        axpy(y, *x, c);
    }
}
