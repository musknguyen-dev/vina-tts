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
    /// What is added after `qkv`, `out` and the two matrices of a [`Ffn::Gelu`].
    pub bias: Option<[Vec<f32>; 4]>,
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

impl Cache {
    /// Give the memory back. Nothing can be added to the sequence afterwards.
    pub fn free(&mut self) {
        *self = Self { cap: 0, k: Vec::new(), v: Vec::new() };
    }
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
    ///
    /// Rows for which `wanted` is false only have to leave their keys and
    /// values behind; what `x` holds for them afterwards is unspecified.
    pub fn forward(
        &self,
        pool: &Pool,
        x: &mut [f32],
        slots: &[Slot],
        caches: &mut [&mut Cache],
        wanted: impl Fn(usize) -> bool,
    ) {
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
        let stores: Vec<Store> = caches
            .iter_mut()
            .map(|c| Store { cap: c.cap, k: Shared2::new(&mut c.k), v: Shared2::new(&mut c.v) })
            .collect();
        let mut buffers = BUFFERS.take();
        for li in 0..self.layers.len() {
            // Later rows look at earlier ones and never the other way round, so
            // a layer can take a long prompt in pieces that stay in the cache.
            let chunk = (CHUNK / h).next_multiple_of(RUN);
            for from in (0..n).step_by(chunk) {
                let to = (from + chunk).min(n);
                let angles = if angles.is_empty() { &[] } else { &angles[from * half..to * half] };
                let wanted = li + 1 < self.layers.len() || (from..to).any(&wanted);
                self.layer(pool, li, &mut x[from * h..to * h], &slots[from..to], angles, &stores, wanted, &mut buffers);
            }
        }
        BUFFERS.set(buffers);
    }

    fn layer(
        &self,
        pool: &Pool,
        li: usize,
        x: &mut [f32],
        slots: &[Slot],
        angles: &[(f32, f32)],
        stores: &[Store],
        wanted: bool,
        buffers: &mut Buffers,
    ) {
        let layer = &self.layers[li];
        let (n, h, d) = (slots.len(), self.hidden, self.head_dim);
        let half = d / 2;
        let (qn, kn) = (self.heads * d, self.kv_heads * d);
        let width = qn + 2 * kn;
        let ffn_width = match &layer.ffn {
            Ffn::Gated { gate_up, .. } => gate_up.outputs,
            Ffn::Gelu { up, .. } => up.outputs,
        };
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
        let normed = sized(&mut buffers.normed, n * h);
        let add = sized(&mut buffers.add, n * h);

        // ---- attention
        {
            let (x, normed) = (&*x, Shared2::new(normed));
            // SAFETY (here and below): each row is handled by one task.
            rows(pool, n, h * 4, |r| layer.norm1.apply(unsafe { normed.slice(r * h, h) }, &x[r * h..][..h]));
        }
        let qkv = sized(&mut buffers.wide, n * width);
        layer.qkv.forward(pool, normed, qkv);
        let shift = |x: &mut [f32], i: usize| {
            if let Some(b) = &layer.bias {
                x.chunks_mut(b[i].len()).for_each(|x| add_rows(x, &b[i]));
            }
        };
        shift(qkv, 0);
        {
            let qkv = Shared2::new(qkv);
            // Sixteen neighbouring positions share cache lines in the store:
            // in a prompt, one thread takes them all.
            let group = if n >= 2 * RUN { RUN } else { 1 };
            let each = |r: usize| {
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
                let cap = stores[s.cache].cap;
                assert!(self.window < usize::MAX || s.pos < cap, "sequence is longer than its cache");
                let at = s.pos % cap;
                for head in 0..self.kv_heads {
                    let base = (li * self.kv_heads + head) * cap * d;
                    // SAFETY: one row per position, and rings are sized so
                    // that a step never wraps onto itself.
                    unsafe {
                        let col = stores[s.cache].k.at(base + at / 16 * 16 * d + at % 16);
                        for (i, k) in k[head * d..][..d].iter().enumerate() {
                            *col.add(i * 16) = *k;
                        }
                        stores[s.cache].v.slice(base + at * d, d).copy_from_slice(&v[head * d..][..d]);
                    }
                }
            };
            rows(pool, n.div_ceil(group), group * width * 8, |g| (g * group..n.min((g + 1) * group)).for_each(each));
        }
        if !wanted {
            return;
        }
        let mixed = sized(&mut buffers.gated, n * qn);
        {
            let (qkv, out) = (&*qkv, Shared2::new(mixed));
            let seen = slots.iter().map(|s| (s.pos + 1).min(self.window)).max().unwrap_or(0);
            // Heads that share keys and values take their turn on them
            // together: they come from memory once.
            let share = self.heads / self.kv_heads;
            rows(pool, runs.len() * self.kv_heads, share * seen * d * n / runs.len().max(1), |i| {
                // Neighbouring tasks share a head and with it what is
                // in the cache of the thread.
                let ((first, len), kv) = (runs[i % runs.len()], i / runs.len());
                let store = &stores[slots[first].cache];
                let cap = store.cap;
                let base = (li * self.kv_heads + kv) * cap * d;
                // SAFETY: all keys and values of these rows were written
                // before this region started and are only read here; each
                // row and head is written by one task.
                unsafe {
                    let k = std::slice::from_raw_parts(store.k.at(base), cap * d);
                    let v = std::slice::from_raw_parts(store.v.at(base), cap * d);
                    let q = |head: usize, r: usize| &qkv[(first + r) * width + (kv * share + head) * d..][..d];
                    let out = |head: usize, r: usize| out.slice((first + r) * qn + (kv * share + head) * d, d);
                    attend(share, len, slots[first].pos, self.window, cap, q, k, v, out);
                }
            });
        }
        layer.out.forward(pool, mixed, add);
        shift(add, 1);
        add_rows(x, add);

        // ---- feed-forward
        {
            let (x, normed) = (&*x, Shared2::new(normed));
            rows(pool, n, h * 4, |r| layer.norm2.apply(unsafe { normed.slice(r * h, h) }, &x[r * h..][..h]));
        }
        let wide = sized(&mut buffers.wide, n * ffn_width);
        match &layer.ffn {
            Ffn::Gelu { up, down } => {
                up.forward(pool, normed, wide);
                shift(wide, 2);
                {
                    let w = Shared2::new(wide);
                    rows(pool, n, ffn_width * 4, |r| gelu(unsafe { w.slice(r * ffn_width, ffn_width) }));
                }
                down.forward(pool, wide, add);
                shift(add, 3);
            }
            Ffn::Gated { gate_up, down } => {
                gate_up.forward(pool, normed, wide);
                let f = ffn_width / 2;
                let gated = sized(&mut buffers.gated, n * f);
                {
                    let (wide, up) = (&*wide, Shared2::new(gated));
                    rows(pool, n, f * 4, |r| {
                        let (gate, u) = wide[r * ffn_width..][..ffn_width].split_at(f);
                        let out = unsafe { up.slice(r * f, f) };
                        out.copy_from_slice(u);
                        silu_gate(out, gate);
                    });
                }
                down.forward(pool, gated, add);
            }
        }
        add_rows(x, add);
    }
}

/// Values of a long prompt, in rows of `hidden`, that go through a layer
/// together.
const CHUNK: usize = 48 * 1024;

/// The keys and values of one sequence, shared between threads.
struct Store {
    cap: usize,
    k: Shared2<f32>,
    v: Shared2<f32>,
}

/// Work space of a layer. Kept between calls: a step of the acoustic decoder
/// takes less time than fetching and clearing fresh memory for it.
#[derive(Default)]
struct Buffers {
    normed: Vec<f32>,
    add: Vec<f32>,
    /// Queries, keys and values, later the widened rows.
    wide: Vec<f32>,
    /// Attention results, later the gated rows.
    gated: Vec<f32>,
}

thread_local! {
    static BUFFERS: std::cell::Cell<Buffers> = const {
        std::cell::Cell::new(Buffers { normed: Vec::new(), add: Vec::new(), wide: Vec::new(), gated: Vec::new() })
    };
}

/// The first `len` values of a buffer, holding whatever was there before.
fn sized(v: &mut Vec<f32>, len: usize) -> &mut [f32] {
    if v.len() < len {
        v.resize(len, 0.0);
    }
    &mut v[..len]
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
/// over itself and the `window - 1` positions before it, for `heads` heads
/// that share their keys and values.
///
/// Keys and values are visited in blocks that fit the L1 cache, all queries
/// taking their turn on a block before the next one is touched.
#[allow(clippy::too_many_arguments)]
fn attend<'a>(
    heads: usize,
    n: usize,
    pos: usize,
    window: usize,
    cap: usize,
    q: impl Fn(usize, usize) -> &'a [f32],
    k: &[f32],
    v: &[f32],
    out: impl Fn(usize, usize) -> &'a mut [f32],
) {
    thread_local! {
        static SCORES: std::cell::RefCell<(Vec<f32>, Vec<f32>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    const BLOCK: usize = 64;
    let d = q(0, 0).len();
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
    let each = || (0..heads).flat_map(|h| (0..n).map(move |r| (h, r, (h * n + r) * span)));
    SCORES.with_borrow_mut(|(scores, norms)| {
        if scores.len() < heads * n * span {
            scores.resize(heads * n * span, 0.0);
        }
        let scale = 1.0 / (d as f32).sqrt();
        blocks(&mut |p, len| {
            let k = &k[p % cap * d..][..len * d];
            for (h, r, row) in each() {
                score(&mut scores[row + p - lo..][..len], q(h, r), k, scale);
            }
        });
        norms.clear();
        for (h, r, row) in each() {
            let (from, to) = range(r);
            let s = &mut scores[row + from - lo..row + to - lo];
            let top = max(s);
            norms.push(1.0 / exp_minus(s, top));
            out(h, r).fill(0.0);
        }
        blocks(&mut |p, len| {
            for ((h, r, row), norm) in each().zip(&*norms) {
                let (from, to) = range(r);
                let (a, b) = (from.max(p), to.min(p + len));
                if a < b {
                    let at = p % cap + a - p;
                    blend(out(h, r), &scores[row + a - lo..row + b - lo], &v[at * d..(at + b - a) * d], *norm);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::Precision;

    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32 - 0.5) * 0.3
            })
            .collect()
    }

    /// A prompt read in one go, in pieces, next to another one, or row by row
    /// gives the same values, to the last bit.
    #[test]
    fn grouping_changes_nothing() {
        const H: usize = 48;
        let linear = |outputs: usize, inputs: usize, seed| {
            Linear::new(&noise(outputs * inputs, seed), outputs, inputs, Precision::I8)
        };
        let layers = (0..2)
            .map(|i| Layer {
                norm1: Norm::Rms { w: vec![1.0; H], eps: 1e-6 },
                qkv: linear(H + 2 * 16, H, 10 + i),
                qk_norm: Some((vec![1.0; 8], vec![1.0; 8])),
                out: linear(H, H, 20 + i),
                norm2: Norm::Rms { w: vec![1.0; H], eps: 1e-6 },
                ffn: Ffn::Gated { gate_up: linear(2 * 64, H, 30 + i), down: linear(H, 64, 40 + i) },
                bias: None,
            })
            .collect();
        let stack = Stack {
            layers,
            hidden: H,
            heads: 6,
            kv_heads: 2,
            head_dim: 8,
            rope: Rope::Halves(1e4),
            window: usize::MAX,
        };
        let pool = Pool::new(4);
        const N: usize = CHUNK / H + 100;
        let input = noise(N * H, 1);
        let run = |steps: &[usize]| {
            let (mut a, mut b) = (stack.cache(N, 0), stack.cache(N, 0));
            let (mut out, mut at) = (Vec::new(), 0);
            for n in steps {
                let rows = &input[at * H..(at + n) * H];
                let mut x = [rows, rows].concat();
                let slots: Vec<Slot> = (0..2 * n).map(|i| Slot { cache: i / n, pos: at + i % n }).collect();
                stack.forward(&pool, &mut x, &slots, &mut [&mut a, &mut b], |_| true);
                assert!(x[..n * H] == x[n * H..], "the same text next to itself");
                out.extend_from_slice(&x[..n * H]);
                at += n;
            }
            out
        };
        let whole = run(&[N]);
        assert!(whole.iter().all(|v| v.is_finite()));
        assert!(whole == run(&[70, 1, N - 71]));
        let single = run(&vec![1; 90]);
        assert!(whole[..90 * H] == single);

        // Rows nobody asks for still leave their keys and values.
        let mut cache = stack.cache(N, 0);
        let mut x = input.clone();
        let slots: Vec<Slot> = (0..N).map(|pos| Slot { cache: 0, pos }).collect();
        stack.forward(&pool, &mut x, &slots, &mut [&mut cache], |r| r + 1 == N);
        assert!(x[(N - 1) * H..] == whole[(N - 1) * H..]);
    }
}
