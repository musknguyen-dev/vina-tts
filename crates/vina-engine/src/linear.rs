//! Matrix products `Y = X W^T` in 32-bit float and in 8-bit integers.
//!
//! Weights are stored in panels of 16 outputs so that every kernel works
//! vertically: one input value (or four 8-bit ones) is broadcast against 16
//! outputs, and no horizontal sums are needed.
//!
//! The 8-bit form keeps one scale per output *and per block of 128 inputs*, on
//! both sides of the product, and quantises activations per token at run time.
//! Fine-grained scales are what keeps the result indistinguishable from float.
//! The arithmetic is exact on every CPU: the AVX2 fallback multiplies
//! magnitudes no larger than 127, whose pairwise sums cannot saturate 16 bits.
//!
//! The 4-bit form halves what has to come from memory, which is what limits the
//! speed of one sentence. It has a scale per output and 32 inputs, and keeps
//! weights as `0..=15`: the inputs are the signed side of the product then, and
//! the offset to take out again is the same for all outputs.

use crate::bytes::Bytes;
use crate::pool::{Pool, Shared2};
use crate::simd::{multiversion, Isa, V8};
use crate::store::{from_bf16, to_bf16};

const NR: usize = 16;
/// Inputs that share a scale.
const BLOCK: usize = 128;
/// Scales and offset corrections in front of each block.
const HEAD: usize = NR * 8;
/// Inputs that share a scale in the 4-bit form, and the scales (bfloat16) and
/// weights of 16 outputs for them.
const SMALL: usize = 32;
const SMALL_HEAD: usize = NR * 2;
const SMALL_BYTES: usize = SMALL_HEAD + SMALL * NR / 2;
/// Enough rows to reuse a panel, few enough for the inputs to stay in L1/L2.
const ROWS: usize = 24;
/// Multiply-adds worth handing to another thread.
const GRAIN: usize = 48 * 1024;
/// Most tasks per thread. Efficiency cores are several times slower than
/// performance cores: small tasks keep the last one from holding all up.
const TASKS: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    F32,
    /// Weights as bfloat16, everything else as above.
    F16,
    I8,
    I4,
}

impl Precision {
    pub fn name(self) -> &'static str {
        match self {
            Precision::F32 => "f32",
            Precision::F16 => "f16",
            Precision::I8 => "i8",
            Precision::I4 => "i4",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        [Precision::F32, Precision::F16, Precision::I8, Precision::I4].into_iter().find(|p| p.name() == name)
    }

    /// Inputs that share a scale.
    fn block(self) -> usize {
        if self == Precision::I4 {
            SMALL
        } else {
            BLOCK
        }
    }
}

#[derive(Clone)]
pub struct Linear {
    pub inputs: usize,
    pub outputs: usize,
    pub precision: Precision,
    data: Bytes,
}

fn panel_bytes(precision: Precision, inputs: usize) -> usize {
    match precision {
        Precision::F32 => inputs * NR * 4,
        Precision::F16 => inputs * NR * 2,
        Precision::I8 => inputs.div_ceil(BLOCK) * HEAD + inputs.next_multiple_of(4) * NR,
        Precision::I4 => inputs.div_ceil(SMALL) * SMALL_BYTES,
    }
}

/// The scale with which `w` is closest to whole numbers in `-8..=7`. Weights that lie on such a grid already are kept as they are.
fn small_scale(w: &[f32]) -> f32 {
    let top = w.iter().copied().fold(0f32, |m, v| if v.abs() > m.abs() { v } else { m });
    if top == 0.0 {
        return 0.0;
    }
    let whole = (1..=8).flat_map(|k| [top / -(k as f32), top / k as f32]);
    let between = (0..=20).flat_map(|k| [top / -8.0, top / 8.0].map(|s| s * (0.55 + 0.025 * k as f32)));
    let (mut best, mut least) = (0.0, f32::INFINITY);
    for s in whole.chain(between).map(|s| from_bf16(to_bf16(s))).filter(|s| *s != 0.0) {
        let error: f32 = w.iter().map(|v| (small_value(*v, s) as f32 * s - v).powi(2)).sum();
        if error < least {
            (best, least) = (s, error);
        }
    }
    best
}

fn small_value(v: f32, scale: f32) -> i8 {
    if scale == 0.0 {
        return 0;
    }
    (v / scale).round_ties_even().clamp(-8.0, 7.0) as i8
}

/// One panel in 8 bits from its 16 rows, the same as in [`Linear::new`].
fn pack_i8(w: &[f32], inputs: usize, panel: &mut [u8]) {
    for (n, out) in panel.chunks_mut(HEAD + BLOCK * NR).enumerate() {
        let (head, body) = out.split_at_mut(HEAD);
        for (o, w) in w.chunks_exact(inputs).enumerate() {
            let w = &w[n * BLOCK..inputs.min((n + 1) * BLOCK)];
            let max = w.iter().fold(0f32, |m, v| m.max(v.abs()));
            let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
            let mut sum = 0i32;
            for (w, out) in w.chunks(4).zip(body.chunks_exact_mut(4 * NR)) {
                for (w, out) in w.iter().zip(&mut out[o * 4..]) {
                    let v = (w * inv).round_ties_even() as i8;
                    *out = v as u8;
                    sum += v as i32;
                }
            }
            head[o * 4..][..4].copy_from_slice(&(max / 127.0).to_le_bytes());
            head[(NR + o) * 4..][..4].copy_from_slice(&(128 * sum).to_le_bytes());
        }
    }
}

impl Linear {
    /// `w` is row-major, `outputs x inputs`, as PyTorch stores it.
    pub fn new(w: &[f32], outputs: usize, inputs: usize, precision: Precision) -> Self {
        assert_eq!(w.len(), outputs * inputs);
        let panels = outputs.div_ceil(NR);
        let at = |o: usize, i: usize| if o < outputs && i < inputs { w[o * inputs + i] } else { 0.0 };
        let data = match precision {
            Precision::F32 => {
                let mut d = Vec::with_capacity(panels * NR * inputs);
                for p in 0..panels {
                    for i in 0..inputs {
                        d.extend((0..NR).map(|o| at(p * NR + o, i)));
                    }
                }
                Bytes::from_slice(&d)
            }
            Precision::F16 => {
                let mut d = Vec::with_capacity(panels * NR * inputs);
                for p in 0..panels {
                    for i in 0..inputs {
                        d.extend((0..NR).map(|o| to_bf16(at(p * NR + o, i))));
                    }
                }
                Bytes::from_slice(&d)
            }
            Precision::I8 => {
                let mut d: Vec<u8> = Vec::with_capacity(panels * panel_bytes(precision, inputs));
                for p in 0..panels {
                    for b in (0..inputs).step_by(BLOCK) {
                        let end = (b + BLOCK).min(inputs).next_multiple_of(4);
                        let mut scale = [0f32; NR];
                        let mut offset = [0i32; NR];
                        let mut q = vec![0i8; (end - b) * NR];
                        for o in 0..NR {
                            let max = (b..end).fold(0f32, |m, i| m.max(at(p * NR + o, i).abs()));
                            scale[o] = max / 127.0;
                            let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
                            for i in b..end {
                                let v = (at(p * NR + o, i) * inv).round_ties_even() as i8;
                                // Four consecutive inputs of one output sit together.
                                q[(i - b) / 4 * 4 * NR + o * 4 + (i - b) % 4] = v;
                                offset[o] += 128 * v as i32;
                            }
                        }
                        d.extend(scale.iter().flat_map(|v| v.to_le_bytes()));
                        d.extend(offset.iter().flat_map(|v| v.to_le_bytes()));
                        d.extend(q.iter().map(|v| *v as u8));
                    }
                }
                Bytes::from_slice(&d)
            }
            Precision::I4 => {
                let mut d = vec![0u8; panels * panel_bytes(precision, inputs)];
                for (n, block) in d.chunks_mut(SMALL_BYTES).enumerate() {
                    let (p, b) = (n / inputs.div_ceil(SMALL), n % inputs.div_ceil(SMALL) * SMALL);
                    let (head, body) = block.split_at_mut(SMALL_HEAD);
                    for o in 0..NR {
                        let w: [f32; SMALL] = std::array::from_fn(|i| at(p * NR + o, b + i));
                        let scale = small_scale(&w);
                        head[o * 2..][..2].copy_from_slice(&to_bf16(scale).to_le_bytes());
                        for (i, w) in w.iter().enumerate() {
                            // Outputs 0 to 7 in the low halves of the bytes, 8 to 15 in the high ones.
                            let v = (small_value(*w, scale) + 8) as u8;
                            body[i / 4 * 32 + o % 8 * 4 + i % 4] |= v << (o / 8 * 4);
                        }
                    }
                }
                Bytes::from_slice(&d)
            }
        };
        Self { inputs, outputs, precision, data }
    }

    /// Weights as the model file for other languages keeps them: a bfloat16
    /// scale per output and 32 inputs, then the values of each output in 6 bits
    /// (plus 32, four in three bytes) or in 8. They run in one of the other forms.
    pub fn from_groups(pool: &Pool, bytes: &[u8], outputs: usize, inputs: usize, precision: Precision) -> Option<Self> {
        let groups = inputs.div_ceil(SMALL);
        let len = [SMALL * 3 / 4, SMALL].into_iter().find(|len| bytes.len() == outputs * groups * (2 + len))?;
        let (scales, values) = bytes.split_at(outputs * groups * 2);
        let row = |o: usize, y: &mut [f32]| {
            let scales = scales[o * groups * 2..].chunks_exact(2);
            let values = values[o * groups * len..].chunks_exact(len);
            for ((y, s), v) in y.chunks_mut(SMALL).zip(scales).zip(values) {
                let scale = from_bf16(u16::from_le_bytes([s[0], s[1]]));
                let mut all = [0f32; SMALL];
                if len == SMALL {
                    all.iter_mut().zip(v).for_each(|(y, v)| *y = scale * *v as i8 as f32);
                    y.copy_from_slice(&all[..y.len()]);
                    continue;
                }
                for (y, v) in all.chunks_exact_mut(4).zip(v.chunks_exact(3)) {
                    let v = u32::from_le_bytes([v[0], v[1], v[2], 0]);
                    for (k, y) in y.iter_mut().enumerate() {
                        *y = scale * ((v >> (6 * k) & 63) as i32 - 32) as f32;
                    }
                }
                y.copy_from_slice(&all[..y.len()]);
            }
        };
        if precision != Precision::I8 {
            let mut w = vec![0f32; outputs * inputs];
            w.chunks_mut(inputs).enumerate().for_each(|(o, y)| row(o, y));
            return Some(Self::new(&w, outputs, inputs, precision));
        }
        let size = panel_bytes(precision, inputs);
        let mut data = vec![0u8; outputs.div_ceil(NR) * size];
        let all = Shared2::new(&mut data);
        pool.run(outputs.div_ceil(NR), |p| {
            // SAFETY: every panel is written by one task.
            let panel = unsafe { all.slice(p * size, size) };
            let mut w = vec![0f32; NR * inputs];
            for (o, y) in w.chunks_mut(inputs).enumerate().take(outputs - p * NR) {
                row(p * NR + o, y);
            }
            pack_i8(&w, inputs, panel);
        });
        Self::from_packed(Bytes::from_slice(&data), outputs, inputs, precision)
    }

    /// Wrap weights packed earlier by [`Linear::new`].
    pub fn from_packed(data: Bytes, outputs: usize, inputs: usize, precision: Precision) -> Option<Self> {
        (data.len() == outputs.div_ceil(NR) * panel_bytes(precision, inputs)).then_some(Self {
            inputs,
            outputs,
            precision,
            data,
        })
    }

    /// Wrap weights whose precision is only known from how long they are.
    pub fn from_any(data: Bytes, outputs: usize, inputs: usize) -> Option<Self> {
        [Precision::I8, Precision::I4, Precision::F16, Precision::F32]
            .into_iter()
            .find_map(|p| Self::from_packed(data.clone(), outputs, inputs, p))
    }

    /// The weights as [`Linear::new`] takes them, as exact as they are kept.
    pub fn unpack(&self) -> Vec<f32> {
        let mut w = vec![0f32; self.outputs * self.inputs];
        let bytes = self.data.as_slice::<u8>();
        let float = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let size = panel_bytes(self.precision, self.inputs);
        for (o, row) in w.chunks_mut(self.inputs).enumerate() {
            let (panel, o) = (o / NR * size, o % NR);
            for (i, w) in row.iter_mut().enumerate() {
                *w = match self.precision {
                    Precision::F32 => float(panel + (i * NR + o) * 4),
                    Precision::F16 => {
                        let at = panel + (i * NR + o) * 2;
                        from_bf16(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
                    }
                    Precision::I8 => {
                        let block = panel + i / BLOCK * (HEAD + BLOCK * NR);
                        let i = i % BLOCK;
                        float(block + o * 4) * bytes[block + HEAD + i / 4 * 4 * NR + o * 4 + i % 4] as i8 as f32
                    }
                    Precision::I4 => {
                        let block = panel + i / SMALL * SMALL_BYTES;
                        let i = i % SMALL;
                        let scale = from_bf16(u16::from_le_bytes([bytes[block + o * 2], bytes[block + o * 2 + 1]]));
                        let pair = bytes[block + SMALL_HEAD + i / 4 * 32 + o % 8 * 4 + i % 4];
                        scale * ((pair >> (o / 8 * 4) & 15) as f32 - 8.0)
                    }
                };
            }
        }
        w
    }

    /// `y +=` the weights of one output, for 4-bit weights.
    pub fn add_row(&self, y: &mut [f32], output: usize) {
        assert!(self.precision == Precision::I4 && output < self.outputs && y.len() == self.inputs);
        let panel = &self.data.as_slice::<u8>()[output / NR * panel_bytes(self.precision, self.inputs)..];
        let (o, shift) = (output % 8, output % NR / 8 * 4);
        for (y, block) in y.chunks_mut(SMALL).zip(panel.chunks_exact(SMALL_BYTES)) {
            let at = output % NR * 2;
            let scale = from_bf16(u16::from_le_bytes([block[at], block[at + 1]]));
            let mut w = [0u8; SMALL];
            for (w, b) in w.chunks_exact_mut(4).zip(block[SMALL_HEAD..].chunks_exact(32)) {
                w.copy_from_slice(&b[o * 4..][..4]);
            }
            for (y, w) in y.iter_mut().zip(w) {
                *y += scale * ((w >> shift & 15) as f32 - 8.0);
            }
        }
    }

    pub fn packed(&self) -> &[u8] {
        self.data.as_slice()
    }

    /// `y = x W^T` for `x` of `n x inputs`, `y` of `n x outputs`.
    pub fn forward(&self, pool: &Pool, x: &[f32], y: &mut [f32]) {
        forward_all(pool, &mut [Job { w: self, x, y }]);
    }

    /// Panels `from..to` for some rows.
    ///
    /// # Safety
    /// `x` and `y` must be valid up to the last row; only the columns of these
    /// panels are written.
    unsafe fn panels(&self, x: Input, all: std::ops::Range<usize>, y: *mut f32, from: usize, to: usize) {
        let size = panel_bytes(self.precision, self.inputs);
        let base = self.data.as_slice::<u8>().as_ptr();
        let block = if all.len() > 2 * ROWS { ROWS } else { all.len().max(1) };
        for first in all.clone().step_by(block) {
            let rows = block.min(all.end - first);
            let mut p = from;
            while p < to {
                let wide = match (x, rows) {
                    (Input::Float(_), _) => 1,
                    (_, 1) => 4,
                    (_, 2) => 2,
                    _ => 1,
                }
                .min(to - p);
                let wide = if wide == 3 { 2 } else { wide };
                if let (Input::I4 { q, stride, scale, offset, blocks }, 3..) = (x, rows) {
                    let mut out = [0f32; NR * 2 * ROWS];
                    for r in (0..rows).step_by(2 * ROWS) {
                        let (row, took) = (first + r, (rows - r).min(2 * ROWS));
                        let at = row * blocks;
                        let (q, scale, offset) = (q.add(row * stride), scale.add(at), offset.add(at));
                        i4_kernel(base.add(p * size), size, q, stride, scale, offset, blocks, took, 0, &mut out);
                        let len = NR.min(self.outputs - p * NR);
                        for k in 0..took {
                            let to = y.add((row + k) * self.outputs + p * NR);
                            std::ptr::copy_nonoverlapping(out.as_ptr().add(k * NR), to, len);
                        }
                    }
                    p += 1;
                    continue;
                }
                let mut r = 0;
                while r < rows {
                    let left = rows - r;
                    let row = first + r;
                    let mut out = [0f32; NR * 6];
                    let took = match x {
                        Input::Float(x) => {
                            let took = left.min(6);
                            f32_kernel(
                                base.add(p * size),
                                self.precision == Precision::F16,
                                self.inputs,
                                x.add(row * self.inputs),
                                took,
                                &mut out,
                            );
                            took
                        }
                        Input::I8 { q, stride, scale, blocks } => {
                            // Six rows keep both multipliers busy; avoid leaving a
                            // short rest that cannot.
                            let took = match (wide, left) {
                                (4, _) => 1,
                                (2, _) => left.min(2),
                                (_, 7 | 8) => 4,
                                (_, 9) => 5,
                                _ => left.min(6),
                            };
                            i8_kernel(
                                base.add(p * size),
                                size,
                                self.inputs,
                                q.add(row * stride),
                                stride,
                                scale.add(row * blocks),
                                blocks,
                                took,
                                wide,
                                &mut out,
                            );
                            took
                        }
                        Input::I4 { q, stride, scale, offset, blocks } => {
                            let took = if wide == 4 { 1 } else { left.min(2) };
                            i4_kernel(
                                base.add(p * size),
                                size,
                                q.add(row * stride),
                                stride,
                                scale.add(row * blocks),
                                offset.add(row * blocks),
                                blocks,
                                took,
                                wide,
                                &mut out,
                            );
                            took
                        }
                    };
                    for k in 0..took {
                        let from = p * NR;
                        let len = (wide * NR).min(self.outputs - from);
                        std::ptr::copy_nonoverlapping(
                            out.as_ptr().add(k * wide * NR),
                            y.add((row + k) * self.outputs + from),
                            len,
                        );
                    }
                    r += took;
                }
                p += wide;
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Input {
    Float(*const f32),
    /// Quantised rows of `stride` bytes and `blocks` scales each.
    I8 {
        q: *const u8,
        stride: usize,
        scale: *const f32,
        blocks: usize,
    },
    /// The same with signed bytes, and eight times the sum of each block.
    I4 {
        q: *const u8,
        stride: usize,
        scale: *const f32,
        offset: *const i32,
        blocks: usize,
    },
}
unsafe impl Send for Input {}
unsafe impl Sync for Input {}

pub struct Job<'a> {
    pub w: &'a Linear,
    pub x: &'a [f32],
    pub y: &'a mut [f32],
}

/// Run several products in one parallel region.
pub fn forward_all(pool: &Pool, jobs: &mut [Job]) {
    struct Part<'a> {
        w: &'a Linear,
        x: Input,
        y: Shared2<f32>,
        rows: std::ops::Range<usize>,
        from: usize,
        to: usize,
    }
    let key = |j: &Job| (j.x.as_ptr(), j.x.len(), j.w.precision);
    let mut quantised: Vec<((*const f32, usize, Precision), Quantised)> = Vec::new();
    for j in jobs.iter() {
        let whole = matches!(j.w.precision, Precision::I8 | Precision::I4);
        if whole && !quantised.iter().any(|q| q.0 == key(j)) {
            quantised.push((key(j), Quantised::new(pool, j.x, j.w.inputs, j.w.precision)));
        }
    }
    let mut parts = Vec::with_capacity(32);
    for j in jobs.iter_mut() {
        let n = j.x.len() / j.w.inputs;
        assert!(j.x.len() == n * j.w.inputs && j.y.len() == n * j.w.outputs, "matrix shapes do not match");
        let x = match j.w.precision {
            Precision::F32 | Precision::F16 => Input::Float(j.x.as_ptr()),
            _ => quantised.iter().find(|q| q.0 == key(j)).unwrap().1.input(),
        };
        let panels = j.w.outputs.div_ceil(NR);
        let work = n * j.w.inputs * j.w.outputs;
        let tasks = (work / GRAIN).clamp(1, pool.threads() * TASKS);
        // The kernels for one and two rows want several panels at a time.
        let wide = match n {
            0 | 1 => 4,
            2 => 2,
            _ => 1,
        };
        let step = panels.div_ceil(tasks).next_multiple_of(wide);
        // Matrices with few outputs are cut between rows as well.
        let row_step = n.div_ceil(tasks.div_ceil(panels.div_ceil(step))).next_multiple_of(ROWS).min(n.max(1));
        let y = Shared2::new(j.y);
        for from in (0..panels).step_by(step) {
            let to = (from + step).min(panels);
            parts.extend((0..n).step_by(row_step).map(|first| Part {
                w: j.w,
                x,
                y,
                rows: first..(first + row_step).min(n),
                from,
                to,
            }));
        }
    }
    pool.run_near(parts.len(), |i| {
        let p = &parts[i];
        // SAFETY: shapes were checked above and parts cover disjoint blocks.
        unsafe { p.w.panels(p.x, p.rows.clone(), p.y.at(0), p.from, p.to) }
    });
}

// ---------------------------------------------------------------- f32

#[inline(always)]
unsafe fn f32_rows<V: V8, const R: usize, const HALF: bool>(
    w: *const u8,
    inputs: usize,
    x: *const f32,
    out: &mut [f32; NR * 6],
) {
    let mut acc = [[V::splat(0.0); 2]; R];
    for i in 0..inputs {
        let (a, b) = if HALF {
            let w = w.cast::<u16>().add(i * NR);
            (V::load_half(w), V::load_half(w.add(8)))
        } else {
            let w = w.cast::<f32>().add(i * NR);
            (V::load(w), V::load(w.add(8)))
        };
        for (r, acc) in acc.iter_mut().enumerate() {
            let v = V::splat(*x.add(r * inputs + i));
            acc[0] = v.mul_add(a, acc[0]);
            acc[1] = v.mul_add(b, acc[1]);
        }
    }
    for (r, acc) in acc.iter().enumerate() {
        acc[0].store(out.as_mut_ptr().add(r * NR));
        acc[1].store(out.as_mut_ptr().add(r * NR + 8));
    }
}

#[inline(always)]
unsafe fn f32_kernel_imp<V: V8>(
    w: *const u8,
    half: bool,
    inputs: usize,
    x: *const f32,
    rows: usize,
    out: &mut [f32; NR * 6],
) {
    match (rows, half) {
        (1, false) => f32_rows::<V, 1, false>(w, inputs, x, out),
        (1, true) => f32_rows::<V, 1, true>(w, inputs, x, out),
        (2, false) => f32_rows::<V, 2, false>(w, inputs, x, out),
        (2, true) => f32_rows::<V, 2, true>(w, inputs, x, out),
        (3, false) => f32_rows::<V, 3, false>(w, inputs, x, out),
        (3, true) => f32_rows::<V, 3, true>(w, inputs, x, out),
        (4, false) => f32_rows::<V, 4, false>(w, inputs, x, out),
        (4, true) => f32_rows::<V, 4, true>(w, inputs, x, out),
        (5, false) => f32_rows::<V, 5, false>(w, inputs, x, out),
        (5, true) => f32_rows::<V, 5, true>(w, inputs, x, out),
        (_, false) => f32_rows::<V, 6, false>(w, inputs, x, out),
        (_, true) => f32_rows::<V, 6, true>(w, inputs, x, out),
    }
}
multiversion! {
    fn f32_kernel(w: *const u8, half: bool, inputs: usize, x: *const f32, rows: usize, out: &mut [f32; NR * 6]) = f32_kernel_imp;
}

// ---------------------------------------------------------------- i8

/// Activations as 8-bit integers with one scale per row and block. Values are
/// stored offset by 128 for the 8-bit VNNI kernel and as signed bytes otherwise.
struct Quantised {
    q: Vec<u8>,
    scale: Vec<f32>,
    /// For 4-bit weights: what their offset of 8 adds to the sum of each block.
    offset: Vec<i32>,
    stride: usize,
    blocks: usize,
}

impl Quantised {
    fn new(pool: &Pool, x: &[f32], inputs: usize, precision: Precision) -> Self {
        let n = x.len() / inputs;
        let (small, block) = (precision == Precision::I4, precision.block());
        let stride = inputs.next_multiple_of(if small { SMALL } else { 4 });
        let blocks = inputs.div_ceil(block);
        let bias = if !small && Isa::detect() == Isa::AvxVnni { 128 } else { 0 };
        let offset = vec![0; if small { n * blocks } else { 0 }];
        let mut out = Self { q: vec![bias; n * stride], scale: vec![0.0; n * blocks], offset, stride, blocks };
        let (q, scale) = (Shared2::new(&mut out.q), Shared2::new(&mut out.scale));
        let offset = Shared2::new(&mut out.offset);
        let tasks = (n * inputs / (8 * 1024)).clamp(1, pool.threads() * 2).min(n.max(1));
        pool.run(tasks, |t| {
            for r in n * t / tasks..n * (t + 1) / tasks {
                // SAFETY: every row belongs to exactly one task.
                let (q, s) = unsafe { (q.slice(r * stride, inputs), scale.slice(r * blocks, blocks)) };
                for (b, (x, q)) in x[r * inputs..][..inputs].chunks(block).zip(q.chunks_mut(block)).enumerate() {
                    s[b] = quantise(x, q, bias);
                    if small {
                        // SAFETY: as above.
                        unsafe { *offset.at(r * blocks + b) = 8 * sum_bytes(q) };
                    }
                }
            }
        });
        out
    }

    fn input(&self) -> Input {
        if !self.offset.is_empty() {
            return Input::I4 {
                q: self.q.as_ptr(),
                stride: self.stride,
                scale: self.scale.as_ptr(),
                offset: self.offset.as_ptr(),
                blocks: self.blocks,
            };
        }
        Input::I8 { q: self.q.as_ptr(), stride: self.stride, scale: self.scale.as_ptr(), blocks: self.blocks }
    }
}

fn sum_bytes(q: &[u8]) -> i32 {
    q.iter().map(|v| *v as i8 as i16).sum::<i16>() as i32
}

#[inline(always)]
unsafe fn quantise_imp<V: V8>(x: &[f32], q: &mut [u8], bias: u8) -> f32 {
    assert_eq!(x.len(), q.len());
    let whole = x.len() / 32 * 32;
    let zero = V::splat(0.0);
    let load = |p: *const f32| [V::load(p), V::load(p.add(8)), V::load(p.add(16)), V::load(p.add(24))];
    let mut top = [zero; 4];
    for i in (0..whole).step_by(32) {
        let v = load(x.as_ptr().add(i));
        for (top, v) in top.iter_mut().zip(v) {
            *top = v.max(zero.sub(v)).max(*top);
        }
    }
    let mut lanes = [0f32; 8];
    top[0].max(top[1]).max(top[2].max(top[3])).store(lanes.as_mut_ptr());
    let max = lanes.iter().copied().chain(x[whole..].iter().map(|v| v.abs())).fold(0f32, f32::max);
    if !(max > 0.0 && max.is_finite()) {
        q.fill(bias);
        return 0.0;
    }
    let inv = V::splat(127.0 / max);
    let scaled = |v: [V; 4]| [v[0].mul(inv), v[1].mul(inv), v[2].mul(inv), v[3].mul(inv)];
    for i in (0..whole).step_by(32) {
        V::store_bytes(scaled(load(x.as_ptr().add(i))), bias, q.as_mut_ptr().add(i));
    }
    if whole < x.len() {
        let (mut rest, mut bytes) = ([0f32; 32], [0u8; 32]);
        rest[..x.len() - whole].copy_from_slice(&x[whole..]);
        V::store_bytes(scaled(load(rest.as_ptr())), bias, bytes.as_mut_ptr());
        let len = x.len() - whole;
        q[whole..].copy_from_slice(&bytes[..len]);
    }
    max / 127.0
}
multiversion! { fn quantise(x: &[f32], q: &mut [u8], bias: u8) -> f32 = quantise_imp; }

/// Sixteen 32-bit accumulators and the four-way byte dot product on them.
trait Dot: Copy {
    unsafe fn zero() -> Self;
    /// `acc[o] += x[0..4] . w[o][0..4]`
    unsafe fn step(self, x: [u8; 4], w: *const i8) -> Self;
    /// `out[o] += acc[o] * scale * ws[o]`, removing the input offset if any.
    unsafe fn finish(self, offset: *const i32, scale: f32, ws: *const f32, out: *mut f32);
}

#[inline(always)]
unsafe fn i8_tile<D: Dot, const R: usize, const P: usize>(
    w: *const u8,
    panel: usize,
    inputs: usize,
    q: *const u8,
    stride: usize,
    scale: *const f32,
    blocks: usize,
    out: *mut f32,
) {
    let mut at = 0;
    for b in 0..blocks {
        let len = (inputs - b * BLOCK).min(BLOCK).div_ceil(4);
        let mut acc = [[D::zero(); P]; R];
        for i in 0..len {
            for (r, acc) in acc.iter_mut().enumerate() {
                let x = std::ptr::read_unaligned(q.add(r * stride + b * BLOCK + i * 4).cast::<[u8; 4]>());
                for (p, acc) in acc.iter_mut().enumerate() {
                    *acc = acc.step(x, w.add(p * panel + at + HEAD + i * 4 * NR).cast());
                }
            }
        }
        for (r, acc) in acc.iter().enumerate() {
            for (p, acc) in acc.iter().enumerate() {
                let head = w.add(p * panel + at);
                acc.finish(head.add(NR * 4).cast(), *scale.add(r * blocks + b), head.cast(), out.add((r * P + p) * NR));
            }
        }
        at += HEAD + len * 4 * NR;
    }
}

#[inline(always)]
unsafe fn i8_dispatch<D: Dot>(
    w: *const u8,
    panel: usize,
    inputs: usize,
    q: *const u8,
    stride: usize,
    scale: *const f32,
    blocks: usize,
    rows: usize,
    wide: usize,
    out: *mut f32,
) {
    match (rows, wide) {
        (1, 1) => i8_tile::<D, 1, 1>(w, panel, inputs, q, stride, scale, blocks, out),
        (1, 2) => i8_tile::<D, 1, 2>(w, panel, inputs, q, stride, scale, blocks, out),
        (1, 4) => i8_tile::<D, 1, 4>(w, panel, inputs, q, stride, scale, blocks, out),
        (2, 1) => i8_tile::<D, 2, 1>(w, panel, inputs, q, stride, scale, blocks, out),
        (2, 2) => i8_tile::<D, 2, 2>(w, panel, inputs, q, stride, scale, blocks, out),
        (3, 1) => i8_tile::<D, 3, 1>(w, panel, inputs, q, stride, scale, blocks, out),
        (4, 1) => i8_tile::<D, 4, 1>(w, panel, inputs, q, stride, scale, blocks, out),
        (5, 1) => i8_tile::<D, 5, 1>(w, panel, inputs, q, stride, scale, blocks, out),
        (6, 1) => i8_tile::<D, 6, 1>(w, panel, inputs, q, stride, scale, blocks, out),
        _ => unreachable!("no {rows}x{wide} tile"),
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn i8_kernel(
    w: *const u8,
    panel: usize,
    inputs: usize,
    q: *const u8,
    stride: usize,
    scale: *const f32,
    blocks: usize,
    rows: usize,
    wide: usize,
    out: &mut [f32; NR * 6],
) {
    let out = out.as_mut_ptr();
    match Isa::detect() {
        #[cfg(target_arch = "x86_64")]
        Isa::AvxVnni => {
            #[target_feature(enable = "avx2,fma,avxvnni")]
            #[allow(clippy::too_many_arguments)]
            unsafe fn f(
                w: *const u8,
                panel: usize,
                inputs: usize,
                q: *const u8,
                stride: usize,
                scale: *const f32,
                blocks: usize,
                rows: usize,
                wide: usize,
                out: *mut f32,
            ) {
                i8_dispatch::<x86::Vnni>(w, panel, inputs, q, stride, scale, blocks, rows, wide, out)
            }
            f(w, panel, inputs, q, stride, scale, blocks, rows, wide, out)
        }
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => {
            #[target_feature(enable = "avx2,fma")]
            #[allow(clippy::too_many_arguments)]
            unsafe fn f(
                w: *const u8,
                panel: usize,
                inputs: usize,
                q: *const u8,
                stride: usize,
                scale: *const f32,
                blocks: usize,
                rows: usize,
                wide: usize,
                out: *mut f32,
            ) {
                i8_dispatch::<x86::Avx2>(w, panel, inputs, q, stride, scale, blocks, rows, wide, out)
            }
            f(w, panel, inputs, q, stride, scale, blocks, rows, wide, out)
        }
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => i8_dispatch::<arm::Neon>(w, panel, inputs, q, stride, scale, blocks, rows, wide, out),
        _ => i8_dispatch::<Plain>(w, panel, inputs, q, stride, scale, blocks, rows, wide, out),
    }
}

// ---------------------------------------------------------------- i4

/// Sixteen accumulators for one block of 32 inputs and 4-bit weights.
trait Small: Copy {
    /// The weights of four inputs, one per byte.
    type Weights: Copy;
    unsafe fn zero() -> Self;
    unsafe fn load(w: *const u8) -> Self::Weights;
    /// `acc[o] += x[0..4] . w[o][0..4]`, at most eight times.
    unsafe fn step(self, x: [u8; 4], w: Self::Weights) -> Self;
    /// `out[o] += (acc[o] - offset) * scale * ws[o]`
    unsafe fn finish(self, offset: i32, scale: f32, ws: *const u8, out: *mut f32);
}

#[inline(always)]
unsafe fn i4_tile<D: Small, const R: usize, const P: usize>(
    w: *const u8,
    panel: usize,
    q: *const u8,
    stride: usize,
    scale: *const f32,
    offset: *const i32,
    blocks: usize,
    out: *mut f32,
) {
    for b in 0..blocks {
        let w = w.add(b * SMALL_BYTES);
        let mut acc = [[D::zero(); P]; R];
        for i in 0..SMALL / 4 {
            for p in 0..P {
                let w = D::load(w.add(p * panel + SMALL_HEAD + i * 32));
                for (r, acc) in acc.iter_mut().enumerate() {
                    let x = std::ptr::read_unaligned(q.add(r * stride + b * SMALL + i * 4).cast::<[u8; 4]>());
                    acc[p] = acc[p].step(x, w);
                }
            }
        }
        for (r, acc) in acc.iter().enumerate() {
            let at = r * blocks + b;
            for (p, acc) in acc.iter().enumerate() {
                acc.finish(*offset.add(at), *scale.add(at), w.add(p * panel), out.add((r * P + p) * NR));
            }
        }
    }
}

/// One panel for many rows, which take their turn on each block: its weights
/// are taken apart once and stay in the nearest cache.
#[inline(always)]
unsafe fn i4_many<D: Small>(
    w: *const u8,
    q: *const u8,
    stride: usize,
    scale: *const f32,
    offset: *const i32,
    blocks: usize,
    rows: usize,
    out: *mut f32,
) {
    #[inline(always)]
    unsafe fn some<D: Small, const R: usize>(
        weights: &[D::Weights; SMALL / 4],
        ws: *const u8,
        q: *const u8,
        stride: usize,
        (scale, offset, blocks): (*const f32, *const i32, usize),
        out: *mut f32,
    ) {
        let mut acc = [D::zero(); R];
        for (i, w) in weights.iter().enumerate() {
            for (r, acc) in acc.iter_mut().enumerate() {
                *acc = acc.step(std::ptr::read_unaligned(q.add(r * stride + i * 4).cast()), *w);
            }
        }
        for (r, acc) in acc.iter().enumerate() {
            acc.finish(*offset.add(r * blocks), *scale.add(r * blocks), ws, out.add(r * NR));
        }
    }
    std::slice::from_raw_parts_mut(out, rows * NR).fill(0.0);
    for b in 0..blocks {
        let w = w.add(b * SMALL_BYTES);
        let weights: [D::Weights; SMALL / 4] = std::array::from_fn(|i| D::load(w.add(SMALL_HEAD + i * 32)));
        let mut r = 0;
        while r < rows {
            let q = q.add(r * stride + b * SMALL);
            let rest = (scale.add(r * blocks + b), offset.add(r * blocks + b), blocks);
            let out = out.add(r * NR);
            let take = match rows - r {
                7 | 8 => 4,
                9 => 5,
                left => left.min(6),
            };
            match take {
                1 => some::<D, 1>(&weights, w, q, stride, rest, out),
                2 => some::<D, 2>(&weights, w, q, stride, rest, out),
                3 => some::<D, 3>(&weights, w, q, stride, rest, out),
                4 => some::<D, 4>(&weights, w, q, stride, rest, out),
                5 => some::<D, 5>(&weights, w, q, stride, rest, out),
                _ => some::<D, 6>(&weights, w, q, stride, rest, out),
            }
            r += take;
        }
    }
}

#[inline(always)]
unsafe fn i4_dispatch<D: Small>(
    w: *const u8,
    panel: usize,
    q: *const u8,
    stride: usize,
    scale: *const f32,
    offset: *const i32,
    blocks: usize,
    rows: usize,
    wide: usize,
    out: *mut f32,
) {
    match (rows, wide) {
        (_, 0) => i4_many::<D>(w, q, stride, scale, offset, blocks, rows, out),
        (1, 1) => i4_tile::<D, 1, 1>(w, panel, q, stride, scale, offset, blocks, out),
        (1, 2) => i4_tile::<D, 1, 2>(w, panel, q, stride, scale, offset, blocks, out),
        (1, 4) => i4_tile::<D, 1, 4>(w, panel, q, stride, scale, offset, blocks, out),
        (2, 1) => i4_tile::<D, 2, 1>(w, panel, q, stride, scale, offset, blocks, out),
        (2, 2) => i4_tile::<D, 2, 2>(w, panel, q, stride, scale, offset, blocks, out),
        _ => unreachable!("no {rows}x{wide} tile"),
    }
}

unsafe fn i4_kernel(
    w: *const u8,
    panel: usize,
    q: *const u8,
    stride: usize,
    scale: *const f32,
    offset: *const i32,
    blocks: usize,
    rows: usize,
    wide: usize,
    out: &mut [f32],
) {
    let out = out.as_mut_ptr();
    /// The kernel compiled for some instruction set.
    #[cfg(target_arch = "x86_64")]
    macro_rules! with {
        ($features:literal, $kind:ty) => {{
            #[target_feature(enable = $features)]
            #[allow(clippy::too_many_arguments)]
            unsafe fn f(
                w: *const u8,
                panel: usize,
                q: *const u8,
                stride: usize,
                scale: *const f32,
                offset: *const i32,
                blocks: usize,
                rows: usize,
                wide: usize,
                out: *mut f32,
            ) {
                i4_dispatch::<$kind>(w, panel, q, stride, scale, offset, blocks, rows, wide, out)
            }
            f(w, panel, q, stride, scale, offset, blocks, rows, wide, out)
        }};
    }
    match Isa::detect() {
        #[cfg(target_arch = "x86_64")]
        Isa::AvxVnni => with!("avx2,fma,avxvnni", x86::SmallVnni),
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => with!("avx2,fma", x86::SmallAvx2),
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => i4_dispatch::<arm::SmallNeon>(w, panel, q, stride, scale, offset, blocks, rows, wide, out),
        _ => i4_dispatch::<SmallPlain>(w, panel, q, stride, scale, offset, blocks, rows, wide, out),
    }
}

#[derive(Clone, Copy)]
struct SmallPlain([i32; NR]);
impl Small for SmallPlain {
    type Weights = [u8; 32];
    #[inline(always)]
    unsafe fn zero() -> Self {
        SmallPlain([0; NR])
    }
    #[inline(always)]
    unsafe fn load(w: *const u8) -> [u8; 32] {
        std::ptr::read_unaligned(w.cast())
    }
    #[inline(always)]
    unsafe fn step(mut self, x: [u8; 4], w: [u8; 32]) -> Self {
        for (i, w) in w.iter().enumerate() {
            let x = x[i % 4] as i8 as i32;
            self.0[i / 4] += x * (w & 15) as i32;
            self.0[8 + i / 4] += x * (w >> 4) as i32;
        }
        self
    }
    #[inline(always)]
    unsafe fn finish(self, offset: i32, scale: f32, ws: *const u8, out: *mut f32) {
        for o in 0..NR {
            let ws = from_bf16(u16::from_le_bytes([*ws.add(o * 2), *ws.add(o * 2 + 1)]));
            *out.add(o) += (self.0[o] - offset) as f32 * (scale * ws);
        }
    }
}

#[derive(Clone, Copy)]
struct Plain([i32; NR]);
impl Dot for Plain {
    #[inline(always)]
    unsafe fn zero() -> Self {
        Plain([0; NR])
    }
    #[inline(always)]
    unsafe fn step(mut self, x: [u8; 4], w: *const i8) -> Self {
        for o in 0..NR {
            for (k, x) in x.iter().enumerate() {
                self.0[o] += *x as i8 as i32 * *w.add(o * 4 + k) as i32;
            }
        }
        self
    }
    #[inline(always)]
    unsafe fn finish(self, _: *const i32, scale: f32, ws: *const f32, out: *mut f32) {
        for o in 0..NR {
            *out.add(o) += self.0[o] as f32 * scale * *ws.add(o);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Dot, Small};
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn finish(acc: [__m256i; 2], scale: f32, ws: *const f32, out: *mut f32) {
        let s = _mm256_set1_ps(scale);
        for (k, acc) in acc.into_iter().enumerate() {
            let w = _mm256_mul_ps(_mm256_loadu_ps(ws.add(k * 8)), s);
            let y = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), w, _mm256_loadu_ps(out.add(k * 8)));
            _mm256_storeu_ps(out.add(k * 8), y);
        }
    }

    /// Unsigned times signed with 32-bit accumulation in one instruction. The
    /// input carries an offset of 128, taken out again in `finish`.
    #[derive(Clone, Copy)]
    pub struct Vnni([__m256i; 2]);
    impl Dot for Vnni {
        #[inline(always)]
        unsafe fn zero() -> Self {
            Vnni([_mm256_setzero_si256(); 2])
        }
        #[inline(always)]
        unsafe fn step(self, x: [u8; 4], w: *const i8) -> Self {
            let x = _mm256_set1_epi32(i32::from_le_bytes(x));
            Vnni([
                _mm256_dpbusd_avx_epi32(self.0[0], x, _mm256_loadu_si256(w.cast())),
                _mm256_dpbusd_avx_epi32(self.0[1], x, _mm256_loadu_si256(w.add(32).cast())),
            ])
        }
        #[inline(always)]
        unsafe fn finish(self, offset: *const i32, scale: f32, ws: *const f32, out: *mut f32) {
            let a = _mm256_sub_epi32(self.0[0], _mm256_loadu_si256(offset.cast()));
            let b = _mm256_sub_epi32(self.0[1], _mm256_loadu_si256(offset.add(8).cast()));
            finish([a, b], scale, ws, out)
        }
    }

    #[inline(always)]
    unsafe fn add_products(acc: __m256i, x: __m256i, abs: __m256i, w: *const i8) -> __m256i {
        let w = _mm256_sign_epi8(_mm256_loadu_si256(w.cast()), x);
        let pairs = _mm256_maddubs_epi16(abs, w);
        _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)))
    }

    /// The same product from AVX2 parts: `|x| * sign(x) w`. Both factors stay
    /// within 127, so the 16-bit pair sums (at most 32 258) never saturate.
    #[derive(Clone, Copy)]
    pub struct Avx2([__m256i; 2]);
    impl Dot for Avx2 {
        #[inline(always)]
        unsafe fn zero() -> Self {
            Avx2([_mm256_setzero_si256(); 2])
        }
        #[inline(always)]
        unsafe fn step(self, x: [u8; 4], w: *const i8) -> Self {
            let x = _mm256_set1_epi32(i32::from_le_bytes(x));
            let abs = _mm256_abs_epi8(x);
            Avx2([add_products(self.0[0], x, abs, w), add_products(self.0[1], x, abs, w.add(32))])
        }
        #[inline(always)]
        unsafe fn finish(self, _: *const i32, scale: f32, ws: *const f32, out: *mut f32) {
            finish(self.0, scale, ws, out)
        }
    }

    #[inline(always)]
    unsafe fn halves(w: *const u8) -> [__m256i; 2] {
        let (w, low) = (_mm256_loadu_si256(w.cast()), _mm256_set1_epi8(15));
        [_mm256_and_si256(w, low), _mm256_and_si256(_mm256_srli_epi16::<4>(w), low)]
    }

    #[inline(always)]
    unsafe fn finish_small(acc: [__m256i; 2], offset: i32, scale: f32, ws: *const u8, out: *mut f32) {
        let (offset, scale) = (_mm256_set1_epi32(offset), _mm256_set1_ps(scale));
        for (k, acc) in acc.into_iter().enumerate() {
            let ws = _mm256_cvtepu16_epi32(_mm_loadu_si128(ws.add(k * 16).cast()));
            let ws = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_slli_epi32::<16>(ws)), scale);
            let y = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc, offset));
            _mm256_storeu_ps(out.add(k * 8), _mm256_fmadd_ps(y, ws, _mm256_loadu_ps(out.add(k * 8))));
        }
    }

    #[derive(Clone, Copy)]
    pub struct SmallVnni([__m256i; 2]);
    impl Small for SmallVnni {
        type Weights = [__m256i; 2];
        #[inline(always)]
        unsafe fn zero() -> Self {
            SmallVnni([_mm256_setzero_si256(); 2])
        }
        #[inline(always)]
        unsafe fn load(w: *const u8) -> [__m256i; 2] {
            halves(w)
        }
        #[inline(always)]
        unsafe fn step(self, x: [u8; 4], w: [__m256i; 2]) -> Self {
            let x = _mm256_set1_epi32(i32::from_le_bytes(x));
            SmallVnni([_mm256_dpbusd_avx_epi32(self.0[0], w[0], x), _mm256_dpbusd_avx_epi32(self.0[1], w[1], x)])
        }
        #[inline(always)]
        unsafe fn finish(self, offset: i32, scale: f32, ws: *const u8, out: *mut f32) {
            finish_small(self.0, offset, scale, ws, out)
        }
    }

    /// Pair sums reach at most 2 * 15 * 127, so the eight steps of a block fit
    /// 16 bits and are widened only once.
    #[derive(Clone, Copy)]
    pub struct SmallAvx2([__m256i; 2]);
    impl Small for SmallAvx2 {
        type Weights = [__m256i; 2];
        #[inline(always)]
        unsafe fn zero() -> Self {
            SmallAvx2([_mm256_setzero_si256(); 2])
        }
        #[inline(always)]
        unsafe fn load(w: *const u8) -> [__m256i; 2] {
            halves(w)
        }
        #[inline(always)]
        unsafe fn step(self, x: [u8; 4], w: [__m256i; 2]) -> Self {
            let x = _mm256_set1_epi32(i32::from_le_bytes(x));
            SmallAvx2([
                _mm256_add_epi16(self.0[0], _mm256_maddubs_epi16(w[0], x)),
                _mm256_add_epi16(self.0[1], _mm256_maddubs_epi16(w[1], x)),
            ])
        }
        #[inline(always)]
        unsafe fn finish(self, offset: i32, scale: f32, ws: *const u8, out: *mut f32) {
            let one = _mm256_set1_epi16(1);
            finish_small(self.0.map(|v| _mm256_madd_epi16(v, one)), offset, scale, ws, out)
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::{Dot, Small, NR};
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub struct Neon([int32x4_t; 4]);
    impl Dot for Neon {
        #[inline(always)]
        unsafe fn zero() -> Self {
            Neon([vdupq_n_s32(0); 4])
        }
        #[inline(always)]
        unsafe fn step(mut self, x: [u8; 4], w: *const i8) -> Self {
            let x = vreinterpretq_s8_s32(vdupq_n_s32(i32::from_le_bytes(x)));
            for (k, acc) in self.0.iter_mut().enumerate() {
                let w = vld1q_s8(w.add(k * 16));
                // Four products of at most 127^2 fit neither 16-bit lane, so
                // widen pairwise: (p0 + p1) and (p2 + p3), then add across.
                let lo = vpaddlq_s16(vmull_s8(vget_low_s8(x), vget_low_s8(w)));
                let hi = vpaddlq_s16(vmull_high_s8(x, w));
                *acc = vaddq_s32(*acc, vpaddq_s32(lo, hi));
            }
            self
        }
        #[inline(always)]
        unsafe fn finish(self, _: *const i32, scale: f32, ws: *const f32, out: *mut f32) {
            for k in 0..NR / 4 {
                let w = vmulq_n_f32(vld1q_f32(ws.add(k * 4)), scale);
                vst1q_f32(out.add(k * 4), vfmaq_f32(vld1q_f32(out.add(k * 4)), vcvtq_f32_s32(self.0[k]), w));
            }
        }
    }

    #[derive(Clone, Copy)]
    pub struct SmallNeon([int32x4_t; 4]);
    impl Small for SmallNeon {
        type Weights = [int8x16_t; 4];
        #[inline(always)]
        unsafe fn zero() -> Self {
            SmallNeon([vdupq_n_s32(0); 4])
        }
        #[inline(always)]
        unsafe fn load(w: *const u8) -> [int8x16_t; 4] {
            let (a, b, low) = (vld1q_u8(w), vld1q_u8(w.add(16)), vdupq_n_u8(15));
            [vandq_u8(a, low), vandq_u8(b, low), vshrq_n_u8::<4>(a), vshrq_n_u8::<4>(b)].map(|v| vreinterpretq_s8_u8(v))
        }
        #[inline(always)]
        unsafe fn step(mut self, x: [u8; 4], w: [int8x16_t; 4]) -> Self {
            let x = vreinterpretq_s8_s32(vdupq_n_s32(i32::from_le_bytes(x)));
            for (acc, w) in self.0.iter_mut().zip(w) {
                // Pairs of products fit 16 bits.
                let pairs = vpaddq_s16(vmull_s8(vget_low_s8(x), vget_low_s8(w)), vmull_high_s8(x, w));
                *acc = vpadalq_s16(*acc, pairs);
            }
            self
        }
        #[inline(always)]
        unsafe fn finish(self, offset: i32, scale: f32, ws: *const u8, out: *mut f32) {
            for (k, acc) in self.0.into_iter().enumerate() {
                let ws = vreinterpret_u16_u8(vld1_u8(ws.add(k * 8)));
                let ws = vmulq_n_f32(vreinterpretq_f32_u32(vshll_n_u16::<16>(ws)), scale);
                let y = vcvtq_f32_s32(vsubq_s32(acc, vdupq_n_s32(offset)));
                vst1q_f32(out.add(k * 4), vfmaq_f32(vld1q_f32(out.add(k * 4)), y, ws));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s as f32 / u32::MAX as f32 * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn groups_are_read_as_they_were_written() {
        let pool = Pool::new(4);
        // The last group and the last panel are not full.
        let (outputs, inputs) = (NR + 3, 2 * SMALL + 5);
        let groups = inputs.div_ceil(SMALL);
        let scale = |o: usize, g: usize| 0.25 * (1 + (o + g) % 3) as f32;
        for bits in [6, 8] {
            let half = 1i32 << (bits - 1);
            let value = |o: usize, i: usize| (o * 31 + i * 7) as i32 % (2 * half) - half;
            let mut bytes = Vec::new();
            for o in 0..outputs {
                for g in 0..groups {
                    bytes.extend(&scale(o, g).to_bits().to_le_bytes()[2..]);
                }
            }
            for o in 0..outputs {
                for four in (0..groups * SMALL).step_by(4) {
                    let v = std::array::from_fn::<i32, 4, _>(|k| value(o, four + k));
                    if bits == 8 {
                        bytes.extend(v.map(|v| v as i8 as u8));
                    } else {
                        let all = v.iter().rev().fold(0u32, |a, v| a << 6 | (v + 32) as u32);
                        bytes.extend(&all.to_le_bytes()[..3]);
                    }
                }
            }
            let want: Vec<f32> = (0..outputs * inputs)
                .map(|k| scale(k / inputs, k % inputs / SMALL) * value(k / inputs, k % inputs) as f32)
                .collect();
            let read = |p| Linear::from_groups(&pool, &bytes, outputs, inputs, p).unwrap().unpack();
            assert_eq!(read(Precision::F32), want, "{bits} bits");
            assert_eq!(read(Precision::I8), Linear::new(&want, outputs, inputs, Precision::I8).unpack());
            bytes.pop();
            assert!(Linear::from_groups(&pool, &bytes, outputs, inputs, Precision::I8).is_none());
        }
    }

    #[test]
    fn products_match_a_naive_loop() {
        let pool = Pool::new(4);
        for (n, inputs, outputs) in
            [(1, 768, 3072), (2, 768, 256), (3, 240, 256), (5, 256, 240), (61, 192, 419), (7, 8, 512)]
        {
            let (w, x) = (noise(inputs * outputs, 7), noise(n * inputs, 9));
            let mut want = vec![0f32; n * outputs];
            for r in 0..n {
                for o in 0..outputs {
                    want[r * outputs + o] = (0..inputs).map(|i| x[r * inputs + i] * w[o * inputs + i]).sum();
                }
            }
            for (precision, tolerance) in
                [(Precision::F32, 1e-5), (Precision::F16, 3e-3), (Precision::I8, 0.012), (Precision::I4, 0.09)]
            {
                let l = Linear::new(&w, outputs, inputs, precision);
                let mut y = vec![0f32; n * outputs];
                l.forward(&pool, &x, &mut y);
                // Unpacking and packing again changes nothing.
                let again = Linear::new(&l.unpack(), outputs, inputs, precision);
                assert!(precision == Precision::I8 || again.unpack() == l.unpack(), "{precision:?}");
                let worst = l.unpack().iter().zip(&w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(worst < 0.2, "{precision:?}: {worst}");
                let err: f32 = y.iter().zip(&want).map(|(a, b)| (a - b).powi(2)).sum();
                let norm: f32 = want.iter().map(|v| v * v).sum();
                let rel = (err / norm).sqrt();
                assert!(rel < tolerance, "{precision:?} {n}x{inputs}x{outputs}: {rel}");
            }
        }
    }

    /// What is spoken must not depend on what else is: neither on the rows
    /// computed along with one, nor on how the work is shared out.
    #[test]
    fn a_row_does_not_depend_on_its_neighbours() {
        for (inputs, outputs) in [(768, 256), (100, 1030)] {
            for precision in [Precision::F32, Precision::F16, Precision::I8, Precision::I4] {
                let l = Linear::new(&noise(inputs * outputs, 3), outputs, inputs, precision);
                let x = noise(75 * inputs, 5);
                let mut alone = vec![0f32; 75 * outputs];
                let one = Pool::new(1);
                x.chunks(inputs).zip(alone.chunks_mut(outputs)).for_each(|(x, y)| l.forward(&one, x, y));
                let pool = Pool::new(5);
                for n in [2, 3, 5, 6, 7, 8, 9, 10, 11, 16, 24, 48, 49, 75] {
                    let mut y = vec![0f32; n * outputs];
                    l.forward(&pool, &x[..n * inputs], &mut y);
                    assert!(y == alone[..n * outputs], "{precision:?} {n}x{inputs}x{outputs}");
                }
            }
        }
    }

    #[test]
    fn activations_are_rounded_to_even() {
        for bias in [0u8, 128] {
            for n in [1, 31, 32, 128, 101] {
                let mut x: Vec<f32> = (0..n).map(|i| (i * 37 % 255) as f32 / 2.0 - 63.0).collect();
                x[n / 2] = -127.0;
                let mut q = vec![0u8; n];
                assert_eq!(quantise(&x, &mut q, bias), 1.0);
                for (x, q) in x.iter().zip(&q) {
                    assert_eq!(q.wrapping_sub(bias) as i8 as f32, x.round_ties_even(), "{x}");
                }
            }
        }
        let mut q = [7u8; 40];
        assert_eq!(quantise(&[0.0; 40], &mut q, 128), 0.0);
        assert_eq!(q, [128; 40]);
    }

    /// Every input and weight at full scale: the case where 8-bit kernels that
    /// let pair sums saturate go wrong.
    #[test]
    fn full_scale_values_do_not_saturate() {
        let pool = Pool::new(1);
        for precision in [Precision::I8, Precision::I4] {
            for (w, x) in [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
                let l = Linear::new(&vec![w; 64 * 32], 32, 64, precision);
                let mut y = vec![0f32; 32];
                l.forward(&pool, &vec![x; 64], &mut y);
                assert!(y.iter().all(|v| (v - 64.0 * w * x).abs() < 1e-3), "{y:?}");
            }
        }
    }

    /// Weights rounded with more care elsewhere must arrive as they are.
    #[test]
    fn weights_on_a_grid_are_kept() {
        for (n, scale) in [0.013f32, -0.4, 7.0, 1e-5].into_iter().enumerate() {
            let scale = from_bf16(to_bf16(scale));
            let mut w: Vec<f32> = (0..32).map(|i| ((i * 7 + n * 5) % 16) as f32 - 8.0).collect();
            for most in [8.0, 5.0, 1.0] {
                w.iter_mut().for_each(|v| *v = v.clamp(-most, most.min(7.0)));
                let w: Vec<f32> = w.iter().map(|v| v * scale).collect();
                let s = small_scale(&w);
                assert!(w.iter().all(|v| small_value(*v, s) as f32 * s == *v), "{scale} {most}");
            }
        }
    }

    #[test]
    fn single_rows() {
        let (outputs, inputs) = (40, 96);
        let w: Vec<f32> = (0..outputs * inputs).map(|i| ((i * 37 % 101) as f32 - 50.0) / 70.0).collect();
        let l = Linear::new(&w, outputs, inputs, Precision::I4);
        for (o, row) in l.unpack().chunks(inputs).enumerate() {
            let mut y = vec![1.0; inputs];
            l.add_row(&mut y, o);
            assert!(y.iter().zip(row).all(|(y, w)| *y == 1.0 + w), "{o}");
        }
    }
}
