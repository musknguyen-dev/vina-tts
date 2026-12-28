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

use crate::bytes::Bytes;
use crate::pool::{Pool, Shared2};
use crate::simd::{multiversion, Isa, V8};

const NR: usize = 16;
/// Inputs that share a scale.
const BLOCK: usize = 128;
/// Scales and offset corrections in front of each block.
const HEAD: usize = NR * 8;
/// Multiply-adds worth handing to another thread.
const GRAIN: usize = 48 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    F32,
    I8,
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
        Precision::I8 => inputs.div_ceil(BLOCK) * HEAD + inputs.next_multiple_of(4) * NR,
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
        };
        Self { inputs, outputs, precision, data }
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

    pub fn packed(&self) -> &[u8] {
        self.data.as_slice()
    }

    /// `y = x W^T` for `x` of `n x inputs`, `y` of `n x outputs`.
    pub fn forward(&self, pool: &Pool, x: &[f32], y: &mut [f32]) {
        forward_all(pool, &mut [Job { w: self, x, y }]);
    }

    /// Panels `from..to` for all rows.
    ///
    /// # Safety
    /// `y` must be valid for `n * outputs` values; only the columns of these
    /// panels are written.
    unsafe fn panels(&self, x: Input, n: usize, y: *mut f32, from: usize, to: usize) {
        let size = panel_bytes(self.precision, self.inputs);
        let base = self.data.as_slice::<u8>().as_ptr();
        // Enough rows to reuse a panel, few enough for the inputs to stay in L1/L2.
        let block = if n > 48 { 24 } else { n.max(1) };
        for first in (0..n).step_by(block) {
            let rows = block.min(n - first);
            let mut p = from;
            while p < to {
                let wide = match (x, rows) {
                    (Input::F32(_), _) => 1,
                    (_, 1) => 4,
                    (_, 2) => 2,
                    _ => 1,
                }
                .min(to - p);
                let wide = if wide == 3 { 2 } else { wide };
                let mut r = 0;
                while r < rows {
                    let left = rows - r;
                    let row = first + r;
                    let mut out = [0f32; NR * 6];
                    let took = match x {
                        Input::F32(x) => {
                            let took = left.min(6);
                            f32_kernel(
                                base.add(p * size).cast(),
                                self.inputs,
                                x.add(row * self.inputs),
                                took,
                                &mut out,
                            );
                            took
                        }
                        Input::I8 { q, stride, scale, blocks } => {
                            let took = if wide > 1 { left.min(2) } else { left.min(4) };
                            let took = if wide == 4 { 1 } else { took };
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
    F32(*const f32),
    /// Quantised rows of `stride` bytes and `blocks` scales each.
    I8 {
        q: *const u8,
        stride: usize,
        scale: *const f32,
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
        n: usize,
        from: usize,
        to: usize,
    }
    let mut quantised: Vec<(*const f32, usize, Quantised)> = Vec::new();
    for j in jobs.iter() {
        let key = (j.x.as_ptr(), j.x.len());
        if j.w.precision == Precision::I8 && !quantised.iter().any(|q| (q.0, q.1) == key) {
            quantised.push((key.0, key.1, Quantised::new(pool, j.x, j.w.inputs)));
        }
    }
    let mut parts = Vec::with_capacity(32);
    for j in jobs.iter_mut() {
        let n = j.x.len() / j.w.inputs;
        assert!(j.x.len() == n * j.w.inputs && j.y.len() == n * j.w.outputs, "matrix shapes do not match");
        let x = match j.w.precision {
            Precision::F32 => Input::F32(j.x.as_ptr()),
            Precision::I8 => quantised.iter().find(|q| (q.0, q.1) == (j.x.as_ptr(), j.x.len())).unwrap().2.input(),
        };
        let panels = j.w.outputs.div_ceil(NR);
        let work = n * j.w.inputs * j.w.outputs;
        // Multiples of four panels let the single-row kernel run at full width.
        let step = panels.div_ceil((work / GRAIN).clamp(1, pool.threads() * 3)).next_multiple_of(4);
        let y = Shared2::new(j.y);
        parts.extend((0..panels).step_by(step).map(|from| Part {
            w: j.w,
            x,
            y,
            n,
            from,
            to: (from + step).min(panels),
        }));
    }
    pool.run(parts.len(), |i| {
        let p = &parts[i];
        // SAFETY: shapes were checked above and parts cover disjoint columns.
        unsafe { p.w.panels(p.x, p.n, p.y.at(0), p.from, p.to) }
    });
}

// ---------------------------------------------------------------- f32

#[inline(always)]
unsafe fn f32_rows<V: V8, const R: usize>(w: *const f32, inputs: usize, x: *const f32, out: &mut [f32; NR * 6]) {
    let mut acc = [[V::splat(0.0); 2]; R];
    for i in 0..inputs {
        let (a, b) = (V::load(w.add(i * NR)), V::load(w.add(i * NR + 8)));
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
unsafe fn f32_kernel_imp<V: V8>(w: *const f32, inputs: usize, x: *const f32, rows: usize, out: &mut [f32; NR * 6]) {
    match rows {
        1 => f32_rows::<V, 1>(w, inputs, x, out),
        2 => f32_rows::<V, 2>(w, inputs, x, out),
        3 => f32_rows::<V, 3>(w, inputs, x, out),
        4 => f32_rows::<V, 4>(w, inputs, x, out),
        5 => f32_rows::<V, 5>(w, inputs, x, out),
        _ => f32_rows::<V, 6>(w, inputs, x, out),
    }
}
multiversion! {
    fn f32_kernel(w: *const f32, inputs: usize, x: *const f32, rows: usize, out: &mut [f32; NR * 6]) = f32_kernel_imp;
}

// ---------------------------------------------------------------- i8

/// Activations as 8-bit integers with one scale per row and block. Values are
/// stored offset by 128 for the VNNI kernel and as signed bytes otherwise.
struct Quantised {
    q: Vec<u8>,
    scale: Vec<f32>,
    stride: usize,
    blocks: usize,
}

impl Quantised {
    fn new(pool: &Pool, x: &[f32], inputs: usize) -> Self {
        let n = x.len() / inputs;
        let (stride, blocks) = (inputs.next_multiple_of(4), inputs.div_ceil(BLOCK));
        let bias = if Isa::detect() == Isa::AvxVnni { 128 } else { 0 };
        let mut out = Self { q: vec![bias; n * stride], scale: vec![0.0; n * blocks], stride, blocks };
        let (q, scale) = (Shared2::new(&mut out.q), Shared2::new(&mut out.scale));
        let tasks = if n * inputs > 64 * 1024 { n.min(pool.threads() * 2) } else { 1 };
        pool.run(tasks, |t| {
            for r in n * t / tasks..n * (t + 1) / tasks {
                // SAFETY: every row belongs to exactly one task.
                let (q, s) = unsafe { (q.slice(r * stride, inputs), scale.slice(r * blocks, blocks)) };
                for (b, (x, q)) in x[r * inputs..][..inputs].chunks(BLOCK).zip(q.chunks_mut(BLOCK)).enumerate() {
                    s[b] = quantise(x, q, bias);
                }
            }
        });
        out
    }

    fn input(&self) -> Input {
        Input::I8 { q: self.q.as_ptr(), stride: self.stride, scale: self.scale.as_ptr(), blocks: self.blocks }
    }
}

#[inline(always)]
unsafe fn quantise_imp<V: V8>(x: &[f32], q: &mut [u8], bias: u8) -> f32 {
    let mut max = 0f32;
    for v in x {
        max = max.max(v.abs());
    }
    if !(max > 0.0 && max.is_finite()) {
        q.fill(bias);
        return 0.0;
    }
    let inv = V::splat(127.0 / max);
    let mut lanes = [0f32; 8];
    for (x, q) in x.chunks(8).zip(q.chunks_mut(8)) {
        lanes[..x.len()].copy_from_slice(x);
        V::load(lanes.as_ptr()).mul(inv).round().store(lanes.as_mut_ptr());
        for (q, v) in q.iter_mut().zip(&lanes) {
            *q = (*v as i32 as u8).wrapping_add(bias);
        }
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
    use super::Dot;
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
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::{Dot, NR};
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
            for (precision, tolerance) in [(Precision::F32, 1e-5), (Precision::I8, 0.012)] {
                let l = Linear::new(&w, outputs, inputs, precision);
                let mut y = vec![0f32; n * outputs];
                l.forward(&pool, &x, &mut y);
                let err: f32 = y.iter().zip(&want).map(|(a, b)| (a - b).powi(2)).sum();
                let norm: f32 = want.iter().map(|v| v * v).sum();
                let rel = (err / norm).sqrt();
                assert!(rel < tolerance, "{precision:?} {n}x{inputs}x{outputs}: {rel}");
            }
        }
    }

    /// Every input and weight at full scale: the case where 8-bit kernels that
    /// let pair sums saturate go wrong.
    #[test]
    fn full_scale_values_do_not_saturate() {
        let pool = Pool::new(1);
        let l = Linear::new(&vec![-1.0; 64 * 32], 32, 64, Precision::I8);
        let mut y = vec![0f32; 32];
        l.forward(&pool, &vec![1.0; 64], &mut y);
        assert!(y.iter().all(|v| (v + 64.0).abs() < 1e-3), "{y:?}");
    }
}
