//! Vector math: activations, normalisation, softmax.

use crate::simd::{multiversion, V8};

/// `e^x`, accurate to about two units in the last place (Cephes `expf`).
///
/// Bounded below by `e^-60`, which is nothing next to 1 but keeps products
/// with it out of the subnormal range, where x86 is a hundred times slower.
#[inline(always)]
unsafe fn exp<V: V8>(x: V) -> V {
    let x = x.min(V::splat(88.0)).max(V::splat(-60.0));
    let n = x.mul(V::splat(std::f32::consts::LOG2_E)).round();
    let r = n.mul_add(V::splat(-0.693_359_4), x);
    let r = n.mul_add(V::splat(2.121_944_4e-4), r);
    let mut p = V::splat(1.987_569_1e-4);
    for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5, 1.0, 1.0] {
        p = p.mul_add(r, V::splat(c));
    }
    p.mul(n.exp2i())
}

/// Replace every value `$v` of the slice `$x` by `$f`.
///
/// A macro and not a function that takes a closure: closures do not inherit
/// the instruction set of the function around them, and end up as calls with
/// their arguments in memory, ten times slower.
macro_rules! map {
    ($V:ty, $x:expr, |$v:ident| $f:expr) => {{
        let x: &mut [f32] = $x;
        let n = x.len() / 8 * 8;
        let p = x.as_mut_ptr();
        let mut i = 0;
        while i < n {
            let $v = <$V>::load(p.add(i));
            $f.store(p.add(i));
            i += 8;
        }
        if n < x.len() {
            let mut tail = [0f32; 8];
            tail[..x.len() - n].copy_from_slice(&x[n..]);
            let $v = <$V>::load(tail.as_ptr());
            $f.store(tail.as_mut_ptr());
            let len = x.len() - n;
            x[n..].copy_from_slice(&tail[..len]);
        }
    }};
}

#[inline(always)]
unsafe fn silu_gate_imp<V: V8>(up: &mut [f32], gate: &[f32]) {
    assert!(up.len() == gate.len() && up.len() % 8 == 0);
    for i in (0..up.len()).step_by(8) {
        let g = V::load(gate.as_ptr().add(i));
        let s = g.div(V::splat(1.0).add(exp(V::splat(0.0).sub(g))));
        V::load(up.as_ptr().add(i)).mul(s).store(up.as_mut_ptr().add(i));
    }
}
multiversion! {
    /// `up *= gate * sigmoid(gate)`
    pub fn silu_gate(up: &mut [f32], gate: &[f32]) = silu_gate_imp;
}

/// `erfc(a)` for `a >= 0`: Abramowitz & Stegun 7.1.26.
#[inline(always)]
unsafe fn erfc<V: V8>(a: V) -> V {
    let t = V::splat(1.0).div(a.mul_add(V::splat(0.327_591_1), V::splat(1.0)));
    let mut p = V::splat(1.061_405_4);
    for c in [-1.453_152, 1.421_413_7, -0.284_496_74, 0.254_829_6] {
        p = p.mul_add(t, V::splat(c));
    }
    p.mul(t).mul(exp(V::splat(0.0).sub(a.mul(a))))
}

#[inline(always)]
unsafe fn erf_imp<V: V8>(x: &mut [f32]) {
    map!(V, x, |x| {
        let a = x.max(V::splat(0.0).sub(x));
        let sign = x.div(a.max(V::splat(1e-30)));
        sign.mul(V::splat(1.0).sub(erfc(a)))
    });
}
multiversion! { pub fn erf(x: &mut [f32]) = erf_imp; }

/// Exact GELU, `x * (1 + erf(x / sqrt 2)) / 2`, to about 1.5e-7 (`f32` rounding).
#[inline(always)]
unsafe fn gelu_imp<V: V8>(x: &mut [f32]) {
    map!(V, x, |x| {
        let zero = V::splat(0.0);
        let a = x.max(zero.sub(x)).mul(V::splat(std::f32::consts::FRAC_1_SQRT_2));
        // q = erfc(|x| / sqrt 2) / 2, so gelu = max(x, 0) - |x| q.
        let q = erfc(a).mul(V::splat(0.5));
        let abs = x.max(zero.sub(x));
        x.max(zero).sub(abs.mul(q))
    });
}
multiversion! { pub fn gelu(x: &mut [f32]) = gelu_imp; }

#[inline(always)]
unsafe fn dot_imp<V: V8>(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut s = [V::splat(0.0); 4];
    let mut i = 0;
    while i + 32 <= n {
        for (k, s) in s.iter_mut().enumerate() {
            *s = V::load(pa.add(i + k * 8)).mul_add(V::load(pb.add(i + k * 8)), *s);
        }
        i += 32;
    }
    while i + 8 <= n {
        s[0] = V::load(pa.add(i)).mul_add(V::load(pb.add(i)), s[0]);
        i += 8;
    }
    let mut r = s[0].add(s[1]).add(s[2].add(s[3])).sum();
    while i < n {
        r += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    r
}
multiversion! { pub fn dot(a: &[f32], b: &[f32]) -> f32 = dot_imp; }

#[inline(always)]
unsafe fn axpy_imp<V: V8>(y: &mut [f32], a: f32, x: &[f32]) {
    assert_eq!(y.len(), x.len());
    let (py, px) = (y.as_mut_ptr(), x.as_ptr());
    let va = V::splat(a);
    let mut i = 0;
    while i + 8 <= y.len() {
        V::load(px.add(i)).mul_add(va, V::load(py.add(i))).store(py.add(i));
        i += 8;
    }
    while i < y.len() {
        *py.add(i) += a * *px.add(i);
        i += 1;
    }
}
multiversion! {
    /// `y += a * x`
    pub fn axpy(y: &mut [f32], a: f32, x: &[f32]) = axpy_imp;
}

/// Root-mean-square norm: `out = x * w / sqrt(mean(x^2) + eps)`.
pub fn rms_norm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let s = 1.0 / (dot(x, x) / x.len() as f32 + eps).sqrt();
    for ((o, x), w) in out.iter_mut().zip(x).zip(w) {
        *o = x * w * s;
    }
}

/// Layer norm with weight and bias.
pub fn layer_norm(out: &mut [f32], x: &[f32], w: &[f32], b: &[f32], eps: f32) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    for (o, x) in out.iter_mut().zip(x) {
        *o = x - mean;
    }
    let s = 1.0 / (dot(out, out) / n + eps).sqrt();
    for ((o, w), b) in out.iter_mut().zip(w).zip(b) {
        *o = *o * s * w + b;
    }
}

#[inline(always)]
unsafe fn softmax_imp<V: V8>(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    map!(V, x, |v| exp(v.sub(V::splat(max))));
    let s = 1.0 / x.iter().sum::<f32>();
    map!(V, x, |v| v.mul(V::splat(s)));
}
multiversion! { pub fn softmax(x: &mut [f32]) = softmax_imp; }

#[inline(always)]
unsafe fn exp_minus_imp<V: V8>(x: &mut [f32], shift: f32) -> f32 {
    map!(V, x, |v| exp(v.sub(V::splat(shift))));
    let mut s = V::splat(0.0);
    let n = x.len() / 8 * 8;
    for i in (0..n).step_by(8) {
        s = s.add(V::load(x.as_ptr().add(i)));
    }
    s.sum() + x[n..].iter().sum::<f32>()
}
multiversion! {
    /// `x = exp(x - shift)`; returns the sum.
    pub fn exp_minus(x: &mut [f32], shift: f32) -> f32 = exp_minus_imp;
}

#[inline(always)]
unsafe fn max_imp<V: V8>(x: &[f32]) -> f32 {
    let n = x.len() / 8 * 8;
    let mut m = V::splat(f32::NEG_INFINITY);
    for i in (0..n).step_by(8) {
        m = m.max(V::load(x.as_ptr().add(i)));
    }
    let mut lanes = [0f32; 8];
    m.store(lanes.as_mut_ptr());
    lanes.iter().chain(&x[n..]).copied().fold(f32::NEG_INFINITY, f32::max)
}
multiversion! { pub fn max(x: &[f32]) -> f32 = max_imp; }

pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, v) in x.iter().enumerate() {
        if *v > x[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activations_match_the_definitions() {
        let xs: Vec<f32> = (-803..803).map(|i| i as f32 * 0.0123).collect();
        let mut g = xs.clone();
        gelu(&mut g);
        for (x, y) in xs.iter().zip(&g) {
            // Reference erf by its Taylor series in f64.
            let z = *x as f64 / 2f64.sqrt();
            let (mut term, mut sum, mut k) = (z, z, 0.0);
            while k < 200.0 {
                k += 1.0;
                term *= -z * z / k;
                sum += term / (2.0 * k + 1.0);
            }
            let erf = if z.abs() > 4.0 { z.signum() } else { sum * 2.0 / std::f64::consts::PI.sqrt() };
            let want = *x as f64 * 0.5 * (1.0 + erf);
            assert!((want - *y as f64).abs() < 2e-6 * (1.0 + x.abs() as f64), "{x}: {want} {y}");
        }
        let gate: Vec<f32> = xs[..1600].to_vec();
        let mut up = vec![2.0; 1600];
        silu_gate(&mut up, &gate);
        for (x, y) in gate.iter().zip(&up) {
            let want = 2.0 * x / (1.0 + (-x).exp());
            assert!((want - y).abs() < 4e-6 * (1.0 + x.abs()), "{x}: {want} {y}");
        }
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut x: Vec<f32> = (0..53).map(|i| (i as f32 * 1.7).sin() * 9.0).collect();
        softmax(&mut x);
        assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(x.iter().all(|v| *v >= 0.0));
    }
}
