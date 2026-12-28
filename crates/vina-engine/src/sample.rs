//! Drawing codes from logits.

use std::collections::VecDeque;

use crate::codec::{CODEBOOKS, CODEBOOK_SIZE};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// 0 always takes the most likely code.
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// Divides the score of codes heard in the last `window` frames.
    pub repetition_penalty: f32,
    pub window: usize,
}

impl Default for Sampling {
    fn default() -> Self {
        Self { temperature: 0.8, top_k: 25, top_p: 0.95, repetition_penalty: 1.2, window: 64 }
    }
}

/// PCG-XSH-RR: small, fast and the same on every platform.
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut r = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x853c_49e6_748f_ea9b);
        r.next();
        r.next();
        r
    }
    fn next(&mut self) -> u32 {
        let s = self.0;
        self.0 = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((((s >> 18) ^ s) >> 27) as u32).rotate_right((s >> 59) as u32)
    }
    /// Uniform in `0..1`.
    pub fn uniform(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 24) as f32
    }
}

pub struct Sampler {
    cfg: Sampling,
    rng: Rng,
    seen: Vec<u16>,
    recent: Vec<VecDeque<u16>>,
    order: Vec<(f32, u16)>,
}

impl Sampler {
    pub fn new(cfg: Sampling, seed: u64) -> Self {
        Self {
            cfg,
            rng: Rng::new(seed),
            seen: vec![0; CODEBOOKS * CODEBOOK_SIZE],
            recent: vec![VecDeque::new(); CODEBOOKS],
            order: Vec::with_capacity(CODEBOOK_SIZE),
        }
    }

    pub fn sample(&mut self, book: usize, logits: &mut [f32]) -> u16 {
        let c = self.cfg;
        let penalised = c.repetition_penalty != 1.0;
        let seen = &mut self.seen[book * CODEBOOK_SIZE..][..CODEBOOK_SIZE];
        if penalised {
            for (l, _) in logits.iter_mut().zip(&*seen).filter(|(_, n)| **n > 0) {
                *l = if *l < 0.0 { *l * c.repetition_penalty } else { *l / c.repetition_penalty };
            }
        }
        let code = if c.temperature <= 0.0 {
            crate::math::argmax(logits) as u16
        } else {
            Self::draw(&mut self.order, &mut self.rng, c, logits)
        };
        if penalised {
            seen[code as usize] += 1;
            let recent = &mut self.recent[book];
            recent.push_back(code);
            if recent.len() > c.window.max(1) {
                seen[recent.pop_front().unwrap() as usize] -= 1;
            }
        }
        code
    }

    fn draw(order: &mut Vec<(f32, u16)>, rng: &mut Rng, c: Sampling, logits: &[f32]) -> u16 {
        order.clear();
        order.extend(logits.iter().enumerate().map(|(i, l)| (*l, i as u16)));
        let by_score = |a: &(f32, u16), b: &(f32, u16)| b.0.total_cmp(&a.0);
        if c.top_k > 0 && c.top_k < order.len() {
            order.select_nth_unstable_by(c.top_k - 1, by_score);
            order.truncate(c.top_k);
        }
        order.sort_unstable_by(by_score);
        let top = order[0].0;
        let mut total = 0.0;
        for (l, _) in order.iter_mut() {
            *l = ((*l - top) / c.temperature).exp();
            total += *l;
        }
        // Nucleus: keep codes until the ones before them reach `top_p`.
        let (mut kept, mut n) = (0.0, 0);
        while n < order.len() && (n == 0 || kept < c.top_p * total) {
            kept += order[n].0;
            n += 1;
        }
        let mut u = rng.uniform() * kept;
        for (p, code) in &order[..n] {
            u -= p;
            if u < 0.0 {
                return *code;
            }
        }
        order[n - 1].1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_follow_the_distribution() {
        let cfg = Sampling { temperature: 1.0, top_k: 3, top_p: 1.0, repetition_penalty: 1.0, window: 1 };
        let mut s = Sampler::new(cfg, 1);
        let mut logits = vec![-50.0; CODEBOOK_SIZE];
        (logits[5], logits[9], logits[700], logits[3]) = (3f32.ln(), 2f32.ln(), 1f32.ln(), 0.5f32.ln());
        let mut hits = [0; 3];
        for _ in 0..60_000 {
            match s.sample(0, &mut logits.clone()) {
                5 => hits[0] += 1,
                9 => hits[1] += 1,
                700 => hits[2] += 1,
                other => panic!("{other} is outside the top 3"),
            }
        }
        for (h, want) in hits.iter().zip([30_000i32, 20_000, 10_000]) {
            assert!((*h - want).abs() < 600, "{hits:?}");
        }
    }

    #[test]
    fn repetition_window_forgets() {
        let cfg = Sampling { temperature: 0.0, repetition_penalty: 2.0, window: 2, ..Default::default() };
        let mut s = Sampler::new(cfg, 1);
        let mut logits = vec![0.0; CODEBOOK_SIZE];
        (logits[1], logits[2], logits[3]) = (1.0, 0.9, 0.8);
        let got: Vec<u16> = (0..6).map(|_| s.sample(0, &mut logits.clone())).collect();
        assert_eq!(got, [1, 2, 3, 1, 2, 3]);
    }
}
