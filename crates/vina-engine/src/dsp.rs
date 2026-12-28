//! Signal processing: resampling, spectra, silence, speed and loudness.

use std::f64::consts::PI;

type C = (f64, f64);

/// A discrete Fourier transform of any length with small prime factors.
struct Fft {
    n: usize,
    roots: Vec<C>,
}

impl Fft {
    fn new(n: usize) -> Self {
        Self { n, roots: (0..n).map(|k| (-2.0 * PI * k as f64 / n as f64).sin_cos()).map(|(s, c)| (c, s)).collect() }
    }

    fn run(&self, x: &[C]) -> Vec<C> {
        let mut out = vec![(0.0, 0.0); self.n];
        self.step(x, 1, &mut out);
        out
    }

    /// Transform `out.len()` samples of `x`, `stride` apart.
    fn step(&self, x: &[C], stride: usize, out: &mut [C]) {
        let n = out.len();
        if n == 1 {
            out[0] = x[0];
            return;
        }
        let p = (2..).find(|p| n % p == 0).unwrap();
        let m = n / p;
        for (k, part) in out.chunks_mut(m).enumerate() {
            self.step(&x[k * stride..], stride * p, part);
        }
        let mut tmp = vec![(0.0, 0.0); p];
        for k in 0..m {
            for (q, t) in tmp.iter_mut().enumerate() {
                let to = k + q * m;
                *t = (0..p).fold((0.0, 0.0), |acc, j| {
                    let (w, v) = (self.roots[(j * to * stride) % self.n], out[k + j * m]);
                    (acc.0 + w.0 * v.0 - w.1 * v.1, acc.1 + w.0 * v.1 + w.1 * v.0)
                });
            }
            tmp.iter().enumerate().for_each(|(q, t)| out[k + q * m] = *t);
        }
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// Sample-rate conversion with a Kaiser-windowed sinc (100 dB stop band),
/// usable on a stream: the output does not depend on how the input is cut.
pub struct Resampler {
    up: usize,
    down: usize,
    half: usize,
    phases: Vec<Vec<f32>>,
    /// Input still needed, starting at input sample `base - (half - 1)`.
    buf: Vec<f32>,
    base: usize,
    received: usize,
    made: usize,
}

impl Resampler {
    pub fn new(from: usize, to: usize) -> Self {
        assert!(from > 0 && to > 0);
        let g = gcd(from, to);
        let (up, down) = (to / g, from / g);
        // Cut-off relative to the input rate, slightly below the new Nyquist.
        let cut = (to as f64 / from as f64).min(1.0) * 0.95;
        let half = if from == to { 1 } else { (64.0 / cut).ceil() as usize };
        let bessel = |x: f64| {
            let (mut sum, mut term) = (1.0, 1.0);
            for k in 1..50 {
                term *= (x / (2.0 * k as f64)).powi(2);
                sum += term;
            }
            sum
        };
        let beta = 10.0;
        let norm = bessel(beta);
        let phase = |p: usize| {
            let frac = p as f64 / up as f64;
            let taps: Vec<f64> = (0..2 * half)
                .map(|i| {
                    let t = i as f64 - (half as f64 - 1.0) - frac;
                    let s = if t == 0.0 { cut } else { (PI * t * cut).sin() / (PI * t) };
                    let r = (1.0 - (t / half as f64).powi(2)).max(0.0);
                    s * bessel(beta * r.sqrt()) / norm
                })
                .collect();
            let sum: f64 = taps.iter().sum();
            taps.iter().map(|t| (t / sum) as f32).collect()
        };
        let phases = if from == to { Vec::new() } else { (0..up).map(phase).collect() };
        Self { up, down, half, phases, buf: vec![0.0; half - 1], base: 0, received: 0, made: 0 }
    }

    pub fn push(&mut self, x: &[f32]) -> Vec<f32> {
        if self.phases.is_empty() {
            return x.to_vec();
        }
        self.buf.extend_from_slice(x);
        self.received += x.len();
        self.make(usize::MAX)
    }

    /// The rest of the output; the stream ends here.
    pub fn finish(&mut self) -> Vec<f32> {
        if self.phases.is_empty() {
            return Vec::new();
        }
        self.buf.resize(self.buf.len() + self.half + 1, 0.0);
        self.make((self.received * self.up).div_ceil(self.down))
    }

    fn make(&mut self, until: usize) -> Vec<f32> {
        let mut out = Vec::new();
        while self.made < until {
            let at = self.made * self.down;
            let from = at / self.up - self.base;
            let Some(x) = self.buf.get(from..from + 2 * self.half) else { break };
            out.push(crate::math::dot(&self.phases[at % self.up], x));
            self.made += 1;
        }
        let used = (self.made * self.down / self.up - self.base).min(self.buf.len());
        self.buf.drain(..used);
        self.base += used;
        out
    }
}

pub fn resample(x: &[f32], from: usize, to: usize) -> Vec<f32> {
    let mut r = Resampler::new(from, to);
    let mut y = r.push(x);
    y.extend(r.finish());
    y
}

/// 80 log-mel energies per 10 ms of 16 kHz audio, computed the way Kaldi does
/// and centred over time: the input of the speaker encoder.
pub fn speaker_features(x: &[f32]) -> Vec<[f32; 80]> {
    const LEN: usize = 400;
    const HOP: usize = 160;
    const N: usize = 512;
    if x.len() < LEN {
        return Vec::new();
    }
    let window: Vec<f64> =
        (0..LEN).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / (LEN - 1) as f64).cos()).powf(0.85)).collect();
    let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
    let (lo, hi) = (mel(20.0), mel(8000.0));
    let step = (hi - lo) / 81.0;
    let bin_mel: Vec<f64> = (0..N / 2).map(|k| mel(k as f64 * 16_000.0 / N as f64)).collect();
    let fft = Fft::new(N);
    let mut out: Vec<[f32; 80]> = (0..(x.len() - LEN) / HOP + 1)
        .map(|t| {
            let mut f: Vec<f64> = x[t * HOP..][..LEN].iter().map(|v| *v as f64).collect();
            let mean = f.iter().sum::<f64>() / LEN as f64;
            f.iter_mut().for_each(|v| *v -= mean);
            for i in (1..LEN).rev() {
                f[i] -= 0.97 * f[i - 1];
            }
            f[0] -= 0.97 * f[0];
            let mut c: Vec<C> = f.iter().zip(&window).map(|(v, w)| (v * w, 0.0)).collect();
            c.resize(N, (0.0, 0.0));
            let s = fft.run(&c);
            std::array::from_fn(|b| {
                let left = lo + b as f64 * step;
                let energy: f64 = (0..N / 2)
                    .map(|k| {
                        let m = bin_mel[k];
                        let w = ((m - left) / step).min((left + 2.0 * step - m) / step).max(0.0);
                        w * (s[k].0 * s[k].0 + s[k].1 * s[k].1)
                    })
                    .sum();
                energy.max(f32::EPSILON as f64).ln() as f32
            })
        })
        .collect();
    let n = out.len() as f32;
    let mean: [f32; 80] = std::array::from_fn(|b| out.iter().map(|f| f[b]).sum::<f32>() / n);
    out.iter_mut().for_each(|f| f.iter_mut().zip(&mean).for_each(|(v, m)| *v -= m));
    out
}

pub const STFT_LEN: usize = 1680;
pub const STFT_HOP: usize = 420;
pub const STFT_BINS: usize = STFT_LEN / 2 + 1;

fn hann() -> Vec<f64> {
    (0..STFT_LEN).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / STFT_LEN as f64).cos()).collect()
}

/// Centred, reflect-padded spectrum; the last frame is dropped. Frame-major.
pub fn stft(x: &[f32]) -> Vec<Vec<(f32, f32)>> {
    let pad = STFT_LEN / 2;
    let n = x.len() as i64;
    let at = |i: i64| -> f64 {
        let i = if i < 0 {
            -i
        } else if i >= n {
            2 * (n - 1) - i
        } else {
            i
        };
        x.get(i as usize).map_or(0.0, |v| *v as f64)
    };
    let (w, fft) = (hann(), Fft::new(STFT_LEN));
    (0..x.len() / STFT_HOP)
        .map(|t| {
            let from = (t * STFT_HOP) as i64 - pad as i64;
            let f: Vec<C> = w.iter().enumerate().map(|(i, w)| (at(from + i as i64) * w, 0.0)).collect();
            fft.run(&f)[..STFT_BINS].iter().map(|c| (c.0 as f32, c.1 as f32)).collect()
        })
        .collect()
}

/// Inverse of [`stft`], repeating the last frame in place of the dropped one.
pub fn istft(spec: &[Vec<(f32, f32)>], len: usize) -> Vec<f32> {
    let (w, fft) = (hann(), Fft::new(STFT_LEN));
    let total = STFT_LEN + STFT_HOP * spec.len();
    let (mut out, mut norm) = (vec![0f64; total], vec![0f64; total]);
    for (t, f) in spec.iter().chain(spec.last()).enumerate() {
        // Conjugate in, so that the forward transform inverts.
        let full: Vec<C> = (0..STFT_LEN)
            .map(|k| {
                if k < STFT_BINS {
                    (f[k].0 as f64, -f[k].1 as f64)
                } else {
                    (f[STFT_LEN - k].0 as f64, f[STFT_LEN - k].1 as f64)
                }
            })
            .collect();
        for (i, (v, w)) in fft.run(&full).iter().zip(&w).enumerate() {
            out[t * STFT_HOP + i] += v.0 / STFT_LEN as f64 * w;
            norm[t * STFT_HOP + i] += w * w;
        }
    }
    (0..len)
        .map(|i| out.get(i + STFT_LEN / 2).map_or(0.0, |v| (v / norm[i + STFT_LEN / 2].max(1e-11)) as f32))
        .collect()
}

/// Samples of silence at the start and at the end (all of them when nothing is
/// louder than `db` below full scale).
pub fn edge_silence(x: &[f32], rate: usize, db: f32) -> (usize, usize) {
    let win = rate / 100;
    let floor = 10f32.powf(db / 20.0);
    let loud = |c: &[f32]| c.iter().map(|v| v.abs()).sum::<f32>() / c.len() as f32 > floor;
    let Some(first) = x.chunks(win).position(loud) else { return (x.len(), x.len()) };
    let last = x.rchunks(win).position(loud).unwrap_or(0);
    ((first * win).min(x.len()), (last * win).min(x.len()))
}

/// Plays faster (`speed > 1`) or slower without changing the pitch.
///
/// Waveform-similarity overlap-add: 30 ms pieces are laid down at a fixed
/// hop, each taken from the place near its nominal position that best
/// continues the previous one. Works on a stream.
pub struct Stretcher {
    speed: f64,
    win: usize,
    reach: usize,
    coarse: usize,
    window: Vec<f32>,
    /// Input still needed; `buf[0]` is input sample `base`.
    buf: Vec<f32>,
    base: usize,
    received: usize,
    /// Second half of the last piece, waiting for its partner.
    tail: Vec<f32>,
    pieces: usize,
    prev: usize,
    sent: usize,
}

impl Stretcher {
    pub const SPEEDS: std::ops::RangeInclusive<f32> = 0.5..=2.5;

    pub fn new(rate: usize, speed: f32) -> Self {
        let speed = speed.clamp(*Self::SPEEDS.start(), *Self::SPEEDS.end()) as f64;
        let win = (rate * 30 / 1000).next_multiple_of(2);
        Self {
            speed: if (speed - 1.0).abs() < 1e-3 { 1.0 } else { speed },
            win,
            reach: rate * 10 / 1000,
            coarse: (rate / 8000).max(1),
            window: (0..win).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / win as f64).cos()) as f32).collect(),
            buf: Vec::new(),
            base: 0,
            received: 0,
            tail: vec![0.0; win / 2],
            pieces: 0,
            prev: 0,
            sent: 0,
        }
    }

    pub fn push(&mut self, x: &[f32]) -> Vec<f32> {
        if self.speed == 1.0 {
            return x.to_vec();
        }
        self.buf.extend_from_slice(x);
        self.received += x.len();
        self.make(usize::MAX)
    }

    pub fn finish(&mut self) -> Vec<f32> {
        if self.speed == 1.0 {
            return Vec::new();
        }
        let want = (self.received as f64 / self.speed).round() as usize;
        let missing = want.saturating_sub(self.sent) as f64 * self.speed;
        self.buf.resize(self.buf.len() + missing as usize + 4 * self.win + 4 * self.reach, 0.0);
        let mut out = self.make(want);
        out.truncate(out.len() - (self.sent - want.min(self.sent)));
        out
    }

    fn make(&mut self, until: usize) -> Vec<f32> {
        let hop = self.win / 2;
        let mut out = Vec::new();
        while self.sent < until {
            let ideal = (self.pieces as f64 * hop as f64 * self.speed) as usize;
            let goal = self.prev + hop;
            if self.base + self.buf.len() < ideal.max(goal) + self.reach + self.coarse + self.win {
                break;
            }
            let pos = if self.pieces == 0 { 0 } else { self.closest(goal, ideal) };
            let piece = &self.buf[pos - self.base..][..self.win];
            if self.pieces == 0 {
                // The first half-window has nothing to overlap with.
                out.extend_from_slice(&piece[..hop]);
            } else {
                out.extend((0..hop).map(|i| self.tail[i] + piece[i] * self.window[i]));
            }
            self.tail = (hop..self.win).map(|i| piece[i] * self.window[i]).collect();
            self.prev = pos;
            self.pieces += 1;
            self.sent += hop;
            let next = (self.pieces as f64 * hop as f64 * self.speed) as usize;
            let keep = next.saturating_sub(self.reach).min(pos + hop).max(self.base);
            let drop = (keep - self.base).min(self.buf.len());
            // Moving the buffer is cheap next to the search, but not free.
            if drop > 16 * self.win {
                self.buf.drain(..drop);
                self.base += drop;
            }
        }
        out
    }

    /// Where, within reach of `ideal`, the input best resembles what follows
    /// at `goal`.
    fn closest(&self, goal: usize, ideal: usize) -> usize {
        let at = |p: usize| &self.buf[p - self.base..][..self.win];
        let goal = at(goal);
        let search = |from: usize, to: usize, step: usize, skip: usize| {
            let mut best = (f32::NEG_INFINITY, from);
            for p in (from..=to).step_by(step) {
                let (mut ab, mut bb) = (0.0, 1e-9);
                for (a, b) in goal.iter().zip(at(p)).step_by(skip) {
                    ab += a * b;
                    bb += b * b;
                }
                let score = ab / f32::sqrt(bb);
                if score > best.0 {
                    best = (score, p);
                }
            }
            best.1
        };
        let (lo, hi) = (ideal.saturating_sub(self.reach).max(self.base), ideal + self.reach);
        let near = search(lo, hi, self.coarse, self.coarse);
        search(near.saturating_sub(self.coarse).max(lo), (near + self.coarse).min(hi), 1, 2)
    }
}

pub fn change_speed(x: &[f32], rate: usize, speed: f32) -> Vec<f32> {
    let mut s = Stretcher::new(rate, speed);
    let mut y = s.push(x);
    y.extend(s.finish());
    y
}

/// Integrated loudness in LUFS (ITU-R BS.1770-4), or `None` for silence.
pub fn loudness(x: &[f32], rate: usize) -> Option<f32> {
    let biquad = |x: Vec<f64>, b: [f64; 3], a: [f64; 2]| {
        let (mut z1, mut z2) = (0.0, 0.0);
        x.into_iter()
            .map(|v| {
                let y = b[0] * v + z1;
                z1 = b[1] * v - a[0] * y + z2;
                z2 = b[2] * v - a[1] * y;
                y
            })
            .collect::<Vec<f64>>()
    };
    let rate_f = rate as f64;
    // High shelf, then high pass (coefficients derived for any sample rate).
    let k = (PI * 1_681.974_450_955_533 / rate_f).tan();
    let (vh, q) = (10f64.powf(3.999_843_853_973_347 / 20.0), 0.707_175_236_955_419_6);
    let vb = vh.powf(0.499_666_774_154_541_6);
    let a0 = 1.0 + k / q + k * k;
    let shelf = [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0];
    let y =
        biquad(x.iter().map(|v| *v as f64).collect(), shelf, [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]);
    let k = (PI * 38.135_470_876_024_44 / rate_f).tan();
    let q = 0.500_327_037_323_877_3;
    let a0 = 1.0 + k / q + k * k;
    let y = biquad(y, [1.0, -2.0, 1.0], [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]);

    let (block, hop) = ((rate * 2 / 5).min(y.len()).max(1), rate / 10);
    let powers: Vec<f64> = (0..=(y.len() - block.min(y.len())) / hop)
        .filter_map(|i| y.get(i * hop..i * hop + block))
        .map(|b| b.iter().map(|v| v * v).sum::<f64>() / block as f64)
        .collect();
    let lufs = |p: f64| -0.691 + 10.0 * p.log10();
    let mean = |min: f64| {
        let kept: Vec<f64> = powers.iter().copied().filter(|p| *p > 0.0 && lufs(*p) > min).collect();
        (!kept.is_empty()).then(|| kept.iter().sum::<f64>() / kept.len() as f64)
    };
    Some(lufs(mean(lufs(mean(-70.0)?) - 10.0)?) as f32)
}

/// Bring speech to `target` LUFS. Peaks above -1 dBFS are bent, not clipped.
pub fn set_loudness(x: &mut [f32], rate: usize, target: f32) {
    let Some(now) = loudness(x, rate) else { return };
    let gain = 10f32.powf((target - now).clamp(-30.0, 30.0) / 20.0);
    const KNEE: f32 = 0.7;
    const CEILING: f32 = 0.891;
    for v in x {
        let y = *v * gain;
        let a = y.abs();
        *v = if a <= KNEE { y } else { (KNEE + (CEILING - KNEE) * ((a - KNEE) / (CEILING - KNEE)).tanh()).copysign(y) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f64, rate: usize, n: usize, amp: f64) -> Vec<f32> {
        (0..n).map(|i| (amp * (2.0 * PI * hz * i as f64 / rate as f64).sin()) as f32).collect()
    }
    fn crossings(x: &[f32]) -> usize {
        x.windows(2).filter(|w| (w[0] < 0.0) != (w[1] < 0.0)).count()
    }

    #[test]
    fn fft_matches_the_definition() {
        let n = 42;
        let x: Vec<C> = (0..n).map(|i| ((i * i % 11) as f64, (i % 5) as f64)).collect();
        for (k, got) in Fft::new(n).run(&x).iter().enumerate() {
            let want = x.iter().enumerate().fold((0.0, 0.0), |a: C, (i, v)| {
                let (s, c) = (-2.0 * PI * (k * i) as f64 / n as f64).sin_cos();
                (a.0 + v.0 * c - v.1 * s, a.1 + v.0 * s + v.1 * c)
            });
            assert!((got.0 - want.0).abs() < 1e-9 && (got.1 - want.1).abs() < 1e-9);
        }
    }

    #[test]
    fn resampling_keeps_a_tone_and_removes_aliases() {
        let y = resample(&tone(1000.0, 44_100, 44_100, 0.5), 44_100, 48_000);
        let want = tone(1000.0, 48_000, 48_000, 0.5);
        assert_eq!(y.len(), want.len());
        let worst = y[500..47_500].iter().zip(&want[500..]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(worst < 1e-4, "{worst}");
        let y = resample(&tone(11_000.0, 48_000, 48_000, 0.5), 48_000, 16_000);
        assert!(y[500..15_500].iter().all(|v| v.abs() < 1e-4));
    }

    #[test]
    fn spectrum_round_trip() {
        let x: Vec<f32> = (0..9000).map(|i| ((i * 37 % 101) as f32 / 101.0 - 0.5) * 0.3).collect();
        let y = istft(&stft(&x), x.len());
        assert!(x[..8000].iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    #[test]
    fn speed_changes_length_not_pitch() {
        let x = tone(200.0, 48_000, 96_000, 0.5);
        for speed in [0.8, 1.2, 2.0] {
            let y = change_speed(&x, 48_000, speed);
            assert_eq!(y.len(), (96_000.0 / speed).round() as usize);
            let hz = crossings(&y) as f32 / 2.0 / (y.len() as f32 / 48_000.0);
            assert!((hz - 200.0).abs() < 3.0, "{speed}: {hz} Hz");
            assert!(y.iter().all(|v| v.abs() < 0.6));
        }
    }

    #[test]
    fn streams_equal_whole_files() {
        let x: Vec<f32> =
            tone(230.0, 48_000, 60_000, 0.4).iter().zip(tone(701.0, 48_000, 60_000, 0.2)).map(|(a, b)| a + b).collect();
        for speed in [0.7, 1.0, 1.2, 1.9] {
            let mut s = Stretcher::new(48_000, speed);
            let mut y: Vec<f32> = x.chunks(3001).flat_map(|c| s.push(c)).collect();
            y.extend(s.finish());
            assert_eq!(y, change_speed(&x, 48_000, speed));
        }
        for to in [24_000, 44_100, 48_000] {
            let mut s = Resampler::new(48_000, to);
            let mut y: Vec<f32> = x.chunks(777).flat_map(|c| s.push(c)).collect();
            y.extend(s.finish());
            assert_eq!(y, resample(&x, 48_000, to));
        }
        assert!(change_speed(&[], 48_000, 1.2).is_empty());
        assert_eq!(change_speed(&[0.1; 100], 48_000, 2.0).len(), 50);
    }

    #[test]
    fn loudness_of_the_reference_tone() {
        // BS.1770: a full-scale 997 Hz sine in one channel reads -3.01 LUFS.
        let x = tone(997.0, 48_000, 96_000, 1.0);
        assert!((loudness(&x, 48_000).unwrap() + 3.01).abs() < 0.05);
        let mut quiet = tone(997.0, 48_000, 96_000, 0.01);
        set_loudness(&mut quiet, 48_000, -20.0);
        assert!((loudness(&quiet, 48_000).unwrap() + 20.0).abs() < 0.1);
        assert_eq!(loudness(&[0.0; 48_000], 48_000), None);
        assert_eq!(loudness(&[], 48_000), None);
    }

    #[test]
    fn silence_at_the_edges() {
        let mut x = vec![0f32; 4800];
        x.extend(tone(300.0, 48_000, 9600, 0.5));
        x.extend(vec![0f32; 2400]);
        assert_eq!(edge_silence(&x, 48_000, -45.0), (4800, 2400));
        assert_eq!(edge_silence(&[0.0; 960], 48_000, -45.0), (960, 960));
        assert_eq!(edge_silence(&[], 48_000, -45.0), (0, 0));
    }
}
