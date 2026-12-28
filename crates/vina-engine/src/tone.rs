//! The balance of low, middle and high sound in a voice.
//!
//! Microphones close to the mouth, small rooms and phones colour a recording:
//! too much bass sounds boomy, too little around 2 kHz sounds unclear. The
//! network copies such colour and even exaggerates it.

use std::f64::consts::PI;

use crate::dsp::{resample, stft, STFT_LEN};
use crate::math::dot;

/// Edges of the bands, in Hz.
const EDGES: [f32; BANDS + 1] = [80.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];
pub const BANDS: usize = 6;
/// Decibels for every band.
pub type Tone = [f32; BANDS];
/// Share of every band in the 25 built-in voices, in dB: average and spread.
const NATURAL: [(f32, f32); BANDS] = [(-5.7, 3.1), (-4.2, 1.8), (-8.2, 3.2), (-14.1, 3.6), (-20.1, 3.8), (-27.5, 5.0)];
/// Bands closer to the average than this many spreads are left alone, so that
/// a voice keeps its character.
const FREE: f32 = 0.7;
/// The most a band is changed, in dB.
pub const MOST: f32 = 9.0;
const RATE: usize = 44_100;
/// Voices hold nothing below this many Hz, but rooms and cables do.
const RUMBLE: f64 = 60.0;

/// How the sound of a voice is spread over the bands. `None` without speech.
pub fn balance(x: &[f32], rate: usize) -> Option<Tone> {
    let spec = stft(&resample(x, rate, RATE));
    let hz = RATE as f32 / STFT_LEN as f32;
    let frames: Vec<Tone> = spec
        .iter()
        .map(|f| {
            let mut out = [0f32; BANDS];
            for (k, (re, im)) in f.iter().enumerate() {
                let at = k as f32 * hz;
                if let Some(b) = (0..BANDS).find(|b| at >= EDGES[*b] && at < EDGES[b + 1]) {
                    out[b] += re * re + im * im;
                }
            }
            out
        })
        .collect();
    let mut loud: Vec<f32> = frames.iter().map(|f| f.iter().sum()).collect();
    loud.sort_by(f32::total_cmp);
    let floor = loud.get(loud.len() * 95 / 100)? * 0.01;
    if floor <= 0.0 {
        return None;
    }
    let mut sum = [0f32; BANDS];
    for f in frames.iter().filter(|f| f.iter().sum::<f32>() > floor) {
        sum.iter_mut().zip(f).for_each(|(s, v)| *s += v);
    }
    let total: f32 = sum.iter().sum();
    Some(sum.map(|s| 10.0 * (s / total + 1e-9).log10()))
}

/// What it takes to bring `balance` into the natural range. All zeros for a
/// voice that is inside already.
pub fn correction(balance: &Tone) -> Tone {
    let mut gain = [0f32; BANDS];
    for _ in 0..60 {
        let now: Tone = std::array::from_fn(|b| balance[b] + gain[b]);
        // Raising one band lowers the share of all others.
        let total = 10.0 * now.iter().map(|v| 10f32.powf(v / 10.0)).sum::<f32>().log10();
        for b in 0..BANDS {
            let (mean, spread) = NATURAL[b];
            let off = now[b] - total - mean;
            let excess = off - off.clamp(-FREE * spread, FREE * spread);
            gain[b] = (gain[b] - 0.4 * excess).clamp(-MOST, MOST);
        }
    }
    gain.map(|g| if g.abs() < 0.5 { 0.0 } else { g })
}

/// Applies a [`Tone`] to a stream and removes rumble. The output is as long
/// as the input and not delayed, once [`Equalizer::finish`] has been called.
pub struct Equalizer {
    taps: Vec<f32>,
    past: Vec<f32>,
    /// Samples still to be dropped to undo the delay.
    skip: usize,
    rumble: [Biquad; 2],
}

impl Equalizer {
    pub fn new(tone: &Tone, rate: usize) -> Self {
        let flat = tone.iter().all(|g| *g == 0.0);
        let half = if flat { 0 } else { rate / 94 };
        let taps = if flat { vec![1.0] } else { taps(tone, rate, half) };
        // Two sections with these factors make a Butterworth filter.
        let rumble = [0.541_196_1, 1.306_563].map(|q| Biquad::high_pass(rate, RUMBLE, q));
        Self { past: vec![0.0; taps.len() - 1], taps, skip: half, rumble }
    }

    pub fn push(&mut self, x: &[f32]) -> Vec<f32> {
        let n = self.taps.len();
        self.past.extend_from_slice(x);
        let out: Vec<f32> = self.past.windows(n).map(|w| dot(w, &self.taps)).collect();
        self.past.drain(..self.past.len() - (n - 1));
        let skip = self.skip.min(out.len());
        self.skip -= skip;
        out[skip..].iter().map(|v| self.rumble.iter_mut().fold(*v as f64, |v, b| b.step(v)) as f32).collect()
    }

    pub fn finish(&mut self) -> Vec<f32> {
        self.push(&vec![0.0; self.taps.len() / 2])
    }

    pub fn run(tone: &Tone, rate: usize, x: &[f32]) -> Vec<f32> {
        let mut e = Self::new(tone, rate);
        let mut out = e.push(x);
        out.extend(e.finish());
        out
    }
}

/// A symmetric filter: it does not shift any frequency against another.
fn taps(tone: &Tone, rate: usize, half: usize) -> Vec<f32> {
    let centre: [f64; BANDS] = std::array::from_fn(|b| (EDGES[b] as f64 * EDGES[b + 1] as f64).sqrt().ln());
    let gain = |hz: f64| -> f64 {
        let at = hz.max(1.0).ln();
        let b = centre.iter().rposition(|c| *c <= at);
        let db = match b {
            None => tone[0] as f64,
            Some(b) if b + 1 == BANDS => tone[b] as f64,
            Some(b) => {
                let t = (at - centre[b]) / (centre[b + 1] - centre[b]);
                let t = t * t * (3.0 - 2.0 * t);
                tone[b] as f64 * (1.0 - t) + tone[b + 1] as f64 * t
            }
        };
        10f64.powf(db / 20.0)
    };
    let steps = 2 * half;
    let gains: Vec<f64> = (0..=steps).map(|k| gain(k as f64 * rate as f64 / 2.0 / steps as f64)).collect();
    let side: Vec<f32> = (0..=half)
        .map(|i| {
            let wave = |k: usize| gains[k] * (PI * (k * i) as f64 / steps as f64).cos();
            let sum = (wave(0) + wave(steps)) / 2.0 + (1..steps).map(wave).sum::<f64>();
            let window = 0.5 + 0.5 * (PI * i as f64 / (half + 1) as f64).cos();
            (sum / steps as f64 * window) as f32
        })
        .collect();
    side[1..].iter().rev().chain(&side).copied().collect()
}

struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    z: [f64; 2],
}

impl Biquad {
    fn high_pass(rate: usize, hz: f64, q: f64) -> Self {
        let (s, c) = (2.0 * PI * hz / rate as f64).sin_cos();
        let alpha = s / (2.0 * q);
        let n = 1.0 + alpha;
        let b = (1.0 + c) / 2.0 / n;
        Self { b: [b, -2.0 * b, b], a: [-2.0 * c / n, (1.0 - alpha) / n], z: [0.0; 2] }
    }

    fn step(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.z[0];
        self.z = [self.b[1] * x - self.a[0] * y + self.z[1], self.b[2] * x - self.a[1] * y];
        y
    }
}

/// Fades the faint hiss between words out of a stream. Works in steps of 5 ms
/// and looks two of them ahead, so that no word loses its beginning.
struct Hush {
    step: usize,
    /// Input that is not through yet, whole steps first.
    waiting: Vec<f32>,
    /// Levels of the last two steps passed on and of all whole ones waiting.
    levels: std::collections::VecDeque<f32>,
    loud: f32,
    gain: f32,
}

impl Hush {
    /// Steps that count as close to one another.
    const NEAR: usize = 2;
    /// Everything this far below the voice, in dB, is turned down...
    const START: f32 = -32.0;
    /// ... by one dB per dB, up to this.
    const DEPTH: f32 = 18.0;

    fn new(rate: usize) -> Self {
        // A usual level to begin with, until the voice has been heard.
        Self { step: rate / 200, waiting: Vec::new(), levels: vec![0.0; Self::NEAR].into(), loud: 0.05, gain: 1.0 }
    }

    fn push(&mut self, x: &[f32], last: bool) -> Vec<f32> {
        self.waiting.extend_from_slice(x);
        let known = self.levels.len() - Self::NEAR;
        for c in self.waiting.chunks(self.step).skip(known) {
            if c.len() == self.step || last {
                self.levels.push_back((c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).sqrt());
            }
        }
        let whole = self.levels.len() - Self::NEAR;
        let ready = if last { whole } else { whole.saturating_sub(Self::NEAR) };
        let mut out: Vec<f32> = self.waiting.drain(..(ready * self.step).min(self.waiting.len())).collect();
        for c in out.chunks_mut(self.step) {
            self.loud = (self.loud * 0.9995).max(self.levels[Self::NEAR]);
            let near = self.levels.iter().take(2 * Self::NEAR + 1).copied().fold(1e-7, f32::max);
            let below = 20.0 * (near / self.loud).log10() - Self::START;
            let want = 10f32.powf(below.clamp(-Self::DEPTH, 0.0) / 20.0);
            // Opens at once, closes gradually.
            let to = if want > self.gain { want } else { self.gain + (want - self.gain) * 0.15 };
            let n = c.len() as f32;
            let from = self.gain;
            c.iter_mut().enumerate().for_each(|(i, v)| *v *= from + (to - from) * (i + 1) as f32 / n);
            self.gain = to;
            self.levels.pop_front();
        }
        out
    }
}

/// All that is done to the speech of a voice made from a recording.
pub struct Finish {
    equalizer: Equalizer,
    hush: Hush,
}

impl Finish {
    pub fn new(tone: &Tone, rate: usize) -> Self {
        Self { equalizer: Equalizer::new(tone, rate), hush: Hush::new(rate) }
    }

    /// `last` ends the stream and returns everything held back.
    pub fn push(&mut self, x: &[f32], last: bool) -> Vec<f32> {
        let mut y = self.equalizer.push(x);
        if last {
            y.extend(self.equalizer.finish());
        }
        self.hush.push(&y, last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const R: usize = 48_000;

    fn tone_at(hz: f32, n: usize) -> Vec<f32> {
        (0..n).map(|i| (i as f32 * hz * 2.0 * std::f32::consts::PI / R as f32).sin()).collect()
    }
    fn level(x: &[f32]) -> f32 {
        let x = &x[x.len() / 4..x.len() * 3 / 4];
        10.0 * (2.0 * x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).log10()
    }

    #[test]
    fn removes_rumble_and_keeps_the_rest() {
        let out = |hz| level(&Equalizer::run(&[0.0; BANDS], R, &tone_at(hz, 2 * R)));
        assert!(out(20.0) < -35.0);
        assert!(out(90.0).abs() < 1.0);
        assert!(out(1000.0).abs() < 0.05);
    }

    #[test]
    fn changes_each_band_as_asked() {
        let tone = [-6.0, 0.0, 0.0, 8.0, 0.0, 3.0];
        for (hz, db) in [(141.0, -6.0), (354.0, 0.0), (1414.0, 8.0), (2828.0, 0.0), (9000.0, 3.0)] {
            let got = level(&Equalizer::run(&tone, R, &tone_at(hz, R)));
            assert!((got - db).abs() < 0.8, "{hz} Hz: {got} dB");
        }
    }

    #[test]
    fn pieces_give_the_same_as_the_whole() {
        let x = tone_at(300.0, 9000);
        let tone = [3.0, 0.0, -4.0, 0.0, 0.0, 1.0];
        let whole = Equalizer::run(&tone, R, &x);
        assert_eq!(whole.len(), x.len());
        let mut e = Equalizer::new(&tone, R);
        let mut parts = Vec::new();
        x.chunks(700).for_each(|c| parts.extend(e.push(c)));
        parts.extend(e.finish());
        assert!(whole.iter().zip(&parts).all(|(a, b)| (a - b).abs() < 1e-5));
        assert_eq!(whole.len(), parts.len());
    }

    #[test]
    fn hiss_between_words_fades() {
        // Half a second of voice, half a second of hiss, voice again.
        let voice = tone_at(300.0, 3 * R / 2);
        let x: Vec<f32> = voice
            .iter()
            .enumerate()
            .map(|(i, v)| if (R / 2..R).contains(&i) { ((i * 7919) % 1000) as f32 * 5e-7 } else { 0.2 * v })
            .collect();
        let mut whole = Hush::new(R);
        let y = whole.push(&x, true);
        assert_eq!(x.len(), y.len());
        let same = |a: usize, b: usize| x[a..b].iter().zip(&y[a..b]).all(|(p, q)| (p - q).abs() < 1e-6);
        assert!(same(0, R / 2) && same(R, x.len()), "words are untouched");
        let rms = |x: &[f32]| x[3 * R / 4..4 * R / 5].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(rms(&x) > 0.0 && rms(&y) < 0.15 * rms(&x));
        let mut parts = Hush::new(R);
        let mut z = Vec::new();
        x.chunks(777).for_each(|c| z.extend(parts.push(c, false)));
        z.extend(parts.push(&[], true));
        assert_eq!(y, z);
    }

    #[test]
    fn corrects_only_what_is_unusual() {
        let usual = NATURAL.map(|n| n.0);
        assert_eq!(correction(&usual), [0.0; BANDS]);
        // A boomy recording with little around 1 to 2 kHz.
        let g = correction(&[-1.7, -10.3, -7.1, -25.8, -19.0, -29.2]);
        assert!(g[0] < 0.0 && g[3] > 5.0 && g.iter().all(|g| g.abs() <= MOST), "{g:?}");
    }
}
