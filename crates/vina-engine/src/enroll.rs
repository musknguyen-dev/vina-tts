//! Turning a recording into a [`Voice`].

use crate::bytes::Bytes;
use crate::codec::{Decoder, Encoder, SAMPLE_RATE};
use crate::dsp::{edge_silence, istft, resample, speaker_features, stft, STFT_BINS};
use crate::linear::Precision;
use crate::onnx::{shrink, Graph, Tensor};
use crate::pool::Pool;
use crate::speech::{Voice, SPEAKER_DIM};
use crate::store::{err, Result, Store};
use crate::tone::{balance, correction, Equalizer, BANDS};

/// Longer references are cut: the model learned from clips up to this long.
pub const MAX_SECONDS: usize = 8;
/// Only this much of a recording is looked at.
const MAX_RECORDING: usize = 120;
/// How many versions of a voice are offered.
pub const CANDIDATES: usize = 3;
/// Quietest moments louder than this, in dB below speech, are noise. Clean
/// recordings measure -47 and less, noise 15 dB below the voice -22 and more.
const NOISY: f32 = -42.0;
/// Silence put after a reference, in samples. The network carries on from the
/// reference: when that stops abruptly, the first word of every sentence tends
/// to come out wrong. Silence halved that in tests, from 19-28% to 8-14%.
const ENDING: usize = SAMPLE_RATE * 24 / 100;
/// Speech below `FAINT` dB is raised to `LEVEL`.
const FAINT: f32 = -34.0;
const LEVEL: f32 = -20.0;
/// Share of samples at the very peak that gives away a clipped recording.
const CLIPPED: f32 = 0.002;
/// Similarity of speaker embeddings of a few seconds each. One person measured
/// 0.83 and more, different people 0.58 and less.
const SAME_PERSON: f32 = 0.65;
const OTHER_PERSON: f32 = 0.5;
const DENOISER_RATE: usize = 44_100;

pub struct Enroller {
    speaker: Graph,
    denoiser: Graph,
    encoder: Encoder,
}

/// The two ONNX files, needed only when building the packed file.
pub struct Graphs {
    pub speaker: Vec<u8>,
    pub denoiser: Vec<u8>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Denoise {
    /// Clean a noisy recording, but fall back to the original if the cleaned
    /// one sounds like somebody else. For a clean recording this would take
    /// four times as long, with no measurable gain in reading errors (5.8%
    /// against 6.3% of 1400 words) and slightly less likeness.
    #[default]
    Auto,
    Always,
    Never,
}

/// What was found in a recording.
#[derive(Clone, Debug)]
pub struct Report {
    /// The piece that was used.
    pub start: f32,
    pub seconds: f32,
    pub noisy: bool,
    pub denoised: bool,
    /// Recorded too loud: the peaks are cut off.
    pub clipped: bool,
    /// More than one person seems to speak.
    pub mixed: bool,
    /// Similarity of a test sentence to the recording, up to 1. The original
    /// voices of the model score around 0.8 themselves.
    pub likeness: f32,
}

pub struct Enrolled {
    /// Versions of the voice, most promising first.
    pub voices: Vec<Voice>,
    /// The speaker embedding that speech in this voice should have.
    pub target: Vec<f32>,
    pub report: Report,
}

fn norm(a: &[f32]) -> f32 {
    a.iter().map(|v| v * v).sum::<f32>().sqrt()
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>() / (norm(a) * norm(b)).max(1e-9)
}

/// Loudness of a recording over time.
struct Levels {
    /// Samples per step (20 ms).
    step: usize,
    rms: Vec<f32>,
    /// Loudness of the voice.
    loud: f32,
}

impl Levels {
    fn new(x: &[f32], rate: usize) -> Self {
        let step = rate / 50;
        let rms: Vec<f32> =
            x.chunks(step).map(|c| (c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).sqrt()).collect();
        let loud = Self::quantile(&rms, 0.95);
        Self { step, rms, loud }
    }

    fn quantile(v: &[f32], q: f32) -> f32 {
        let mut v = v.to_vec();
        v.sort_by(f32::total_cmp);
        v[((v.len() - 1) as f32 * q) as usize].max(1e-7)
    }

    /// The quietest moments, in dB relative to the voice.
    fn noise(&self) -> f32 {
        20.0 * (Self::quantile(&self.rms, 0.05) / self.loud).log10()
    }

    /// Pieces of 4 to [`MAX_SECONDS`] seconds that start after a pause and end
    /// in one, spread over the samples `from..to`.
    fn pieces(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        const MOST: usize = 8;
        let (from, to) = (from / self.step, (to / self.step).min(self.rms.len()));
        // Quieter than a quarter of the way up from the noise to the voice.
        let floor = Self::quantile(&self.rms, 0.05).max(self.loud * 1e-3);
        let quiet = floor * (self.loud / floor).powf(0.25);
        // Middles of pauses of at least 120 ms.
        let mut pauses = vec![from];
        let mut run = 0;
        for i in from..to {
            if self.rms[i] <= quiet {
                run += 1;
            } else {
                if run >= 6 {
                    pauses.push(i - run / 2);
                }
                run = 0;
            }
        }
        pauses.push(to);
        let longest = MAX_SECONDS * 50;
        let mut out: Vec<(usize, usize)> = Vec::new();
        for a in &pauses {
            if let Some(b) = pauses.iter().rfind(|b| **b >= a + longest / 2 && **b <= a + longest) {
                out.push((*a, *b));
            }
        }
        if out.is_empty() {
            // Nobody stops to breathe: plain cuts.
            out = (from..to - longest / 2).step_by(longest).map(|a| (a, to.min(a + longest))).collect();
        }
        let n = out.len();
        let keep = n.min(MOST);
        (0..keep).map(|i| out[i * n / keep]).map(|(a, b)| (a * self.step, b * self.step)).collect()
    }
}

/// Turn down what is left of the background in the pauses. The network copies
/// the hiss between the words of a reference as faithfully as the words.
fn hush(x: &mut [f32], rate: usize) {
    const SOFT: f32 = 0.1;
    // Quiet moments this many steps from speech belong to its decay.
    const NEAR: usize = 2;
    let levels = Levels::new(x, rate);
    let floor = Levels::quantile(&levels.rms, 0.05);
    let limit = (floor * 2.5).min(levels.loud * 0.04);
    let quiet: Vec<bool> = levels.rms.iter().map(|v| *v < limit).collect();
    let gain: Vec<f32> = (0..quiet.len())
        .map(|i| {
            let around = &quiet[i.saturating_sub(NEAR)..(i + NEAR + 1).min(quiet.len())];
            if around.iter().all(|q| *q) {
                SOFT
            } else {
                1.0
            }
        })
        .collect();
    for (i, v) in x.iter_mut().enumerate() {
        // Glide between the middles of the steps.
        let at = (i as f32 / levels.step as f32 - 0.5).max(0.0);
        let (a, t) = (at as usize, at.fract());
        let next = gain[(a + 1).min(gain.len() - 1)];
        *v *= gain[a] * (1.0 - t) + next * t;
    }
}

impl Enroller {
    /// With `small`, weights are converted to 8 bits if the store is being built.
    pub fn load(s: &mut Store, graphs: Option<Graphs>, small: bool) -> Result<Self> {
        let (a, b) = graphs.map_or((None, None), |g| (Some(g.speaker), Some(g.denoiser)));
        let mut graph = |name: &str, data: Option<Vec<u8>>| -> Result<Graph> {
            let bytes = s.bytes(name, || match data {
                Some(d) => Ok(Bytes::from_slice(&d)),
                None => err(format!("{name} is missing")),
            })?;
            if small {
                let bytes = Bytes::from_slice(&shrink(bytes.as_slice())?);
                s.replace(name, bytes.clone());
                return Graph::parse(bytes.as_slice());
            }
            Graph::parse(bytes.as_slice())
        };
        Ok(Self {
            speaker: graph("onnx.speaker", a)?,
            denoiser: graph("onnx.denoiser", b)?,
            encoder: Encoder::load(s, if small { Precision::I8 } else { Precision::F32 })?,
        })
    }

    /// Clean up background noise. Returns 44.1 kHz audio.
    pub fn denoise(&self, pool: &Pool, x: &[f32], rate: usize) -> Result<Vec<f32>> {
        let mut x = resample(x, rate, DENOISER_RATE);
        let len = x.len();
        let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        if peak < 1e-6 {
            return Ok(x);
        }
        x.iter_mut().for_each(|v| *v /= peak);
        x.resize(len + 441, 0.0);
        let spec = stft(&x);
        let t = spec.len();
        let mut parts = vec![vec![0f32; STFT_BINS * t]; 3];
        for (j, frame) in spec.iter().enumerate() {
            for (k, (re, im)) in frame.iter().enumerate() {
                let mag = re.hypot(*im);
                let (cos, sin) = if mag > 0.0 { (re / mag, im / mag) } else { (1.0, 0.0) };
                parts[0][k * t + j] = mag;
                parts[1][k * t + j] = cos;
                parts[2][k * t + j] = sin;
            }
        }
        let inputs = parts.into_iter().map(|p| Tensor::floats(vec![1, STFT_BINS, t], p)).collect();
        let out = self.denoiser.run(pool, inputs)?;
        let (mag, cos, sin) = (out[0].f()?, out[1].f()?, out[2].f()?);
        let bins = out[0].shape[1].min(STFT_BINS);
        let spec: Vec<Vec<(f32, f32)>> = (0..t)
            .map(|j| {
                (0..STFT_BINS)
                    .map(|k| {
                        if k < bins {
                            (mag[k * t + j] * cos[k * t + j], mag[k * t + j] * sin[k * t + j])
                        } else {
                            (0.0, 0.0)
                        }
                    })
                    .collect()
            })
            .collect();
        let mut y = istft(&spec, len);
        y.iter_mut().for_each(|v| *v *= peak);
        Ok(y)
    }

    /// The 192 numbers that describe who is speaking.
    pub fn speaker(&self, pool: &Pool, x: &[f32], rate: usize) -> Result<Vec<f32>> {
        let f = speaker_features(&resample(x, rate, 16_000));
        if f.len() < 50 {
            return err("the recording is too short");
        }
        let input = Tensor::floats(vec![1, f.len(), 80], f.concat());
        let out = self.speaker.run(pool, vec![input])?;
        let v = out[0].f()?;
        if v.len() != SPEAKER_DIM {
            return err("unexpected speaker embedding size");
        }
        Ok(v.to_vec())
    }

    /// Make a voice from mono audio of any sample rate.
    ///
    /// From a long recording up to [`CANDIDATES`] different pieces are tried,
    /// the most typical one first. With cleaning there are two versions of the
    /// best piece: cleaned, and as it was.
    pub fn enroll(&self, pool: &Pool, decoder: &Decoder, x: &[f32], rate: usize, denoise: Denoise) -> Result<Enrolled> {
        if rate < 8000 {
            return err("the sample rate must be at least 8000 Hz");
        }
        // Rumble would pass for noise, and the voice would learn to tremble.
        let x = &Equalizer::run(&[0.0; BANDS], rate, &x[..x.len().min(MAX_RECORDING * rate)]);
        let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        if !(peak.is_finite() && peak > 1e-4) {
            return err("the recording is silent");
        }
        let levels = Levels::new(x, rate);
        let clipped = x.iter().filter(|v| v.abs() >= 0.99 * peak).count() as f32 / x.len() as f32 > CLIPPED;
        let noisy = levels.noise() > NOISY;
        let only = denoise == Denoise::Always;
        let denoise = match denoise {
            Denoise::Auto => noisy,
            Denoise::Always => true,
            Denoise::Never => false,
        };
        let (lead, tail) = edge_silence(x, rate, 20.0 * peak.log10() - 40.0);
        let margin = rate / 20;
        let (from, to) = (lead.saturating_sub(margin), x.len() - tail.saturating_sub(margin));
        if to - from < rate {
            return err("the recording needs at least one second of speech");
        }
        // A faint recording would give a faint, hissy voice.
        let gain = (10f32.powf(LEVEL / 20.0) / levels.loud).min(0.95 / peak);
        let x: Vec<f32> =
            if levels.loud < 10f32.powf(FAINT / 20.0) { x.iter().map(|v| v * gain).collect() } else { x.to_vec() };

        let mut pieces = vec![(from, to)];
        let mut mixed = false;
        let mut speaker = None;
        if to - from > MAX_SECONDS * rate {
            let all = levels.pieces(from, to);
            let seen: Vec<Vec<f32>> =
                all.iter().map(|(a, b)| self.speaker(pool, &x[*a..*b], rate)).collect::<Result<_>>()?;
            let typical: Vec<f32> =
                seen.iter().map(|a| seen.iter().map(|b| cosine(a, b)).sum::<f32>() / seen.len() as f32).collect();
            let mut order: Vec<usize> = (0..all.len()).collect();
            order.sort_by(|a, b| typical[*b].total_cmp(&typical[*a]));
            let main = &seen[order[0]];
            mixed = seen.iter().any(|v| cosine(main, v) < OTHER_PERSON);
            // Several pieces of one person describe them better than one does.
            let same: Vec<&Vec<f32>> = seen.iter().filter(|v| cosine(main, v) >= SAME_PERSON).collect();
            let mean = (0..SPEAKER_DIM).map(|i| same.iter().map(|v| v[i]).sum::<f32>() / same.len() as f32);
            let mean: Vec<f32> = mean.collect();
            let k = norm(main) / norm(&mean).max(1e-6);
            speaker = Some(mean.iter().map(|v| v * k).collect::<Vec<f32>>());
            order.retain(|i| cosine(main, &seen[*i]) >= SAME_PERSON);
            pieces = order.iter().take(CANDIDATES).map(|i| all[*i]).collect();
        }

        let encode = |x: &[f32], rate| {
            let mut x = resample(x, rate, SAMPLE_RATE);
            if let Some(gain) = balance(&x, SAMPLE_RATE).map(|b| correction(&b)) {
                x = Equalizer::run(&gain, SAMPLE_RATE, &x);
            }
            hush(&mut x, SAMPLE_RATE);
            x.resize(x.len() + ENDING, 0.0);
            self.encoder.encode(pool, decoder, &x)
        };
        let mut voices = Vec::new();
        let (a, b) = pieces[0];
        let raw = match speaker {
            Some(s) => s,
            None => self.speaker(pool, &x[a..b], rate)?,
        };
        let mut target = raw.clone();
        if denoise {
            let clean = self.denoise(pool, &x[a..b], rate)?;
            target = self.speaker(pool, &clean, DENOISER_RATE)?;
            voices.push(Voice { speaker: target.clone(), reference: encode(&clean, DENOISER_RATE), lean: Vec::new() });
            pieces.truncate(if only { 0 } else { 1 });
        }
        for (a, b) in &pieces {
            voices.push(Voice { speaker: raw.clone(), reference: encode(&x[*a..*b], rate), lean: Vec::new() });
        }
        Ok(Enrolled {
            voices,
            target,
            report: Report {
                seconds: (b - a) as f32 / rate as f32,
                start: a as f32 / rate as f32,
                noisy,
                denoised: denoise,
                clipped,
                mixed,
                likeness: 0.0,
            },
        })
    }

    pub fn encode(&self, pool: &Pool, decoder: &Decoder, x: &[f32]) -> Vec<crate::speech::Frame> {
        self.encoder.encode(pool, decoder, x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tone bursts of `on` seconds with pauses of `off` seconds.
    fn bursts(n: usize, on: f32, off: f32, noise: f32) -> Vec<f32> {
        let mut x = Vec::new();
        for _ in 0..n {
            x.extend((0..(on * 16_000.0) as usize).map(|i| 0.3 * (i as f32 * 0.1).sin()));
            x.extend(vec![0.0; (off * 16_000.0) as usize]);
        }
        x.iter_mut().enumerate().for_each(|(i, v)| *v += noise * ((i * 7919 % 1000) as f32 / 500.0 - 1.0));
        x
    }

    #[test]
    fn tells_noise_from_silence() {
        assert!(Levels::new(&bursts(4, 1.0, 0.3, 0.0001), 16_000).noise() < NOISY);
        assert!(Levels::new(&bursts(4, 1.0, 0.3, 0.05), 16_000).noise() > NOISY);
    }

    #[test]
    fn hushes_pauses_but_not_speech() {
        let x = bursts(4, 1.0, 0.4, 0.004);
        let mut y = x.clone();
        hush(&mut y, 16_000);
        assert!(x[..15_000].iter().zip(&y).all(|(a, b)| a == b), "speech is untouched");
        let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        assert!(rms(&y[18_400..20_000]) < 0.15 * rms(&x[18_400..20_000]));
    }

    #[test]
    fn cuts_long_recordings_in_pauses() {
        let x = bursts(12, 1.7, 0.3, 0.001);
        let pieces = Levels::new(&x, 16_000).pieces(0, x.len());
        assert!((2..=8).contains(&pieces.len()));
        for (a, b) in pieces {
            assert!((4 * 16_000..=8 * 16_000).contains(&(b - a)), "{a} {b}");
            for edge in [a, b].into_iter().filter(|e| *e > 0 && *e < x.len() - 320) {
                assert!(x[edge - 160..edge + 160].iter().all(|v| v.abs() < 0.01), "cut at {edge} is not in a pause");
            }
        }
        let endless = bursts(1, 30.0, 0.0, 0.0);
        assert!(!Levels::new(&endless, 16_000).pieces(0, endless.len()).is_empty());
    }
}
