//! The MOSS audio tokenizer: 16 residual codes per 80 ms frame <-> 48 kHz
//! audio. Causal transformers at 50, 100, 200 and 400 tokens per second, with
//! a sliding attention window, so decoding can be streamed frame by frame and
//! gives the same samples however the frames are grouped.

use crate::linear::{Linear, Precision};
use crate::net::{combine, Cache, Ffn, Layer, Norm, Rope, Slot, Stack};
use crate::pool::Pool;
use crate::store::{Raw, Result, Store};

pub const SAMPLE_RATE: usize = 48_000;
/// Codes per frame.
pub const CODEBOOKS: usize = 16;
pub const CODEBOOK_SIZE: usize = 1024;
/// Mono samples per frame.
pub const FRAME: usize = 3840;

const HIDDEN: usize = 256;
const FFN: usize = 1024;
const LATENT: usize = 768;
const RVQ: usize = 512;
const CODE_DIM: usize = 8;
/// Longest run of frames decoded in one go.
pub const MAX_STEP: usize = 25;

struct Stage {
    input: Linear,
    stack: Stack,
    output: Linear,
    /// Tokens per frame at this stage.
    rate: usize,
}

/// `(module index, layers, input, output, tokens per frame, window in tokens)`
type Shape = (usize, usize, usize, usize, usize, usize);
const DECODER: [Shape; 4] =
    [(1, 4, 192, 768, 4, 500), (3, 2, 384, 768, 8, 800), (5, 2, 384, 768, 16, 1200), (7, 4, 384, 240, 32, 1600)];
const ENCODER: [Shape; 4] =
    [(1, 4, 240, 384, 32, 1600), (3, 2, 768, 384, 16, 1200), (5, 2, 768, 384, 8, 800), (7, 4, 768, 192, 4, 500)];

fn stage(s: &mut Store, side: &str, shape: Shape, precision: Precision) -> Result<Stage> {
    let (module, layers, inputs, outputs, rate, window) = shape;
    let p = format!("codec.{side}.{module}");
    let plain = |name: String, len: usize| move |r: &Raw| r.get(&name, len);
    // The matrices at both ends are small, and errors there are heard at once.
    let ends = if precision == Precision::I8 { Precision::F16 } else { precision };
    let input =
        s.linear(&format!("{p}.in"), (HIDDEN, inputs), ends, plain(format!("{p}.input_proj.weight"), HIDDEN * inputs))?;
    let mut stack = Vec::new();
    for i in 0..layers {
        let l = format!("{p}.transformer.layers.{i}");
        let mut norm = |k: usize| -> Result<Norm> {
            let mut get = |part: &str| {
                let name = format!("{l}.norm{k}.{part}");
                s.floats(&name, HIDDEN, |r| r.get(&name, HIDDEN))
            };
            Ok(Norm::Layer { w: get("weight")?, b: get("bias")? })
        };
        let (norm1, norm2) = (norm(1)?, norm(2)?);
        // The per-channel residual scale is folded into the projection before it.
        let scaled = |weight: String, k: usize, inputs: usize| {
            let scale = format!("{l}.layer_scale_{k}.scale");
            move |r: &Raw| {
                let (mut w, scale) = (r.get(&weight, HIDDEN * inputs)?, r.get(&scale, HIDDEN)?);
                w.chunks_mut(inputs).zip(scale).for_each(|(row, s)| row.iter_mut().for_each(|v| *v *= s));
                Ok(w)
            }
        };
        stack.push(Layer {
            norm1,
            qkv: s.linear(
                &format!("{l}.qkv"),
                (3 * HIDDEN, HIDDEN),
                precision,
                plain(format!("{l}.self_attn.in_proj.weight"), 3 * HIDDEN * HIDDEN),
            )?,
            qk_norm: None,
            out: s.linear(
                &format!("{l}.out"),
                (HIDDEN, HIDDEN),
                precision,
                scaled(format!("{l}.self_attn.out_proj.weight"), 1, HIDDEN),
            )?,
            norm2,
            ffn: Ffn::Gelu {
                up: s.linear(
                    &format!("{l}.up"),
                    (FFN, HIDDEN),
                    precision,
                    plain(format!("{l}.ffn.0.weight"), FFN * HIDDEN),
                )?,
                down: s.linear(
                    &format!("{l}.down"),
                    (HIDDEN, FFN),
                    precision,
                    scaled(format!("{l}.ffn.2.weight"), 2, FFN),
                )?,
            },
            bias: None,
        });
    }
    let output = s.linear(
        &format!("{p}.out"),
        (outputs, HIDDEN),
        ends,
        plain(format!("{p}.output_proj.weight"), outputs * HIDDEN),
    )?;
    let stack = Stack {
        layers: stack,
        hidden: HIDDEN,
        heads: 4,
        kv_heads: 4,
        head_dim: 64,
        rope: Rope::Pairs(10_000.0),
        window,
    };
    Ok(Stage { input, stack, output, rate })
}

impl Stage {
    fn run(&self, pool: &Pool, x: &[f32], pos: usize, cache: &mut Cache) -> Vec<f32> {
        let n = x.len() / self.input.inputs;
        let mut h = vec![0f32; n * HIDDEN];
        self.input.forward(pool, x, &mut h);
        let slots: Vec<Slot> = (0..n).map(|i| Slot { cache: 0, pos: pos + i }).collect();
        self.stack.forward(pool, &mut h, &slots, &mut [cache], |_| true);
        let mut y = vec![0f32; n * self.output.outputs];
        self.output.forward(pool, &h, &mut y);
        y
    }
}

/// `n x (d * h)` -> `n * h x d`
fn unpatch(x: &[f32], width: usize, h: usize) -> Vec<f32> {
    let d = width / h;
    let mut y = vec![0f32; x.len()];
    for (x, y) in x.chunks(width).zip(y.chunks_mut(width)) {
        for c in 0..d {
            for t in 0..h {
                y[t * d + c] = x[c * h + t];
            }
        }
    }
    y
}

/// `n * h x d` -> `n x (d * h)`
fn patch(x: &[f32], d: usize, h: usize) -> Vec<f32> {
    let width = d * h;
    let mut y = vec![0f32; x.len()];
    for (x, y) in x.chunks(width).zip(y.chunks_mut(width)) {
        for c in 0..d {
            for t in 0..h {
                y[c * h + t] = x[t * d + c];
            }
        }
    }
    y
}

/// Undo weight normalisation: `w = g * v / |v|` per output row.
fn weight_norm(r: &Raw, name: &str, outputs: usize, inputs: usize) -> Result<Vec<f32>> {
    let g = r.get(&format!("{name}.parametrizations.weight.original0"), outputs)?;
    let mut v = r.get(&format!("{name}.parametrizations.weight.original1"), outputs * inputs)?;
    for (row, g) in v.chunks_mut(inputs).zip(g) {
        let s = g / row.iter().map(|v| v * v).sum::<f32>().sqrt();
        row.iter_mut().for_each(|v| *v *= s);
    }
    Ok(v)
}

pub struct Decoder {
    codebooks: Vec<f32>,
    /// Per codebook, `CODE_DIM` columns of length `LATENT`: the codebook's own
    /// projection and the shared output projection multiplied out.
    columns: Vec<f32>,
    bias: Vec<f32>,
    stages: Vec<Stage>,
}

pub struct DecoderState {
    caches: Vec<Cache>,
    frames: usize,
}

fn codebooks(s: &mut Store) -> Result<Vec<f32>> {
    s.floats("codec.codebooks", CODEBOOKS * CODEBOOK_SIZE * CODE_DIM, |r| {
        let mut out = Vec::new();
        for i in 0..CODEBOOKS {
            out.extend(r.get(&format!("codec.quantizer.quantizers.{i}.codebook.weight"), CODEBOOK_SIZE * CODE_DIM)?);
        }
        Ok(out)
    })
}

impl Decoder {
    pub fn load(s: &mut Store, precision: Precision) -> Result<Self> {
        let codebooks = codebooks(s)?;
        let q = "codec.quantizer";
        let columns = s.floats("codec.columns", CODEBOOKS * CODE_DIM * LATENT, |r| {
            let shared = weight_norm(r, &format!("{q}.output_proj"), LATENT, RVQ)?;
            let mut out = Vec::new();
            for i in 0..CODEBOOKS {
                let own = weight_norm(r, &format!("{q}.quantizers.{i}.out_proj"), RVQ, CODE_DIM)?;
                for c in 0..CODE_DIM {
                    out.extend(
                        shared.chunks(RVQ).map(|row| (0..RVQ).map(|k| row[k] * own[k * CODE_DIM + c]).sum::<f32>()),
                    );
                }
            }
            Ok(out)
        })?;
        let bias = s.floats("codec.bias", LATENT, |r| {
            let shared = weight_norm(r, &format!("{q}.output_proj"), LATENT, RVQ)?;
            let mut out = r.get(&format!("{q}.output_proj.bias"), LATENT)?;
            for i in 0..CODEBOOKS {
                let own = r.get(&format!("{q}.quantizers.{i}.out_proj.bias"), RVQ)?;
                for (o, row) in out.iter_mut().zip(shared.chunks(RVQ)) {
                    *o += row.iter().zip(&own).map(|(a, b)| a * b).sum::<f32>();
                }
            }
            Ok(out)
        })?;
        let stages = DECODER.iter().map(|d| stage(s, "decoder", *d, precision)).collect::<Result<_>>()?;
        Ok(Self { codebooks, columns, bias, stages })
    }

    pub fn start(&self) -> DecoderState {
        let caches = self.stages.iter().map(|s| s.stack.cache(usize::MAX - 64, MAX_STEP * s.rate)).collect();
        DecoderState { caches, frames: 0 }
    }

    /// Decode the next frames of a stream to mono samples.
    pub fn decode(&self, pool: &Pool, state: &mut DecoderState, frames: &[[u16; CODEBOOKS]]) -> Vec<f32> {
        let mut out = Vec::with_capacity(frames.len() * FRAME);
        for frames in frames.chunks(MAX_STEP) {
            let mut x = Vec::with_capacity(frames.len() * LATENT);
            for frame in frames {
                let mut y = self.bias.clone();
                for (i, code) in frame.iter().enumerate() {
                    let e =
                        &self.codebooks[(i * CODEBOOK_SIZE + *code as usize % CODEBOOK_SIZE) * CODE_DIM..][..CODE_DIM];
                    combine(&mut y, e, &self.columns[i * CODE_DIM * LATENT..][..CODE_DIM * LATENT]);
                }
                x.extend(y);
            }
            let mut x = unpatch(&x, LATENT, 4);
            for (i, (s, cache)) in self.stages.iter().zip(&mut state.caches).enumerate() {
                let y = s.run(pool, &x, state.frames * s.rate, cache);
                // The last stage emits 240 samples per token, left and right alternating.
                x = if i + 1 < self.stages.len() { unpatch(&y, LATENT, 2) } else { y };
            }
            out.extend(x.chunks_exact(2).map(|lr| (lr[0] + lr[1]) * 0.5));
            state.frames += frames.len();
        }
        out
    }
}

/// The other direction, needed to enrol a voice from a recording.
pub struct Encoder {
    stages: Vec<Stage>,
    project: Vec<f32>,
    project_bias: Vec<f32>,
    /// Per codebook: input projection, its bias, output projection, its bias.
    down: Vec<f32>,
    down_bias: Vec<f32>,
    up: Vec<f32>,
    up_bias: Vec<f32>,
    codebooks: Vec<f32>,
}

impl Encoder {
    pub fn load(s: &mut Store, precision: Precision) -> Result<Self> {
        let q = "codec.quantizer";
        let stages = ENCODER.iter().map(|d| stage(s, "encoder", *d, precision)).collect::<Result<_>>()?;
        let mut each = |name: &str, len: usize, get: &dyn Fn(&Raw, &str) -> Result<Vec<f32>>| {
            s.floats(&format!("codec.enc.{name}"), CODEBOOKS * len, |r| {
                let mut out = Vec::new();
                for i in 0..CODEBOOKS {
                    out.extend(get(r, &format!("{q}.quantizers.{i}"))?);
                }
                Ok(out)
            })
        };
        let down = each("down", CODE_DIM * RVQ, &|r, n| weight_norm(r, &format!("{n}.in_proj"), CODE_DIM, RVQ))?;
        let down_bias = each("down_bias", CODE_DIM, &|r, n| r.get(&format!("{n}.in_proj.bias"), CODE_DIM))?;
        let up = each("up", CODE_DIM * RVQ, &|r, n| weight_norm(r, &format!("{n}.out_proj"), RVQ, CODE_DIM))?;
        let up_bias = each("up_bias", RVQ, &|r, n| r.get(&format!("{n}.out_proj.bias"), RVQ))?;
        let mut codebooks = codebooks(s)?;
        for e in codebooks.chunks_mut(CODE_DIM) {
            let norm = e.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            e.iter_mut().for_each(|v| *v /= norm);
        }
        // Residuals need the codebook as stored, so keep that scale with `up`.
        Ok(Self {
            stages,
            project: s.floats("codec.enc.project", RVQ * LATENT, |r| {
                weight_norm(r, &format!("{q}.input_proj"), RVQ, LATENT)
            })?,
            project_bias: s.floats("codec.enc.project_bias", RVQ, |r| r.get(&format!("{q}.input_proj.bias"), RVQ))?,
            down,
            down_bias,
            up,
            up_bias,
            codebooks,
        })
    }

    /// Mono 48 kHz samples to codes. The end is padded with silence to a whole
    /// frame. `raw_codebooks` are the unnormalised entries of the decoder.
    pub fn encode(&self, pool: &Pool, decoder: &Decoder, wav: &[f32]) -> Vec<[u16; CODEBOOKS]> {
        let frames = wav.len().div_ceil(FRAME);
        let mut caches: Vec<Cache> =
            self.stages.iter().map(|s| s.stack.cache(usize::MAX - 64, MAX_STEP * s.rate)).collect();
        let mut out = Vec::with_capacity(frames);
        for first in (0..frames).step_by(MAX_STEP) {
            let n = MAX_STEP.min(frames - first);
            let mut x = vec![0f32; n * FRAME * 2];
            for (i, lr) in x.chunks_mut(2).enumerate() {
                lr.fill(wav.get(first * FRAME + i).copied().unwrap_or(0.0));
            }
            for (i, (s, cache)) in self.stages.iter().zip(&mut caches).enumerate() {
                if i > 0 {
                    x = patch(&x, 384, 2);
                }
                x = s.run(pool, &x, first * s.rate, cache);
            }
            for x in patch(&x, 192, 4).chunks(LATENT) {
                out.push(self.quantise(decoder, x));
            }
        }
        out
    }

    fn quantise(&self, decoder: &Decoder, x: &[f32]) -> [u16; CODEBOOKS] {
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
        let mut rest: Vec<f32> =
            self.project.chunks(LATENT).zip(&self.project_bias).map(|(w, b)| dot(w, x) + b).collect();
        let mut codes = [0u16; CODEBOOKS];
        for (i, code) in codes.iter_mut().enumerate() {
            let e: Vec<f32> = self.down[i * CODE_DIM * RVQ..][..CODE_DIM * RVQ]
                .chunks(RVQ)
                .zip(&self.down_bias[i * CODE_DIM..])
                .map(|(w, b)| dot(w, &rest) + b)
                .collect();
            // Unit vectors on both sides: nearest means largest dot product.
            let book = &self.codebooks[i * CODEBOOK_SIZE * CODE_DIM..][..CODEBOOK_SIZE * CODE_DIM];
            let scores: Vec<f32> = book.chunks(CODE_DIM).map(|c| dot(c, &e)).collect();
            let best = crate::math::argmax(&scores);
            *code = best as u16;
            let entry = &decoder.codebooks[(i * CODEBOOK_SIZE + best) * CODE_DIM..][..CODE_DIM];
            let up = &self.up[i * RVQ * CODE_DIM..][..RVQ * CODE_DIM];
            for ((r, w), b) in rest.iter_mut().zip(up.chunks(CODE_DIM)).zip(&self.up_bias[i * RVQ..]) {
                *r -= dot(w, entry) + b;
            }
        }
        codes
    }
}
