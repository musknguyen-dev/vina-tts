//! Reading recordings and writing speech.

use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use crate::{err, Error, Result};

fn to_i16(v: f32) -> i16 {
    (v.clamp(-1.0, 1.0) * 32767.0).round() as i16
}

/// 16-bit little-endian samples.
pub fn pcm16(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| to_i16(*v).to_le_bytes()).collect()
}

/// The 44 bytes in front of mono 16-bit samples. `None` is for a stream of
/// unknown length.
pub fn wav_header(samples: Option<usize>, rate: usize) -> [u8; 44] {
    let bytes = samples.map_or(u32::MAX - 36, |n| (n * 2).min(u32::MAX as usize - 36) as u32);
    let mut h = [0u8; 44];
    h[..4].copy_from_slice(b"RIFF");
    h[4..8].copy_from_slice(&(bytes + 36).to_le_bytes());
    h[8..16].copy_from_slice(b"WAVEfmt ");
    h[16..20].copy_from_slice(&16u32.to_le_bytes());
    h[20..22].copy_from_slice(&1u16.to_le_bytes());
    h[22..24].copy_from_slice(&1u16.to_le_bytes());
    h[24..28].copy_from_slice(&(rate as u32).to_le_bytes());
    h[28..32].copy_from_slice(&(rate as u32 * 2).to_le_bytes());
    h[32..34].copy_from_slice(&2u16.to_le_bytes());
    h[34..36].copy_from_slice(&16u16.to_le_bytes());
    h[36..40].copy_from_slice(b"data");
    h[40..].copy_from_slice(&bytes.to_le_bytes());
    h
}

pub fn wav(x: &[f32], rate: usize) -> Vec<u8> {
    let mut out = wav_header(Some(x.len()), rate).to_vec();
    out.extend(pcm16(x));
    out
}

pub fn write_wav(path: &Path, x: &[f32], rate: usize) -> Result<()> {
    std::fs::write(path, wav(x, rate)).map_err(|e| Error(format!("{}: {e}", path.display())))
}

/// Compressed formats, made by the `ffmpeg` program when it is installed.
pub const FFMPEG_FORMATS: [&str; 4] = ["mp3", "opus", "aac", "flac"];

/// Encode as `wav`, `pcm` (raw 16-bit) or one of [`FFMPEG_FORMATS`].
pub fn encode(x: &[f32], rate: usize, format: &str) -> Result<Vec<u8>> {
    let args: &[&str] = match format {
        "wav" => return Ok(wav(x, rate)),
        "pcm" => return Ok(pcm16(x)),
        "mp3" => &["-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3"],
        "opus" => &["-c:a", "libopus", "-b:a", "64k", "-f", "ogg"],
        "aac" => &["-c:a", "aac", "-b:a", "128k", "-f", "adts"],
        "flac" => &["-f", "flac"],
        other => return err(format!("unknown audio format \"{other}\"")),
    };
    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-f", "wav", "-i", "pipe:0"])
        .args(args)
        .arg("pipe:1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| Error(format!("writing {format} needs ffmpeg, which was not found; use wav instead")))?;
    let mut input = child.stdin.take().ok_or_else(|| Error("ffmpeg has no input".into()))?;
    let data = wav(x, rate);
    let feed = std::thread::spawn(move || input.write_all(&data));
    let mut out = Vec::new();
    if let Some(mut o) = child.stdout.take() {
        o.read_to_end(&mut out)?;
    }
    let ok = child.wait()?.success() && feed.join().is_ok_and(|r| r.is_ok());
    if ok && !out.is_empty() {
        Ok(out)
    } else {
        err(format!("ffmpeg could not write {format}"))
    }
}

/// Decode a recording to mono samples and their rate.
pub fn decode(data: Vec<u8>) -> Result<(Vec<f32>, usize)> {
    if data.get(..4) == Some(b"RIFF") {
        if let Some(r) = decode_wav(&data) {
            return Ok(r);
        }
    }
    decode_other(data)
}

pub fn read(path: &Path) -> Result<(Vec<f32>, usize)> {
    decode(std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?)
}

fn decode_wav(data: &[u8]) -> Option<(Vec<f32>, usize)> {
    let u16_at = |b: &[u8], i: usize| Some(u16::from_le_bytes(b.get(i..i + 2)?.try_into().ok()?));
    let u32_at = |b: &[u8], i: usize| Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?));
    let mut at = 12;
    let mut format = None;
    loop {
        let (id, len) = (data.get(at..at + 4)?, u32_at(data, at + 4)? as usize);
        let body = &data[at + 8..data.len().min((at + 8).checked_add(len)?)];
        match id {
            b"fmt " => {
                let mut kind = u16_at(body, 0)?;
                if kind == 0xfffe {
                    kind = u16_at(body, 24)?;
                }
                format = Some((kind, u16_at(body, 2)? as usize, u32_at(body, 4)? as usize, u16_at(body, 14)?));
            }
            b"data" => {
                let (kind, channels, rate, bits) = format?;
                let size = bits as usize / 8;
                if channels == 0 || size == 0 || rate == 0 {
                    return None;
                }
                let one = |b: &[u8]| -> f32 {
                    match (kind, bits) {
                        (1, 8) => (b[0] as f32 - 128.0) / 128.0,
                        (1, 16) => i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0,
                        (1, 24) => i32::from_le_bytes([0, b[0], b[1], b[2]]) as f32 / 2_147_483_648.0,
                        (1, 32) => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0,
                        (3, 32) => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                        _ => f64::from_le_bytes(b.try_into().unwrap_or_default()) as f32,
                    }
                };
                if !matches!((kind, bits), (1, 8 | 16 | 24 | 32) | (3, 32 | 64)) {
                    return None;
                }
                let mono = body
                    .chunks_exact(size * channels)
                    .map(|f| f.chunks_exact(size).map(one).sum::<f32>() / channels as f32)
                    .collect();
                return Some((mono, rate));
            }
            _ => {}
        }
        at = (at + 8).checked_add(len)?.checked_add(len & 1)?;
    }
}

#[cfg(not(feature = "import"))]
fn decode_other(_: Vec<u8>) -> Result<(Vec<f32>, usize)> {
    err("only WAV recordings are supported by this build")
}

#[cfg(feature = "import")]
fn decode_other(data: Vec<u8>) -> Result<(Vec<f32>, usize)> {
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::CODEC_TYPE_NULL;
    use symphonia::core::io::MediaSourceStream;

    let bad = |e: symphonia::core::errors::Error| Error(format!("cannot read this recording: {e}"));
    let stream = MediaSourceStream::new(Box::new(std::io::Cursor::new(data)), Default::default());
    let probed = symphonia::default::get_probe()
        .format(&Default::default(), stream, &Default::default(), &Default::default())
        .map_err(bad)?;
    let mut format = probed.format;
    let track = format.tracks().iter().find(|t| t.codec_params.codec != CODEC_TYPE_NULL);
    let Some(track) = track else { return err("this file has no sound") };
    let id = track.id;
    let mut decoder = symphonia::default::get_codecs().make(&track.codec_params, &Default::default()).map_err(bad)?;
    let (mut mono, mut rate) = (Vec::new(), 0);
    // Reading stops at the first error, normally the end of the file.
    while let Ok(packet) = format.next_packet() {
        if packet.track_id() != id {
            continue;
        }
        let Ok(audio) = decoder.decode(&packet) else { continue };
        let spec = *audio.spec();
        rate = spec.rate as usize;
        let channels = spec.channels.count().max(1);
        let mut buf = SampleBuffer::<f32>::new(audio.capacity() as u64, spec);
        buf.copy_interleaved_ref(audio);
        mono.extend(buf.samples().chunks_exact(channels).map(|f| f.iter().sum::<f32>() / channels as f32));
        if mono.len() > rate * 60 {
            break; // Far more than cloning uses.
        }
    }
    if mono.is_empty() {
        err("this file has no sound")
    } else {
        Ok((mono, rate))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_round_trip() {
        let x: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.05).sin() * 0.8).collect();
        let (y, rate) = decode(wav(&x, 48_000)).unwrap();
        assert_eq!((y.len(), rate), (1000, 48_000));
        assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-4));
    }

    #[test]
    fn broken_files_are_errors() {
        assert!(decode(vec![]).is_err());
        assert!(decode(b"RIFF".to_vec()).is_err());
        for cut in [10, 20, 30, 43] {
            assert!(decode(wav(&[0.1; 10], 8000)[..cut].to_vec()).is_err());
        }
    }
}
