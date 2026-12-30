//! Weight files. [`Raw`] reads the original safetensors checkpoints. [`Store`]
//! hands weights to the networks, either built from a [`Raw`] checkpoint or
//! mapped straight from a `.vina` file holding them already packed.
//!
//! A `.vina` file is a JSON index followed by 64-byte aligned blobs:
//!
//! ```text
//! "VINA" | version u32 | index length u64 | index JSON | blobs
//! ```

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;
use serde_json::{json, Value};

use crate::bytes::{Bytes, Pod};
use crate::linear::{Linear, Precision};
use crate::pool::Pool;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error(e.to_string())
    }
}

pub(crate) fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error(msg.into()))
}

fn map(path: &Path) -> Result<Mmap> {
    let file = std::fs::File::open(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    // SAFETY: model files are written once and then renamed into place; this
    // program never modifies one that is mapped.
    unsafe { Mmap::map(&file) }.map_err(|e| Error(format!("{}: {e}", path.display())))
}

/// `8-byte length | JSON | data`, as used by safetensors.
fn header(b: &[u8], at: usize) -> Option<(Value, usize)> {
    let len = usize::try_from(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?)).ok()?;
    let end = (at + 8).checked_add(len)?;
    Some((serde_json::from_slice(b.get(at + 8..end)?).ok()?, end))
}

/// The original checkpoints: one or more safetensors files, names prefixed.
#[derive(Default)]
pub struct Raw {
    files: Vec<(String, Mmap, Value, usize)>,
}

impl Raw {
    pub fn open(files: &[(&str, &Path)]) -> Result<Self> {
        let mut out = Self::default();
        for (prefix, path) in files {
            let m = map(path)?;
            let Some((index, start)) = header(&m, 0) else {
                return err(format!("{} is not a safetensors file", path.display()));
            };
            out.files.push((prefix.to_string(), m, index, start));
        }
        Ok(out)
    }

    /// A tensor as `f32`, checked against the expected number of values.
    pub fn get(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        for (prefix, m, index, start) in &self.files {
            let Some(t) = name.strip_prefix(prefix.as_str()).and_then(|n| index.get(n)) else { continue };
            let offset = |i: usize| t["data_offsets"][i].as_u64().map(|v| v as usize + start);
            let data = offset(0).zip(offset(1)).and_then(|(a, b)| m.get(a..b));
            let Some(data) = data else { return err(format!("tensor {name} is out of bounds")) };
            let out: Vec<f32> = match t["dtype"].as_str() {
                Some("F32") => data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
                Some("BF16") => {
                    data.chunks_exact(2).map(|b| from_bf16(u16::from_le_bytes(b.try_into().unwrap()))).collect()
                }
                other => return err(format!("tensor {name} has unsupported type {other:?}")),
            };
            if out.len() != len {
                return err(format!("tensor {name} has {} values, expected {len}", out.len()));
            }
            return Ok(out);
        }
        err(format!("tensor {name} is missing"))
    }
}

pub fn from_bf16(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

/// Round to the nearest bfloat16, ties to even.
pub fn to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

const MAGIC: &[u8; 4] = b"VINA";
/// Bumped whenever the packed layout changes; old files are then rebuilt.
pub const VERSION: u32 = 1;

enum Source {
    Raw(Raw),
    Packed { map: Arc<Mmap>, start: usize },
}

pub struct Store {
    source: Source,
    /// Blobs whose names start with this come from here instead.
    renewed: Option<(&'static str, Raw)>,
    /// Matrices are kept in the precision asked for, not in that of the file.
    recast: bool,
    index: BTreeMap<String, Value>,
    /// Blobs collected while building from raw weights.
    built: Vec<(String, Bytes)>,
    pub meta: Value,
}

impl Store {
    pub fn from_raw(raw: Raw, meta: Value) -> Self {
        Self { source: Source::Raw(raw), renewed: None, recast: false, index: BTreeMap::new(), built: Vec::new(), meta }
    }

    pub fn open(path: &Path) -> Result<Self> {
        let m = map(path)?;
        let bad = || Error(format!("{} is not a vina model file of version {VERSION}", path.display()));
        if m.get(..4) != Some(MAGIC) || m.get(4..8) != Some(&VERSION.to_le_bytes()) {
            return Err(bad());
        }
        let (mut json, end) = header(&m, 8).ok_or_else(bad)?;
        let index = json["blobs"].as_object().ok_or_else(bad)?.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        let source = Source::Packed { map: Arc::new(m), start: end.next_multiple_of(64) };
        Ok(Self { source, renewed: None, recast: false, index, built: Vec::new(), meta: json["meta"].take() })
    }

    /// Build the blobs whose names start with `prefix` from `raw`. Loading and
    /// saving then gives a file with these in place of the old ones.
    pub fn renew(&mut self, prefix: &'static str, raw: Raw) {
        self.renewed = Some((prefix, raw));
    }

    /// Convert matrices to the precision asked for when loading. Saving then
    /// gives a file with these in place of the old ones.
    pub fn recast(&mut self) {
        self.recast = true;
    }

    /// Whether what is loaded can be saved.
    fn is_building(&self) -> bool {
        self.renewed.is_some() || self.recast
    }

    /// Write everything built so far. Goes to a temporary file first, so an
    /// interrupted write never leaves a broken model behind.
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut index = serde_json::Map::new();
        let mut at = 0usize;
        for (name, b) in &self.built {
            index.insert(name.clone(), json!([at, b.len()]));
            at = (at + b.len()).next_multiple_of(64);
        }
        let head =
            serde_json::to_vec(&json!({ "meta": self.meta, "blobs": index })).map_err(|e| Error(e.to_string()))?;
        let tmp = path.with_extension(format!("part{}", std::process::id()));
        let mut f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&tmp)?);
        f.write_all(MAGIC)?;
        f.write_all(&VERSION.to_le_bytes())?;
        f.write_all(&(head.len() as u64).to_le_bytes())?;
        f.write_all(&head)?;
        let mut pos = 16 + head.len();
        for (_, b) in &self.built {
            f.write_all(&vec![0u8; pos.next_multiple_of(64) - pos])?;
            f.write_all(b.as_slice::<u8>())?;
            pos = pos.next_multiple_of(64) + b.len();
        }
        f.into_inner().map_err(|e| Error(e.to_string()))?.sync_all()?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    fn blob(&mut self, name: &str, make: impl FnOnce(&Raw) -> Result<Bytes>) -> Result<Bytes> {
        if let Some((prefix, raw)) = &self.renewed {
            if name.starts_with(prefix) {
                let b = make(raw)?;
                self.built.push((name.to_string(), b.clone()));
                return Ok(b);
            }
        }
        match &self.source {
            Source::Raw(raw) => {
                let b = make(raw)?;
                self.built.push((name.to_string(), b.clone()));
                Ok(b)
            }
            Source::Packed { map, start } => {
                let range = self.index.get(name).and_then(|v| Some((v[0].as_u64()? as usize, v[1].as_u64()? as usize)));
                let b = range
                    .and_then(|(at, len)| Bytes::from_map(map.clone(), start.checked_add(at)?, len))
                    .ok_or_else(|| Error(format!("the model file has no usable {name}")))?;
                if self.is_building() {
                    self.built.push((name.to_string(), b.clone()));
                }
                Ok(b)
            }
        }
    }

    /// Any other file, stored as it is.
    pub fn bytes(&mut self, name: &str, make: impl FnOnce() -> Result<Bytes>) -> Result<Bytes> {
        self.blob(name, |_| make())
    }

    fn values<T: Pod>(&mut self, name: &str, len: usize, make: impl FnOnce(&Raw) -> Result<Vec<T>>) -> Result<Bytes> {
        let b = self.blob(name, |r| make(r).map(|v| Bytes::from_slice(&v)))?;
        if b.len() != len * std::mem::size_of::<T>() {
            return err(format!("{name} has the wrong size"));
        }
        Ok(b)
    }

    pub fn floats(&mut self, name: &str, len: usize, make: impl FnOnce(&Raw) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
        Ok(self.values(name, len, make)?.as_slice().to_vec())
    }

    /// Numbers of a file that cannot be made here.
    pub fn numbers(&mut self, name: &str, len: usize) -> Result<Vec<f32>> {
        self.floats(name, len, |_| err(format!("{name} is missing")))
    }

    /// The same, stored as bfloat16.
    pub fn halves(&mut self, name: &str, len: usize) -> Result<Vec<f32>> {
        let b = self.values::<u16>(name, len, |_| err(format!("{name} is missing")))?;
        Ok(b.as_slice::<u16>().iter().map(|v| from_bf16(*v)).collect())
    }

    /// A matrix as [`Linear::from_groups`] takes it, or one that was not rounded.
    pub fn grouped(
        &mut self,
        pool: &Pool,
        name: &str,
        (outputs, inputs): (usize, usize),
        precision: Precision,
    ) -> Result<Linear> {
        let b = self.blob(name, |_| err(format!("{name} is missing")))?;
        if b.len() == outputs * inputs * 4 {
            return Ok(Linear::new(b.as_slice(), outputs, inputs, precision));
        }
        Linear::from_groups(pool, b.as_slice(), outputs, inputs, precision)
            .ok_or_else(|| Error(format!("{name} has the wrong size")))
    }

    pub fn linear(
        &mut self,
        name: &str,
        (outputs, inputs): (usize, usize),
        precision: Precision,
        make: impl FnOnce(&Raw) -> Result<Vec<f32>>,
    ) -> Result<Linear> {
        let data = self.blob(name, |r| {
            let w = make(r)?;
            if w.len() != outputs * inputs {
                return err(format!("{name} has the wrong shape"));
            }
            Ok(Bytes::from_slice(Linear::new(&w, outputs, inputs, precision).packed()))
        })?;
        let l = Linear::from_any(data, outputs, inputs).ok_or_else(|| Error(format!("{name} has the wrong size")))?;
        if !self.recast || l.precision == precision {
            return Ok(l);
        }
        let l = Linear::new(&l.unpack(), outputs, inputs, precision);
        self.replace(name, Bytes::from_slice(l.packed()));
        Ok(l)
    }

    /// Save other bytes under a name than were loaded.
    pub fn replace(&mut self, name: &str, b: Bytes) {
        if let Some(old) = self.built.iter_mut().find(|v| v.0 == name) {
            old.1 = b;
        }
    }

    /// Rows of `width` values with 8 bits each and one scale per row, or
    /// bfloat16 ones in files made for more precision.
    pub fn rows(
        &mut self,
        name: &str,
        (n, width): (usize, usize),
        small: bool,
        make: impl FnOnce(&Raw) -> Result<Vec<f32>>,
    ) -> Result<Rows> {
        let pack = |v: Vec<f32>| if small { pack_rows(&v, width) } else { halves(&v) };
        let data = self.blob(name, |r| Ok(pack(make(r)?)))?;
        let mut rows = Rows { small: data.len() == n * (width + 4), width, data };
        if rows.data.len() != n * width * 2 && !rows.small {
            return err(format!("{name} has the wrong size"));
        }
        if self.recast && rows.small != small {
            let mut all = vec![0f32; n * width];
            all.chunks_mut(width).enumerate().for_each(|(i, y)| rows.add(y, i));
            rows = Rows { small, width, data: pack(all) };
            self.replace(name, rows.data.clone());
        }
        Ok(rows)
    }
}

fn halves(v: &[f32]) -> Bytes {
    Bytes::from_slice(&v.iter().map(|v| to_bf16(*v)).collect::<Vec<u16>>())
}

/// All scales, then all values.
fn pack_rows(v: &[f32], width: usize) -> Bytes {
    let scales: Vec<f32> = v.chunks(width).map(|r| r.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0).collect();
    let mut out: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    for (row, s) in v.chunks(width).zip(&scales) {
        out.extend(row.iter().map(|v| if *s > 0.0 { (v / s).round_ties_even() as i8 as u8 } else { 0 }));
    }
    Bytes::from_slice(&out)
}

/// A table of which single rows are needed.
pub struct Rows {
    data: Bytes,
    width: usize,
    small: bool,
}

impl Rows {
    /// `y += row i`
    pub fn add(&self, y: &mut [f32], i: usize) {
        if !self.small {
            let row = &self.data.as_slice::<u16>()[i * self.width..][..self.width];
            return y.iter_mut().zip(row).for_each(|(y, v)| *y += from_bf16(*v));
        }
        let bytes = self.data.as_slice::<u8>();
        let scale = f32::from_le_bytes(bytes[i * 4..][..4].try_into().unwrap());
        let row = &bytes[bytes.len() / (self.width + 4) * 4 + i * self.width..][..self.width];
        y.iter_mut().zip(row).for_each(|(y, v)| *y += *v as i8 as f32 * scale);
    }
}
