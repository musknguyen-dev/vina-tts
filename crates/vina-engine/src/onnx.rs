//! A small ONNX interpreter: just the operators of the two graphs used when
//! enrolling a voice (speaker encoder and denoiser).

use std::cell::RefCell;
use std::collections::HashMap;

use crate::math::exp_minus;
use crate::pool::{Pool, Shared2};
use crate::simd::{multiversion, V8};
use crate::store::{err, Error, Result};

// ---------------------------------------------------------------- protobuf

/// One field of a protobuf message.
enum Field<'a> {
    Int(u64),
    Bytes(&'a [u8]),
    F32(f32),
    F64(&'a [u8]),
}

struct Message<'a>(&'a [u8]);

impl<'a> Message<'a> {
    fn varint(&mut self) -> Option<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let (b, rest) = self.0.split_first()?;
            self.0 = rest;
            v |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Some(v);
            }
        }
        None
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (a, b) = self.0.split_at_checked(n)?;
        self.0 = b;
        Some(a)
    }

    fn fields(mut self) -> Result<Vec<(u64, Field<'a>)>> {
        let mut out = Vec::new();
        while !self.0.is_empty() {
            let field = (|| {
                let key = self.varint()?;
                let value = match key & 7 {
                    0 => Field::Int(self.varint()?),
                    1 => Field::F64(self.take(8)?),
                    2 => {
                        let n = usize::try_from(self.varint()?).ok()?;
                        Field::Bytes(self.take(n)?)
                    }
                    5 => Field::F32(f32::from_le_bytes(self.take(4)?.try_into().ok()?)),
                    _ => return None,
                };
                Some((key >> 3, value))
            })();
            out.push(field.ok_or_else(|| Error("damaged ONNX file".into()))?);
        }
        Ok(out)
    }
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn ints(f: &Field) -> Vec<i64> {
    match f {
        Field::Int(v) => vec![*v as i64],
        Field::Bytes(b) => {
            let mut m = Message(b);
            std::iter::from_fn(|| m.varint().map(|v| v as i64)).collect()
        }
        Field::F32(_) | Field::F64(_) => vec![],
    }
}

// ---------------------------------------------------------------- tensors

#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    F(Vec<f32>),
    /// Integers and booleans.
    I(Vec<i64>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Data,
}

impl Tensor {
    pub fn floats(shape: Vec<usize>, v: Vec<f32>) -> Self {
        debug_assert_eq!(shape.iter().product::<usize>(), v.len());
        Self { shape, data: Data::F(v) }
    }
    fn ints(shape: Vec<usize>, v: Vec<i64>) -> Self {
        Self { shape, data: Data::I(v) }
    }
    pub fn f(&self) -> Result<&[f32]> {
        match &self.data {
            Data::F(v) => Ok(v),
            Data::I(_) => err("expected a float tensor"),
        }
    }
    fn i(&self) -> Result<&[i64]> {
        match &self.data {
            Data::I(v) => Ok(v),
            Data::F(_) => err("expected an integer tensor"),
        }
    }

    fn parse(b: &[u8]) -> Result<Self> {
        let (mut shape, mut kind, mut raw) = (Vec::new(), 0, None);
        let (mut fs, mut is) = (Vec::new(), Vec::new());
        for (id, f) in Message(b).fields()? {
            match (id, &f) {
                (1, _) => shape.extend(ints(&f).iter().map(|v| *v as usize)),
                (2, Field::Int(v)) => kind = *v,
                (4, Field::F32(v)) => fs.push(*v),
                (4, Field::Bytes(b)) => fs.extend(b.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()))),
                (7, _) => is.extend(ints(&f)),
                (9, Field::Bytes(b)) => raw = Some(*b),
                (14, Field::Int(1)) => return err("external ONNX tensors are not supported"),
                _ => {}
            }
        }
        let data = match (kind, raw) {
            (1, Some(r)) => Data::F(r.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()),
            (1, None) => Data::F(fs),
            (7, Some(r)) => Data::I(r.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect()),
            (7, None) => Data::I(is),
            // As `shrink` writes it: a scale for each part along the first axis.
            (3, Some(r)) => {
                let part = r.len().checked_div(fs.len()).unwrap_or(0).max(1);
                Data::F(r.chunks(part).zip(&fs).flat_map(|(r, s)| r.iter().map(move |b| *b as i8 as f32 * s)).collect())
            }
            (9, Some(r)) => Data::I(r.iter().map(|b| *b as i64).collect()),
            _ => return err(format!("ONNX tensor type {kind} is not supported")),
        };
        let len = match &data {
            Data::F(v) => v.len(),
            Data::I(v) => v.len(),
        };
        if len != shape.iter().product::<usize>() {
            return err("ONNX tensor has the wrong length");
        }
        Ok(Self { shape, data })
    }
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v > 0x7f {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn put_field(out: &mut Vec<u8>, id: u64, f: &Field) {
    let kind = match f {
        Field::Int(_) => 0,
        Field::Bytes(_) => 2,
        Field::F32(_) => 5,
        Field::F64(_) => 1,
    };
    put_varint(out, id << 3 | kind);
    match f {
        Field::Int(v) => put_varint(out, *v),
        Field::Bytes(b) => {
            put_varint(out, b.len() as u64);
            out.extend(*b);
        }
        Field::F32(v) => out.extend(v.to_le_bytes()),
        Field::F64(b) => out.extend(*b),
    }
}

/// Copy a message, with some of its fields changed.
fn rewrite(b: &[u8], change: impl Fn(u64, &[u8]) -> Result<Option<Vec<u8>>>) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(b.len());
    for (id, f) in Message(b).fields()? {
        let new = if let Field::Bytes(b) = f { change(id, b)? } else { None };
        put_field(&mut out, id, &new.as_ref().map_or(f, |b| Field::Bytes(b)));
    }
    Ok(out)
}

/// The same model with large weights in 8 bits, a quarter of the size. Only
/// [`Graph::parse`] understands the result.
pub fn shrink(model: &[u8]) -> Result<Vec<u8>> {
    const LARGE: usize = 1024;
    let tensor = |b: &[u8]| -> Result<Option<Vec<u8>>> {
        let fields = Message(b).fields()?;
        if !fields.iter().any(|f| matches!(f, (2, Field::Int(1)))) {
            return Ok(None);
        }
        let t = Tensor::parse(b)?;
        let v = t.f()?;
        if t.shape.len() < 2 || v.len() < LARGE {
            return Ok(None);
        }
        let mut out = Vec::new();
        for (id, f) in fields.iter().filter(|(id, _)| ![2, 4, 9].contains(id)) {
            put_field(&mut out, *id, f);
        }
        let part = v.len() / t.shape[0];
        let scales: Vec<f32> = v.chunks(part).map(|r| r.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0).collect();
        let small: Vec<u8> = v
            .chunks(part)
            .zip(&scales)
            .flat_map(|(r, s)| r.iter().map(move |v| if *s > 0.0 { (v / s).round_ties_even() as i8 as u8 } else { 0 }))
            .collect();
        put_field(&mut out, 2, &Field::Int(3));
        put_field(&mut out, 4, &Field::Bytes(&scales.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<_>>()));
        put_field(&mut out, 9, &Field::Bytes(&small));
        Ok(Some(out))
    };
    rewrite(model, |id, b| {
        if id == 7 {
            rewrite(b, |id, b| if id == 5 { tensor(b) } else { Ok(None) }).map(Some)
        } else {
            Ok(None)
        }
    })
}

#[derive(Default)]
struct Node {
    op: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    ints: HashMap<String, Vec<i64>>,
    floats: HashMap<String, f32>,
    strings: HashMap<String, String>,
    value: Option<Tensor>,
}

impl Node {
    fn int(&self, name: &str, default: i64) -> i64 {
        self.ints.get(name).and_then(|v| v.first().copied()).unwrap_or(default)
    }
    fn list(&self, name: &str, n: usize, default: usize) -> Vec<usize> {
        self.ints.get(name).map_or(vec![default; n], |v| v.iter().map(|v| *v as usize).collect())
    }
}

pub struct Graph {
    nodes: Vec<Node>,
    weights: HashMap<String, Tensor>,
    inputs: Vec<String>,
    outputs: Vec<String>,
    /// Index of the last node reading each value, to free memory early.
    last_use: HashMap<String, usize>,
}

impl Graph {
    pub fn parse(model: &[u8]) -> Result<Self> {
        let graph = Message(model).fields()?.into_iter().find_map(|(id, f)| match f {
            Field::Bytes(b) if id == 7 => Some(b),
            _ => None,
        });
        let Some(graph) = graph else { return err("not an ONNX model") };
        let mut g =
            Graph { nodes: vec![], weights: HashMap::new(), inputs: vec![], outputs: vec![], last_use: HashMap::new() };
        for (id, f) in Message(graph).fields()? {
            let Field::Bytes(b) = f else { continue };
            let name = |b, id| -> Result<String> {
                Ok(Message(b)
                    .fields()?
                    .into_iter()
                    .find_map(|(k, f)| match f {
                        Field::Bytes(b) if k == id => Some(text(b)),
                        _ => None,
                    })
                    .unwrap_or_default())
            };
            match id {
                1 => g.nodes.push(Self::node(b)?),
                5 => {
                    g.weights.insert(name(b, 8)?, Tensor::parse(b)?);
                }
                11 => g.inputs.push(name(b, 1)?),
                12 => g.outputs.push(name(b, 1)?),
                _ => {}
            }
        }
        for (i, n) in g.nodes.iter().enumerate() {
            for name in &n.inputs {
                g.last_use.insert(name.clone(), i);
            }
        }
        for name in &g.outputs {
            g.last_use.insert(name.clone(), usize::MAX);
        }
        g.inputs.retain(|i| !g.weights.contains_key(i));
        Ok(g)
    }

    fn node(b: &[u8]) -> Result<Node> {
        let mut n = Node::default();
        for (id, f) in Message(b).fields()? {
            let Field::Bytes(b) = f else { continue };
            match id {
                1 => n.inputs.push(text(b)),
                2 => n.outputs.push(text(b)),
                4 => n.op = text(b),
                5 => {
                    let mut name = String::new();
                    let fields = Message(b).fields()?;
                    for (id, f) in &fields {
                        if let (1, Field::Bytes(b)) = (id, f) {
                            name = text(b);
                        }
                    }
                    for (id, f) in &fields {
                        match (id, f) {
                            (2, Field::F32(v)) => {
                                n.floats.insert(name.clone(), *v);
                            }
                            (3 | 8, _) => n.ints.entry(name.clone()).or_default().extend(ints(f)),
                            (4, Field::Bytes(b)) => {
                                n.strings.insert(name.clone(), text(b));
                            }
                            (5, Field::Bytes(b)) => n.value = Some(Tensor::parse(b)?),
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(n)
    }

    pub fn run(&self, pool: &Pool, inputs: Vec<Tensor>) -> Result<Vec<Tensor>> {
        let mut live: HashMap<&str, Tensor> = self.inputs.iter().map(String::as_str).zip(inputs).collect();
        for (i, n) in self.nodes.iter().enumerate() {
            // Reshaping a value nobody else needs is free.
            let first = n.inputs.first().map_or("", String::as_str);
            let reuse = matches!(n.op.as_str(), "Reshape" | "Unsqueeze" | "Squeeze")
                && live.contains_key(first)
                && self.last_use[first] == i;
            let out = if reuse {
                let mut t = live.remove(first).unwrap();
                let spec = n.inputs.get(1).and_then(|s| live.get(s.as_str()).or_else(|| self.weights.get(s)));
                let spec = spec.ok_or_else(|| Error(format!("{}: no shape", n.op)))?;
                t.shape = new_shape(&n.op, &t.shape, spec.i()?)?;
                vec![t]
            } else {
                let args: Vec<Option<&Tensor>> =
                    n.inputs.iter().map(|name| live.get(name.as_str()).or_else(|| self.weights.get(name))).collect();
                eval(pool, n, &args).map_err(|e| Error(format!("{} (node {i}): {e}", n.op)))?
            };
            for name in &n.inputs {
                if self.last_use[name] == i {
                    if let Some(t) = live.remove(name.as_str()) {
                        recycle(t);
                    }
                }
            }
            for (name, t) in n.outputs.iter().zip(out) {
                if self.last_use.contains_key(name) {
                    live.insert(name, t);
                }
            }
        }
        SPARE.take();
        self.outputs.iter().map(|o| live.remove(o.as_str()).ok_or_else(|| Error(format!("no output {o}")))).collect()
    }
}

// ---------------------------------------------------------------- operators

fn axis(a: i64, rank: usize) -> Result<usize> {
    let a = if a < 0 { a + rank as i64 } else { a };
    if (0..rank as i64).contains(&a) {
        Ok(a as usize)
    } else {
        err("axis out of range")
    }
}

/// `(product before axis, axis, product after axis)`
fn around(shape: &[usize], a: usize) -> (usize, usize, usize) {
    (shape[..a].iter().product(), shape[a], shape[a + 1..].iter().product())
}

fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let at = |s: &[usize], i: usize| if i + s.len() >= rank { s[i + s.len() - rank] } else { 1 };
    (0..rank)
        .map(|i| match (at(a, i), at(b, i)) {
            (x, y) if x == y => Ok(x),
            (1, y) => Ok(y),
            (x, 1) => Ok(x),
            _ => err(format!("shapes {a:?} and {b:?} do not match")),
        })
        .collect()
}

/// For each element of `shape`, the index into a tensor of shape `s`.
fn index_map(s: &[usize], shape: &[usize]) -> Vec<usize> {
    let mut out = vec![0usize];
    let pad = shape.len() - s.len();
    let mut stride: usize = s.iter().product();
    for (i, n) in shape.iter().enumerate() {
        let own = if i < pad { 1 } else { s[i - pad] };
        if i >= pad {
            stride /= own.max(1);
        }
        let step = if own == 1 { 0 } else { stride };
        out = out.iter().flat_map(|base| (0..*n).map(move |k| base + k * step)).collect();
    }
    out
}

const BLOCK: usize = 1 << 15;

thread_local! {
    /// Buffers of tensors no longer needed. The denoiser makes hundreds of
    /// tensors of tens of megabytes; asking the system for fresh memory each
    /// time takes longer than most of the arithmetic.
    static SPARE: RefCell<Vec<Vec<f32>>> = const { RefCell::new(Vec::new()) };
}

/// `n` numbers with arbitrary contents.
fn buffer(n: usize) -> Vec<f32> {
    let old = SPARE.with_borrow_mut(|spare| {
        // The tightest fit, but never one that wastes most of a big buffer.
        let fits = |v: &Vec<f32>| v.capacity() >= n && v.capacity() / 2 <= n;
        let best = (0..spare.len()).filter(|i| fits(&spare[*i])).min_by_key(|i| spare[*i].capacity())?;
        Some(spare.swap_remove(best))
    });
    match old {
        Some(mut v) => {
            v.resize(n, 0.0);
            v
        }
        None => vec![0.0; n],
    }
}

fn recycle(t: Tensor) {
    if let Data::F(v) = t.data {
        keep(v);
    }
}

fn keep(v: Vec<f32>) {
    if v.capacity() >= BLOCK {
        SPARE.with_borrow_mut(|spare| spare.push(v));
    }
}

trait Number: Copy + Default + Send + Sync {
    fn buffer(n: usize) -> Vec<Self> {
        vec![Self::default(); n]
    }
}
impl Number for i64 {}
impl Number for f32 {
    fn buffer(n: usize) -> Vec<f32> {
        buffer(n)
    }
}

/// Mean and variance of `x`.
fn moments(pool: &Pool, x: &[f32]) -> (f32, f32) {
    let sum = |f: &(dyn Fn(&[f32]) -> f64 + Sync)| -> f64 {
        let mut parts = vec![0f64; x.len().div_ceil(BLOCK)];
        let out = Shared2::new(&mut parts);
        // SAFETY: one element per task.
        pool.run(x.len().div_ceil(BLOCK), |i| unsafe {
            out.slice(i, 1)[0] = f(&x[i * BLOCK..x.len().min((i + 1) * BLOCK)]);
        });
        parts.iter().sum::<f64>() / x.len() as f64
    };
    let mean = sum(&|x| x.iter().map(|v| *v as f64).sum()) as f32;
    let var = sum(&|x| x.iter().map(|v| ((*v - mean) as f64).powi(2)).sum()) as f32;
    (mean, var)
}

/// Compute `n` values in parallel blocks: `f(offset, block)`.
fn fill<R: Number>(pool: &Pool, n: usize, f: impl Fn(usize, &mut [R]) + Sync) -> Vec<R> {
    let mut y = R::buffer(n);
    let out = Shared2::new(&mut y);
    pool.run(n.div_ceil(BLOCK), |i| {
        // SAFETY: tasks write disjoint ranges.
        f(i * BLOCK, unsafe { out.slice(i * BLOCK, BLOCK.min(n - i * BLOCK)) });
    });
    y
}

fn zip<T, F>(pool: &Pool, a: (&[usize], &[T]), b: (&[usize], &[T]), f: F) -> Result<(Vec<usize>, Vec<T>)>
where
    T: Number,
    F: Fn(T, T) -> T + Sync,
{
    let shape = broadcast(a.0, b.0)?;
    let n: usize = shape.iter().product();
    // One side repeated over runs of the other: `[b, c, 1, 1]` against `[b, c, h, w]`.
    let run = |s: &[usize]| {
        let mut s = [vec![1; shape.len() - s.len()], s.to_vec()].concat();
        s.truncate(s.iter().rposition(|d| *d != 1).map_or(0, |p| p + 1));
        let lead = s.len();
        (s[..] == shape[..lead]).then(|| shape[lead..].iter().product::<usize>())
    };
    let data = if a.1.len() == n && b.1.len() == n {
        fill(pool, n, |at, out| {
            let (a, b) = (&a.1[at..at + out.len()], &b.1[at..at + out.len()]);
            out.iter_mut().zip(a).zip(b).for_each(|((o, a), b)| *o = f(*a, *b));
        })
    } else if a.1.len() == n && b.1.len() == 1 {
        let k = b.1[0];
        fill(pool, n, |at, out| out.iter_mut().zip(&a.1[at..]).for_each(|(o, a)| *o = f(*a, k)))
    } else if let (true, Some(r)) = (a.1.len() == n && n > 0, run(b.0)) {
        fill(pool, n, |at, out| {
            let mut done = 0;
            while done < out.len() {
                let i = at + done;
                let len = (r - i % r).min(out.len() - done);
                let k = b.1[i / r];
                out[done..done + len].iter_mut().zip(&a.1[i..]).for_each(|(o, a)| *o = f(*a, k));
                done += len;
            }
        })
    } else {
        let (ia, ib) = (index_map(a.0, &shape), index_map(b.0, &shape));
        ia.iter().zip(&ib).map(|(i, j)| f(a.1[*i], b.1[*j])).collect()
    };
    Ok((shape, data))
}

fn map(pool: &Pool, t: &Tensor, f: impl Fn(f32) -> f32 + Sync) -> Result<Vec<Tensor>> {
    let x = t.f()?;
    let y = fill(pool, x.len(), |at, out| out.iter_mut().zip(&x[at..]).for_each(|(o, v)| *o = f(*v)));
    Ok(vec![Tensor::floats(t.shape.clone(), y)])
}

/// Copy selected blocks along an axis, for either element type.
fn select(t: &Tensor, a: usize, picks: &[usize], shape: Vec<usize>) -> Tensor {
    fn go<T: Copy>(v: &[T], (before, n, after): (usize, usize, usize), picks: &[usize]) -> Vec<T> {
        let mut out = Vec::with_capacity(before * picks.len() * after);
        for b in 0..before {
            for p in picks {
                out.extend_from_slice(&v[(b * n + p) * after..][..after]);
            }
        }
        out
    }
    let around = around(&t.shape, a);
    let data = match &t.data {
        Data::F(v) => Data::F(go(v, around, picks)),
        Data::I(v) => Data::I(go(v, around, picks)),
    };
    Tensor { shape, data }
}

/// The shape after `Reshape`, `Unsqueeze` or `Squeeze`.
fn new_shape(op: &str, old: &[usize], spec: &[i64]) -> Result<Vec<usize>> {
    match op {
        "Reshape" => {
            let mut shape = spec.to_vec();
            for (i, d) in shape.iter_mut().enumerate().filter(|(_, d)| **d == 0) {
                *d = *old.get(i).ok_or_else(|| Error("bad shape".into()))? as i64;
            }
            let known: i64 = shape.iter().filter(|d| **d > 0).product();
            let total = old.iter().product::<usize>() as i64;
            shape.iter_mut().filter(|d| **d < 0).for_each(|d| *d = total / known.max(1));
            if shape.iter().product::<i64>() != total {
                return err(format!("cannot reshape {old:?} to {shape:?}"));
            }
            Ok(shape.iter().map(|d| *d as usize).collect())
        }
        "Unsqueeze" => {
            let rank = old.len() + spec.len();
            let mut at = spec.iter().map(|a| axis(*a, rank)).collect::<Result<Vec<_>>>()?;
            at.sort_unstable();
            let mut shape = old.to_vec();
            for a in at {
                if a > shape.len() {
                    return err("bad axes");
                }
                shape.insert(a, 1);
            }
            Ok(shape)
        }
        _ => {
            let at = spec.iter().map(|a| axis(*a, old.len())).collect::<Result<Vec<_>>>()?;
            Ok(old.iter().enumerate().filter(|(i, _)| !at.contains(i)).map(|(_, d)| *d).collect())
        }
    }
}

fn eval(pool: &Pool, n: &Node, args: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let arg = |i: usize| args.get(i).copied().flatten().ok_or_else(|| Error(format!("input {i} is missing")));
    let one = |t: Tensor| Ok(vec![t]);
    match n.op.as_str() {
        "Constant" => one(n.value.clone().ok_or_else(|| Error("no value".into()))?),
        "Relu" => map(pool, arg(0)?, |v| v.max(0.0)),
        "Sigmoid" => map(pool, arg(0)?, |v| 1.0 / (1.0 + (-v).exp())),
        "Tanh" => map(pool, arg(0)?, f32::tanh),
        "Sqrt" => map(pool, arg(0)?, f32::sqrt),
        "Erf" => {
            let t = arg(0)?;
            let x = t.f()?;
            let y = fill(pool, x.len(), |at, out| {
                out.copy_from_slice(&x[at..at + out.len()]);
                crate::math::erf(out);
            });
            one(Tensor::floats(t.shape.clone(), y))
        }
        "Add" | "Sub" | "Mul" | "Div" | "Pow" | "Mod" | "Equal" => {
            let (a, b) = (arg(0)?, arg(1)?);
            if let (Data::I(x), Data::I(y)) = (&a.data, &b.data) {
                if matches!(n.op.as_str(), "Div" | "Mod") && y.contains(&0) {
                    return err("division by zero");
                }
                let f = |x: i64, y: i64| match n.op.as_str() {
                    "Add" => x + y,
                    "Sub" => x - y,
                    "Mul" => x * y,
                    "Div" => x / y,
                    "Mod" => x.rem_euclid(y),
                    "Equal" => (x == y) as i64,
                    _ => x.pow(y as u32),
                };
                let (s, v) = zip(pool, (&a.shape, x), (&b.shape, y), f)?;
                return one(Tensor::ints(s, v));
            }
            let (x, y) = ((&a.shape[..], a.f()?), (&b.shape[..], b.f()?));
            let (s, v) = match n.op.as_str() {
                "Add" => zip(pool, x, y, |a, b| a + b)?,
                "Sub" => zip(pool, x, y, |a, b| a - b)?,
                "Mul" => zip(pool, x, y, |a, b| a * b)?,
                "Div" => zip(pool, x, y, |a, b| a / b)?,
                "Pow" => zip(pool, x, y, |a, b| if b == 2.0 { a * a } else { a.powf(b) })?,
                _ => return err("not defined for floats"),
            };
            one(Tensor::floats(s, v))
        }
        "Where" => {
            let (c, a, b) = (arg(0)?, arg(1)?.i()?, arg(2)?.i()?);
            let shape = broadcast(&broadcast(&c.shape, &arg(1)?.shape)?, &arg(2)?.shape)?;
            let (ic, ia, ib) =
                (index_map(&c.shape, &shape), index_map(&arg(1)?.shape, &shape), index_map(&arg(2)?.shape, &shape));
            let c = c.i()?;
            let v = (0..ic.len()).map(|i| if c[ic[i]] != 0 { a[ia[i]] } else { b[ib[i]] }).collect();
            one(Tensor::ints(shape, v))
        }
        "Cast" => {
            let t = arg(0)?;
            let data = match (n.int("to", 1), &t.data) {
                (1, Data::I(v)) => Data::F(v.iter().map(|v| *v as f32).collect()),
                (7, Data::F(v)) => Data::I(v.iter().map(|v| *v as i64).collect()),
                (1 | 7, d) => d.clone(),
                _ => return err("unsupported cast"),
            };
            one(Tensor { shape: t.shape.clone(), data })
        }
        "Shape" => {
            let s = &arg(0)?.shape;
            one(Tensor::ints(vec![s.len()], s.iter().map(|v| *v as i64).collect()))
        }
        "ConstantOfShape" => {
            let shape: Vec<usize> = arg(0)?.i()?.iter().map(|v| *v as usize).collect();
            let len = shape.iter().product();
            let data = match n.value.as_ref().map(|t| &t.data) {
                Some(Data::I(v)) => Data::I(vec![v[0]; len]),
                Some(Data::F(v)) => Data::F(vec![v[0]; len]),
                None => Data::F(vec![0.0; len]),
            };
            one(Tensor { shape, data })
        }
        "Reshape" | "Unsqueeze" | "Squeeze" => {
            let t = arg(0)?;
            let data = match &t.data {
                Data::F(v) => Data::F(fill(pool, v.len(), |at, out| out.copy_from_slice(&v[at..at + out.len()]))),
                Data::I(v) => Data::I(v.clone()),
            };
            one(Tensor { shape: new_shape(&n.op, &t.shape, arg(1)?.i()?)?, data })
        }
        "Expand" => {
            let t = arg(0)?;
            let want: Vec<usize> = arg(1)?.i()?.iter().map(|v| *v as usize).collect();
            let shape = broadcast(&t.shape, &want)?;
            let v = t.f()?;
            let data = index_map(&t.shape, &shape).iter().map(|i| v[*i]).collect();
            one(Tensor::floats(shape, data))
        }
        "Gather" => {
            let (t, idx) = (arg(0)?, arg(1)?);
            let a = axis(n.int("axis", 0), t.shape.len())?;
            let picks = idx.i()?.iter().map(|i| axis(*i, t.shape[a])).collect::<Result<Vec<_>>>()?;
            let shape = [&t.shape[..a], &idx.shape, &t.shape[a + 1..]].concat();
            one(select(t, a, &picks, shape))
        }
        "Slice" => {
            let mut t = arg(0)?.clone();
            let (starts, ends) = (arg(1)?.i()?, arg(2)?.i()?);
            let axes: Vec<i64> = match args.get(3).copied().flatten() {
                Some(a) => a.i()?.to_vec(),
                None => (0..starts.len() as i64).collect(),
            };
            let steps: Vec<i64> = match args.get(4).copied().flatten() {
                Some(s) => s.i()?.to_vec(),
                None => vec![1; starts.len()],
            };
            for (((s, e), a), step) in starts.iter().zip(ends).zip(&axes).zip(&steps) {
                let a = axis(*a, t.shape.len())?;
                let len = t.shape[a] as i64;
                let fix = |v: i64| if v < 0 { v.saturating_add(len) } else { v };
                let picks: Vec<usize> = if *step > 0 {
                    (fix(*s).clamp(0, len)..fix(*e).clamp(0, len)).step_by(*step as usize).map(|v| v as usize).collect()
                } else {
                    let (from, to) = (fix(*s).clamp(-1, len - 1), fix(*e).clamp(-1, len - 1));
                    (0..).map(|k| from + k * step).take_while(|v| *v > to).map(|v| v as usize).collect()
                };
                let mut shape = t.shape.clone();
                shape[a] = picks.len();
                t = select(&t, a, &picks, shape);
            }
            one(t)
        }
        "Split" => {
            let (t, sizes) = (arg(0)?, arg(1)?.i()?);
            let a = axis(n.int("axis", 0), t.shape.len())?;
            let mut from = 0;
            Ok(sizes
                .iter()
                .map(|s| {
                    let picks: Vec<usize> = (from..from + *s as usize).collect();
                    from += *s as usize;
                    let mut shape = t.shape.clone();
                    shape[a] = picks.len();
                    select(t, a, &picks, shape)
                })
                .collect())
        }
        "Concat" => {
            let first = arg(0)?;
            let a = axis(n.int("axis", 0), first.shape.len())?;
            let parts = (0..args.len()).map(arg).collect::<Result<Vec<_>>>()?;
            let mut shape = first.shape.clone();
            shape[a] = parts.iter().map(|p| p.shape[a]).sum();
            let before: usize = shape[..a].iter().product();
            fn join<T: Copy>(parts: &[&[T]], before: usize) -> Vec<T> {
                let mut out = Vec::with_capacity(parts.iter().map(|p| p.len()).sum());
                for b in 0..before {
                    for p in parts {
                        let n = p.len() / before;
                        out.extend_from_slice(&p[b * n..][..n]);
                    }
                }
                out
            }
            let data = match first.data {
                Data::F(_) => Data::F(join(&parts.iter().map(|p| p.f()).collect::<Result<Vec<_>>>()?, before)),
                Data::I(_) => Data::I(join(&parts.iter().map(|p| p.i()).collect::<Result<Vec<_>>>()?, before)),
            };
            one(Tensor { shape, data })
        }
        "Transpose" => {
            let t = arg(0)?;
            let perm = n.list("perm", 0, 0);
            let mut strides = vec![1usize; t.shape.len()];
            for i in (0..t.shape.len().saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * t.shape[i + 1];
            }
            let shape: Vec<usize> = perm.iter().map(|p| t.shape[*p]).collect();
            let mut idx = vec![0usize];
            for p in &perm {
                idx = idx
                    .iter()
                    .flat_map(|b| (0..t.shape[*p]).map(move |k| (b, k)))
                    .map(|(b, k)| b + k * strides[*p])
                    .collect();
            }
            let data = match &t.data {
                Data::F(v) => Data::F(idx.iter().map(|i| v[*i]).collect()),
                Data::I(v) => Data::I(idx.iter().map(|i| v[*i]).collect()),
            };
            one(Tensor { shape, data })
        }
        "ReduceProd" => one(Tensor::ints(vec![], vec![arg(0)?.i()?.iter().product()])),
        "ReduceMean" => {
            let t = arg(0)?;
            let axes = n.ints.get("axes").cloned().unwrap_or_default();
            if axes.len() != 1 || axis(axes[0], t.shape.len())? + 1 != t.shape.len() {
                return err("only the last axis can be averaged");
            }
            let len = *t.shape.last().unwrap();
            let v = t.f()?.chunks(len.max(1)).map(|c| c.iter().sum::<f32>() / len as f32).collect();
            let mut shape = t.shape[..t.shape.len() - 1].to_vec();
            if n.int("keepdims", 1) != 0 {
                shape.push(1);
            }
            one(Tensor::floats(shape, v))
        }
        "Pad" => {
            let t = arg(0)?;
            let pads = arg(1)?.i()?;
            let r = t.shape.len();
            if pads.iter().any(|p| *p < 0) {
                return err("negative padding");
            }
            if pads.iter().all(|p| *p == 0) {
                return one(t.clone());
            }
            let fill = args.get(2).copied().flatten().map_or(Ok(0.0), |v| v.f().map(|v| v[0]))?;
            let mut cur = t.clone();
            for a in 0..r {
                let (lo, hi) = (pads[a] as usize, pads[a + r] as usize);
                let (before, len, after) = around(&cur.shape, a);
                let v = cur.f()?;
                let mut out = Vec::with_capacity(before * (len + lo + hi) * after);
                for b in 0..before {
                    out.resize(out.len() + lo * after, fill);
                    out.extend_from_slice(&v[b * len * after..][..len * after]);
                    out.resize(out.len() + hi * after, fill);
                }
                let mut shape = cur.shape.clone();
                shape[a] = len + lo + hi;
                cur = Tensor::floats(shape, out);
            }
            one(cur)
        }
        "AveragePool" => {
            let t = arg(0)?;
            let (k, s) = (n.list("kernel_shape", 1, 1), n.list("strides", 1, 1));
            let len = *t.shape.last().unwrap();
            if t.shape.len() != 3 || k != s || n.ints.get("pads").is_some_and(|p| p.iter().any(|p| *p != 0)) {
                return err("only unpadded 1-D pooling without overlap is supported");
            }
            let count = if n.int("ceil_mode", 0) != 0 { len.div_ceil(k[0]) } else { len / k[0] };
            let v = t
                .f()?
                .chunks(len)
                .flat_map(|row| row.chunks(k[0]).take(count).map(|c| c.iter().sum::<f32>() / c.len() as f32))
                .collect();
            one(Tensor::floats(vec![t.shape[0], t.shape[1], count], v))
        }
        "BatchNormalization" => {
            let (t, s, b, m, v) = (arg(0)?, arg(1)?.f()?, arg(2)?.f()?, arg(3)?.f()?, arg(4)?.f()?);
            let eps = n.floats.get("epsilon").copied().unwrap_or(1e-5);
            let mut y = t.f()?.to_vec();
            let run: usize = t.shape[2..].iter().product();
            for (i, y) in y.chunks_mut(run.max(1)).enumerate() {
                let c = i % t.shape[1];
                let k = s[c] / (v[c] + eps).sqrt();
                let d = b[c] - m[c] * k;
                y.iter_mut().for_each(|y| *y = *y * k + d);
            }
            one(Tensor::floats(t.shape.clone(), y))
        }
        "InstanceNormalization" => {
            let (t, s, b) = (arg(0)?, arg(1)?.f()?, arg(2)?.f()?);
            let eps = n.floats.get("epsilon").copied().unwrap_or(1e-5);
            let x = t.f()?;
            let run: usize = t.shape[2..].iter().product::<usize>().max(1);
            let channels = t.shape[1];
            let scale: Vec<(f32, f32, f32)> = x
                .chunks(run)
                .enumerate()
                .map(|(i, x)| {
                    let (mean, var) = moments(pool, x);
                    (mean, s[i % channels] / (var + eps).sqrt(), b[i % channels])
                })
                .collect();
            let y = fill(pool, x.len(), |at, out| {
                let mut done = 0;
                while done < out.len() {
                    let i = at + done;
                    let len = (run - i % run).min(out.len() - done);
                    let (mean, k, b) = scale[i / run];
                    out[done..done + len].iter_mut().zip(&x[i..]).for_each(|(o, x)| *o = (*x - mean) * k + b);
                    done += len;
                }
            });
            one(Tensor::floats(t.shape.clone(), y))
        }
        "Resize" => {
            let (t, scale) = (arg(0)?, arg(2)?.f()?);
            let floor = n.strings.get("nearest_mode").is_some_and(|m| m == "floor");
            let nearest = n.strings.get("mode").is_none_or(|m| m == "nearest");
            if !floor || !nearest || scale.len() != t.shape.len() {
                return err("unsupported resize mode");
            }
            let mut t = t.clone();
            for (a, s) in scale.iter().enumerate().filter(|(_, s)| **s != 1.0) {
                let len = (t.shape[a] as f32 * s).floor() as usize;
                let picks: Vec<usize> =
                    (0..len).map(|i| ((i as f32 / s).floor() as usize).min(t.shape[a] - 1)).collect();
                let mut shape = t.shape.clone();
                shape[a] = len;
                t = select(&t, a, &picks, shape);
            }
            one(t)
        }
        "Conv" => conv(pool, n, arg(0)?, arg(1)?, args.get(2).copied().flatten()),
        "Softmax" => {
            let t = arg(0)?;
            let mut y = t.f()?.to_vec();
            for row in y.chunks_mut(*t.shape.last().unwrap_or(&1)) {
                let top = crate::math::max(row);
                let s = exp_minus(row, top);
                row.iter_mut().for_each(|v| *v /= s);
            }
            one(Tensor::floats(t.shape.clone(), y))
        }
        op => err(format!("operator {op} is not supported")),
    }
}

/// 1-D and 2-D convolution, channels first, one group.
fn conv(pool: &Pool, n: &Node, x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Result<Vec<Tensor>> {
    let one_d = x.shape.len() == 3;
    if n.int("group", 1) != 1 || !(one_d || x.shape.len() == 4) || x.shape[0] != 1 || w.shape[1] != x.shape[1] {
        return err("unsupported convolution");
    }
    let dims = x.shape.len() - 2;
    let two = |v: Vec<usize>, d: usize| if one_d { (d, v[0]) } else { (v[0], v[1]) };
    let (kh, kw) = two(w.shape[2..].to_vec(), 1);
    let (sh, sw) = two(n.list("strides", dims, 1), 1);
    let (dh, dw) = two(n.list("dilations", dims, 1), 1);
    let pads = n.list("pads", dims * 2, 0);
    let (ph, pw) = two(pads[..dims].to_vec(), 0);
    let (ph2, pw2) = two(pads[dims..].to_vec(), 0);
    let (h, width) = two(x.shape[2..].to_vec(), 1);
    let (ci, co) = (x.shape[1], w.shape[0]);
    let (span_h, span_w) = ((kh - 1) * dh + 1, (kw - 1) * dw + 1);
    if h + ph + ph2 < span_h || width + pw + pw2 < span_w {
        return err("input is smaller than the kernel");
    }
    let (oh, full) = ((h + ph + ph2 - span_h) / sh + 1, width + pw + pw2 - span_w + 1);
    let ow = (full - 1) / sw + 1;
    let (src, w) = (x.f()?, w.f()?);
    // Copy with side padding so that every kernel column is a plain offset.
    let pitch = width + pw + pw2;
    let mut padded = buffer(ci * h * pitch);
    let rows = Shared2::new(&mut padded);
    pool.run(ci, |c| {
        // SAFETY: one channel per task.
        let p = unsafe { rows.slice(c * h * pitch, h * pitch) };
        for (p, s) in p.chunks_mut(pitch).zip(src[c * h * width..].chunks(width)) {
            p[..pw].fill(0.0);
            p[pw..pw + width].copy_from_slice(s);
            p[pw + width..].fill(0.0);
        }
    });
    let bias = bias.map(|b| b.f()).transpose()?;
    let mut y = buffer(co * oh * ow);
    let out = Shared2::new(&mut y);
    // One output row for all channels per task: they share the same input rows.
    // A 1-D convolution has a single row, so its channels are split instead.
    let groups = if oh == 1 { pool.threads().min(co) } else { 1 };
    pool.run(oh * groups, |task| {
        let (row, g) = (task / groups, task % groups);
        let mut terms = Vec::with_capacity(ci * kh * kw);
        for c in co * g / groups..co * (g + 1) / groups {
            let kernel = &w[c * ci * kh * kw..][..ci * kh * kw];
            terms.clear();
            for i in 0..ci {
                for a in 0..kh {
                    let Some(r) = (row * sh + a * dh).checked_sub(ph).filter(|r| *r < h) else { continue };
                    for b in 0..kw {
                        terms.push((kernel[(i * kh + a) * kw + b], (i * h + r) * pitch + b * dw));
                    }
                }
            }
            // SAFETY: each (channel, row) belongs to one task.
            let out = unsafe { out.slice((c * oh + row) * ow, ow) };
            let bias = bias.map_or(0.0, |b| b[c]);
            if sw == 1 {
                weighted(out, &terms, &padded, bias);
            } else {
                let mut all = vec![0f32; full];
                weighted(&mut all, &terms, &padded, bias);
                out.iter_mut().zip(all.iter().step_by(sw)).for_each(|(o, v)| *o = *v);
            }
        }
    });
    keep(padded);
    let shape = if one_d { vec![1, co, ow] } else { vec![1, co, oh, ow] };
    Ok(vec![Tensor::floats(shape, y)])
}

/// `out[i] = bias + sum of w * x[offset + i]`
#[inline(always)]
unsafe fn weighted_imp<V: V8>(out: &mut [f32], terms: &[(f32, usize)], x: &[f32], bias: f32) {
    let n = out.len();
    assert!(terms.iter().all(|(_, o)| o + n <= x.len()));
    if n < 8 {
        for (i, y) in out.iter_mut().enumerate() {
            *y = bias + terms.iter().map(|(w, o)| w * x[o + i]).sum::<f32>();
        }
        return;
    }
    // Several registers at a time: one alone would spend its time waiting for
    // its own previous sum.
    let (x, y) = (x.as_ptr(), out.as_mut_ptr());
    let mut at = 0;
    while at + 64 <= n {
        columns::<V, 8>(y, terms, x, bias, at);
        at += 64;
    }
    match (n - at) / 8 {
        1 => columns::<V, 1>(y, terms, x, bias, at),
        2 => columns::<V, 2>(y, terms, x, bias, at),
        3 => columns::<V, 3>(y, terms, x, bias, at),
        4 => columns::<V, 4>(y, terms, x, bias, at),
        5 => columns::<V, 5>(y, terms, x, bias, at),
        6 => columns::<V, 6>(y, terms, x, bias, at),
        7 => columns::<V, 7>(y, terms, x, bias, at),
        _ => {}
    }
    if n % 8 != 0 {
        columns::<V, 1>(y, terms, x, bias, n - 8);
    }
}

/// Eight times `K` outputs from `at` on.
#[inline(always)]
unsafe fn columns<V: V8, const K: usize>(y: *mut f32, terms: &[(f32, usize)], x: *const f32, bias: f32, at: usize) {
    let mut acc = [V::splat(bias); K];
    for (w, o) in terms {
        let (w, p) = (V::splat(*w), x.add(o + at));
        for (i, acc) in acc.iter_mut().enumerate() {
            *acc = w.mul_add(V::load(p.add(i * 8)), *acc);
        }
    }
    for (i, a) in acc.iter().enumerate() {
        a.store(y.add(at + i * 8));
    }
}
multiversion! { fn weighted(out: &mut [f32], terms: &[(f32, usize)], x: &[f32], bias: f32) = weighted_imp; }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_sums_of_every_width() {
        let x: Vec<f32> = (0..400).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
        for count in [1, 7, 40] {
            let terms: Vec<(f32, usize)> = (0..count).map(|i| ((i as f32 * 0.7).sin(), i * 5)).collect();
            for n in 1..=140 {
                let mut out = vec![0.0; n];
                weighted(&mut out, &terms, &x, 0.25);
                for (i, v) in out.iter().enumerate() {
                    let want = 0.25 + terms.iter().map(|(w, o)| w * x[o + i]).sum::<f32>();
                    assert!((v - want).abs() < 1e-4, "{count} terms, {n} wide, at {i}: {v} {want}");
                }
            }
        }
    }

    #[test]
    fn broadcasting() {
        let pool = Pool::new(1);
        let a: Vec<f32> = (0..6).map(|v| v as f32).collect();
        let (s, v) = zip(&pool, (&[2, 3], &a), (&[2, 1], &[10.0, 20.0]), |a, b| a + b).unwrap();
        assert_eq!((s, v), (vec![2, 3], vec![10., 11., 12., 23., 24., 25.]));
        let (s, v) = zip(&pool, (&[3], &a[..3]), (&[2, 1], &[10.0, 20.0]), |a, b| a + b).unwrap();
        assert_eq!((s, v), (vec![2, 3], vec![10., 11., 12., 20., 21., 22.]));
        assert!(broadcast(&[2, 3], &[2]).is_err());
    }

    #[test]
    fn damaged_files_are_errors() {
        assert!(Graph::parse(&[]).is_err());
        assert!(Graph::parse(&[0x3a, 0xff, 0xff, 0xff, 0x7f, 1]).is_err());
        assert!(Graph::parse(b"hello world, this is not protobuf").is_err());
    }
}
