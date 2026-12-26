//! A small runner for one ONNX model: the PaddleOCR line reader
//! `latin_PP-OCRv5_mobile_rec` (Apache-2.0), the second reader of
//! `tesseract_ocr::second_reader`.
//!
//! It knows exactly the operations that model uses and refuses a file with any
//! other ([`OnnxError::Unsupported`]) when it is loaded, not when it runs. The
//! matrix products are `ndarray`'s. No Tesseract transcode; checked against
//! ONNX Runtime (`tests/line_model.rs`).

use std::collections::HashMap;
use std::sync::Arc;

use ndarray::{ArrayView2, ArrayViewMut2};

/// Why a model could not be loaded or run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OnnxError {
    /// The file is not a readable ONNX model.
    Malformed(&'static str),
    /// The model uses something this runner does not know.
    Unsupported(String),
    /// Two tensors do not fit together.
    Shape(&'static str),
}

impl std::fmt::Display for OnnxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Malformed(what) => write!(f, "not a readable ONNX model: {what}"),
            Self::Unsupported(what) => write!(f, "the ONNX runner does not know {what}"),
            Self::Shape(what) => write!(f, "tensor shapes do not fit: {what}"),
        }
    }
}

impl std::error::Error for OnnxError {}

type Result<T> = std::result::Result<T, OnnxError>;

/// The protobuf wire format, as far as an ONNX file needs it.
struct Wire<'a>(&'a [u8]);

enum Field<'a> {
    Int(u64),
    F32(f32),
    Bytes(&'a [u8]),
}

impl<'a> Wire<'a> {
    fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let (&b, rest) = self
                .0
                .split_first()
                .ok_or(OnnxError::Malformed("it ends early"))?;
            self.0 = rest;
            v |= u64::from(b & 0x7f) << shift;
            if b < 0x80 {
                return Ok(v);
            }
        }
        Err(OnnxError::Malformed("a number is too long"))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (a, b) = self
            .0
            .split_at_checked(n)
            .ok_or(OnnxError::Malformed("it ends early"))?;
        self.0 = b;
        Ok(a)
    }

    /// The next field: its number and value.
    fn next(&mut self) -> Result<Option<(u64, Field<'a>)>> {
        if self.0.is_empty() {
            return Ok(None);
        }
        let key = self.varint()?;
        let value = match key & 7 {
            0 => Field::Int(self.varint()?),
            1 => {
                self.take(8)?;
                Field::Int(0)
            }
            2 => {
                let n = usize::try_from(self.varint()?).unwrap_or(usize::MAX);
                Field::Bytes(self.take(n)?)
            }
            5 => {
                let b = self.take(4)?;
                Field::F32(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            _ => return Err(OnnxError::Malformed("an unknown field type")),
        };
        Ok(Some((key >> 3, value)))
    }
}

/// Adds the integers of a repeated field, packed or not.
#[allow(clippy::cast_possible_wrap)]
fn push_ints(out: &mut Vec<i64>, f: &Field<'_>) -> Result<()> {
    match f {
        Field::Int(v) => out.push(*v as i64),
        Field::Bytes(b) => {
            let mut w = Wire(b);
            while !w.0.is_empty() {
                out.push(w.varint()? as i64);
            }
        }
        Field::F32(_) => return Err(OnnxError::Malformed("a number of the wrong type")),
    }
    Ok(())
}

/// A tensor of the running model.
#[derive(Clone, Debug)]
enum Value {
    F(Arc<Tensor>),
    I(Vec<i64>),
}

/// Row-major `f32` numbers with their shape.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    /// The size of each dimension.
    pub shape: Vec<usize>,
    /// The numbers, last dimension fastest.
    pub data: Vec<f32>,
}

impl Tensor {
    fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        if shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b)) == Some(data.len()) {
            Ok(Self { shape, data })
        } else {
            Err(OnnxError::Shape("a tensor does not fill its shape"))
        }
    }

    fn map(&self, f: impl Fn(f32) -> f32) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&v| f(v)).collect(),
        }
    }
}

fn read_tensor(bytes: &[u8]) -> Result<Value> {
    let (mut dims, mut kind) = (Vec::new(), 0);
    let (mut floats, mut ints, mut raw) = (Vec::new(), Vec::new(), None);
    let mut w = Wire(bytes);
    while let Some((n, f)) = w.next()? {
        match (n, f) {
            (1, f) => push_ints(&mut dims, &f)?,
            (2, Field::Int(v)) => kind = v,
            (4, Field::F32(v)) => floats.push(v),
            (4, Field::Bytes(b)) => floats.extend(le_floats(b)),
            (5 | 7, f) => push_ints(&mut ints, &f)?,
            (9, Field::Bytes(b)) => raw = Some(b),
            _ => {}
        }
    }
    match kind {
        1 => {
            let data = raw.map_or(floats, |b| le_floats(b).collect());
            let shape = dims
                .iter()
                .map(|&d| usize::try_from(d).unwrap_or(0))
                .collect();
            Ok(Value::F(Arc::new(Tensor::new(shape, data)?)))
        }
        6 | 7 => Ok(Value::I(match (raw, kind) {
            (Some(b), 6) => b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i64::from(i32::from_le_bytes(*c)))
                .collect(),
            (Some(b), _) => b
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect(),
            (None, _) => ints,
        })),
        k => Err(OnnxError::Unsupported(format!("tensors of type {k}"))),
    }
}

fn le_floats(b: &[u8]) -> impl Iterator<Item = f32> + '_ {
    b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c))
}

#[derive(Default)]
struct Attributes {
    ints: HashMap<String, Vec<i64>>,
    floats: HashMap<String, f32>,
    tensor: Option<Value>,
}

impl Attributes {
    fn read(&mut self, bytes: &[u8]) -> Result<()> {
        let (mut name, mut ints, mut float, mut w) = (String::new(), Vec::new(), None, Wire(bytes));
        while let Some((n, f)) = w.next()? {
            match (n, f) {
                (1, Field::Bytes(b)) => name = String::from_utf8_lossy(b).into_owned(),
                (2, Field::F32(v)) => float = Some(v),
                (3 | 8, f) => push_ints(&mut ints, &f)?,
                (5, Field::Bytes(b)) => self.tensor = Some(read_tensor(b)?),
                _ => {}
            }
        }
        if let Some(v) = float {
            self.floats.insert(name, v);
        } else {
            self.ints.insert(name, ints);
        }
        Ok(())
    }

    fn ints(&self, name: &str) -> &[i64] {
        self.ints.get(name).map_or(&[], Vec::as_slice)
    }

    /// `name` as sizes; `N` numbers, or `default`.
    fn sizes<const N: usize>(&self, name: &str, default: usize) -> Result<[usize; N]> {
        let v = self.ints(name);
        if v.is_empty() {
            return Ok([default; N]);
        }
        let v: Vec<usize> = v.iter().filter_map(|&i| usize::try_from(i).ok()).collect();
        <[usize; N]>::try_from(v).map_err(|_| OnnxError::Unsupported(format!("this {name}")))
    }

    fn float(&self, name: &str, default: f32) -> f32 {
        self.floats.get(name).copied().unwrap_or(default)
    }
}

/// A two-dimensional window: kernel, steps and the padding before and after.
#[derive(Clone, Copy, Debug)]
struct Window {
    kernel: [usize; 2],
    stride: [usize; 2],
    pads: [usize; 4],
}

impl Window {
    fn read(a: &Attributes) -> Result<Self> {
        if a.ints("dilations").iter().any(|&d| d != 1) {
            return Err(OnnxError::Unsupported("dilated windows".into()));
        }
        let w = Self {
            kernel: a.sizes("kernel_shape", 0)?,
            stride: a.sizes("strides", 1)?,
            pads: a.sizes("pads", 0)?,
        };
        if w.kernel.contains(&0) || w.stride.contains(&0) {
            return Err(OnnxError::Malformed("an empty window"));
        }
        Ok(w)
    }

    fn output(&self, size: [usize; 2]) -> Result<[usize; 2]> {
        let out = |i: usize| {
            (size[i] + self.pads[i] + self.pads[i + 2])
                .checked_sub(self.kernel[i])
                .map(|free| free / self.stride[i] + 1)
                .ok_or(OnnxError::Shape("a window larger than its image"))
        };
        Ok([out(0)?, out(1)?])
    }
}

#[derive(Clone, Copy, Debug)]
enum Arithmetic {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[derive(Debug)]
enum Op {
    Identity,
    Arithmetic(Arithmetic),
    Conv {
        window: Window,
        groups: usize,
    },
    AveragePool(Window),
    GlobalAveragePool,
    BatchNormalization {
        epsilon: f32,
    },
    HardSigmoid {
        alpha: f32,
        beta: f32,
    },
    Sigmoid,
    Relu,
    Sqrt,
    Softmax {
        axis: i64,
    },
    ReduceMean {
        axes: Vec<i64>,
        keep: bool,
    },
    MatMul,
    Reshape,
    Transpose(Vec<usize>),
    Squeeze(Vec<i64>),
    Unsqueeze(Vec<i64>),
    Slice {
        axes: Vec<i64>,
        starts: Vec<i64>,
        ends: Vec<i64>,
    },
    Concat {
        axis: i64,
    },
    Shape,
}

impl Op {
    fn read(name: &str, a: &Attributes) -> Result<Self> {
        Ok(match name {
            "Identity" => Self::Identity,
            "Add" => Self::Arithmetic(Arithmetic::Add),
            "Sub" => Self::Arithmetic(Arithmetic::Sub),
            "Mul" => Self::Arithmetic(Arithmetic::Mul),
            "Div" => Self::Arithmetic(Arithmetic::Div),
            "Pow" => Self::Arithmetic(Arithmetic::Pow),
            "Conv" => Self::Conv {
                window: Window::read(a)?,
                groups: a.sizes::<1>("group", 1)?[0].max(1),
            },
            "AveragePool" => {
                let w = Window::read(a)?;
                if w.pads != [0; 4] {
                    return Err(OnnxError::Unsupported("padded averages".into()));
                }
                Self::AveragePool(w)
            }
            "GlobalAveragePool" => Self::GlobalAveragePool,
            "BatchNormalization" => Self::BatchNormalization {
                epsilon: a.float("epsilon", 1e-5),
            },
            "HardSigmoid" => Self::HardSigmoid {
                alpha: a.float("alpha", 0.2),
                beta: a.float("beta", 0.5),
            },
            "Sigmoid" => Self::Sigmoid,
            "Relu" => Self::Relu,
            "Sqrt" => Self::Sqrt,
            "Softmax" => Self::Softmax {
                axis: a.ints("axis").first().copied().unwrap_or(1),
            },
            "ReduceMean" => Self::ReduceMean {
                axes: a.ints("axes").to_vec(),
                keep: a.ints("keepdims").first() != Some(&0),
            },
            "MatMul" => Self::MatMul,
            "Reshape" => Self::Reshape,
            "Transpose" => Self::Transpose(
                a.ints("perm")
                    .iter()
                    .map(|&p| usize::try_from(p).unwrap_or(usize::MAX))
                    .collect(),
            ),
            "Squeeze" => Self::Squeeze(a.ints("axes").to_vec()),
            "Unsqueeze" => Self::Unsqueeze(a.ints("axes").to_vec()),
            "Slice" => Self::Slice {
                axes: a.ints("axes").to_vec(),
                starts: a.ints("starts").to_vec(),
                ends: a.ints("ends").to_vec(),
            },
            "Concat" => Self::Concat {
                axis: a.ints("axis").first().copied().unwrap_or(0),
            },
            "Shape" => Self::Shape,
            _ => return Err(OnnxError::Unsupported(format!("the operation {name}"))),
        })
    }
}

#[derive(Debug)]
struct Step {
    op: Op,
    inputs: Vec<usize>,
    output: usize,
    /// The values no later step needs.
    done: Vec<usize>,
}

/// A loaded model with one input and one output. [`Self::run`] borrows it, so
/// several threads can share one.
pub struct OnnxModel {
    steps: Vec<Step>,
    constants: Vec<Option<Value>>,
    input: usize,
    output: usize,
}

impl std::fmt::Debug for OnnxModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxModel")
            .field("steps", &self.steps.len())
            .finish_non_exhaustive()
    }
}

impl OnnxModel {
    /// Loads a model file.
    ///
    /// # Errors
    /// [`OnnxError`] when the file is damaged or uses an operation this runner
    /// does not have.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut graph = None;
        let mut w = Wire(bytes);
        while let Some((n, f)) = w.next()? {
            if let (7, Field::Bytes(b)) = (n, f) {
                graph = Some(b);
            }
        }
        let mut names: HashMap<String, usize> = HashMap::new();
        let mut constants: Vec<Option<Value>> = Vec::new();
        let (mut steps, mut input, mut output) = (Vec::new(), None, None);
        let mut w = Wire(graph.ok_or(OnnxError::Malformed("it holds no graph"))?);
        while let Some((n, f)) = w.next()? {
            let Field::Bytes(b) = f else { continue };
            match n {
                1 => {
                    let (inputs, out, op, a) = read_node(b)?;
                    // Later nodes only read what earlier ones wrote, or the input.
                    let inputs = inputs
                        .iter()
                        .map(|i| slot(&mut names, &mut constants, i))
                        .collect::<Vec<_>>();
                    let output = slot(&mut names, &mut constants, &out);
                    if op == "Constant" {
                        constants[output] = a.tensor;
                        continue;
                    }
                    let op = Op::read(&op, &a)?;
                    match (&op, inputs.as_slice()) {
                        (Op::Identity, &[i]) if constants[i].is_some() => {
                            constants[output] = constants[i].clone();
                        }
                        _ => steps.push(Step {
                            op,
                            inputs,
                            output,
                            done: Vec::new(),
                        }),
                    }
                }
                11 => input = Some(value_name(b)?),
                12 => output = Some(value_name(b)?),
                _ => {}
            }
        }
        let find = |n: Option<String>| {
            n.and_then(|n| names.get(&n).copied())
                .ok_or(OnnxError::Malformed("its input or output is missing"))
        };
        let (input, output) = (find(input)?, find(output)?);
        let mut needed_later = vec![false; constants.len()];
        needed_later[output] = true;
        for step in steps.iter_mut().rev() {
            for &i in &step.inputs {
                if constants[i].is_none() && !std::mem::replace(&mut needed_later[i], true) {
                    step.done.push(i);
                }
            }
        }
        Ok(Self {
            steps,
            constants,
            input,
            output,
        })
    }

    /// Runs the model on `x`.
    ///
    /// # Errors
    /// [`OnnxError::Shape`] when `x` does not fit the model.
    pub fn run(&self, x: Tensor) -> Result<Tensor> {
        let x = Tensor::new(x.shape, x.data)?;
        let mut live: Vec<Option<Value>> = vec![None; self.constants.len()];
        live[self.input] = Some(Value::F(Arc::new(x)));
        for step in &self.steps {
            let args = step
                .inputs
                .iter()
                .map(|&i| {
                    let v = live[i].as_ref().or(self.constants[i].as_ref());
                    v.ok_or(OnnxError::Malformed("a step reads a value nobody wrote"))
                })
                .collect::<Result<Vec<_>>>()?;
            let out = run_op(&step.op, &args)?;
            live[step.output] = Some(out);
            for &i in &step.done {
                live[i] = None;
            }
        }
        match live[self.output].take() {
            Some(Value::F(t)) => Ok(Arc::try_unwrap(t).unwrap_or_else(|t| (*t).clone())),
            _ => Err(OnnxError::Malformed("it writes no output")),
        }
    }
}

fn slot(names: &mut HashMap<String, usize>, values: &mut Vec<Option<Value>>, n: &str) -> usize {
    *names.entry(n.to_owned()).or_insert_with(|| {
        values.push(None);
        values.len() - 1
    })
}

fn read_node(bytes: &[u8]) -> Result<(Vec<String>, String, String, Attributes)> {
    let (mut inputs, mut outputs, mut op) = (Vec::new(), Vec::new(), String::new());
    let mut a = Attributes::default();
    let mut w = Wire(bytes);
    while let Some((n, f)) = w.next()? {
        let Field::Bytes(b) = f else { continue };
        let text = || String::from_utf8_lossy(b).into_owned();
        match n {
            1 => inputs.push(text()),
            2 => outputs.push(text()),
            4 => op = text(),
            5 => a.read(b)?,
            _ => {}
        }
    }
    let output = outputs
        .into_iter()
        .next()
        .ok_or(OnnxError::Malformed("a step without a result"))?;
    Ok((inputs, output, op, a))
}

fn value_name(bytes: &[u8]) -> Result<String> {
    let mut w = Wire(bytes);
    while let Some((n, f)) = w.next()? {
        if let (1, Field::Bytes(b)) = (n, f) {
            return Ok(String::from_utf8_lossy(b).into_owned());
        }
    }
    Err(OnnxError::Malformed("a value without a name"))
}

fn axis(a: i64, rank: usize) -> Result<usize> {
    let rank_i = i64::try_from(rank).unwrap_or(i64::MAX);
    usize::try_from(if a < 0 { a + rank_i } else { a })
        .ok()
        .filter(|&a| a < rank)
        .ok_or(OnnxError::Shape("an axis the tensor does not have"))
}

fn dims4(t: &Tensor) -> Result<[usize; 4]> {
    <[usize; 4]>::try_from(t.shape.as_slice())
        .map_err(|_| OnnxError::Shape("an image needs four dimensions"))
}

fn run_op(op: &Op, args: &[&Value]) -> Result<Value> {
    let arg = |i: usize| {
        args.get(i)
            .copied()
            .ok_or(OnnxError::Malformed("a step lacks an input"))
    };
    let float = |i: usize| match arg(i)? {
        Value::F(t) => Ok(t),
        Value::I(_) => Err(OnnxError::Unsupported("whole numbers here".into())),
    };
    let t = match op {
        Op::Identity => return Ok(arg(0)?.clone()),
        Op::Shape => {
            let dims = &float(0)?.shape;
            return Ok(Value::I(
                dims.iter()
                    .map(|&d| i64::try_from(d).unwrap_or(i64::MAX))
                    .collect(),
            ));
        }
        // On lists of whole numbers (shapes) these work along their only axis.
        Op::Slice { starts, ends, .. } if matches!(arg(0)?, Value::I(_)) => {
            let Value::I(v) = arg(0)? else { unreachable!() };
            let r = range(starts.first(), ends.first(), v.len());
            return Ok(Value::I(v[r].to_vec()));
        }
        Op::Concat { .. } if matches!(arg(0)?, Value::I(_)) => {
            let mut out = Vec::new();
            for a in args {
                let Value::I(v) = a else {
                    return Err(OnnxError::Shape("mixed lists"));
                };
                out.extend_from_slice(v);
            }
            return Ok(Value::I(out));
        }
        Op::Squeeze(_) | Op::Unsqueeze(_) | Op::Reshape if matches!(arg(0)?, Value::I(_)) => {
            return Ok(arg(0)?.clone());
        }
        Op::Reshape => {
            let Value::I(to) = arg(1)? else {
                return Err(OnnxError::Unsupported("this Reshape".into()));
            };
            return reshaped(float(0)?, |from| reshape_to(from, to));
        }
        Op::Squeeze(axes) => {
            return reshaped(float(0)?, |from| {
                let gone = axes
                    .iter()
                    .map(|&a| axis(a, from.len()))
                    .collect::<Result<Vec<_>>>()?;
                Ok((0..from.len())
                    .filter(|i| !gone.contains(i))
                    .map(|i| from[i])
                    .collect())
            });
        }
        Op::Unsqueeze(axes) => {
            return reshaped(float(0)?, |from| {
                let mut to = from.to_vec();
                for &a in axes {
                    let at = axis(a, to.len() + 1)?;
                    to.insert(at, 1);
                }
                Ok(to)
            });
        }
        Op::Arithmetic(kind) => arithmetic(*kind, float(0)?, float(1)?)?,
        Op::Conv { window, groups } => {
            if args.len() > 2 {
                return Err(OnnxError::Unsupported("filters with an offset".into()));
            }
            conv(float(0)?, float(1)?, *window, *groups)?
        }
        Op::AveragePool(w) => average_pool(float(0)?, *w)?,
        Op::GlobalAveragePool => {
            let x = float(0)?;
            let [n, c, h, w] = dims4(x)?;
            let size = (h * w).max(1);
            let data = x
                .data
                .chunks_exact(size)
                .map(|p| p.iter().sum::<f32>() / size as f32);
            Tensor::new(vec![n, c, 1, 1], data.collect())?
        }
        Op::BatchNormalization { epsilon } => {
            let (x, scale, bias, mean, var) =
                (float(0)?, float(1)?, float(2)?, float(3)?, float(4)?);
            let [_, c, h, w] = dims4(x)?;
            if [scale, bias, mean, var].iter().any(|t| t.data.len() != c) {
                return Err(OnnxError::Shape("a normalization of the wrong width"));
            }
            let mut out = x.as_ref().clone();
            for (i, plane) in out.data.chunks_exact_mut((h * w).max(1)).enumerate() {
                let i = i % c;
                let k = scale.data[i] / (var.data[i] + epsilon).sqrt();
                let b = bias.data[i] - mean.data[i] * k;
                plane.iter_mut().for_each(|v| *v = *v * k + b);
            }
            out
        }
        Op::HardSigmoid { alpha, beta } => float(0)?.map(|v| (alpha * v + beta).clamp(0.0, 1.0)),
        Op::Sigmoid => float(0)?.map(|v| 1.0 / (1.0 + (-v).exp())),
        Op::Relu => float(0)?.map(|v| v.max(0.0)),
        Op::Sqrt => float(0)?.map(f32::sqrt),
        Op::Softmax { axis: a } => {
            let mut out = float(0)?.as_ref().clone();
            let rank = out.shape.len();
            if axis(*a, rank)? + 1 != rank {
                return Err(OnnxError::Unsupported("Softmax along an inner axis".into()));
            }
            for row in out.data.chunks_exact_mut(out.shape[rank - 1].max(1)) {
                let top = row.iter().copied().fold(f32::MIN, f32::max);
                row.iter_mut().for_each(|v| *v = (*v - top).exp());
                let sum: f32 = row.iter().sum();
                row.iter_mut().for_each(|v| *v /= sum);
            }
            out
        }
        Op::ReduceMean { axes, keep } => reduce_mean(float(0)?, axes, *keep)?,
        Op::MatMul => mat_mul(float(0)?, float(1)?)?,
        Op::Transpose(perm) => transpose(float(0)?, perm)?,
        Op::Slice { axes, starts, ends } => slice(float(0)?, axes, starts, ends)?,
        Op::Concat { axis: a } => {
            let parts = (0..args.len()).map(float).collect::<Result<Vec<_>>>()?;
            concat(&parts, *a)?
        }
    };
    Ok(Value::F(Arc::new(t)))
}

fn reshaped(x: &Arc<Tensor>, to: impl FnOnce(&[usize]) -> Result<Vec<usize>>) -> Result<Value> {
    let shape = to(&x.shape)?;
    Ok(Value::F(Arc::new(Tensor::new(shape, x.data.clone())?)))
}

fn reshape_to(from: &[usize], to: &[i64]) -> Result<Vec<usize>> {
    let total: usize = from.iter().product();
    let mut out = Vec::with_capacity(to.len());
    let mut open = None;
    for (i, &d) in to.iter().enumerate() {
        out.push(match d {
            0 => *from
                .get(i)
                .ok_or(OnnxError::Shape("a kept dimension is missing"))?,
            -1 => {
                open = Some(i);
                1
            }
            d => usize::try_from(d).map_err(|_| OnnxError::Shape("a negative size"))?,
        });
    }
    if let Some(i) = open {
        out[i] = total / out.iter().product::<usize>().max(1);
    }
    Ok(out)
}

fn range(start: Option<&i64>, end: Option<&i64>, len: usize) -> std::ops::Range<usize> {
    let n = i64::try_from(len).unwrap_or(i64::MAX);
    let at = |v: i64| usize::try_from((if v < 0 { v + n } else { v }).clamp(0, n)).unwrap_or(len);
    let (s, e) = (
        at(start.copied().unwrap_or(0)),
        at(end.copied().unwrap_or(n)),
    );
    s..e.max(s)
}

/// Splits a shape at `axis`: the count before it, at it and after it.
fn around(shape: &[usize], axis: usize) -> (usize, usize, usize) {
    let before = shape[..axis].iter().product();
    (before, shape[axis], shape[axis + 1..].iter().product())
}

fn slice(x: &Tensor, axes: &[i64], starts: &[i64], ends: &[i64]) -> Result<Tensor> {
    let mut out = x.clone();
    for (i, &a) in axes.iter().enumerate() {
        let a = axis(a, out.shape.len())?;
        let r = range(starts.get(i), ends.get(i), out.shape[a]);
        let (_, size, after) = around(&out.shape, a);
        let row = (size * after).max(1);
        let data = out.data.chunks_exact(row);
        let data = data
            .flat_map(|c| &c[r.start * after..r.end * after])
            .copied()
            .collect();
        out.shape[a] = r.len();
        out = Tensor::new(out.shape, data)?;
    }
    Ok(out)
}

fn concat(parts: &[&Arc<Tensor>], a: i64) -> Result<Tensor> {
    let first = parts.first().ok_or(OnnxError::Shape("nothing to join"))?;
    let a = axis(a, first.shape.len())?;
    let same = |p: &Tensor| {
        p.shape.len() == first.shape.len()
            && (0..p.shape.len()).all(|i| i == a || p.shape[i] == first.shape[i])
    };
    if !parts.iter().all(|p| same(p)) {
        return Err(OnnxError::Shape("parts that do not join"));
    }
    let (before, _, after) = around(&first.shape, a);
    let mut shape = first.shape.clone();
    shape[a] = parts.iter().map(|p| p.shape[a]).sum();
    let mut data = Vec::with_capacity(shape.iter().product());
    for i in 0..before {
        for p in parts {
            let n = p.shape[a] * after;
            data.extend_from_slice(&p.data[i * n..(i + 1) * n]);
        }
    }
    Tensor::new(shape, data)
}

fn transpose(x: &Tensor, perm: &[usize]) -> Result<Tensor> {
    let rank = x.shape.len();
    let mut seen = vec![false; rank];
    for &p in perm {
        *seen
            .get_mut(p)
            .ok_or(OnnxError::Shape("a transpose of other axes"))? = true;
    }
    if perm.len() != rank || seen.contains(&false) || rank == 0 {
        return Err(OnnxError::Shape("a transpose of other axes"));
    }
    let mut strides = vec![1usize; rank];
    for i in (0..rank - 1).rev() {
        strides[i] = strides[i + 1] * x.shape[i + 1];
    }
    let shape: Vec<usize> = perm.iter().map(|&p| x.shape[p]).collect();
    let steps: Vec<usize> = perm.iter().map(|&p| strides[p]).collect();
    let mut data = Vec::with_capacity(x.data.len());
    let (mut at, mut offset) = (vec![0usize; rank], 0usize);
    let (last, step) = (shape[rank - 1], steps[rank - 1]);
    let rows = x.data.len().checked_div(last).unwrap_or(0);
    for _ in 0..rows {
        data.extend((0..last).map(|i| x.data[offset + i * step]));
        for d in (0..rank - 1).rev() {
            at[d] += 1;
            offset += steps[d];
            if at[d] < shape[d] {
                break;
            }
            offset -= steps[d] * shape[d];
            at[d] = 0;
        }
    }
    Tensor::new(shape, data)
}

fn reduce_mean(x: &Tensor, axes: &[i64], keep: bool) -> Result<Tensor> {
    let rank = x.shape.len();
    let mut axes = axes
        .iter()
        .map(|&a| axis(a, rank))
        .collect::<Result<Vec<_>>>()?;
    axes.sort_unstable();
    axes.dedup();
    let mut out = x.clone();
    for &a in axes.iter().rev() {
        let (_, size, after) = around(&out.shape, a);
        let mut data = Vec::with_capacity(out.data.len() / size.max(1));
        for block in out.data.chunks_exact((size * after).max(1)) {
            let from = data.len();
            data.resize(from + after, 0.0f32);
            for row in block.chunks_exact(after.max(1)) {
                data[from..].iter_mut().zip(row).for_each(|(o, v)| *o += v);
            }
            data[from..].iter_mut().for_each(|o| *o /= size as f32);
        }
        out.shape[a] = 1;
        out = Tensor::new(out.shape, data)?;
    }
    if !keep {
        for &a in axes.iter().rev() {
            out.shape.remove(a);
        }
    }
    Ok(out)
}

fn arithmetic(kind: Arithmetic, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    match kind {
        Arithmetic::Add => broadcast(a, b, |x, y| x + y),
        Arithmetic::Sub => broadcast(a, b, |x, y| x - y),
        Arithmetic::Mul => broadcast(a, b, |x, y| x * y),
        Arithmetic::Div => broadcast(a, b, |x, y| x / y),
        Arithmetic::Pow => broadcast(a, b, |x, y| if y == 2.0 { x * x } else { x.powf(y) }),
    }
}

/// Element by element, repeating a dimension of size one.
fn broadcast(a: &Tensor, b: &Tensor, f: impl Fn(f32, f32) -> f32) -> Result<Tensor> {
    if a.shape == b.shape {
        let data = a.data.iter().zip(&b.data).map(|(&x, &y)| f(x, y)).collect();
        return Tensor::new(a.shape.clone(), data);
    }
    let rank = a.shape.len().max(b.shape.len());
    let wide = |s: &[usize]| [vec![1; rank - s.len()], s.to_vec()].concat();
    let (sa, sb) = (wide(&a.shape), wide(&b.shape));
    let mut shape = Vec::with_capacity(rank);
    for (&x, &y) in sa.iter().zip(&sb) {
        if x != y && x != 1 && y != 1 {
            return Err(OnnxError::Shape("two tensors of different sizes"));
        }
        shape.push(if x == 1 { y } else { x });
    }
    // The dimensions at the end in which neither side repeats, or one side does
    // throughout, are one run.
    let runs = |s: &[usize], i: usize| s[i] == shape[i];
    let (mut split, mut ra, mut rb) = (rank, true, true);
    while split > 0 {
        let i = split - 1;
        let (na, nb) = (runs(&sa, i), runs(&sb, i));
        if split == rank {
            (ra, rb) = (na, nb);
        } else if shape[i] != 1 && (na, nb) != (ra, rb) {
            break;
        } else if shape[i] != 1 {
            (ra, rb) = (na, nb);
        }
        split = i;
    }
    let run: usize = shape[split..].iter().product();
    // A run of single elements says nothing about repeating.
    let (len_a, len_b) = (
        sa[split..].iter().product::<usize>(),
        sb[split..].iter().product::<usize>(),
    );
    let strides = |s: &[usize], len: usize| {
        let mut out = vec![0; split];
        let mut step = len;
        for i in (0..split).rev() {
            out[i] = if s[i] == 1 { 0 } else { step };
            step *= s[i];
        }
        out
    };
    let (ta, tb) = (strides(&sa, len_a), strides(&sb, len_b));
    let total: usize = shape.iter().product();
    let mut data = Vec::with_capacity(total);
    let (mut at, mut oa, mut ob) = (vec![0usize; split], 0, 0);
    while data.len() < total {
        let (x, y) = (&a.data[oa..oa + len_a], &b.data[ob..ob + len_b]);
        match (len_a == run, len_b == run) {
            (true, true) => data.extend(x.iter().zip(y).map(|(&x, &y)| f(x, y))),
            (true, false) if len_b == 1 => data.extend(x.iter().map(|&x| f(x, y[0]))),
            (false, true) if len_a == 1 => data.extend(y.iter().map(|&y| f(x[0], y))),
            _ => return Err(OnnxError::Unsupported("this repetition".into())),
        }
        for d in (0..split).rev() {
            at[d] += 1;
            (oa, ob) = (oa + ta[d], ob + tb[d]);
            if at[d] < shape[d] {
                break;
            }
            (oa, ob) = (oa - ta[d] * shape[d], ob - tb[d] * shape[d]);
            at[d] = 0;
        }
    }
    Tensor::new(shape, data)
}

/// `out = a · b` for row-major matrices of `m × k` and `k × n`.
fn gemm(a: &[f32], b: &[f32], out: &mut [f32], [m, k, n]: [usize; 3]) -> Result<()> {
    let bad = |_| OnnxError::Shape("matrices that do not multiply");
    let a = ArrayView2::from_shape((m, k), a).map_err(bad)?;
    let b = ArrayView2::from_shape((k, n), b).map_err(bad)?;
    let out = ArrayViewMut2::from_shape((m, n), out).map_err(bad)?;
    ndarray::simd::matmul_f32(a, b, out)
        .map_err(|_| OnnxError::Shape("matrices that do not multiply"))
}

fn mat_mul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (ra, rb) = (a.shape.len(), b.shape.len());
    if ra < 2 || rb < 2 {
        return Err(OnnxError::Unsupported("products with a vector".into()));
    }
    let (m, k, n) = (a.shape[ra - 2], a.shape[ra - 1], b.shape[rb - 1]);
    let batches: usize = a.shape[..ra - 2].iter().product();
    let shared = rb == 2;
    if b.shape[rb - 2] != k || !(shared || a.shape[..ra - 2] == b.shape[..rb - 2]) {
        return Err(OnnxError::Shape("matrices that do not multiply"));
    }
    let mut shape = a.shape.clone();
    shape[ra - 1] = n;
    let mut data = vec![0.0; batches * m * n];
    for i in 0..batches {
        let b = if shared {
            &b.data[..]
        } else {
            &b.data[i * k * n..(i + 1) * k * n]
        };
        let out = &mut data[i * m * n..(i + 1) * m * n];
        gemm(&a.data[i * m * k..(i + 1) * m * k], b, out, [m, k, n])?;
    }
    Tensor::new(shape, data)
}

fn conv(x: &Tensor, w: &Tensor, win: Window, groups: usize) -> Result<Tensor> {
    let ([n, c, h, wd], [o, ci, kh, kw]) = (dims4(x)?, dims4(w)?);
    if [kh, kw] != win.kernel || ci * groups != c || o % groups != 0 {
        return Err(OnnxError::Shape("a filter of another width"));
    }
    let [oh, ow] = win.output([h, wd])?;
    let mut data = vec![0.0f32; n * o * oh * ow];
    let (inp, outp) = (h * wd, oh * ow);
    for i in 0..n {
        let x = &x.data[i * c * inp..(i + 1) * c * inp];
        let out = &mut data[i * o * outp..(i + 1) * o * outp];
        if groups == c && o == c {
            for g in 0..c {
                let filter = &w.data[g * kh * kw..(g + 1) * kh * kw];
                let plane = &x[g * inp..(g + 1) * inp];
                filter_plane(
                    plane,
                    wd,
                    filter,
                    win,
                    &mut out[g * outp..(g + 1) * outp],
                    ow,
                );
            }
        } else if groups == 1 {
            let k = c * kh * kw;
            let plain = win.kernel == [1, 1] && win.stride == [1, 1] && win.pads == [0; 4];
            let columns = if plain {
                Vec::new()
            } else {
                columns(x, [c, h, wd], win, [oh, ow])
            };
            let x = if plain { x } else { &columns };
            gemm(&w.data, x, out, [o, k, outp])?;
        } else {
            return Err(OnnxError::Unsupported("filters in groups".into()));
        }
    }
    Tensor::new(vec![n, o, oh, ow], data)
}

/// The columns of the output whose input column, `shift` beside it, is on the
/// image.
fn inside(size: usize, out: usize, stride: usize, shift: usize, pad: usize) -> (usize, usize) {
    let from = pad.saturating_sub(shift).div_ceil(stride);
    let to = if size + pad > shift {
        (size + pad - shift).div_ceil(stride)
    } else {
        0
    };
    (from.min(out), to.min(out).max(from.min(out)))
}

/// One filter over one plane: a row of output is the weighted sum of shifted
/// rows of input.
fn filter_plane(x: &[f32], w: usize, filter: &[f32], win: Window, out: &mut [f32], ow: usize) {
    let h = x.len() / w.max(1);
    let ([_, kw], [sh, sw]) = (win.kernel, win.stride);
    for (oy, row) in out.chunks_exact_mut(ow.max(1)).enumerate() {
        for (i, &f) in filter.iter().enumerate() {
            let (ky, kx) = (i / kw, i % kw);
            let Some(y) = (oy * sh + ky).checked_sub(win.pads[0]).filter(|&y| y < h) else {
                continue;
            };
            let (from, to) = inside(w, ow, sw, kx, win.pads[1]);
            if from == to {
                continue;
            }
            let line = &x[y * w + from * sw + kx - win.pads[1]..(y + 1) * w];
            if sw == 1 {
                row[from..to]
                    .iter_mut()
                    .zip(line)
                    .for_each(|(o, v)| *o += f * v);
            } else {
                let line = line.iter().step_by(sw);
                row[from..to]
                    .iter_mut()
                    .zip(line)
                    .for_each(|(o, v)| *o += f * v);
            }
        }
    }
}

/// Every place of the window as a column, one row per weight of the filter.
fn columns(x: &[f32], [c, h, w]: [usize; 3], win: Window, [oh, ow]: [usize; 2]) -> Vec<f32> {
    let ([kh, kw], [sh, sw]) = (win.kernel, win.stride);
    let size = oh * ow;
    let mut out = vec![0.0f32; c * kh * kw * size];
    for (i, plane) in out.chunks_exact_mut(size.max(1)).enumerate() {
        let (ch, ky, kx) = (i / (kh * kw), i / kw % kh, i % kw);
        let (from, to) = inside(w, ow, sw, kx, win.pads[1]);
        for (oy, row) in plane.chunks_exact_mut(ow.max(1)).enumerate() {
            let Some(y) = (oy * sh + ky).checked_sub(win.pads[0]).filter(|&y| y < h) else {
                continue;
            };
            if from < to {
                let at = (ch * h + y) * w;
                let line = &x[at + from * sw + kx - win.pads[1]..at + w];
                let line = line.iter().step_by(sw);
                row[from..to]
                    .iter_mut()
                    .zip(line)
                    .for_each(|(o, v)| *o = *v);
            }
        }
    }
    out
}

fn average_pool(x: &Tensor, win: Window) -> Result<Tensor> {
    let [n, c, h, w] = dims4(x)?;
    let [oh, ow] = win.output([h, w])?;
    let share = 1.0 / (win.kernel[0] * win.kernel[1]) as f32;
    let filter = vec![share; win.kernel[0] * win.kernel[1]];
    let mut data = vec![0.0; n * c * oh * ow];
    let planes = x.data.chunks_exact((h * w).max(1));
    for (plane, out) in planes.zip(data.chunks_exact_mut((oh * ow).max(1))) {
        filter_plane(plane, w, &filter, win, out, ow);
    }
    Tensor::new(vec![n, c, oh, ow], data)
}
