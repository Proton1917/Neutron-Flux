use cuda_core::{DeviceBuffer, Event, Stream, sys};
use cutile::prelude::*;
use serde_json::json;
use std::{env, error::Error as StdError, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn StdError>>;

#[cutile::module]
mod kernels {
    use cutile::core::*;

    #[cutile::entry]
    fn swiglu<const B: i32>(gate: &mut Tensor<f32, { [B] }>, up: &Tensor<f32, { [-1] }>) {
        let x = gate.load();
        let y = up.load_like(gate);
        let one = broadcast_scalar(1.0f32, gate.shape());
        let a = divf(x, one + exp(negf(x)), rounding::NearestEven, ftz::Disabled);
        gate.store(a * y);
    }

    #[cutile::entry]
    fn mul_sigmoid<const B: i32>(y: &mut Tensor<f32, { [B] }>, gate: &Tensor<f32, { [-1] }>) {
        let x = y.load();
        let g = gate.load_like(y);
        let one = broadcast_scalar(1.0f32, y.shape());
        let s = divf(
            one,
            one + exp(negf(g)),
            rounding::NearestEven,
            ftz::Disabled,
        );
        y.store(x * s);
    }
}

unsafe extern "C" {
    fn flux_activation(
        op: i32,
        stream: sys::CUstream,
        x: sys::CUdeviceptr,
        other: sys::CUdeviceptr,
        len: usize,
        threads: i32,
        lanes: i32,
    ) -> i32;
}

fn median(xs: &[f64]) -> f64 {
    let mut v = xs.to_owned();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn mark(event: &Event, stream: &Stream) {
    // External event nodes measure only the GPU work between them during replay.
    let flags = sys::CUevent_record_flags_enum_CU_EVENT_RECORD_EXTERNAL;
    // SAFETY: the events and the stream share a context and outlive every replay.
    assert_eq!(
        unsafe { sys::cuEventRecordWithFlags(event.cu_event(), stream.cu_stream(), flags) },
        0
    );
}

#[derive(Clone, Copy, Debug)]
enum Launch {
    Flux,
    Cuda(i32, i32),
    Rust(usize),
}

struct Work {
    stream: Arc<Stream>,
    inputs: DeviceBuffer<f32>,
    x: Vec<Tensor<f32>>,
    other: Tensor<f32>,
    op: i32,
    n: usize,
    start: Event,
    end: Event,
}

impl Work {
    fn ptr(t: &Tensor<f32>) -> sys::CUdeviceptr {
        t.as_buffer().unwrap().cu_deviceptr()
    }

    fn cuda(&self, x: &Tensor<f32>, launch: Launch) {
        let (threads, lanes) = match launch {
            Launch::Flux => (0, 0),
            Launch::Cuda(t, l) => (t, l),
            _ => unreachable!(),
        };
        // SAFETY: only the active stream accesses these disjoint, n-element buffers.
        // The caller synchronizes it before reading, resetting or freeing the data.
        let status = unsafe {
            flux_activation(
                self.op,
                self.stream.cu_stream(),
                Self::ptr(x),
                Self::ptr(&self.other),
                self.n,
                threads,
                lanes,
            )
        };
        assert_eq!(status, 0);
    }

    fn reset(&self) {
        for x in &self.x {
            // SAFETY: the source and outputs have the same size, live through the
            // next synchronization and are only accessed on this stream.
            assert_eq!(
                unsafe {
                    sys::cuMemcpyDtoDAsync_v2(
                        Self::ptr(x),
                        self.inputs.cu_deviceptr(),
                        self.n * 4,
                        self.stream.cu_stream(),
                    )
                },
                0
            );
        }
    }

    fn read(&self, slot: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; self.n];
        // SAFETY: after synchronized replay this copies exactly n f32s from a live tensor.
        assert_eq!(
            unsafe {
                sys::cuMemcpyDtoH_v2(
                    out.as_mut_ptr().cast(),
                    Self::ptr(&self.x[slot]),
                    self.n * 4,
                )
            },
            0
        );
        out
    }

    fn eager(&mut self, launch: Launch) -> Result<f64> {
        self.reset();
        self.stream.synchronize()?;
        let t = Instant::now();
        match launch {
            Launch::Rust(block) if self.op == 2 => {
                kernels::mul_sigmoid((&mut self.x[0]).partition([block]), &self.other)
                    .sync_on(&self.stream)?;
            }
            Launch::Rust(block) => {
                kernels::swiglu((&mut self.x[0]).partition([block]), &self.other)
                    .sync_on(&self.stream)?;
            }
            _ => {
                self.cuda(&self.x[0], launch);
                self.stream.synchronize()?;
            }
        }
        Ok(t.elapsed().as_secs_f64() * 1e6)
    }

    fn graph(&mut self, launch: Launch) -> Result<(CudaGraph<()>, f64)> {
        let first_ms = self.eager(launch)? / 1e3;
        let stream = self.stream.clone();
        let graph = CudaGraph::scope(&stream, |scope| {
            mark(&self.start, &self.stream);
            if let Launch::Rust(block) = launch {
                for x in &mut self.x {
                    if self.op == 2 {
                        scope.record(kernels::mul_sigmoid(x.partition([block]), &self.other))?;
                    } else {
                        scope.record(kernels::swiglu(x.partition([block]), &self.other))?;
                    }
                }
            } else {
                for x in &self.x {
                    self.cuda(x, launch);
                }
            }
            mark(&self.end, &self.stream);
            Ok(())
        })?;
        Ok((graph, first_ms))
    }

    fn sample(&self, graph: &CudaGraph<()>) -> Result<f64> {
        self.reset();
        graph.launch().sync_on(&self.stream)?;
        Ok(self.start.elapsed_ms(&self.end)? as f64 * 1e3 / self.x.len() as f64)
    }
}

fn errors(got: &[f32], expected: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), expected.len());
    let (mut worst, mut diff, mut scale) = (0f64, 0f64, 0f64);
    for (&a, &b) in got.iter().zip(expected) {
        assert!(a.is_finite() && b.is_finite());
        let d = (a as f64 - b as f64).abs();
        worst = worst.max(d);
        diff += d * d;
        scale += (b as f64).powi(2);
        assert!(
            d <= 2e-6 + 2e-6 * (b as f64).abs(),
            "element mismatch: {a} vs {b}"
        );
    }
    (worst, (diff / scale.max(f64::MIN_POSITIVE)).sqrt())
}

fn run(ctx: &Arc<Context>, name: &str, n: usize, trace: Option<&str>) -> Result<()> {
    let op = match name {
        "std" => 0,
        "moe" => 1,
        "gate" => 2,
        _ => return Err("expected std, moe or gate".into()),
    };
    if n == 0
        || n > i32::MAX as usize
        || !n.is_multiple_of(128)
        || (op == 1 && !n.is_multiple_of(256))
    {
        return Err("use a positive multiple of 128, or 256 for moe".into());
    }
    let stream = ctx.new_stream()?;
    let (input, other) = if let Some(path) = trace {
        let bytes = std::fs::read(path)?;
        if !bytes.len().is_multiple_of(8) || bytes.len() / 8 < n {
            return Err("expected two equally sized FP32 arrays".into());
        }
        let read = |v: &[u8]| {
            v[..n * 4]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let (left, right) = bytes.split_at(bytes.len() / 2);
        (read(left), read(right))
    } else {
        let mut state = 741u32;
        let mut draw = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) as f32 / 16777216.0 - 0.5) * 12.0
        };
        let mut input: Vec<f32> = (0..n).map(|_| draw()).collect();
        let mut other: Vec<f32> = (0..n).map(|_| draw()).collect();
        for (i, v) in [-80., -20., -1., -0., 0., 1., 20., 80.]
            .into_iter()
            .enumerate()
        {
            if op == 2 {
                other[i] = v;
            } else {
                input[i] = v;
            }
        }
        (input, other)
    };
    let cpu: Vec<f32> = input
        .iter()
        .zip(&other)
        .map(|(&x, &y)| {
            let (x, y) = (x as f64, y as f64);
            if op == 2 {
                (x / (1. + (-y).exp())) as f32
            } else {
                (x * y / (1. + (-x).exp())) as f32
            }
        })
        .collect();
    let chain = (2_097_152 / n).clamp(1, 64);
    let mut w = Work {
        inputs: DeviceBuffer::from_host(&stream, &input)?,
        x: (0..chain)
            .map(|_| {
                Tensor::from_buffer(
                    DeviceBuffer::<f32>::zeroed(&stream, n).unwrap(),
                    vec![n as i32],
                )
            })
            .collect(),
        other: Tensor::from_buffer(DeviceBuffer::from_host(&stream, &other)?, vec![n as i32]),
        stream,
        op,
        n,
        start: ctx.new_event_with_flags(Some(0))?,
        end: ctx.new_event_with_flags(Some(0))?,
    };
    let (baseline, cpp_first) = w.graph(Launch::Flux)?;
    w.sample(&baseline)?;
    let expected = w.read(0);
    let cpp_error = errors(&expected, &cpu);
    let mut sweep = vec![];
    let mut chosen = vec![(Launch::Flux, baseline)];
    let cuda: Vec<_> = [32, 64, 128, 256, 512]
        .into_iter()
        .flat_map(|t| [1, 2, 4].map(|l| Launch::Cuda(t, l)))
        .collect();
    let rust: Vec<_> = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
        .into_iter()
        .filter(|&b| n.is_multiple_of(b))
        .map(Launch::Rust)
        .collect();
    for candidates in [cuda, rust] {
        let mut best = None;
        let mut best_us = f64::INFINITY;
        for launch in candidates {
            let (graph, first_ms) = w.graph(launch)?;
            w.sample(&graph)?;
            let result = w.read(0);
            let err = errors(&result, &expected);
            let cpu_error = errors(&result, &cpu);
            assert_eq!(err, errors(&w.read(chain - 1), &expected));
            let changed = result
                .iter()
                .zip(&expected)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            let times = (0..7)
                .map(|_| w.sample(&graph))
                .collect::<Result<Vec<_>>>()?;
            let us = median(&times);
            sweep.push(
                json!({"launch":format!("{launch:?}"),"first_ms":first_ms,"median_us":us,
                "vs_cpu":cpu_error,"vs_cpp":err,"changed":changed}),
            );
            if us < best_us {
                best_us = us;
                best = Some((launch, graph));
            }
        }
        chosen.push(best.unwrap());
    }
    // Select on the sweep, then time every permutation on fresh measurements.
    let orders = [
        [0, 1, 2],
        [2, 1, 0],
        [1, 2, 0],
        [0, 2, 1],
        [2, 0, 1],
        [1, 0, 2],
    ];
    let mut times: [Vec<f64>; 3] = Default::default();
    let mut eager: [Vec<f64>; 3] = Default::default();
    for rep in 0..42 {
        for j in orders[rep % orders.len()] {
            let gpu = w.sample(&chosen[j].1)?;
            if rep >= 6 {
                times[j].push(gpu);
            }
        }
    }
    for rep in 0..24 {
        for j in orders[rep % orders.len()] {
            let wall = w.eager(chosen[j].0)?;
            if rep >= 6 {
                eager[j].push(wall);
            }
        }
    }
    let [cpp, control, rust] = times.each_ref().map(|v| median(v));
    let labels: Vec<_> = chosen.iter().map(|(v, _)| format!("{v:?}")).collect();
    println!(
        "{}",
        json!({
            "op":name,"n":n,"input":if trace.is_some(){"checkpoint"}else{"synthetic"},"chain":chain,
            "launches":labels,"sweep":sweep,"cpp_first_ms":cpp_first,"cpp_vs_cpu":cpp_error,
            "cuda_us":cpp,"control_us":control,"rust_us":rust,"speedup":cpp/rust,"vs_control":control/rust,
            "gpu_us":times,"eager_us":eager.each_ref().map(|v|median(v)),
        })
    );
    Ok(())
}

fn main() -> Result<()> {
    let ctx = Context::new(cutile::tile_kernel::get_default_device())?;
    eprintln!("GPU {}", ctx.name()?);
    let cases = env::args().skip(1).collect::<Vec<_>>();
    if cases.is_empty() {
        return Err("provide test cases, e.g. std:17408 moe:4096 gate:6144".into());
    }
    for case in cases {
        let mut fields = case.splitn(3, ':');
        let name = fields.next().unwrap();
        let len = fields
            .next()
            .ok_or("expected op:elements[:trace]")?
            .parse()?;
        run(&ctx, name, len, fields.next())?;
    }
    Ok(())
}
