use std::{collections::BTreeMap, fs::File, path::Path};

use anyhow::{Result, ensure};
use bytemuck::cast_slice;
use flux_models::qwen4::{EXPERTS, HIDDEN, STREAMS, TOP_K, VOCAB};
use half::bf16;
use memmap2::Mmap;
use safetensors::{
    Dtype, SafeTensors,
    tensor::{TensorView, serialize_to_file},
};
use serde_json::{Value, json};

use super::{Attention, Qwen4, State, WIDTH, Work, gdn};
use crate::Output;
use crate::device::Buffer;

enum Values {
    Floats(Vec<f32>),
    Integers(Vec<i64>),
}

pub(crate) struct Trace {
    rows: usize,
    layer: usize,
    tensors: BTreeMap<String, (Vec<usize>, Values)>,
}

impl Trace {
    fn add(&mut self, name: &str, shape: &[usize], values: Values) {
        self.tensors
            .insert(name.to_owned(), (shape.to_vec(), values));
    }

    fn layer(&mut self, name: &str, shape: &[usize], values: Values) {
        self.add(&format!("layers.{}.{name}", self.layer), shape, values);
    }

    fn floats(&mut self, name: &str, shape: &[usize], data: &Buffer) {
        self.layer(
            name,
            shape,
            Values::Floats(data.read(shape.iter().product())),
        );
    }

    fn ring(&mut self, name: &str, buffer: &Buffer, window: usize) {
        let slots = buffer.len() / (WIDTH * 4);
        let raw = buffer.read::<f32>(slots * WIDTH);
        let mut out = vec![0.0; WIDTH * window];
        for j in 0..window {
            let t = (self.rows + slots - window + j) % slots;
            for c in 0..WIDTH {
                out[c * window + j] = raw[t * WIDTH + c];
            }
        }
        self.layer(name, &[WIDTH, window], Values::Floats(out));
    }

    pub(super) fn ple(&mut self, work: &Work, state: &State) {
        self.floats("ple_embedding", &[self.rows, HIDDEN], &work.mixed);
        self.ring("ple_conv", &state.ple_history, 9);
        let streams = work.streams.read::<f32>(self.rows * WIDTH);
        let (_, Values::Floats(before)) = &self.tensors["layers.0.hidden"] else {
            unreachable!()
        };
        let residual = streams
            .into_iter()
            .zip(before)
            .map(|(x, prev)| x - prev)
            .collect();
        self.layer(
            "ple_output",
            &[self.rows, STREAMS, HIDDEN],
            Values::Floats(residual),
        );
    }

    pub(super) fn attention(&mut self, work: &Work, state: &State, attention: &Attention) {
        let n = self.rows;
        self.floats("after_attention", &[n, STREAMS, HIDDEN], &work.streams);
        match attention {
            Attention::Linear { slot, .. } => {
                let offset = slot * gdn::STATE_BYTES;
                let mut matrix = state
                    .recurrent
                    .slice(offset)
                    .read::<f32>(gdn::STATE_BYTES / 4);
                for head in matrix.chunks_exact_mut(128 * 128) {
                    for k in 0..128 {
                        for v in k + 1..128 {
                            head.swap(k * 128 + v, v * 128 + k);
                        }
                    }
                }
                self.layer("recurrent", &[32, 128, 128], Values::Floats(matrix));
                self.ring(
                    "conv",
                    &state
                        .conv
                        .range(slot * gdn::HISTORY_BYTES, gdn::HISTORY_BYTES),
                    4,
                );
            }
            Attention::Full { slot, .. } => {
                let kv = &state.kv[*slot];
                assert_eq!(kv.len(), n);
                let mut keys = Vec::with_capacity(n * 512);
                let mut values = Vec::with_capacity(n * 512);
                let mut indices = vec![-1i64; n * n];
                for t in 0..n {
                    let (k, v) = kv.cached_kv(t);
                    keys.extend(k);
                    values.extend(v);
                    let groups = work.attention.selected_groups(t, t + 1);
                    let selected = groups
                        .into_iter()
                        .flat_map(|g| 4 * g..4 * g + 4)
                        .chain(((t + 1) / 4 * 4) as u32..(t + 1) as u32);
                    for (j, id) in selected.enumerate() {
                        indices[t * n + j] = i64::from(id);
                    }
                }
                self.layer("key", &[n, 2, 256], Values::Floats(keys));
                self.layer("value", &[n, 2, 256], Values::Floats(values));
                self.layer("qsa_indices", &[n, n], Values::Integers(indices));
                let pooled = (0..n / 4).flat_map(|g| kv.cached_index_key(g)).collect();
                self.layer("index_keys", &[n / 4, 128], Values::Floats(pooled));
                let tail = (n / 4 * 4..n)
                    .flat_map(|t| work.index.slice((t * 640 + 512) * 4).read::<f32>(128))
                    .collect();
                self.layer("index_tail", &[n % 4, 128], Values::Floats(tail));
            }
        }
    }

    pub(super) fn block(&mut self, work: &Work) {
        let n = self.rows;
        self.floats("hidden", &[n, STREAMS, HIDDEN], &work.streams);
        self.floats("route_weights", &[n, TOP_K], &work.moe.route_weights);
        self.floats("router_logits", &[n, EXPERTS], &work.moe.logits);
        let routes = work
            .moe
            .route_indices
            .read::<u32>(n * TOP_K)
            .into_iter()
            .map(i64::from)
            .collect();
        self.layer("route_indices", &[n, TOP_K], Values::Integers(routes));
        self.layer += 1;
    }

    fn save(&self, path: &Path) -> Result<()> {
        let mut views = Vec::with_capacity(self.tensors.len());
        for (name, (shape, values)) in &self.tensors {
            let (dtype, bytes) = match values {
                Values::Floats(values) => (Dtype::F32, cast_slice(values)),
                Values::Integers(values) => (Dtype::I64, cast_slice(values)),
            };
            views.push((name, TensorView::new(dtype, shape.clone(), bytes)?));
        }
        serialize_to_file(views, None, path)?;
        Ok(())
    }
}

impl Qwen4 {
    pub(crate) fn trace(&mut self, path: &Path, destination: &Path) -> Result<Value> {
        let file = File::open(path)?;
        let mapped = unsafe { Mmap::map(&file)? };
        let inputs = SafeTensors::deserialize(&mapped)?;
        let ids = inputs.tensor("input_ids")?;
        ensure!(
            ids.dtype() == Dtype::I64 && ids.shape().len() == 1,
            "input_ids 需要一维 I64 序列"
        );
        let tokens = cast_slice::<u8, i64>(ids.data())
            .iter()
            .copied()
            .map(u32::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let n = tokens.len();
        ensure!((1..=64).contains(&n), "完整状态记录支持 1 到 64 个 token");
        let mut capture = Trace {
            rows: n,
            layer: 0,
            tensors: BTreeMap::new(),
        };
        capture.add(
            "input_ids",
            &[n],
            Values::Integers(tokens.iter().copied().map(i64::from).collect()),
        );
        let ple_ids = self
            .storage
            .lookup
            .rows(&[], &tokens)?
            .into_iter()
            .flatten()
            .map(i64::from)
            .collect();
        capture.add(
            &format!("layers.{}.ple_ids", super::PLE_LAYER),
            &[n, 16],
            Values::Integers(ple_ids),
        );
        let mut session = self.session()?;
        let result = self.forward(
            &mut session,
            &tokens,
            Output::All,
            false,
            Some(&mut capture),
        )?;
        let dense = self
            .work
            .embeddings
            .read::<bf16>(n * HIDDEN)
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        capture.add("input_embeddings", &[n, HIDDEN], Values::Floats(dense));
        capture.add(
            "last_hidden",
            &[n, HIDDEN],
            Values::Floats(self.work.mixed.read(n * HIDDEN)),
        );
        let top1: Vec<_> = result
            .logits
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0
            })
            .collect();
        capture.add(
            "logits",
            &[n, VOCAB],
            Values::Floats(result.logits.into_iter().flatten().collect()),
        );
        capture.save(destination)?;
        Ok(json!({"path":destination,"layers":capture.layer,"tokens":n,"top1":top1}))
    }
}
