use anyhow::Result;
use flux_models::qwen4::{EXPERT_WIDTH, EXPERTS, HIDDEN, TOP_K};
use rayon::prelude::*;
use safetensors::Dtype;
use std::rc::Rc;

use super::weights::{HostTensor, Mapped};
use crate::device::{Buffer, Encoder, Gpu};

const GROUP_SIZE: usize = 128;
const TILE_ROWS: usize = 16;
const SLOTS: usize = TOP_K + 1;
const MATRIX_ELEMENTS: usize = HIDDEN * EXPERT_WIDTH;
const EXPERT_BYTES: usize =
    3 * (MATRIX_ELEMENTS / 2 + MATRIX_ELEMENTS / GROUP_SIZE / 2 + MATRIX_ELEMENTS / GROUP_SIZE * 2);
pub(super) const ROUTED_BYTES: usize = EXPERT_BYTES * EXPERTS;

pub(super) struct Staging {
    arena: Buffer,
    pool: rayon::ThreadPool,
}

impl Staging {
    pub(super) fn new(gpu: &Gpu) -> Result<Self> {
        let workers = std::thread::available_parallelism()?
            .get()
            .saturating_sub(2)
            .clamp(1, 8);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .thread_name(|i| format!("flux-weights-{i}"))
            .build()?;
        Ok(Self {
            arena: gpu.alloc(ROUTED_BYTES)?,
            pool,
        })
    }

    fn gather(&self, host: &[HostTensor], routes: &[u32]) {
        let mut bits = [0u64; EXPERTS / 64];
        for &index in routes {
            bits[index as usize / 64] |= 1 << (index % 64);
        }
        let pool = &self.pool;
        // 路由命令已完成。各线程只接收各自专家的独立字节区间，Metal 句柄留在调度线程。
        unsafe {
            self.arena.fill(|bytes| {
                let selected: Vec<_> = bytes
                    .chunks_exact_mut(EXPERT_BYTES)
                    .enumerate()
                    .filter(|(id, _)| bits[*id / 64] & (1 << (*id % 64)) != 0)
                    .collect();
                pool.install(|| {
                    selected.into_par_iter().for_each(|(id, output)| {
                        let mut offset = 0;
                        for source in &host[id * 9..id * 9 + 9] {
                            let data = source.data();
                            output[offset..offset + data.len()].copy_from_slice(data);
                            offset += data.len();
                        }
                    })
                });
            });
        }
    }
}

// 每个专家至多产生一个尾块。其余块恰好各有 TILE_ROWS 个路由位置。
fn tile_capacity(rows: usize) -> usize {
    let slots = rows * TOP_K;
    slots.min(slots.div_ceil(TILE_ROWS) + EXPERTS - 1)
}

pub(crate) struct MoeScratch {
    pub(super) logits: Buffer,
    pub(crate) route_indices: Buffer,
    pub(crate) route_weights: Buffer,
    shared_weights: Buffer,
    hidden: Buffer,
    projected: Buffer,
    tile_count: Buffer,
    tiles: Buffer,
}

impl MoeScratch {
    pub(crate) fn new(gpu: &Gpu, rows: usize) -> Result<Self> {
        let floats = |width| gpu.alloc(rows * width * size_of::<f32>());
        Ok(Self {
            logits: floats(EXPERTS)?,
            route_indices: gpu.alloc(rows * TOP_K * size_of::<u32>())?,
            route_weights: floats(TOP_K)?,
            shared_weights: floats(1)?,
            hidden: floats(SLOTS * EXPERT_WIDTH)?,
            projected: floats(SLOTS * HIDDEN)?,
            tile_count: gpu.alloc(size_of::<u32>())?,
            tiles: gpu.alloc(tile_capacity(rows) * (TILE_ROWS + 2) * size_of::<u32>())?,
        })
    }
}

pub(crate) struct Moe {
    router: Buffer,
    shared_gate: Buffer,
    experts: Buffer,
    shards: Vec<Buffer>,
    mtp: bool,
    staging: Option<Rc<Staging>>,
    host: Vec<HostTensor>,
}

impl Moe {
    pub(super) fn load(
        gpu: &Gpu,
        weights: &Mapped<'_>,
        prefix: &str,
        mtp: bool,
        staging: Option<&Rc<Staging>>,
    ) -> Result<Self> {
        let router = weights.bf16(&format!("{prefix}.gate.weight"), &[EXPERTS, HIDDEN])?;
        let shared_gate =
            weights.bf16(&format!("{prefix}.shared_expert_gate.weight"), &[1, HIDDEN])?;
        let mut shards = Vec::<Buffer>::new();
        let mut host = Vec::new();
        let mut offset = 0;
        let mut address = |name: String, dtype, shape: &[usize]| -> Result<u64> {
            if let Some(arena) = staging
                && name.contains(".experts.")
            {
                let source = weights.host(&name, dtype, shape)?;
                let ptr = arena.arena.gpu_address() + offset as u64;
                offset += source.data().len();
                host.push(source);
                return Ok(ptr);
            }
            let tensor = weights.get(&name, dtype, shape)?;
            let ptr = tensor.gpu_address();
            if !shards
                .iter()
                .any(|s| s.resource_id() == tensor.resource_id())
            {
                shards.push(tensor);
            }
            Ok(ptr)
        };

        // 与 Metal 的 Expert 逐字段对应。表尾的共享专家和 MTP 使用 BF16 行主序。
        let mut table = Vec::with_capacity(EXPERTS + 1);
        for id in 0..=EXPERTS {
            let name = if id == EXPERTS {
                format!("{prefix}.shared_expert")
            } else {
                format!("{prefix}.experts.{id}")
            };
            let mut projection = |kind: &str, k: usize, n: usize| -> Result<[u64; 3]> {
                let name = format!("{name}.{kind}_proj");
                if mtp || id == EXPERTS {
                    let ptr = address(format!("{name}.weight"), Dtype::BF16, &[n, k])?;
                    return Ok([ptr, 0, 0]);
                }
                let groups = k / GROUP_SIZE;
                Ok([
                    address(format!("{name}.qweight"), Dtype::I32, &[k / 8, n])?,
                    address(format!("{name}.qzeros"), Dtype::I32, &[groups, n / 8])?,
                    address(format!("{name}.scales"), Dtype::F16, &[groups, n])?,
                ])
            };
            table.push([
                projection("gate", HIDDEN, EXPERT_WIDTH)?,
                projection("up", HIDDEN, EXPERT_WIDTH)?,
                projection("down", EXPERT_WIDTH, HIDDEN)?,
            ]);
        }
        let experts = gpu.alloc(size_of_val(table.as_slice()))?;
        experts.write(&table);
        if let Some(arena) = staging {
            anyhow::ensure!(
                offset == arena.arena.len() && host.len() == EXPERTS * 9,
                "专家权重与共享缓冲区的形状有差异"
            );
        }
        Ok(Self {
            router,
            shared_gate,
            experts,
            shards,
            mtp,
            staging: staging.cloned(),
            host,
        })
    }

    pub(crate) fn encode(
        &self,
        enc: &mut Encoder<'_>,
        scratch: &MoeScratch,
        input: &Buffer,
        output: &Buffer,
        rows: usize,
    ) -> Result<f64> {
        debug_assert!(scratch.logits.len() >= rows * EXPERTS * size_of::<f32>());
        debug_assert!(output.len() >= rows * HIDDEN * size_of::<f32>());
        enc.linear(&self.router, input, &scratch.logits, rows, EXPERTS, HIDDEN);
        enc.dispatch(
            "moe_route",
            &[
                &scratch.logits,
                &self.shared_gate,
                input,
                &scratch.route_indices,
                &scratch.route_weights,
                &scratch.shared_weights,
                &scratch.tile_count,
            ],
            &[],
            [rows, 1, 1],
            32,
        );

        let mut gpu_time = 0.0;
        if let Some(staging) = &self.staging {
            gpu_time += enc.synchronize()?;
            staging.gather(&self.host, &scratch.route_indices.read::<u32>(rows * TOP_K));
            enc.use_resource(&staging.arena, false);
        }
        for shard in &self.shards {
            enc.use_resource(shard, false);
        }
        let grouped = rows >= 8 && !self.mtp;
        if grouped {
            enc.dispatch(
                "moe_group",
                &[&scratch.route_indices, &scratch.tile_count, &scratch.tiles],
                &[(rows * TOP_K) as u32],
                [EXPERTS, 1, 1],
                32,
            );
        }
        for (name, tile_name, x, y, cols) in [
            (
                "moe_gate_up",
                "moe_group_gate_up",
                input,
                &scratch.hidden,
                EXPERT_WIDTH,
            ),
            (
                "moe_down",
                "moe_group_down",
                &scratch.hidden,
                &scratch.projected,
                HIDDEN,
            ),
        ] {
            if grouped {
                let tile_cols = if cols == EXPERT_WIDTH { 16 } else { 32 };
                enc.dispatch(
                    tile_name,
                    &[&self.experts, &scratch.tile_count, &scratch.tiles, x, y],
                    &[rows as u32],
                    [
                        cols / tile_cols,
                        rows.div_ceil(TILE_ROWS) + tile_capacity(rows),
                        1,
                    ],
                    32,
                );
            } else {
                enc.dispatch(
                    name,
                    &[&self.experts, &scratch.route_indices, x, y],
                    &[self.mtp as u32],
                    [cols / 8, SLOTS, rows],
                    256,
                );
            }
        }
        enc.dispatch(
            "moe_combine",
            &[
                &scratch.route_weights,
                &scratch.shared_weights,
                &scratch.projected,
                output,
            ],
            &[],
            [HIDDEN / (128 * 4), rows, 1],
            128,
        );
        Ok(gpu_time)
    }
}
