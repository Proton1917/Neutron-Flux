use anyhow::Result;
use flux_models::qwen4::{EXPERT_WIDTH, EXPERTS, HIDDEN, TOP_K};
use rayon::prelude::*;
use safetensors::Dtype;
use std::rc::Rc;

use super::weights::{HostTensor, Mapped};
use crate::dense::Matrix;
use crate::device::{Buffer, Encoder, Gpu};

const GPTQ_GROUP: usize = 128;
const MLX_GROUP: usize = 64;
const TILE_ROWS: usize = 16;
const SLOTS: usize = TOP_K + 1;
const MATRIX_ELEMENTS: usize = HIDDEN * EXPERT_WIDTH;

pub(super) fn routed_bytes(mlx: bool) -> usize {
    let metadata = if mlx {
        MATRIX_ELEMENTS / MLX_GROUP * 4
    } else {
        MATRIX_ELEMENTS / GPTQ_GROUP / 2 + MATRIX_ELEMENTS / GPTQ_GROUP * 2
    };
    EXPERTS * 3 * (MATRIX_ELEMENTS / 2 + metadata)
}

pub(super) struct Staging {
    arena: Buffer,
    pool: rayon::ThreadPool,
}

impl Staging {
    pub(super) fn new(gpu: &Gpu, mlx: bool) -> Result<Self> {
        let workers = std::thread::available_parallelism()?
            .get()
            .saturating_sub(2)
            .clamp(1, 8);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .thread_name(|i| format!("flux-weights-{i}"))
            .build()?;
        Ok(Self {
            arena: gpu.alloc(routed_bytes(mlx))?,
            pool,
        })
    }

    fn gather(&self, host: &[HostTensor], routes: &[u32], mlx: bool) {
        let mut bits = [0u64; EXPERTS / 64];
        for &index in routes {
            bits[index as usize / 64] |= 1 << (index % 64);
        }
        let pool = &self.pool;
        let expert_bytes = self.arena.len() / EXPERTS;
        // 路由命令已完成。各线程只接收各自专家的独立字节区间，Metal 句柄留在调度线程。
        unsafe {
            self.arena.fill(|bytes| {
                let selected: Vec<_> = bytes
                    .chunks_exact_mut(expert_bytes)
                    .enumerate()
                    .filter(|(id, _)| bits[*id / 64] & (1 << (*id % 64)) != 0)
                    .collect();
                pool.install(|| {
                    selected.into_par_iter().for_each(|(id, output)| {
                        let mut offset = 0;
                        let sources = if mlx { host } else { &host[id * 9..id * 9 + 9] };
                        for source in sources {
                            let mut data = source.data();
                            if mlx {
                                let stride = data.len() / EXPERTS;
                                data = &data[id * stride..(id + 1) * stride];
                            }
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
    dispatch: Buffer,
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
            dispatch: gpu.alloc(12 * size_of::<u32>())?,
            tiles: gpu.alloc(tile_capacity(rows) * (TILE_ROWS + 2) * size_of::<u32>())?,
        })
    }
}

pub(crate) struct Moe {
    router: Matrix,
    shared_gate: Buffer,
    experts: Buffer,
    shards: Vec<Buffer>,
    routed: Vec<Buffer>,
    mtp: bool,
    mlx: bool,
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
        let mlx = weights.mlx();
        let router = weights.matrix(&format!("{prefix}.gate"), EXPERTS, HIDDEN)?;
        let shared_gate = if mlx {
            // 门控只有一行。把三个原始张量依次放到同一缓冲区，随 Top-K 一起计算。
            let gate = gpu.alloc(HIDDEN + HIDDEN / MLX_GROUP * 4)?;
            let mut offset = 0;
            for (suffix, dtype, cols) in [
                ("weight", Dtype::U32, HIDDEN / 4),
                ("scales", Dtype::BF16, HIDDEN / MLX_GROUP),
                ("biases", Dtype::BF16, HIDDEN / MLX_GROUP),
            ] {
                let name = format!("{prefix}.shared_expert_gate.{suffix}");
                let tensor = weights.host(&name, dtype, &[1, cols])?;
                gate.write_at(offset, tensor.data());
                offset += tensor.data().len();
            }
            gate
        } else {
            weights.bf16(&format!("{prefix}.shared_expert_gate.weight"), &[1, HIDDEN])?
        };
        let mut shards = Vec::<Buffer>::new();
        let mut routed_shards = Vec::<Buffer>::new();
        let mut host = Vec::new();
        let mut offset = 0;
        // MLX 沿第 0 维堆放路由专家。暂存区按专家连续排列，常驻模式沿用各原始张量的步长。
        let mut address =
            |name: String, dtype, shape: &[usize], routed: bool| -> Result<(u64, usize)> {
                let count = if routed && mlx { EXPERTS } else { 1 };
                if let Some(arena) = staging.filter(|_| routed) {
                    let source = weights.host(&name, dtype, shape)?;
                    let ptr = arena.arena.gpu_address() + offset as u64;
                    offset += source.data().len() / count;
                    host.push(source);
                    return Ok((ptr, arena.arena.len() / EXPERTS));
                }
                let tensor = weights.get(&name, dtype, shape)?;
                let ptr = tensor.gpu_address();
                let stride = tensor.len() / count;
                let buffers = if routed && mlx && !mtp {
                    host.push(weights.host(&name, dtype, shape)?);
                    &mut routed_shards
                } else {
                    &mut shards
                };
                if !buffers
                    .iter()
                    .any(|s| s.resource_id() == tensor.resource_id())
                {
                    buffers.push(tensor);
                }
                Ok((ptr, stride))
            };

        let dims = [
            ("gate", HIDDEN, EXPERT_WIDTH),
            ("up", HIDDEN, EXPERT_WIDTH),
            ("down", EXPERT_WIDTH, HIDDEN),
        ];
        let mut table = vec![[[0u64; 3]; 3]; EXPERTS + 1];
        if mlx {
            let (experts, shared) = table.split_at_mut(EXPERTS);
            for (module, entries) in [("switch_mlp", experts), ("shared_expert", shared)] {
                let routed = entries.len() == EXPERTS;
                let wide = mtp && !routed;
                for (j, (kind, k, n)) in dims.into_iter().enumerate() {
                    let groups = k / if wide { 128 } else { MLX_GROUP };
                    let cols = k / if wide { 4 } else { 8 };
                    let fields = [
                        ("weight", Dtype::U32, cols),
                        ("scales", Dtype::BF16, groups),
                        ("biases", Dtype::BF16, groups),
                    ];
                    for (field, (suffix, dtype, width)) in fields.into_iter().enumerate() {
                        let name = format!("{prefix}.{module}.{kind}_proj.{suffix}");
                        let shape = [entries.len(), n, width];
                        let axes = if routed { &shape[..] } else { &shape[1..] };
                        let (base, stride) = address(name, dtype, axes, routed)?;
                        for (id, entry) in entries.iter_mut().enumerate() {
                            entry[j][field] = base + (id * stride) as u64;
                        }
                    }
                }
            }
        } else {
            for (id, entry) in table.iter_mut().enumerate() {
                let routed = id < EXPERTS;
                let name = if routed {
                    format!("{prefix}.experts.{id}")
                } else {
                    format!("{prefix}.shared_expert")
                };
                for (j, (kind, k, n)) in dims.into_iter().enumerate() {
                    let mut field = |suffix: &str, dtype, shape: &[usize]| {
                        let key = format!("{name}.{kind}_proj.{suffix}");
                        address(key, dtype, shape, routed).map(|(ptr, _)| ptr)
                    };
                    if mtp || !routed {
                        entry[j][0] = field("weight", Dtype::BF16, &[n, k])?;
                    } else {
                        let groups = k / GPTQ_GROUP;
                        entry[j] = [
                            field("qweight", Dtype::I32, &[k / 8, n])?,
                            field("qzeros", Dtype::I32, &[groups, n / 8])?,
                            field("scales", Dtype::F16, &[groups, n])?,
                        ];
                    }
                }
            }
        }
        let experts = gpu.alloc(size_of_val(table.as_slice()))?;
        experts.write(&table);
        if let Some(arena) = staging {
            anyhow::ensure!(
                offset * if mlx { EXPERTS } else { 1 } == arena.arena.len(),
                "专家权重与共享缓冲区的形状有差异"
            );
        }
        Ok(Self {
            router,
            shared_gate,
            experts,
            shards,
            routed: routed_shards,
            mtp,
            mlx,
            staging: staging.cloned(),
            host,
        })
    }

    pub(super) fn place(&mut self, gpu: &Gpu, staging: Option<&Rc<Staging>>) -> Result<()> {
        // 仅在整个批次完成后更改地址。共享专家始终保留原地址和最后一项表记录。
        debug_assert!(self.mlx && !self.mtp && self.host.len() == 9);
        let mut table = vec![[[0u64; 3]; 3]; EXPERTS];
        let mut mapped = Vec::new();
        let mut offset = 0;
        for (field, source) in self.host.iter().enumerate() {
            let size = source.data().len() / EXPERTS;
            let (base, stride) = if let Some(staging) = staging {
                (
                    staging.arena.gpu_address() + offset as u64,
                    staging.arena.len() / EXPERTS,
                )
            } else {
                let buffer = source.bind(gpu)?;
                let base = buffer.gpu_address();
                mapped.push(buffer);
                (base, size)
            };
            for (id, entry) in table.iter_mut().enumerate() {
                entry[field / 3][field % 3] = base + (id * stride) as u64;
            }
            offset += size;
        }
        debug_assert_eq!(offset * EXPERTS, routed_bytes(true));
        self.experts.write(&table);
        self.routed = mapped;
        self.staging = staging.cloned();
        Ok(())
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
        let grouped = !self.mtp && (self.mlx || rows >= 8);
        let short = grouped && self.mlx && rows <= 8;
        let single = short && rows == 1;
        let (kernels, tile_cols, group_threads) = match (self.mlx, grouped) {
            (false, false) => (["moe_gate_up", "moe_down"], [8, 8], 256),
            (false, true) => (["moe_group_gate_up", "moe_group_down"], [16, 32], 32),
            (true, false) => (["moe_affine_gate_up", "moe_affine_down"], [8, 8], 256),
            (true, true) if single => (
                ["moe_affine_single_gate_up", "moe_affine_single_down"],
                [8, 16],
                128,
            ),
            (true, true) if short => (
                ["moe_affine_short_gate_up", "moe_affine_short_down"],
                [8, 16],
                128,
            ),
            (true, true) => (
                ["moe_affine_group_gate_up", "moe_affine_group_down"],
                [16, 32],
                32,
            ),
        };
        let gate_blocks = EXPERT_WIDTH / tile_cols[0];
        let down_blocks = HIDDEN / tile_cols[1];
        let shared_tiles = rows.div_ceil(TILE_ROWS);
        self.router.encode(enc, input, &scratch.logits, rows);
        enc.dispatch(
            "moe_route",
            &[
                &scratch.logits,
                &self.shared_gate,
                input,
                &scratch.route_indices,
                &scratch.route_weights,
                &scratch.shared_weights,
                &scratch.dispatch,
            ],
            &[
                self.mlx as u32,
                gate_blocks as u32,
                down_blocks as u32,
                shared_tiles as u32,
            ],
            [rows, 1, 1],
            32,
        );

        let mut gpu_time = 0.0;
        if let Some(staging) = &self.staging {
            gpu_time += enc.synchronize()?;
            staging.gather(
                &self.host,
                &scratch.route_indices.read::<u32>(rows * TOP_K),
                self.mlx,
            );
            enc.use_resource(&staging.arena, false);
        }
        for shard in self.shards.iter().chain(&self.routed) {
            enc.use_resource(shard, false);
        }
        if grouped && !single {
            enc.dispatch(
                "moe_group",
                &[&scratch.route_indices, &scratch.dispatch, &scratch.tiles],
                &[(rows * TOP_K) as u32],
                [EXPERTS, 1, 1],
                32,
            );
        }
        for (name, x, y, blocks, indirect_offset) in [
            (kernels[0], input, &scratch.hidden, gate_blocks, 16),
            (
                kernels[1],
                &scratch.hidden,
                &scratch.projected,
                down_blocks,
                32,
            ),
        ] {
            if single {
                enc.dispatch(
                    name,
                    &[&self.experts, &scratch.route_indices, x, y],
                    &[],
                    [blocks, SLOTS, 1],
                    group_threads,
                );
            } else if grouped {
                enc.dispatch_indirect(
                    name,
                    &[&self.experts, &scratch.dispatch, &scratch.tiles, x, y],
                    &[rows as u32],
                    &scratch.dispatch.slice(indirect_offset),
                    group_threads,
                );
            } else {
                enc.dispatch(
                    name,
                    &[&self.experts, &scratch.route_indices, x, y],
                    &[self.mtp as u32],
                    [blocks, SLOTS, rows],
                    group_threads,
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
