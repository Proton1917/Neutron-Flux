use crate::KvFormat;
use crate::device::{Buffer, Encoder, Gpu};
use anyhow::{Result, ensure};
use std::{cell::Cell, rc::Rc};

#[cfg(test)]
mod tests;

const ATTENTION_HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 256;
const INDEX_HEADS: usize = 4;
const INDEX_DIM: usize = 128;
const GROUP_TOKENS: usize = 4;
const GROUP_BUDGET: usize = 512;
pub(crate) const PAGE_TOKENS: usize = 2048;
const HISTORY_TOKENS: usize = 12;
const SIMDGROUP_SIZE: usize = 32;
const SIMDGROUPS_PER_TILE: usize = 8;
const TILE_THREADS: usize = SIMDGROUP_SIZE * SIMDGROUPS_PER_TILE;
const SCORE_TILE_ROWS: usize = 64;
const SPLIT_ROWS: usize = 8;
const SPLIT_TOKENS: usize = 64;
const PARTIAL_STRIDE: usize = 260;
const MAX_ATTENDED: usize = GROUP_BUDGET * GROUP_TOKENS + GROUP_TOKENS - 1;
const ATTENTION_PITCH: usize = MAX_ATTENDED.next_multiple_of(32);
const MAX_SPLITS: usize = MAX_ATTENDED.div_ceil(SPLIT_TOKENS);
const INDEX_BYTES_PER_GROUP: usize = INDEX_DIM * size_of::<u16>();
const HISTORY_BYTES: usize = HISTORY_TOKENS * INDEX_DIM * size_of::<f32>();

#[derive(Clone)]
pub(super) struct Positions {
    table: Buffer,
    end: u32,
    delta: u32,
}

impl Positions {
    pub(super) fn new(gpu: &Gpu, images: &[flux_models::vision::Image]) -> Result<Self> {
        let (triples, delta) = flux_models::vision::positions(images)?;
        let end = u32::try_from(triples.len())?;
        let table = gpu.alloc(size_of_val(triples.as_slice()))?;
        table.write(&triples);
        Ok(Self { table, end, delta })
    }
}

#[derive(Clone)]
pub(crate) struct AttentionState {
    pub(super) positions: Option<Positions>,
    context: usize,
    format: KvFormat,
    len: usize,
    pages: Vec<Rc<Buffer>>,
    page_table: Buffer,
    history: Rc<Buffer>,
    history_start: usize,
}

pub(crate) struct AttentionScratch {
    rows: usize,
    group_capacity: usize,
    pub(super) fused_prefill: bool,
    reported_prefill: Cell<bool>,
    query: Buffer,
    index_query: Buffer,
    scores: Buffer,
    selected: Buffer,
    partial: Buffer,
}

impl AttentionScratch {
    pub(crate) fn new(gpu: &Gpu, rows: usize, context: usize) -> Result<Self> {
        Self::with_prefill(gpu, rows, context, gpu.fused_prefill)
    }

    fn with_prefill(gpu: &Gpu, rows: usize, context: usize, fused_prefill: bool) -> Result<Self> {
        ensure!((1..=context).contains(&rows), "无效的注意力分块长度");
        ensure!(!fused_prefill || gpu.fused_prefill, "缺少融合预填充管线");
        let group_capacity = context / GROUP_TOKENS;
        let padded = rows.next_multiple_of(8);
        let score_rows = padded.min(SCORE_TILE_ROWS);
        let score_elements = if group_capacity > GROUP_BUDGET {
            score_rows * group_capacity
        } else {
            1
        };
        // 短批次始终保留分片归约空间。基线预填充还要暂存一块注意力分数。
        let split = rows.min(SPLIT_ROWS) * MAX_SPLITS * PARTIAL_STRIDE;
        // 融合路径先完成全部选组，打分和短批次归约可依次使用同一段内存。
        let (partial, scores) = if fused_prefill {
            let shared =
                gpu.alloc((split * ATTENTION_HEADS).max(score_elements) * size_of::<u32>())?;
            (shared.clone(), shared)
        } else {
            let partial = split.max(score_rows * ATTENTION_PITCH) * ATTENTION_HEADS;
            (
                gpu.alloc(partial * size_of::<f32>())?,
                gpu.alloc(score_elements * size_of::<u32>())?,
            )
        };
        Ok(Self {
            rows,
            fused_prefill,
            reported_prefill: Cell::new(false),
            group_capacity,
            query: gpu.alloc(rows * ATTENTION_HEADS * HEAD_DIM * size_of::<f32>())?,
            index_query: gpu.alloc(padded * INDEX_HEADS * INDEX_DIM * size_of::<f32>())?,
            scores,
            selected: gpu.alloc(rows * GROUP_BUDGET * size_of::<u32>())?,
            partial,
        })
    }

    pub(crate) fn selected_groups(&self, row: usize, visible: usize) -> Vec<u32> {
        let complete = visible / GROUP_TOKENS;
        if complete <= GROUP_BUDGET {
            return (0..complete as u32).collect();
        }
        self.selected
            .slice(row * GROUP_BUDGET * size_of::<u32>())
            .read(GROUP_BUDGET)
    }
}

impl AttentionState {
    pub(super) const BASE_BYTES: usize = HISTORY_BYTES + size_of::<u64>();

    pub(super) fn private_bytes(&self) -> usize {
        self.history.len() + self.page_table.len()
    }

    pub(crate) fn new(gpu: &Gpu, context: usize, format: KvFormat) -> Result<Self> {
        Ok(Self {
            context,
            format,
            positions: None,
            len: 0,
            pages: Vec::new(),
            page_table: gpu.alloc(size_of::<u64>())?,
            history: Rc::new(gpu.alloc(HISTORY_BYTES)?),
            history_start: 0,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn truncate(&mut self, len: usize) -> Result<()> {
        ensure!(len <= self.len, "注意力截断位置超过缓存长度");
        let group_start = len / GROUP_TOKENS * GROUP_TOKENS;
        ensure!(
            len.is_multiple_of(GROUP_TOKENS) || group_start >= self.history_start,
            "截断位置的 QSA 尾组已超出保留范围"
        );
        self.pages.truncate(len.div_ceil(PAGE_TOKENS));
        self.history_start = self.history_start.min(len);
        self.len = len;
        Ok(())
    }

    pub(crate) fn prepare(&mut self, gpu: &Gpu, pos: usize, count: usize) -> Result<()> {
        ensure!(pos == self.len, "注意力追加位置须等于缓存长度");
        ensure!(
            count > 0 && count <= self.context - pos,
            "注意力追加超出上下文长度"
        );
        let end = pos + count;
        let page_count = end.div_ceil(PAGE_TOKENS);
        let page_slot = pos % PAGE_TOKENS;
        let copy_last_page = page_slot != 0 && Rc::strong_count(&self.pages[pos / PAGE_TOKENS]) > 1;
        let history = if Rc::strong_count(&self.history) > 1 {
            let copy = gpu.alloc(HISTORY_BYTES)?;
            copy.copy_from(&self.history, HISTORY_BYTES);
            Some(Rc::new(copy))
        } else {
            None
        };
        if copy_last_page || self.pages.len() < page_count {
            let mut pages = self.pages.clone();
            if copy_last_page {
                let page = gpu.alloc(self.page_bytes())?;
                let prior = &pages[pos / PAGE_TOKENS];
                page.copy_from(prior, page_slot * self.kv_row_bytes());
                let index_prefix = page_slot / GROUP_TOKENS * INDEX_BYTES_PER_GROUP;
                if index_prefix != 0 {
                    let offset = PAGE_TOKENS * self.kv_row_bytes();
                    page.slice(offset)
                        .copy_from(&prior.slice(offset), index_prefix);
                }
                pages[pos / PAGE_TOKENS] = Rc::new(page);
            }
            while pages.len() < page_count {
                pages.push(Rc::new(gpu.alloc(self.page_bytes())?));
            }
            let addresses: Vec<_> = pages.iter().map(|page| page.gpu_address()).collect();
            let table = gpu.alloc(addresses.len() * size_of::<u64>())?;
            table.write(&addresses);
            self.pages = pages;
            self.page_table = table;
        }
        if let Some(history) = history {
            self.history = history;
        }
        self.history_start = self.history_start.max(end.saturating_sub(HISTORY_TOKENS));
        self.len = end;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &self,
        enc: &Encoder<'_>,
        scratch: &AttentionScratch,
        pos: usize,
        count: usize,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        index: &Buffer,
        q_norm: &Buffer,
        k_norm: &Buffer,
        index_q_norm: &Buffer,
        index_k_norm: &Buffer,
        output: Option<&Buffer>,
    ) {
        debug_assert_eq!(pos + count, self.len);
        debug_assert!(count <= scratch.rows && self.len / GROUP_TOKENS <= scratch.group_capacity);
        let quantized = u32::from(self.format == KvFormat::Int8);
        let (coordinates, end, delta) = self
            .positions
            .as_ref()
            .map_or((&self.page_table, 0, 0), |p| (&p.table, p.end, p.delta));
        let append = [
            pos as u32,
            quantized,
            u32::from(output.is_none()),
            end,
            delta,
        ];
        for (page_index, page) in self.pages.iter().enumerate() {
            if output.is_none() && page_index < pos / PAGE_TOKENS {
                continue;
            }
            enc.use_resource(page, page_index >= pos / PAGE_TOKENS);
        }
        enc.dispatch(
            "attention_prepare",
            &[
                q,
                k,
                v,
                index,
                q_norm,
                k_norm,
                index_q_norm,
                &self.page_table,
                &scratch.query,
                &scratch.index_query,
                coordinates,
            ],
            &append,
            [count, 1, 1],
            TILE_THREADS,
        );
        let new_groups = self.len / GROUP_TOKENS - pos / GROUP_TOKENS;
        if new_groups != 0 {
            enc.dispatch(
                "attention_compress",
                &[
                    index,
                    &self.history,
                    index_k_norm,
                    &self.page_table,
                    coordinates,
                ],
                &append,
                [new_groups, 1, 1],
                SIMDGROUP_SIZE,
            );
        }
        let tail_rows = count.min(HISTORY_TOKENS);
        enc.dispatch(
            "attention_index_tail",
            &[index, &self.history],
            &[(count - tail_rows) as u32, pos as u32],
            [tail_rows, 1, 1],
            SIMDGROUP_SIZE,
        );

        let Some(output) = output else { return };
        let fused = scratch.fused_prefill && count > SPLIT_ROWS;
        let max_groups = self.len / GROUP_TOKENS;
        let tile_rows = if fused && max_groups > GROUP_BUDGET {
            // attention_index_qk 按四行写入，尾块需要有对齐空间。
            (scratch.scores.len() / size_of::<u32>() / max_groups) / 4 * 4
        } else {
            SCORE_TILE_ROWS
        };
        for first_row in (0..count).step_by(tile_rows) {
            let rows = (count - first_row).min(tile_rows);
            let visible = pos + first_row + rows;
            let groups = visible / GROUP_TOKENS;
            let attended = groups.min(GROUP_BUDGET) * GROUP_TOKENS + visible % GROUP_TOKENS;
            let part_size = if count <= SPLIT_ROWS {
                SPLIT_TOKENS
            } else {
                MAX_ATTENDED
            };
            // 窗口内较早的行可见 2048 至 2051 个 token，按整个窗口的最大值分配分片。
            let parts = (if visible >= MAX_ATTENDED {
                MAX_ATTENDED
            } else {
                attended
            })
            .div_ceil(part_size);
            let tile = [
                pos as u32,
                first_row as u32,
                groups as u32,
                parts as u32,
                part_size as u32,
                quantized,
            ];
            if groups > GROUP_BUDGET {
                let (kernel, grid, threads) = if rows > SPLIT_ROWS {
                    (
                        "attention_index_qk",
                        [rows.div_ceil(4), groups.div_ceil(128), 1],
                        128,
                    )
                } else {
                    (
                        "attention_index_score",
                        [groups.div_ceil(SIMDGROUPS_PER_TILE), rows, 1],
                        TILE_THREADS,
                    )
                };
                enc.dispatch(
                    kernel,
                    &[&scratch.index_query, &self.page_table, &scratch.scores],
                    &tile,
                    grid,
                    threads,
                );
                enc.dispatch(
                    "attention_index_topk",
                    &[&scratch.scores, &scratch.selected],
                    &tile,
                    [rows, 1, 1],
                    TILE_THREADS,
                );
            }
            // 选组按整批行号写入，等所有索引块完成后再统一调度融合内核。
            if fused {
                continue;
            }
            if count > SPLIT_ROWS {
                let (score, value) = match self.format {
                    KvFormat::Bf16 => ("sparse_score_bf16", "sparse_value_bf16"),
                    KvFormat::Int8 | KvFormat::Fp8 => ("sparse_score_int8", "sparse_value_int8"),
                };
                enc.dispatch(
                    score,
                    &[
                        &scratch.query,
                        &self.page_table,
                        &scratch.selected,
                        &scratch.partial,
                    ],
                    &tile,
                    [visible.min(MAX_ATTENDED).div_ceil(32), KV_HEADS, rows],
                    SIMDGROUP_SIZE,
                );
                enc.dispatch(
                    "sparse_softmax",
                    &[&scratch.partial],
                    &tile,
                    [ATTENTION_HEADS, rows, 1],
                    SIMDGROUP_SIZE,
                );
                enc.dispatch(
                    value,
                    &[
                        &scratch.partial,
                        &self.page_table,
                        &scratch.selected,
                        q,
                        output,
                    ],
                    &tile,
                    [HEAD_DIM / 64, KV_HEADS, rows],
                    SIMDGROUP_SIZE,
                );
                continue;
            }
            let kernel = match self.format {
                KvFormat::Bf16 => "attention_apply_gqa_bf16",
                KvFormat::Int8 | KvFormat::Fp8 => "attention_apply_gqa_int8",
            };
            enc.dispatch(
                kernel,
                &[
                    &scratch.query,
                    q,
                    &self.page_table,
                    &scratch.selected,
                    &scratch.partial,
                    output,
                ],
                &tile,
                [KV_HEADS, rows, parts],
                TILE_THREADS,
            );
            if parts > 1 {
                enc.dispatch(
                    "attention_finish",
                    &[q, &scratch.partial, output],
                    &tile,
                    [ATTENTION_HEADS, rows, 1],
                    SIMDGROUP_SIZE,
                );
            }
        }
        if fused {
            let kernel = match self.format {
                KvFormat::Bf16 => "sparse_prefill_bf16",
                KvFormat::Int8 | KvFormat::Fp8 => "sparse_prefill_int8",
            };
            enc.dispatch(
                kernel,
                &[
                    &scratch.query,
                    &self.page_table,
                    &scratch.selected,
                    q,
                    output,
                ],
                &[pos as u32],
                [KV_HEADS, count, 1],
                TILE_THREADS,
            );
            if !scratch.reported_prefill.replace(true) {
                eprintln!("nflux:metal-prefill fused");
            }
        }
    }

    pub(crate) fn cached_kv(&self, position: usize) -> (Vec<f32>, Vec<f32>) {
        assert!(position < self.len);
        let row_size = self.kv_row_bytes();
        let row = self.pages[position / PAGE_TOKENS].slice(position % PAGE_TOKENS * row_size);
        let elements = 2 * KV_HEADS * HEAD_DIM;
        let mut values = match self.format {
            KvFormat::Bf16 => read_bf16(&row, elements),
            KvFormat::Int8 | KvFormat::Fp8 => {
                let scales = row.slice(elements).read::<f32>(2 * KV_HEADS);
                row.read::<i8>(elements)
                    .into_iter()
                    .enumerate()
                    .map(|(index, value)| f32::from(value) * scales[index / HEAD_DIM])
                    .collect()
            }
        };
        let value = values.split_off(KV_HEADS * HEAD_DIM);
        (values, value)
    }

    pub(crate) fn cached_index_key(&self, group: usize) -> Vec<f32> {
        assert!(group < self.len / GROUP_TOKENS);
        let groups_per_page = PAGE_TOKENS / GROUP_TOKENS;
        let offset =
            PAGE_TOKENS * self.kv_row_bytes() + group % groups_per_page * INDEX_BYTES_PER_GROUP;
        let row = self.pages[group / groups_per_page].slice(offset);
        read_bf16(&row, INDEX_DIM)
    }

    fn kv_row_bytes(&self) -> usize {
        kv_row_bytes(self.format)
    }

    fn page_bytes(&self) -> usize {
        page_bytes(self.format)
    }
}

fn kv_row_bytes(format: KvFormat) -> usize {
    match format {
        KvFormat::Bf16 => 2 * KV_HEADS * HEAD_DIM * size_of::<u16>(),
        KvFormat::Int8 | KvFormat::Fp8 => 2 * KV_HEADS * (HEAD_DIM + size_of::<f32>()),
    }
}

pub(super) fn page_bytes(format: KvFormat) -> usize {
    PAGE_TOKENS * kv_row_bytes(format) + PAGE_TOKENS / GROUP_TOKENS * INDEX_BYTES_PER_GROUP
}

fn read_bf16(buffer: &Buffer, len: usize) -> Vec<f32> {
    buffer
        .read::<u16>(len)
        .into_iter()
        .map(|value| f32::from_bits(u32::from(value) << 16))
        .collect()
}
