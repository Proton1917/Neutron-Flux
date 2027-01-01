use bytemuck::{Pod, Zeroable};

use crate::device::{Buffer, Encoder};

pub(crate) const TOPK_MAX: usize = 64;
pub(crate) const TOPK_TILE: usize = 512;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct TopEntry {
    pub(crate) score: f32,
    pub(crate) token: u32,
}

#[test]
#[ignore = "需要 Apple Silicon 和 Metal"]
fn top_k_breaks_ties_across_tiles_and_masks_tail() -> anyhow::Result<()> {
    use crate::device::Gpu;
    let gpu = Gpu::new()?;
    let n = TOPK_TILE + 5;
    let mut values = vec![-1.0f32; 2 * n];
    // 第一行跨块并列，第二行按编号递增。两行都屏蔽完整块和尾块中的一个高分。
    for id in [1, 17, 33, 511, 512, 516] {
        values[id] = 3.0;
    }
    for (i, value) in values[n..].iter_mut().enumerate() {
        *value = i as f32;
    }
    let logits = gpu.alloc(size_of_val(values.as_slice()))?;
    logits.write(&values);
    let tiles = gpu.alloc(4 * TOPK_MAX * size_of::<TopEntry>())?;
    let out = gpu.alloc(2 * TOPK_MAX * size_of::<TopEntry>())?;
    for k in [1, 20, TOPK_MAX] {
        let enc = gpu.encoder()?;
        enc.top_k(&logits, &tiles, &out, 2, n, k, [1, 516]);
        enc.finish()?;
        let got = out.read::<TopEntry>(2 * k);
        for (row, logits) in values.chunks_exact(n).enumerate() {
            let mut ids: Vec<_> = (0..n).filter(|&i| i != 1 && i != 516).collect();
            ids.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
            for (v, id) in got[row * k..(row + 1) * k].iter().zip(ids) {
                assert_eq!(v.token as usize, id);
                assert_eq!(v.score, logits[id]);
            }
        }
    }
    Ok(())
}

#[derive(Clone)]
pub(crate) struct Matrix {
    pub(crate) weight: Buffer,
    pub(crate) affine: Option<Affine>,
    pub(crate) outputs: usize,
    pub(crate) inputs: usize,
}

#[derive(Clone)]
pub(crate) struct Affine {
    pub(crate) scale: Buffer,
    pub(crate) bias: Buffer,
    pub(crate) bits: usize,
    pub(crate) group: usize,
    pub(crate) fp16: bool,
}

impl Matrix {
    pub(crate) fn affine4_64(&self) -> Option<&Affine> {
        self.affine
            .as_ref()
            .filter(|a| !a.fp16 && a.bits == 4 && a.group == 64)
    }

    pub(crate) fn mpp_coefficients(&self, tile: usize) -> Option<&Affine> {
        self.affine4_64()
            .filter(|_| cfg!(metal4) && self.outputs.is_multiple_of(tile))
    }

    pub(crate) fn draft_token(&self, enc: &Encoder<'_>, x: &Buffer, out: &Buffer) {
        if let Some(a) = self.affine4_64() {
            enc.dispatch(
                "affine4_one",
                &[&self.weight, &a.scale, &a.bias, x, out],
                &[self.inputs as u32, self.outputs as u32, 1, 64],
                [1, self.outputs / 2, 1],
                32,
            );
        } else {
            self.encode(enc, x, out, 1);
        }
    }

    pub(crate) fn encode(&self, enc: &Encoder<'_>, x: &Buffer, out: &Buffer, rows: usize) {
        let Some(affine) = self.affine.as_ref() else {
            return enc.linear(&self.weight, x, out, rows, self.outputs, self.inputs);
        };
        debug_assert!(x.len() >= rows * self.inputs * 4 && out.len() >= rows * self.outputs * 4);
        let tile = if self.outputs <= 256 || rows < 64 {
            32
        } else {
            64
        };
        let bulk = if self.outputs.is_multiple_of(32) {
            rows / tile * tile
        } else {
            0
        };
        let mpp = if tile == 64 {
            "affine4_mpp64"
        } else {
            "affine4_mpp32"
        };
        if bulk > 0 && self.mpp_coefficients(tile).is_some() && enc.has_pipeline(mpp) {
            enc.dispatch(
                mpp,
                &[&self.weight, &affine.scale, &affine.bias, x, out],
                &[self.outputs as u32, self.inputs as u32, bulk as u32],
                [self.outputs / tile, bulk / tile, 1],
                tile * 2,
            );
        } else if bulk > 0 {
            let kernel = match (affine.bits, tile, affine.fp16) {
                (4, 64, false) => "affine4_mm64",
                (4, _, false) => "affine4_mm32",
                (_, 64, false) => "affine8_mm64",
                (_, _, false) => "affine8_mm32",
                (4, 64, true) => "affine4_mm64_f16",
                (4, _, true) => "affine4_mm32_f16",
                (_, 64, true) => "affine8_mm64_f16",
                (_, _, true) => "affine8_mm32_f16",
            };
            enc.dispatch(
                kernel,
                &[&self.weight, &affine.scale, &affine.bias, x, out],
                &[self.outputs as u32, self.inputs as u32, affine.group as u32],
                [self.outputs / 32, bulk / tile, 1],
                tile * 2,
            );
        }
        if bulk == rows {
            return;
        }
        let rows = rows - bulk;
        let x = x.slice(bulk * self.inputs * 4);
        let out = out.slice(bulk * self.outputs * 4);
        let params = [
            self.inputs as u32,
            self.outputs as u32,
            rows as u32,
            affine.group as u32,
        ];
        let buffers = [&self.weight, &affine.scale, &affine.bias, &x, &out];
        let wide = affine.bits == 8;
        let grouped_bf16 = !affine.fp16 && affine.group == 64;
        if grouped_bf16 && !wide && self.outputs <= 4 {
            let (kernel, groups) = if self.outputs == 4 && rows >= 32 {
                ("affine4_injection_four", 1)
            } else {
                ("affine4_injection", self.outputs)
            };
            enc.dispatch(kernel, &buffers, &params, [groups, rows, 1], 256);
        } else if grouped_bf16
            && !wide
            && rows <= 8
            && self.outputs <= 256
            && self.outputs.is_multiple_of(2)
            && self.inputs >= 1024
        {
            let width = rows.min(4);
            let kernels = [
                "affine4_one_split",
                "affine4_two_split",
                "affine4_three_split",
                "affine4_four_split",
            ];
            enc.dispatch(
                kernels[width - 1],
                &buffers,
                &params,
                [rows.div_ceil(width), self.outputs / 2, 1],
                128,
            );
        } else if grouped_bf16
            && !wide
            && rows <= 8
            && self.inputs >= 1024
            && (512..=8192).contains(&self.outputs)
            && self.outputs.is_multiple_of(4)
        {
            // 保留单步的输入分区和归约顺序。超过五行时分成两组以控制寄存器占用。
            let (kernel, columns, groups) = match rows {
                1 => ("affine4_one", 2, 1),
                2 => ("affine4_two", 4, 1),
                3 | 6 => ("affine4_three", 4, rows / 3),
                5 => ("affine4_five", 2, 1),
                _ => ("affine4_four", 2, rows.div_ceil(4)),
            };
            enc.dispatch(
                kernel,
                &buffers,
                &params,
                [groups, self.outputs / columns, 1],
                32,
            );
        } else if grouped_bf16 && wide && self.outputs.is_multiple_of(8) {
            enc.dispatch(
                "affine8_narrow",
                &buffers,
                &params,
                [self.outputs / 8, rows.div_ceil(8), 1],
                256,
            );
        } else if grouped_bf16 && !wide && self.outputs.is_multiple_of(16) {
            let (kernel, cols, threads) = match (self.outputs, self.inputs) {
                (..=256, _) => ("affine4_narrow", 8, 256),
                (16384.., _) => ("affine4_long", 16, 32),
                (_, ..=512) => ("affine4_short", 16, 64),
                _ => ("affine4_wide_k", 16, 256),
            };
            enc.dispatch(
                kernel,
                &buffers,
                &params,
                [self.outputs / cols, rows.div_ceil(8), 1],
                threads,
            );
        } else if rows < 4 || !self.outputs.is_multiple_of(32) {
            enc.dispatch(
                match (wide, affine.fp16) {
                    (false, false) => "affine4_mv",
                    (true, false) => "affine8_mv",
                    (false, true) => "affine4_mv_f16",
                    (true, true) => "affine8_mv_f16",
                },
                &buffers,
                &params,
                [self.outputs.div_ceil(16), rows, 1],
                128,
            );
        } else {
            enc.dispatch(
                match (wide, affine.fp16) {
                    (false, false) => "affine4_verify",
                    (true, false) => "affine8_verify",
                    (false, true) => "affine4_verify_f16",
                    (true, true) => "affine8_verify_f16",
                },
                &buffers,
                &params,
                [self.outputs / 32, rows.div_ceil(8), 1],
                32,
            );
        }
    }
}

impl Encoder<'_> {
    pub(crate) fn greedy(
        &self,
        logits: &Buffer,
        top: &Buffer,
        winners: &Buffer,
        rows: usize,
        vocabulary: usize,
        mask: [u32; 2],
    ) {
        let blocks = vocabulary.div_ceil(2048);
        self.dispatch(
            "greedy_tiles",
            &[logits, top],
            &[vocabulary as u32, blocks as u32, mask[0], mask[1]],
            [blocks, rows, 1],
            256,
        );
        self.dispatch(
            "greedy_tokens",
            &[top, winners],
            &[blocks as u32],
            [rows, 1, 1],
            32,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn top_k(
        &self,
        logits: &Buffer,
        tiles: &Buffer,
        out: &Buffer,
        rows: usize,
        vocabulary: usize,
        k: usize,
        mask: [u32; 2],
    ) {
        debug_assert!((1..=TOPK_MAX).contains(&k));
        let blocks = vocabulary.div_ceil(TOPK_TILE);
        debug_assert!(blocks <= 1024);
        let params = [vocabulary as u32, blocks as u32, k as u32, mask[0], mask[1]];
        self.dispatch(
            "topk_tiles",
            &[logits, tiles],
            &params,
            [blocks, rows, 1],
            32,
        );
        self.dispatch("topk_merge", &[tiles, out], &params, [rows, 1, 1], 256);
    }

    pub(crate) fn linear(
        &self,
        weight: &Buffer,
        x: &Buffer,
        out: &Buffer,
        rows: usize,
        outputs: usize,
        inputs: usize,
    ) {
        debug_assert!(weight.len() >= inputs * outputs * 2);
        debug_assert!(x.len() >= rows * inputs * 4);
        debug_assert!(out.len() >= rows * outputs * 4);
        debug_assert!(inputs.is_multiple_of(64));
        let shape = [outputs as u32, inputs as u32];
        if rows == 1 {
            self.dispatch(
                "bf16_mv",
                &[weight, x, out],
                &shape,
                [outputs.div_ceil(4), 1, 1],
                128,
            );
            return;
        }
        let mut bulk = if outputs.is_multiple_of(32) {
            rows / 64 * 64
        } else {
            0
        };
        if bulk > 0 {
            self.dispatch(
                "bf16_mm",
                &[weight, x, out],
                &shape,
                [outputs / 32, bulk / 64, 1],
                128,
            );
        }
        if outputs.is_multiple_of(32) && rows - bulk >= 8 {
            let blocks = (rows - bulk) / 8;
            self.dispatch(
                "bf16_eight",
                &[
                    weight,
                    &x.slice(bulk * inputs * 4),
                    &out.slice(bulk * outputs * 4),
                ],
                &shape,
                [outputs / 16, blocks, 1],
                64,
            );
            bulk += blocks * 8;
        }
        if bulk < rows {
            self.dispatch(
                "bf16_block",
                &[weight, x, out],
                &[shape[0], shape[1], bulk as u32, rows as u32],
                [outputs.div_ceil(4), (rows - bulk).div_ceil(8), 1],
                128,
            );
        }
    }
}
