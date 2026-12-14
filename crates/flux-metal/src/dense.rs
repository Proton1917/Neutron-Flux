use crate::device::{Buffer, Encoder};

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
}

impl Matrix {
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
        if bulk > 0 {
            let kernel = match (affine.bits, tile) {
                (4, 64) => "affine4_mm64",
                (4, _) => "affine4_mm32",
                (_, 64) => "affine8_mm64",
                _ => "affine8_mm32",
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
        if !wide && affine.group == 64 && self.outputs <= 4 {
            enc.dispatch(
                "affine4_injection",
                &buffers,
                &params,
                [self.outputs, rows, 1],
                256,
            );
        } else if wide
            && affine.group == 64
            && self.outputs.is_multiple_of(8)
            && self.outputs <= 256
            && rows >= 2
        {
            enc.dispatch(
                "affine8_narrow",
                &buffers,
                &params,
                [self.outputs / 8, rows.div_ceil(8), 1],
                256,
            );
        } else if !wide
            && affine.group == 64
            && self.outputs.is_multiple_of(16)
            && (rows >= 2 || self.outputs <= 256 && self.inputs >= 2048)
        {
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
                if wide { "affine8_mv" } else { "affine4_mv" },
                &buffers,
                &params,
                [self.outputs.div_ceil(16), rows, 1],
                128,
            );
        } else {
            enc.dispatch(
                if wide {
                    "affine8_verify"
                } else {
                    "affine4_verify"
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
        debug_assert!(inputs.is_multiple_of(128));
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
                [outputs.div_ceil(128), blocks, 1],
                128,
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
