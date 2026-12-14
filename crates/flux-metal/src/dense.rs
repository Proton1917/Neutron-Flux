use crate::device::{Buffer, Encoder};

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
        let mut bulk = if outputs.is_multiple_of(64) {
            rows / 64 * 64
        } else {
            0
        };
        if bulk > 0 {
            self.dispatch(
                "bf16_mm",
                &[weight, x, out],
                &shape,
                [outputs / 64, bulk / 64, 1],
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
