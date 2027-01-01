//! Device-independent diagnostics for model tests. The caller owns the
//! accuracy threshold for its reference, precision and execution path.
use anyhow::{Result, ensure};

#[derive(Debug, Default)]
pub struct Comparison {
    pub matching_top1: usize,
    pub first_mismatch: Option<usize>,
    pub max_abs: f64,
    pub max_relative_l2: f64,
}

pub fn compare<'a>(
    actual: &[Vec<f32>],
    expected: impl ExactSizeIterator<Item = &'a [f32]>,
) -> Result<Comparison> {
    ensure!(
        !actual.is_empty() && actual.len() == expected.len(),
        "logits 行数不符，实际 {}，参考 {}",
        actual.len(),
        expected.len()
    );
    let width = actual[0].len();
    let mut report = Comparison::default();
    for (row, (got, reference)) in actual.iter().zip(expected).enumerate() {
        ensure!(
            width > 0 && got.len() == width && reference.len() == width,
            "第 {row} 行词表宽度不符，实际 {}，参考 {}，首行 {width}",
            got.len(),
            reference.len()
        );
        let (mut observed, mut target) = (0, 0);
        let (mut error, mut norm) = (0., 0.);
        for (col, (&a, &b)) in got.iter().zip(reference).enumerate() {
            ensure!(
                a.is_finite() && b.is_finite(),
                "第 {row} 行第 {col} 列出现非有限值，实际 {a}，参考 {b}"
            );
            if a > got[observed] {
                observed = col;
            }
            if b > reference[target] {
                target = col;
            }
            let delta = f64::from(a) - f64::from(b);
            report.max_abs = report.max_abs.max(delta.abs());
            error += delta * delta;
            norm += f64::from(b).powi(2);
        }
        if observed == target {
            report.matching_top1 += 1;
        } else {
            report.first_mismatch.get_or_insert(row);
        }
        ensure!(
            norm > 0. || error == 0.,
            "第 {row} 行参考范数为零，实际输出非零"
        );
        if norm > 0. {
            report.max_relative_l2 = report.max_relative_l2.max((error / norm).sqrt());
        }
    }
    Ok(report)
}

#[test]
fn catches_truncated_rows_and_invalid_values() {
    let rows = [vec![1., 2.], vec![3., 4.]];
    let reference = || rows.iter().map(Vec::as_slice);
    assert!(compare(&rows[..1], reference()).is_err());
    assert!(compare(&rows, [1., 2.].chunks_exact(2)).is_err());
    assert!(compare(&rows, [1., 2., 3., 4., 5., 6.].chunks_exact(3)).is_err());
    assert!(compare(&[vec![1., 2.], vec![3.]], reference()).is_err());
    assert!(compare(&[vec![1., 2.], vec![f32::NAN, 1.]], reference()).is_err());
    assert!(compare(&rows, [1., 2., f32::INFINITY, 4.].chunks_exact(2)).is_err());
    assert!(compare(&rows, [0.; 4].chunks_exact(2)).is_err());
    assert!(compare(&[], std::iter::empty()).is_err());
}

#[test]
fn reports_top1_and_worst_row_without_averaging_it_away() -> Result<()> {
    let rows = [vec![0., 0.], vec![4., 3.], vec![3., 3.]];
    let reference = [0., 0., 3., 4., 3., 2.];
    let result = compare(&rows, reference.chunks_exact(2))?;
    assert_eq!(result.matching_top1, 2);
    assert_eq!(result.first_mismatch, Some(1));
    assert_eq!(result.max_abs, 1.);
    assert!((result.max_relative_l2 - (2.0_f64 / 25.).sqrt()).abs() < 1e-12);
    Ok(())
}
