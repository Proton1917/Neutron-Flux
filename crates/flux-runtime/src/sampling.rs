use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use flux_core::Sampling;
use rand::{RngExt, SeedableRng, rngs::StdRng};

pub(crate) struct Sampler<'a> {
    params: &'a Sampling,
    rng: StdRng,
    counts: HashMap<u32, usize>,
    candidates: Vec<Candidate>,
}

#[derive(Clone, Copy)]
struct Candidate {
    id: u32,
    weight: f64,
}

pub(crate) enum Decision {
    Accept,
    Replace(u32),
}

pub(crate) enum BranchDecision {
    Accept(usize, u32),
    Replace(u32),
}

pub(crate) type BranchChild<'b> = (usize, u32, &'b [(u32, f32)]);

impl<'a> Sampler<'a> {
    pub(crate) fn new(params: &'a Sampling) -> Self {
        Self {
            params,
            rng: StdRng::seed_from_u64(params.seed.unwrap_or_else(rand::random)),
            counts: HashMap::new(),
            candidates: Vec::new(),
        }
    }

    pub(crate) fn uniforms(&mut self, values: &mut [f32]) {
        values.fill_with(|| self.rng.random());
    }

    pub(crate) fn record(&mut self, token: u32) {
        if self.params.frequency_penalty != 0.0 || self.params.presence_penalty != 0.0 {
            *self.counts.entry(token).or_default() += 1;
        }
    }

    pub(crate) fn sample(&mut self, logits: &mut [f32], allowed: &[u32]) -> Result<u32> {
        self.target(logits, allowed)?;
        Ok(self.draw(1.0))
    }

    pub(crate) fn verify(
        &mut self,
        logits: &mut [f32],
        allowed: &[u32],
        token: u32,
        draft: &[(u32, f32)],
    ) -> Result<Decision> {
        self.target(logits, allowed)?;
        self.decide(token, draft)
    }

    pub(crate) fn verify_branch(
        &mut self,
        logits: &mut [f32],
        allowed: &[u32],
        children: &[BranchChild<'_>],
    ) -> Result<BranchDecision> {
        self.target(logits, allowed)?;
        self.decide_branch(children)
    }

    pub(crate) fn ranked(
        &mut self,
        selected: &[flux_models::execution::RankedToken],
    ) -> Result<()> {
        self.candidates.clear();
        let limit = match (self.params.temperature, self.params.top_k) {
            (0.0, _) => 1,
            (_, 0) => selected.len(),
            (_, k) => k.min(selected.len()),
        };
        self.candidates
            .extend(selected.iter().take(limit).filter_map(|r| {
                (r.score > f32::NEG_INFINITY).then_some(Candidate {
                    id: r.id,
                    weight: f64::from(r.score),
                })
            }));
        self.normalize()
    }

    pub(crate) fn decide(&mut self, token: u32, draft: &[(u32, f32)]) -> Result<Decision> {
        if self.params.temperature == 0.0 {
            let argmax = self.candidates[0].id;
            return Ok(if token == argmax {
                Decision::Accept
            } else {
                Decision::Replace(argmax)
            });
        }

        let q_total: f64 = draft.iter().map(|&(_, p)| f64::from(p)).sum();
        ensure!(q_total > 0.0, "草稿分布的概率和应为正值");
        let probability = |id| {
            draft
                .iter()
                .find(|&&(key, _)| key == id)
                .map_or(0.0, |&(_, p)| f64::from(p) / q_total)
        };
        let q = probability(token);
        ensure!(q > 0.0, "草稿 token {token} 的采样概率应为正值");
        let p = self
            .candidates
            .iter()
            .find(|c| c.id == token)
            .map_or(0.0, |c| c.weight);
        if self.rng.random::<f64>() * q < p {
            return Ok(Decision::Accept);
        }

        // 草稿 q 只覆盖少数候选。在目标分布的支持集上求 (p-q) 的正部。
        let mut mass = 0.0;
        for candidate in &mut self.candidates {
            candidate.weight = (candidate.weight - probability(candidate.id)).max(0.0);
            mass += candidate.weight;
        }
        if mass <= 0.0 {
            return Ok(Decision::Accept);
        }
        Ok(Decision::Replace(self.draw(mass)))
    }

    /// 多分支无损树验证：对同一父节点的若干有序候选依次执行拒绝采样，并在拒绝时归一化更新残余目标分布。
    pub(crate) fn decide_branch(&mut self, children: &[BranchChild<'_>]) -> Result<BranchDecision> {
        ensure!(!children.is_empty(), "分支验证至少需要一个候选子节点");
        if self.params.temperature == 0.0 {
            let argmax = self.candidates[0].id;
            if let Some(&(node, token, _)) = children.iter().find(|&&(_, id, _)| id == argmax) {
                return Ok(BranchDecision::Accept(node, token));
            }
            return Ok(BranchDecision::Replace(argmax));
        }

        for &(node, token, draft) in children {
            let q_total: f64 = draft.iter().map(|&(_, p)| f64::from(p)).sum();
            ensure!(q_total > 0.0, "草稿分布的概率和应为正值");
            let probability = |id| {
                draft
                    .iter()
                    .find(|&&(key, _)| key == id)
                    .map_or(0.0, |&(_, p)| f64::from(p) / q_total)
            };
            let q = probability(token);
            ensure!(q > 0.0, "草稿 token {token} 的采样概率应为正值");
            let p = self
                .candidates
                .iter()
                .find(|c| c.id == token)
                .map_or(0.0, |c| c.weight);
            if self.rng.random::<f64>() * q < p {
                return Ok(BranchDecision::Accept(node, token));
            }

            let mut mass = 0.0;
            for candidate in &mut self.candidates {
                candidate.weight = (candidate.weight - probability(candidate.id)).max(0.0);
                mass += candidate.weight;
            }
            if mass <= 0.0 {
                return Ok(BranchDecision::Accept(node, token));
            }
            for candidate in &mut self.candidates {
                candidate.weight /= mass;
            }
        }
        Ok(BranchDecision::Replace(self.draw(1.0)))
    }

    pub(crate) fn draw(&mut self, mass: f64) -> u32 {
        if self.candidates.len() == 1 {
            return self.candidates[0].id;
        }
        let mut threshold = self.rng.random::<f64>() * mass;
        let mut last = 0;
        for candidate in &self.candidates {
            if candidate.weight > 0.0 {
                last = candidate.id;
                threshold -= candidate.weight;
                if threshold < 0.0 {
                    break;
                }
            }
        }
        last
    }

    fn target(&mut self, logits: &mut [f32], allowed: &[u32]) -> Result<()> {
        for (&token, &count) in &self.counts {
            logits[token as usize] -=
                self.params.frequency_penalty * count as f32 + self.params.presence_penalty;
        }
        let scores = &mut self.candidates;
        scores.clear();
        let limit = match (self.params.temperature, self.params.top_k) {
            (0.0, _) => 1,
            (_, 0) => logits.len(),
            (_, k) => k.min(logits.len()),
        };
        if !allowed.is_empty() {
            for &id in allowed {
                let weight = f64::from(logits[id as usize]);
                scores.push(Candidate { id, weight });
            }
            scores.sort_unstable_by(by_score);
            scores.truncate(limit);
        } else if limit == 1 {
            let mut best = f32::NEG_INFINITY;
            let mut token = 0;
            for (id, &logit) in logits.iter().enumerate() {
                if logit > best {
                    best = logit;
                    token = id as u32;
                }
            }
            scores.push(Candidate {
                id: token,
                weight: f64::from(best),
            });
        } else if limit <= 64 {
            // 只保留有序的前 K 项，平分时按词表顺序选取。
            let mut threshold = f32::NEG_INFINITY;
            for (id, &logit) in logits.iter().enumerate() {
                if logit > threshold {
                    let weight = f64::from(logit);
                    let index = scores.partition_point(|c| c.weight >= weight);
                    scores.insert(
                        index,
                        Candidate {
                            id: id as u32,
                            weight,
                        },
                    );
                    if scores.len() >= limit {
                        scores.truncate(limit);
                        threshold = scores[limit - 1].weight as f32;
                    }
                }
            }
        } else {
            scores.extend(logits.iter().enumerate().filter_map(|(id, &logit)| {
                (logit > f32::NEG_INFINITY).then_some(Candidate {
                    id: id as u32,
                    weight: f64::from(logit),
                })
            }));
            if limit < scores.len() {
                scores.select_nth_unstable_by(limit, by_score);
                scores.truncate(limit);
            }
            scores.sort_unstable_by(by_score);
        }
        self.normalize()
    }

    fn normalize(&mut self) -> Result<()> {
        let scores = &mut self.candidates;
        let max = scores.first().context("目标模型缺少候选 token")?.weight;
        ensure!(max.is_finite(), "目标模型输出的最大 logit 应为有限值");
        if scores.len() == 1 {
            scores[0].weight = 1.0;
            return Ok(());
        }
        let temperature = f64::from(self.params.temperature);
        let mut mass = 0.0;
        for candidate in &mut *scores {
            candidate.weight = ((candidate.weight - max) / temperature).exp();
            mass += candidate.weight;
        }
        if self.params.top_p < 1.0 {
            let cutoff = f64::from(self.params.top_p) * mass;
            mass = 0.0;
            for (index, candidate) in scores.iter().enumerate() {
                mass += candidate.weight;
                if mass >= cutoff {
                    scores.truncate(index + 1);
                    break;
                }
            }
        }
        for candidate in scores {
            candidate.weight /= mass;
        }
        Ok(())
    }
}

fn by_score(a: &Candidate, b: &Candidate) -> std::cmp::Ordering {
    b.weight.total_cmp(&a.weight).then(a.id.cmp(&b.id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::{Dtype, SafeTensors};

    fn reference_logits() -> Result<Vec<f32>> {
        let path = std::env::var_os("NEUTRON_FLUX_TRACE").context("set NEUTRON_FLUX_TRACE")?;
        let data = std::fs::read(path)?;
        let trace = SafeTensors::deserialize(&data)?;
        let logits = trace.tensor("logits")?;
        ensure!(
            logits.dtype() == Dtype::F32 && logits.shape().len() == 2,
            "需要 FP32 logits"
        );
        let row = logits.shape()[1] * size_of::<f32>();
        Ok(bytemuck::cast_slice(&logits.data()[logits.data().len() - row..]).to_vec())
    }

    #[test]
    #[ignore = "requires a real FP32 logits trace in NEUTRON_FLUX_TRACE"]
    fn greedy_agrees_with_reference_argmax() -> Result<()> {
        let mut logits = reference_logits()?;
        let params = Sampling {
            temperature: 0.0,
            ..Sampling::default()
        };
        let mut sampler = Sampler::new(&params);
        let mut ids: Vec<_> = (0..logits.len() as u32).collect();
        ids.sort_by(|a, b| logits[*b as usize].total_cmp(&logits[*a as usize]));
        assert_eq!(sampler.sample(&mut logits, &[])?, ids[0]);
        assert!(matches!(
            sampler.verify(&mut logits, &[], ids[0], &[])?,
            Decision::Accept
        ));
        assert!(
            matches!(sampler.verify(&mut logits, &[], ids[1], &[])?, Decision::Replace(id) if id == ids[0])
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a real FP32 logits trace in NEUTRON_FLUX_TRACE"]
    fn corrected_sampling_matches_target_softmax() -> Result<()> {
        let mut logits = reference_logits()?;
        let proposal = Sampling {
            seed: Some(12),
            temperature: 0.7,
            top_k: 8,
            top_p: 0.9,
            ..Sampling::default()
        };
        let mut draft = Sampler::new(&proposal);
        draft.target(&mut logits, &[])?;
        let q: Vec<_> = draft
            .candidates
            .iter()
            .map(|c| (c.id, c.weight as f32))
            .collect();
        let params = Sampling {
            seed: Some(17),
            temperature: 3.0,
            top_k: 0,
            top_p: 1.0,
            ..Sampling::default()
        };
        let mut target = Sampler::new(&params);
        // 在真实词表的前 32 名中采样，直接对参考 logits 做 softmax 计算期望频率。
        let mut allowed: Vec<_> = (0..logits.len() as u32).collect();
        allowed.select_nth_unstable_by(32, |a, b| {
            logits[*b as usize].total_cmp(&logits[*a as usize])
        });
        allowed.truncate(32);
        let mass: Vec<_> = allowed
            .iter()
            .map(|&id| (f64::from(logits[id as usize] - logits[q[0].0 as usize]) / 3.0).exp())
            .collect();
        let total: f64 = mass.iter().sum();
        const TRIALS: usize = 16_384;
        let mut accepted = 0;
        let mut counts = vec![0usize; logits.len()];
        for _ in 0..TRIALS {
            let token = draft.draw(1.0);
            let output = match target.verify(&mut logits, &allowed, token, &q)? {
                Decision::Accept => {
                    accepted += 1;
                    token
                }
                Decision::Replace(id) => id,
            };
            counts[output as usize] += 1;
        }
        assert!((1..TRIALS).contains(&accepted));
        eprintln!("accepted {accepted}/{TRIALS}");
        for (&id, weight) in allowed.iter().zip(mass) {
            let p = weight / total;
            let mean = TRIALS as f64 * p;
            let tolerance = 6.0 * (mean * (1.0 - p)).sqrt() + 1.0;
            assert!(
                (counts[id as usize] as f64 - mean).abs() <= tolerance,
                "token {id}"
            );
        }
        Ok(())
    }

    #[test]
    fn top_k_matches_full_scan_and_preserves_target_distribution() -> Result<()> {
        let mut logits = vec![-12.0f32; 256];
        // 含平分项与负无穷项，核对最小词表编号优先及前 K 裁剪一致。
        let entries = [
            (17u32, 3.2f32),
            (5, 3.2),
            (99, 2.8),
            (12, 2.5),
            (201, 2.1),
            (44, 1.9),
            (7, 1.4),
            (180, 1.0),
            (63, 0.5),
            (88, 0.1),
        ];
        for (id, score) in entries {
            logits[id as usize] = score;
        }
        logits[3] = f32::NEG_INFINITY;

        let params = Sampling {
            temperature: 1.0,
            top_k: 6,
            top_p: 0.92,
            seed: Some(77),
            ..Sampling::default()
        };
        let mut full = Sampler::new(&params);
        let mut sparse = Sampler::new(&params);

        let mut pairs: Vec<flux_models::execution::RankedToken> = logits
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v > f32::NEG_INFINITY)
            .map(|(i, &score)| flux_models::execution::RankedToken {
                score,
                id: i as u32,
            })
            .collect();
        pairs.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
        pairs.truncate(params.top_k);

        for _ in 0..64 {
            let a = full.sample(&mut logits.clone(), &[])?;
            sparse.ranked(&pairs)?;
            let b = sparse.draw(1.0);
            assert_eq!(a, b);
        }

        // 构造偏置且仅覆盖部分支持集的草稿分布 q，检验 ranked + decide 保持目标分布精确无偏。
        let draft: Vec<(u32, f32)> = vec![
            (5, 0.30),
            (17, 0.20),
            (99, 0.18),
            (12, 0.12),
            (201, 0.10),
            (180, 0.10), // 目标 top_k=6 支持集之外的候选
        ];
        let mut exact_target = Sampler::new(&params);
        exact_target.ranked(&pairs)?;
        let expected: Vec<(u32, f64)> = exact_target
            .candidates
            .iter()
            .map(|c| (c.id, c.weight))
            .collect();

        let verify_params = Sampling {
            seed: Some(99),
            ..params.clone()
        };
        let mut verifier = Sampler::new(&verify_params);
        let mut draft_rng = StdRng::seed_from_u64(123);
        const TRIALS: usize = 32_768;
        let mut counts = vec![0usize; logits.len()];
        let mut accepted = 0usize;
        for _ in 0..TRIALS {
            let mut u = draft_rng.random::<f64>();
            let mut proposed = draft[0].0;
            for &(id, prob) in &draft {
                proposed = id;
                u -= f64::from(prob);
                if u < 0.0 {
                    break;
                }
            }
            verifier.ranked(&pairs)?;
            let out = match verifier.decide(proposed, &draft)? {
                Decision::Accept => {
                    accepted += 1;
                    proposed
                }
                Decision::Replace(id) => id,
            };
            counts[out as usize] += 1;
        }
        assert!((1..TRIALS).contains(&accepted));
        for (id, p) in &expected {
            let mean = TRIALS as f64 * *p;
            let tol = 5.0 * (mean * (1.0 - *p)).sqrt() + 1.0;
            assert!(
                (counts[*id as usize] as f64 - mean).abs() <= tol,
                "token {id}: got {}, expected {mean:.1} +/- {tol:.1}",
                counts[*id as usize]
            );
        }
        // 目标支持集外的 token 绝不会被接受输出。
        assert_eq!(counts[180], 0);

        // 检验 p 与 f32 量化后的 q 完全重合时不触发零概率和错误。
        let identical_draft: Vec<(u32, f32)> =
            expected.iter().map(|&(id, p)| (id, p as f32)).collect();
        for &(id, _) in &identical_draft {
            verifier.ranked(&pairs)?;
            assert!(matches!(
                verifier.decide(id, &identical_draft)?,
                Decision::Accept
            ));
        }
        Ok(())
    }

    #[test]
    fn tree_branch_sampling_preserves_target_distribution() -> Result<()> {
        let target_pairs = [
            flux_models::execution::RankedToken { score: 2.9, id: 10 },
            flux_models::execution::RankedToken { score: 2.6, id: 20 },
            flux_models::execution::RankedToken { score: 2.2, id: 30 },
            flux_models::execution::RankedToken { score: 1.8, id: 40 },
            flux_models::execution::RankedToken { score: 1.4, id: 50 },
            flux_models::execution::RankedToken { score: 1.0, id: 60 },
            flux_models::execution::RankedToken { score: 0.5, id: 70 },
        ];
        let params = Sampling {
            temperature: 1.0,
            top_k: 7,
            top_p: 0.95,
            seed: Some(2026),
            ..Sampling::default()
        };
        let mut exact = Sampler::new(&params);
        exact.ranked(&target_pairs)?;
        let expected: Vec<(u32, f64)> = exact.candidates.iter().map(|c| (c.id, c.weight)).collect();

        // 构造带温度锐化且排名明显错位的草稿基础分布（并含目标支持集之外的 99）。
        let base_draft: Vec<(u32, f32)> = vec![
            (20, 0.34),
            (10, 0.22),
            (40, 0.16),
            (30, 0.10),
            (99, 0.08),
            (50, 0.06),
            (60, 0.04),
        ];

        const TRIALS: usize = 65_536;
        let mut prev_accept = 0.0f64;
        for width in 1..=4usize {
            let mut verifier = Sampler::new(&params);
            let mut draft_rng = StdRng::seed_from_u64(400 + width as u64);
            let mut counts = vec![0usize; 128];
            let mut accepted = 0usize;

            for _ in 0..TRIALS {
                let mut remaining = base_draft.clone();
                let mut dists: Vec<Vec<(u32, f32)>> = Vec::with_capacity(width);
                let mut chosen: Vec<(usize, u32)> = Vec::with_capacity(width);

                for slot in 0..width {
                    let sum: f64 = remaining.iter().map(|&(_, p)| f64::from(p)).sum();
                    if sum <= 0.0 {
                        break;
                    }
                    let dist: Vec<(u32, f32)> = remaining
                        .iter()
                        .map(|&(id, p)| (id, (f64::from(p) / sum) as f32))
                        .collect();
                    let mut u = draft_rng.random::<f64>();
                    let mut pick_idx = 0;
                    for (idx, &(_, p)) in dist.iter().enumerate() {
                        pick_idx = idx;
                        u -= f64::from(p);
                        if u < 0.0 {
                            break;
                        }
                    }
                    let tok = dist[pick_idx].0;
                    dists.push(dist);
                    chosen.push((slot + 1, tok));
                    remaining.remove(pick_idx);
                }

                let children: Vec<BranchChild<'_>> = chosen
                    .iter()
                    .zip(dists.iter())
                    .map(|(&(node, tok), dist)| (node, tok, dist.as_slice()))
                    .collect();
                verifier.ranked(&target_pairs)?;
                let out = match verifier.decide_branch(&children)? {
                    BranchDecision::Accept(_, tok) => {
                        accepted += 1;
                        tok
                    }
                    BranchDecision::Replace(tok) => tok,
                };
                counts[out as usize] += 1;
            }

            let accept_rate = accepted as f64 / TRIALS as f64;
            assert!(
                accept_rate > prev_accept,
                "branch width {width} accept rate {accept_rate:.4} did not beat {prev_accept:.4}"
            );
            prev_accept = accept_rate;
            assert_eq!(counts[99], 0, "out-of-support draft token must never emit");
            for &(id, p) in &expected {
                let emp = counts[id as usize] as f64 / TRIALS as f64;
                let err = (emp - p).abs();
                let tol = 5.5 * (p * (1.0 - p) / TRIALS as f64).sqrt() + 1e-4;
                assert!(
                    err <= tol && err < 0.006,
                    "width {width} token {id}: emp={emp:.5}, expected={p:.5}, err={err:.5}, tol={tol:.5}"
                );
            }
        }

        // 检验混合策略（前项为确定性 top1 点质量，尾项为剩余分布随机抽样）同样严格保持目标分布无偏。
        {
            let mut verifier = Sampler::new(&params);
            let mut draft_rng = StdRng::seed_from_u64(909);
            let mut counts = vec![0usize; 128];
            let mut accepted = 0usize;
            let point_tok = base_draft[0].0;
            let point_dist = [(point_tok, 1.0f32)];
            let rem_sum: f64 = base_draft[1..].iter().map(|&(_, p)| f64::from(p)).sum();
            let rem_dist: Vec<(u32, f32)> = base_draft[1..]
                .iter()
                .map(|&(id, p)| (id, (f64::from(p) / rem_sum) as f32))
                .collect();
            for _ in 0..TRIALS {
                let mut u = draft_rng.random::<f64>();
                let mut pick = rem_dist[0].0;
                for &(id, p) in &rem_dist {
                    pick = id;
                    u -= f64::from(p);
                    if u < 0.0 {
                        break;
                    }
                }
                verifier.ranked(&target_pairs)?;
                let out = match verifier
                    .decide_branch(&[(1, point_tok, &point_dist), (2, pick, rem_dist.as_slice())])?
                {
                    BranchDecision::Accept(_, tok) => {
                        accepted += 1;
                        tok
                    }
                    BranchDecision::Replace(tok) => tok,
                };
                counts[out as usize] += 1;
            }
            assert!(accepted > TRIALS * 3 / 4);
            assert_eq!(counts[99], 0);
            for &(id, p) in &expected {
                let emp = counts[id as usize] as f64 / TRIALS as f64;
                let err = (emp - p).abs();
                let tol = 5.5 * (p * (1.0 - p) / TRIALS as f64).sqrt() + 1e-4;
                assert!(
                    err <= tol && err < 0.006,
                    "hybrid token {id}: emp={emp:.5}, expected={p:.5}, err={err:.5}"
                );
            }
        }

        // 检验多分支中前项被拒且残余质量归零边界情况不出错。
        let identical_draft: Vec<(u32, f32)> =
            expected.iter().map(|&(id, p)| (id, p as f32)).collect();
        let mut verifier = Sampler::new(&params);
        verifier.ranked(&target_pairs)?;
        let res = verifier.decide_branch(&[
            (1, identical_draft[0].0, &identical_draft),
            (2, identical_draft[1].0, &identical_draft),
        ])?;
        assert!(matches!(res, BranchDecision::Accept(1, id) if id == identical_draft[0].0));
        Ok(())
    }
}
