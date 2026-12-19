use flux_models::execution::DraftPlan;

#[derive(Clone, Copy, Default)]
struct Rate {
    accepted: f64,
    attempts: f64,
}

impl Rate {
    fn update(&mut self, accepted: bool) {
        self.attempts = self.attempts * 0.9 + 1.;
        self.accepted = self.accepted * 0.9 + f64::from(accepted);
    }

    fn probability(self) -> f64 {
        (self.accepted + 1.) / (self.attempts + 2.)
    }
}

#[derive(Clone, Copy, Default)]
struct DepthCost {
    seconds: f64,
    last: usize,
}

impl DepthCost {
    fn record(&mut self, elapsed: f64, round: usize) {
        let weight = if self.last == 0 { 1.0 } else { 0.2 };
        self.seconds += weight * (elapsed - self.seconds);
        self.last = round;
    }
}

pub(crate) struct Native {
    fixed: Option<usize>,
    elapsed: f64,
    tokens: f64,
    weight: f64,
    rounds: usize,
    reached: Vec<Rate>,
    costs: Vec<DepthCost>,
}

impl Native {
    pub(crate) fn new(depth: usize, fixed: Option<usize>) -> Self {
        Self {
            fixed,
            elapsed: 0.,
            tokens: 0.,
            weight: 0.,
            rounds: 0,
            reached: vec![Rate::default(); depth],
            costs: vec![DepthCost::default(); depth + 1],
        }
    }

    pub(crate) fn record(&mut self, offered: usize, committed: usize, elapsed: f64, tree: bool) {
        self.elapsed = 0.8 * self.elapsed + elapsed;
        self.tokens = 0.8 * self.tokens + committed as f64;
        self.weight = 0.8 * self.weight + 1.;
        self.rounds += 1;
        self.costs[offered].record(elapsed, self.rounds);
        if !tree {
            for (i, rate) in self.reached.iter_mut().take(offered).enumerate() {
                rate.update(i + 1 < committed);
            }
        }
    }

    pub(crate) fn choose(&self, limit: usize) -> DraftPlan {
        DraftPlan {
            depth: self.depth(limit),
            high_acceptance: self.rounds == 0 || self.tokens >= 3.5 * self.weight,
        }
    }

    fn depth(&self, limit: usize) -> usize {
        if let Some(fixed) = self.fixed {
            return fixed.min(limit);
        }
        // 从实测长度不同的轮次估算每多预测一个位置需要的草拟和验证时间。
        if self.rounds < 6 || self.rounds.is_multiple_of(12) {
            return limit;
        }
        let mut observed = self.costs.iter().enumerate().filter(|(_, c)| c.last > 0);
        let Some((a, short)) = observed.next() else {
            return limit;
        };
        let Some((b, long)) = observed.next_back() else {
            return limit;
        };
        let marginal = (long.seconds - short.seconds) / (b - a) as f64;
        // 短链由当前预测的置信度截断，高成本的长链再检查近期的实际收益。
        for i in 4..limit {
            let rate = self.reached[i];
            if rate.attempts >= 4.
                && rate.probability() < 0.5
                && rate.probability() * self.elapsed < marginal * self.tokens
            {
                return i;
            }
        }
        limit
    }
}

pub(crate) struct Adaptive {
    depth: usize,
    cycles: usize,
    after_full: bool,
    chances: Vec<[Rate; 2]>,
    costs: Vec<DepthCost>,
}

impl Adaptive {
    pub(crate) fn new(depth: usize) -> Self {
        Self {
            depth,
            cycles: 0,
            after_full: false,
            chances: vec![[Rate::default(); 2]; depth],
            costs: vec![DepthCost::default(); depth + 1],
        }
    }

    pub(crate) fn choose(&self, remaining: usize) -> usize {
        let depth = self.depth.min(remaining.saturating_sub(1));
        if depth == 0 {
            return 0;
        }
        if self.cycles == 0 || (self.after_full && self.costs[self.depth].last == self.cycles) {
            return depth;
        }
        // 各候选位置以先前各位置全被接受为条件。第零个位置为主模型已经给出的锚点。
        let mut expected = 1.;
        let mut reach = 1.;
        let mut best = 0;
        let mut best_rate = if self.costs[0].seconds > 0. {
            1. / self.costs[0].seconds
        } else {
            0.
        };
        let full = self.costs[self.depth];
        let half = self.depth / 2;
        if full.last == 0 {
            return depth;
        }
        if self.costs[half].last == 0 {
            return half.min(depth);
        }
        if self.costs[0].last == 0 {
            return 0;
        }
        let mut stale = None;
        for i in 1..=depth {
            let chances = self.chances[i - 1];
            let overall = Rate {
                accepted: chances[0].accepted + chances[1].accepted,
                attempts: chances[0].attempts + chances[1].attempts,
            };
            let local = chances[usize::from(self.after_full)];
            reach *= (local.accepted + 2. * overall.probability()) / (local.attempts + 2.);
            expected += reach;
            let cost = self.costs[i];
            let estimate = if cost.last > 0 {
                cost.seconds
            } else {
                let (low, high) = if i < half {
                    (0, half)
                } else {
                    (half, self.depth)
                };
                let slope =
                    (self.costs[high].seconds - self.costs[low].seconds) / (high - low) as f64;
                self.costs[low].seconds + slope * (i - low) as f64
            };
            let rate = expected / estimate;
            if rate > best_rate {
                best = i;
                best_rate = rate;
            }
            if self.cycles - cost.last >= 24 && (i == self.depth || i == half) {
                stale = Some(i);
            }
        }
        if self.cycles - self.costs[0].last >= 32 && !self.after_full {
            return 0;
        }
        stale.unwrap_or(best)
    }

    pub(crate) fn observe(&mut self, depth: usize, elapsed: f64, committed: usize) {
        self.cycles += 1;
        let accepted = committed - 1;
        self.costs[depth].record(elapsed, self.cycles);
        // 首次拒绝后的候选缺少独立标签，跳过这些位置。
        for (i, slot) in self
            .chances
            .iter_mut()
            .enumerate()
            .take(depth.min(accepted + 1))
        {
            slot[usize::from(self.after_full)].update(i < accepted);
        }
        self.after_full = depth > 0 && accepted == depth;
    }
}

#[cfg(test)]
mod tests {
    use super::Native;

    #[test]
    fn fixed_chain_respects_token_budget_and_skips_adaptive_shortening() {
        let mut fixed = Native::new(7, Some(5));
        let mut adaptive = Native::new(7, None);
        for round in 0..10 {
            let offered = if round % 2 == 0 { 4 } else { 7 };
            for plan in [&mut fixed, &mut adaptive] {
                plan.record(offered, 1, offered as f64, false);
            }
        }
        assert_eq!(adaptive.choose(7).depth, 4);
        for limit in 0..=7 {
            assert_eq!(fixed.choose(limit).depth, limit.min(5));
        }
    }
}
