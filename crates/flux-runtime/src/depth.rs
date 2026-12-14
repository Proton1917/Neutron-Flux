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

    pub(crate) fn observe(&mut self, depth: usize, elapsed: f64, accepted: usize) {
        self.cycles += 1;
        let cost = &mut self.costs[depth];
        let weight = if cost.last == 0 { 1.0 } else { 0.2 };
        cost.seconds += weight * (elapsed - cost.seconds);
        cost.last = self.cycles;
        // 首次拒绝后的候选缺少独立标签，跳过这些位置。
        for i in 0..depth.min(accepted + 1) {
            self.chances[i][usize::from(self.after_full)].update(i < accepted);
        }
        self.after_full = depth > 0 && accepted == depth;
    }
}
