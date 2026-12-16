/// SGLang 风格 RadixAttention 前缀基数树：
/// 按压缩 token 边组织多分支共享前缀，O(L) 最长匹配查找，叶子优先 LRU 驱逐（保留高频公共根前缀）。
pub(crate) struct RadixTree<V> {
    root: Node<V>,
    count: usize,
    clock: u64,
}

struct Node<V> {
    edge: Vec<u32>,
    value: Option<V>,
    last_used: u64,
    children: Vec<Node<V>>,
}

impl<V> Node<V> {
    fn new(edge: Vec<u32>, clock: u64) -> Self {
        Self {
            edge,
            value: None,
            last_used: clock,
            children: Vec::new(),
        }
    }

    fn has_valued_descendant(&self) -> bool {
        self.children
            .iter()
            .any(|c| c.value.is_some() || c.has_valued_descendant())
    }

    /// 回收无值空叶子，并在内部空节点仅剩单个子节点时合并压缩边。
    fn prune(&mut self) {
        for child in &mut self.children {
            child.prune();
        }
        self.children
            .retain(|c| c.value.is_some() || !c.children.is_empty());
        if self.value.is_none() && self.children.len() == 1 && !self.edge.is_empty() {
            let mut only = self.children.pop().unwrap();
            let mut merged = std::mem::take(&mut self.edge);
            merged.extend_from_slice(&only.edge);
            self.edge = merged;
            self.value = only.value.take();
            self.last_used = self.last_used.max(only.last_used);
            self.children = only.children;
        }
    }
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl<V> RadixTree<V> {
    pub(crate) fn new() -> Self {
        Self {
            root: Node::new(Vec::new(), 0),
            count: 0,
            clock: 0,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.count
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub(crate) fn clear(&mut self) {
        self.root.children.clear();
        self.root.value = None;
        self.count = 0;
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    pub(crate) fn insert(&mut self, tokens: &[u32], value: V) {
        let now = self.tick();
        let mut cur = &mut self.root;
        let mut rest = tokens;
        cur.last_used = now;

        while !rest.is_empty() {
            let first = rest[0];
            let pos = cur
                .children
                .iter()
                .position(|c| c.edge.first() == Some(&first));
            let Some(idx) = pos else {
                let mut leaf = Node::new(rest.to_vec(), now);
                leaf.value = Some(value);
                cur.children.push(leaf);
                self.count += 1;
                return;
            };
            let common = common_prefix_len(&cur.children[idx].edge, rest);
            if common < cur.children[idx].edge.len() {
                // 在分叉处拆分压缩边，保留原节点子树并在公共前缀建立中间节点。
                let mut old = cur.children.swap_remove(idx);
                let tail = old.edge.split_off(common);
                let prefix = std::mem::replace(&mut old.edge, tail);
                let mut mid = Node::new(prefix, now);
                mid.children.push(old);
                if common == rest.len() {
                    mid.value = Some(value);
                    self.count += 1;
                } else {
                    let mut leaf = Node::new(rest[common..].to_vec(), now);
                    leaf.value = Some(value);
                    mid.children.push(leaf);
                    self.count += 1;
                }
                cur.children.push(mid);
                return;
            }
            cur = &mut cur.children[idx];
            cur.last_used = now;
            rest = &rest[common..];
        }

        if cur.value.is_none() {
            self.count += 1;
        }
        cur.value = Some(value);
        cur.last_used = now;
    }

    /// 沿基数树查找满足 `predicate(depth, &value)` 的最长匹配前缀，并更新命中路径的 LRU 时间戳。
    pub(crate) fn find_longest_matching<F>(&mut self, tokens: &[u32], predicate: F) -> Option<usize>
    where
        F: Fn(usize, &V) -> bool,
    {
        let mut best_depth: Option<usize> = None;
        let mut cur = &self.root;
        let mut depth = 0usize;
        if let Some(v) = &cur.value
            && predicate(0, v)
        {
            best_depth = Some(0);
        }
        let mut rest = tokens;
        while !rest.is_empty() {
            let first = rest[0];
            let Some(child) = cur.children.iter().find(|c| c.edge.first() == Some(&first)) else {
                break;
            };
            let common = common_prefix_len(&child.edge, rest);
            if common < child.edge.len() {
                break;
            }
            depth += common;
            rest = &rest[common..];
            cur = child;
            if let Some(v) = &cur.value
                && predicate(depth, v)
            {
                best_depth = Some(depth);
            }
        }
        if let Some(target) = best_depth {
            self.touch(&tokens[..target]);
        }
        best_depth
    }

    pub(crate) fn get(&self, tokens: &[u32]) -> Option<&V> {
        let mut cur = &self.root;
        let mut rest = tokens;
        while !rest.is_empty() {
            let first = rest[0];
            let child = cur
                .children
                .iter()
                .find(|c| c.edge.first() == Some(&first))?;
            if !rest.starts_with(&child.edge) {
                return None;
            }
            rest = &rest[child.edge.len()..];
            cur = child;
        }
        cur.value.as_ref()
    }

    fn touch(&mut self, tokens: &[u32]) {
        let now = self.tick();
        let mut cur = &mut self.root;
        cur.last_used = now;
        let mut rest = tokens;
        while !rest.is_empty() {
            let first = rest[0];
            let Some(child) = cur
                .children
                .iter_mut()
                .find(|c| c.edge.first() == Some(&first))
            else {
                break;
            };
            if !rest.starts_with(&child.edge) {
                break;
            }
            rest = &rest[child.edge.len()..];
            cur = child;
            cur.last_used = now;
        }
    }

    /// 叶子优先 LRU 驱逐：优先释放最久未使用的叶子快照，保护公共前缀根和 `protected` 前缀。
    pub(crate) fn evict_lru(&mut self, protected: Option<&[u32]>) -> bool {
        if self.count == 0 {
            return false;
        }
        let mut best_leaf: Option<(u64, Vec<u32>)> = None;
        let mut best_any: Option<(u64, Vec<u32>)> = None;
        let mut path = Vec::new();
        Self::scan_victim(
            &self.root,
            &mut path,
            protected,
            &mut best_leaf,
            &mut best_any,
        );
        let Some((_, victim)) = best_leaf.or(best_any) else {
            return false;
        };
        self.remove_exact(&victim)
    }

    fn scan_victim(
        node: &Node<V>,
        path: &mut Vec<u32>,
        protected: Option<&[u32]>,
        best_leaf: &mut Option<(u64, Vec<u32>)>,
        best_any: &mut Option<(u64, Vec<u32>)>,
    ) {
        if node.value.is_some() {
            let is_protected = protected.is_some_and(|p| p == path.as_slice());
            if !is_protected {
                let is_leaf = !node.has_valued_descendant();
                if is_leaf
                    && best_leaf
                        .as_ref()
                        .is_none_or(|(ts, _)| node.last_used < *ts)
                {
                    *best_leaf = Some((node.last_used, path.clone()));
                }
                if best_any.as_ref().is_none_or(|(ts, _)| node.last_used < *ts) {
                    *best_any = Some((node.last_used, path.clone()));
                }
            }
        }
        for child in &node.children {
            let prev_len = path.len();
            path.extend_from_slice(&child.edge);
            Self::scan_victim(child, path, protected, best_leaf, best_any);
            path.truncate(prev_len);
        }
    }

    fn remove_exact(&mut self, tokens: &[u32]) -> bool {
        let mut cur = &mut self.root;
        let mut rest = tokens;
        while !rest.is_empty() {
            let first = rest[0];
            let Some(child) = cur
                .children
                .iter_mut()
                .find(|c| c.edge.first() == Some(&first))
            else {
                return false;
            };
            if !rest.starts_with(&child.edge) {
                return false;
            }
            rest = &rest[child.edge.len()..];
            cur = child;
        }
        if cur.value.take().is_some() {
            self.count -= 1;
            self.root.prune();
            true
        } else {
            false
        }
    }

    pub(crate) fn retain_with<F>(&mut self, mut keep: F)
    where
        F: FnMut(usize, &V) -> bool,
    {
        let mut removed = 0usize;
        Self::retain_rec(&mut self.root, 0, &mut keep, &mut removed);
        self.count -= removed;
        self.root.prune();
    }

    fn retain_rec<F>(node: &mut Node<V>, depth: usize, keep: &mut F, removed: &mut usize)
    where
        F: FnMut(usize, &V) -> bool,
    {
        if let Some(v) = &node.value
            && !keep(depth, v)
        {
            node.value = None;
            *removed += 1;
        }
        for child in &mut node.children {
            let next_depth = depth + child.edge.len();
            Self::retain_rec(child, next_depth, keep, removed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RadixTree;

    #[test]
    fn radix_prefix_split_longest_match_and_leaf_first_lru() {
        let mut tree = RadixTree::new();
        // 公共系统提示 [1,2,3,4]，两个多轮分叉 [1,2,3,4,5,6] 和 [1,2,3,4,7,8]
        tree.insert(&[1, 2, 3, 4], "sys");
        tree.insert(&[1, 2, 3, 4, 5, 6], "branch_a");
        tree.insert(&[1, 2, 3, 4, 7, 8], "branch_b");
        tree.insert(&[1, 2, 9, 10], "branch_c");
        assert_eq!(tree.len(), 4);

        // 最长匹配命中 branch_a
        let hit = tree.find_longest_matching(&[1, 2, 3, 4, 5, 6, 99], |_, _| true);
        assert_eq!(hit, Some(6));
        assert_eq!(tree.get(&[1, 2, 3, 4, 5, 6]), Some(&"branch_a"));

        // 分叉节点 [1,2,3,4] 命中公共系统提示
        let hit2 = tree.find_longest_matching(&[1, 2, 3, 4, 42], |_, _| true);
        assert_eq!(hit2, Some(4));
        assert_eq!(tree.get(&[1, 2, 3, 4]), Some(&"sys"));

        // 叶子优先 LRU：branch_b 比 sys 更晚插入，但 sys 是内部共享节点，因此先驱逐最旧叶子 branch_b
        assert!(tree.evict_lru(None));
        assert_eq!(tree.len(), 3);
        assert_eq!(tree.get(&[1, 2, 3, 4, 7, 8]), None);
        assert_eq!(tree.get(&[1, 2, 3, 4]), Some(&"sys"));

        // 保护 branch_c 时驱逐 branch_a
        assert!(tree.evict_lru(Some(&[1, 2, 9, 10])));
        assert_eq!(tree.get(&[1, 2, 3, 4, 5, 6]), None);
        assert_eq!(tree.get(&[1, 2, 9, 10]), Some(&"branch_c"));
        assert_eq!(tree.get(&[1, 2, 3, 4]), Some(&"sys"));

        // retain_with 裁剪短节点
        tree.retain_with(|depth, _| depth >= 4);
        assert_eq!(tree.len(), 2);
    }
}
