use std::ops::Range;

use super::ROW_BYTES;

const WAYS: usize = 4;
const CACHE_ENTRY_BYTES: usize = size_of::<Entry>() + size_of::<u32>();

struct Entry {
    row: u32,
    data: [u8; ROW_BYTES],
}

pub(super) struct RowCache {
    slots: Vec<u32>,
    entries: Vec<Entry>,
}

impl RowCache {
    pub(super) fn new(budget: usize, rows: usize) -> Self {
        let slots = (budget / CACHE_ENTRY_BYTES).min(rows);
        Self {
            slots: vec![0; slots],
            entries: Vec::with_capacity(slots),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn capacity_bytes(&self) -> usize {
        self.slots.len() * CACHE_ENTRY_BYTES
    }

    pub(super) fn get(&mut self, row: u32) -> Option<&[u8]> {
        let set = self.set(row);
        let ways = &mut self.slots[set];
        let found = ways
            .iter()
            .position(|&id| id != 0 && self.entries[id as usize - 1].row == row)?;
        ways[..=found].rotate_right(1);
        Some(&self.entries[ways[0] as usize - 1].data)
    }

    pub(super) fn insert(&mut self, row: u32, data: &[u8]) {
        let set = self.set(row);
        let ways = &mut self.slots[set];
        if ways.is_empty() {
            return;
        }
        // 组内按最近访问排序。首次写入连续追加，满组后复用最久闲置的行。
        ways.rotate_right(1);
        let entry = Entry {
            row,
            data: data.try_into().expect("one packed PLE row"),
        };
        if ways[0] == 0 {
            self.entries.push(entry);
            ways[0] = self.entries.len() as u32;
        } else {
            self.entries[ways[0] as usize - 1] = entry;
        }
    }

    fn set(&self, row: u32) -> Range<usize> {
        // 乘法混合分散相邻的逻辑行，0 表示空槽。
        let hash = u64::from(row.wrapping_mul(0x9E37_79B9));
        let sets = self.slots.len().div_ceil(WAYS) as u64;
        let start = ((hash * sets) >> 32) as usize * WAYS;
        start..(start + WAYS).min(self.slots.len())
    }
}
