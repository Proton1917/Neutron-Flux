use std::collections::{HashMap, VecDeque};
use std::io::{self, Write};
use std::sync::Arc;

use serde_json::Value;

pub(crate) struct Entry {
    messages: Arc<[Value]>,
    size: usize,
}

impl Entry {
    pub(crate) fn new(messages: Vec<Value>) -> Self {
        let mut size = CountBytes::default();
        serde_json::to_writer(&mut size, &messages).expect("Value serialization into CountBytes");
        Self {
            messages: messages.into(),
            size: size.0,
        }
    }
}

pub(crate) struct History {
    entries: HashMap<String, Entry>,
    order: VecDeque<String>,
    bytes: usize,
    max_entries: usize,
    max_bytes: usize,
}

impl History {
    pub(crate) fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
            max_entries,
            max_bytes,
        }
    }

    pub(crate) fn get(&mut self, id: &str) -> Option<Arc<[Value]>> {
        let messages = Arc::clone(&self.entries.get(id)?.messages);
        self.order.retain(|key| key != id);
        self.order.push_back(id.to_owned());
        Some(messages)
    }

    pub(crate) fn insert(&mut self, id: String, entry: Entry) {
        if self.max_entries == 0 || entry.size > self.max_bytes {
            return;
        }
        while self.entries.len() >= self.max_entries || self.bytes > self.max_bytes - entry.size {
            let oldest = self
                .order
                .pop_front()
                .expect("history contains an entry to evict");
            self.bytes -= self
                .entries
                .remove(&oldest)
                .expect("history order matches entries")
                .size;
        }
        self.order.push_back(id.clone());
        self.bytes += entry.size;
        self.entries.insert(id, entry);
    }
}

#[derive(Default)]
struct CountBytes(usize);

impl Write for CountBytes {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0 += buf.len();
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
