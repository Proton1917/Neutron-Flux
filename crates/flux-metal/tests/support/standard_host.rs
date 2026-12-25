//! Only memory and matrix descriptors for running the production weight reader
//! on any host. No inference operations or tensor layout rules live here.
use anyhow::Result;

pub struct Memory;
impl Memory {
    pub fn read() -> Result<Self> {
        Ok(Self)
    }

    pub fn pressure_level() -> Result<u32> {
        Ok(1)
    }

    pub fn headroom(&self) -> usize {
        usize::MAX
    }
}

pub mod device {
    use anyhow::Result;
    use bytemuck::{Pod, cast_slice};
    use memmap2::Mmap;
    use std::{cell::RefCell, sync::Arc};

    pub struct Gpu;
    pub struct Buffer(RefCell<Vec<u8>>);

    impl Gpu {
        pub fn alloc(&self, n: usize) -> Result<Buffer> {
            Ok(Buffer(RefCell::new(vec![0; n])))
        }

        pub fn map(&self, map: Arc<Mmap>) -> Result<Buffer> {
            Ok(Buffer(RefCell::new(map.to_vec())))
        }
    }

    impl Buffer {
        pub fn range(&self, start: usize, len: usize) -> Self {
            Self(RefCell::new(self.0.borrow()[start..start + len].to_vec()))
        }

        pub fn write<T: Pod>(&self, data: &[T]) {
            self.0.borrow_mut().copy_from_slice(cast_slice(data));
        }

        pub fn bytes(&self) -> Vec<u8> {
            self.0.borrow().clone()
        }
    }
}

pub mod dense {
    use super::device::Buffer;
    pub struct Matrix {
        pub weight: Buffer,
        pub affine: Option<Affine>,
        pub outputs: usize,
        pub inputs: usize,
    }

    pub struct Affine {
        pub scale: Buffer,
        pub bias: Buffer,
        pub bits: usize,
        pub group: usize,
        pub fp16: bool,
    }
}
