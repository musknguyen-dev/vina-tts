//! Weight storage that is either owned or a window into a mapped file.

use std::sync::Arc;

#[derive(Clone)]
enum Owner {
    Heap(Arc<[u64]>),
    Map(Arc<memmap2::Mmap>),
}

/// Immutable bytes, at least 8-byte aligned.
#[derive(Clone)]
pub struct Bytes {
    owner: Owner,
    start: usize,
    len: usize,
}

impl Bytes {
    pub fn from_slice<T: Pod>(v: &[T]) -> Self {
        let len = std::mem::size_of_val(v);
        let mut heap = vec![0u64; len.div_ceil(8)];
        // SAFETY: `T: Pod` has no padding, and the buffer holds `len` bytes.
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr().cast::<u8>(), heap.as_mut_ptr().cast(), len) };
        Self { owner: Owner::Heap(heap.into()), start: 0, len }
    }

    pub fn from_map(map: Arc<memmap2::Mmap>, start: usize, len: usize) -> Option<Self> {
        (start % 8 == 0 && start.checked_add(len)? <= map.len()).then_some(Self { owner: Owner::Map(map), start, len })
    }

    pub fn as_slice<T: Pod>(&self) -> &[T] {
        let base = match &self.owner {
            Owner::Heap(v) => v.as_ptr().cast::<u8>(),
            Owner::Map(m) => m.as_ptr(),
        };
        let size = std::mem::size_of::<T>();
        // SAFETY: the range was checked on construction, the start is 8-byte
        // aligned and every `Pod` type accepts any bit pattern.
        unsafe { std::slice::from_raw_parts(base.add(self.start).cast(), self.len / size) }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Plain numbers: no padding, any bit pattern valid, alignment at most 8.
///
/// # Safety
/// Implementors must uphold all three.
pub unsafe trait Pod: Copy + 'static {}
unsafe impl Pod for u8 {}
unsafe impl Pod for i8 {}
unsafe impl Pod for u16 {}
unsafe impl Pod for i32 {}
unsafe impl Pod for f32 {}
