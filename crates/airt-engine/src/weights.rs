//! A model file's bytes: memory-mapped from disk where the platform has it
//! (weights are read in place, never copied), or owned in memory.

use std::path::Path;

pub enum Weights {
    #[cfg(feature = "mmap")]
    Mapped(memmap2::Mmap),
    Owned(Vec<u8>),
}

impl Weights {
    /// Map `path` read-only (read it into memory without the `mmap` feature).
    pub fn open<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        #[cfg(feature = "mmap")]
        {
            let file = std::fs::File::open(path)?;
            // SAFETY: a read-only mapping; the engine never writes to it, and a
            // model file is not expected to change while it is loaded.
            Ok(Weights::Mapped(unsafe { memmap2::Mmap::map(&file)? }))
        }
        #[cfg(not(feature = "mmap"))]
        {
            Ok(Weights::Owned(std::fs::read(path)?))
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        match self {
            #[cfg(feature = "mmap")]
            Weights::Mapped(m) => m,
            Weights::Owned(v) => v,
        }
    }

    pub fn len(&self) -> usize {
        self.as_bytes().len()
    }

    pub fn is_empty(&self) -> bool {
        self.as_bytes().is_empty()
    }
}
