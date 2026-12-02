//! Tiered Paged KV-Cache Manager (RAM <-> NVMe SSD).
//!
//! Core OS-like primitives:
//! - Fixed-size KV blocks (`block_bytes` bytes per `tokens_per_block` tokens)
//! - Copy-on-Write (CoW) reference counting for O(1) `fork_session()`
//! - Content-addressed prefix deduplication across sessions
//! - Transparent LRU eviction from RAM to a backing NVMe/SSD swap file

use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use thiserror::Error;

pub type BlockId = u64;
pub type TokenId = u32;

#[derive(Debug, Error)]
pub enum KvError {
    #[error("I/O error on NVMe swap file: {0}")]
    Io(#[from] std::io::Error),
    #[error("block {0} not found")]
    BlockNotFound(BlockId),
    #[error("all RAM blocks are pinned; cannot evict")]
    OutOfRam,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockTier {
    /// Resident in fast RAM / Unified Memory.
    Ram(usize),
    /// Evicted to NVMe/SSD swap file at the given byte offset.
    Ssd(u64),
}

#[derive(Debug, Clone)]
pub struct BlockMeta {
    pub id: BlockId,
    pub ref_count: usize,
    pub pinned: bool,
    pub tier: BlockTier,
    /// Optional prefix hash if this block is full & immutable (eligible for radix sharing).
    pub prefix_hash: Option<u64>,
    pub token_count: usize,
}

#[derive(Debug, Clone)]
pub struct KvConfig {
    /// Number of tokens stored in one fixed-size KV block (e.g., 16).
    pub tokens_per_block: usize,
    /// Byte size of one KV block payload (K + V tensors for `tokens_per_block` tokens).
    pub block_bytes: usize,
    /// Maximum number of blocks resident in RAM simultaneously.
    pub max_ram_blocks: usize,
    /// Backing file path on NVMe/SSD for Tier-2 block swapping.
    pub swap_path: PathBuf,
}

#[derive(Debug, Default, Clone)]
pub struct KvStats {
    pub total_blocks: usize,
    pub ram_blocks_used: usize,
    pub ram_blocks_capacity: usize,
    pub ssd_blocks_swapped: usize,
    pub prefix_cache_hits: u64,
    pub cow_forks: u64,
    pub ssd_evictions: u64,
    pub ssd_reloads: u64,
}

/// `set_colouring`: blocks in successive RAM slots start this many bytes further into their
/// buffers, wrapping after `COLOUR_SPAN` (32 steps of a 128-byte cache line, so 4 KiB of slack
/// at most per buffer).
pub const COLOUR_STEP: usize = 128;
pub const COLOUR_SPAN: usize = 4096;

/// Manages a fixed-capacity RAM pool of KV blocks backed by an NVMe swap file.
pub struct PagedKvPool {
    cfg: KvConfig,
    next_block_id: BlockId,
    /// Fixed RAM slots (`max_ram_blocks` entries). A slot's buffer holds the block's bytes at
    /// `colour_offset(slot)`, with that much slack in front (see `set_colouring`).
    ram_slots: Vec<Option<Vec<u8>>>,
    /// Whether RAM buffers start their block at a slot-dependent offset (`set_colouring`).
    colouring: bool,
    free_ram_slots: Vec<usize>,
    /// LRU queue of RAM-resident block IDs (front = oldest / eviction candidate).
    ram_lru: VecDeque<BlockId>,
    /// Metadata for every live block (RAM or SSD).
    blocks: HashMap<BlockId, BlockMeta>,
    /// Content-addressed prefix table: `prefix_hash -> BlockId`.
    prefix_index: HashMap<u64, BlockId>,
    /// Backing NVMe/SSD swap file.
    swap_file: File,
    next_swap_offset: u64,
    free_swap_offsets: Vec<u64>,
    /// Telemetry counters.
    pub prefix_cache_hits: u64,
    pub cow_forks: u64,
    pub ssd_evictions: u64,
    pub ssd_reloads: u64,
}

impl PagedKvPool {
    pub fn new(cfg: KvConfig) -> Result<Self, KvError> {
        if let Some(parent) = cfg.swap_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let swap_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&cfg.swap_path)?;

        let free_ram_slots = (0..cfg.max_ram_blocks).rev().collect();
        let ram_slots = vec![None; cfg.max_ram_blocks];

        Ok(Self {
            cfg,
            next_block_id: 1,
            ram_slots,
            colouring: false,
            free_ram_slots,
            ram_lru: VecDeque::new(),
            blocks: HashMap::new(),
            prefix_index: HashMap::new(),
            swap_file,
            next_swap_offset: 0,
            free_swap_offsets: Vec::new(),
            prefix_cache_hits: 0,
            cow_forks: 0,
            ssd_evictions: 0,
            ssd_reloads: 0,
        })
    }

    /// Start each RAM slot's block at a different offset in its buffer (a multiple of 128
    /// bytes, up to `COLOUR_SPAN`), so that the same place in blocks held in different slots
    /// does not fall on the same cache sets. Only the RAM buffers change: the swap file and
    /// every byte slice the pool hands out hold exactly the block's `block_bytes`. Call before
    /// any block is allocated (it panics otherwise).
    pub fn set_colouring(&mut self, on: bool) {
        assert!(self.ram_slots.iter().all(Option::is_none), "set_colouring after blocks were allocated");
        self.colouring = on;
    }

    /// Where a slot's block starts in its RAM buffer.
    #[inline]
    pub fn colour_offset(&self, slot: usize) -> usize {
        if self.colouring {
            (slot % (COLOUR_SPAN / COLOUR_STEP)) * COLOUR_STEP
        } else {
            0
        }
    }

    /// A fresh RAM buffer for `slot`, zeroed, with the block's place at `colour_offset(slot)`.
    fn new_ram_buffer(&self, slot: usize) -> Vec<u8> {
        vec![0u8; self.colour_offset(slot) + self.cfg.block_bytes]
    }

    /// The block bytes of a RAM slot's buffer (without the colour slack).
    #[inline]
    fn data(&self, slot: usize) -> Option<&[u8]> {
        let off = self.colour_offset(slot);
        let n = self.cfg.block_bytes;
        self.ram_slots[slot].as_deref().map(|b| &b[off..off + n])
    }

    #[inline]
    fn data_mut(&mut self, slot: usize) -> Option<&mut [u8]> {
        let off = self.colour_offset(slot);
        let n = self.cfg.block_bytes;
        self.ram_slots[slot].as_deref_mut().map(|b| &mut b[off..off + n])
    }

    pub fn config(&self) -> &KvConfig {
        &self.cfg
    }

    pub fn swap_path(&self) -> &Path {
        &self.cfg.swap_path
    }

    /// Deterministic 64-bit FNV-1a chain hash for prefix block deduplication.
    pub fn hash_prefix(parent_hash: u64, tokens: &[TokenId]) -> u64 {
        let mut h: u64 = if parent_hash == 0 {
            0xcbf29ce484222325
        } else {
            parent_hash
        };
        for &t in tokens {
            for b in t.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        h
    }

    /// Allocate a brand-new RAM-resident block (evicting an LRU block to SSD if RAM is full).
    pub fn alloc_block(&mut self, initial_data: Option<&[u8]>) -> Result<BlockId, KvError> {
        let slot = self.acquire_ram_slot()?;
        self.ram_slots[slot] = Some(self.new_ram_buffer(slot));
        if let Some(src) = initial_data {
            let buf = self.data_mut(slot).unwrap();
            let n = src.len().min(buf.len());
            buf[..n].copy_from_slice(&src[..n]);
        }

        let id = self.next_block_id;
        self.next_block_id += 1;

        self.blocks.insert(
            id,
            BlockMeta {
                id,
                ref_count: 1,
                pinned: false,
                tier: BlockTier::Ram(slot),
                prefix_hash: None,
                token_count: 0,
            },
        );
        self.ram_lru.push_back(id);
        Ok(id)
    }

    /// Look up an existing immutable prefix block, incrementing its ref_count on hit.
    pub fn lookup_or_reuse_prefix(&mut self, prefix_hash: u64) -> Option<BlockId> {
        let id = *self.prefix_index.get(&prefix_hash)?;
        if let Some(meta) = self.blocks.get_mut(&id) {
            meta.ref_count += 1;
            self.prefix_cache_hits += 1;
            return Some(id);
        }
        None
    }

    /// Register a filled block in the content-addressed prefix index for sharing.
    pub fn register_prefix(&mut self, id: BlockId, prefix_hash: u64, token_count: usize) -> Result<(), KvError> {
        let meta = self.blocks.get_mut(&id).ok_or(KvError::BlockNotFound(id))?;
        meta.prefix_hash = Some(prefix_hash);
        meta.token_count = token_count;
        self.prefix_index.insert(prefix_hash, id);
        Ok(())
    }

    /// O(1) Copy-on-Write fork: increments ref_count on every block in the chain.
    pub fn fork_blocks(&mut self, block_ids: &[BlockId]) -> Result<Vec<BlockId>, KvError> {
        for &id in block_ids {
            let meta = self.blocks.get_mut(&id).ok_or(KvError::BlockNotFound(id))?;
            meta.ref_count += 1;
        }
        self.cow_forks += 1;
        Ok(block_ids.to_vec())
    }

    /// Prepare a block for mutation. If `ref_count > 1`, allocates a private copy (CoW).
    pub fn ensure_writable(&mut self, id: BlockId) -> Result<BlockId, KvError> {
        let ref_count = self
            .blocks
            .get(&id)
            .ok_or(KvError::BlockNotFound(id))?
            .ref_count;

        if ref_count <= 1 {
            self.ensure_in_ram(id)?;
            return Ok(id);
        }

        // Copy-on-write: bring source into RAM, clone its bytes into a fresh block, dec old ref.
        let cloned_bytes = self.read_block(id)?.to_vec();
        let new_id = self.alloc_block(Some(&cloned_bytes))?;
        self.release_block(id);
        Ok(new_id)
    }

    /// Ensure a block is resident in RAM, transparently paging it back from NVMe SSD if needed.
    pub fn ensure_in_ram(&mut self, id: BlockId) -> Result<usize, KvError> {
        let tier = self
            .blocks
            .get(&id)
            .ok_or(KvError::BlockNotFound(id))?
            .tier;

        match tier {
            BlockTier::Ram(slot) => {
                self.touch_lru(id);
                Ok(slot)
            }
            BlockTier::Ssd(offset) => {
                let slot = self.acquire_ram_slot()?;
                self.ram_slots[slot] = Some(self.new_ram_buffer(slot));
                let off = self.colour_offset(slot);
                let n = self.cfg.block_bytes;
                let buf = self.ram_slots[slot].as_mut().unwrap();
                self.swap_file.read_exact_at(&mut buf[off..off + n], offset)?;
                self.free_swap_offsets.push(offset);

                if let Some(meta) = self.blocks.get_mut(&id) {
                    meta.tier = BlockTier::Ram(slot);
                }
                self.ram_lru.push_back(id);
                self.ssd_reloads += 1;
                Ok(slot)
            }
        }
    }

    /// Read block bytes (reloading from SSD transparently if swapped out).
    pub fn read_block(&mut self, id: BlockId) -> Result<&[u8], KvError> {
        let slot = self.ensure_in_ram(id)?;
        Ok(self.data(slot).unwrap())
    }

    /// Write bytes into a block (reloading from SSD first if needed).
    pub fn write_block(&mut self, id: BlockId, data: &[u8]) -> Result<(), KvError> {
        let slot = self.ensure_in_ram(id)?;
        let buf = self.data_mut(slot).unwrap();
        let n = data.len().min(buf.len());
        buf[..n].copy_from_slice(&data[..n]);
        Ok(())
    }

    /// Explicitly evict a specific block from RAM to the NVMe swap file.
    pub fn evict_block_to_ssd(&mut self, id: BlockId) -> Result<bool, KvError> {
        let (slot, pinned) = match self.blocks.get(&id) {
            Some(m) => match m.tier {
                BlockTier::Ram(s) => (s, m.pinned),
                BlockTier::Ssd(_) => return Ok(false),
            },
            None => return Err(KvError::BlockNotFound(id)),
        };
        if pinned {
            return Ok(false);
        }

        let offset = self.alloc_swap_offset();
        self.swap_file.write_all_at(self.data(slot).unwrap(), offset)?;
        self.ram_slots[slot] = None;

        self.free_ram_slots.push(slot);
        self.ram_lru.retain(|&bid| bid != id);

        if let Some(meta) = self.blocks.get_mut(&id) {
            meta.tier = BlockTier::Ssd(offset);
        }
        self.ssd_evictions += 1;
        Ok(true)
    }

    /// Decrement ref_count and free resources when it hits zero.
    pub fn release_block(&mut self, id: BlockId) {
        let should_free = if let Some(meta) = self.blocks.get_mut(&id) {
            meta.ref_count = meta.ref_count.saturating_sub(1);
            meta.ref_count == 0
        } else {
            false
        };

        if should_free {
            if let Some(meta) = self.blocks.remove(&id) {
                if let Some(ph) = meta.prefix_hash {
                    if self.prefix_index.get(&ph) == Some(&id) {
                        self.prefix_index.remove(&ph);
                    }
                }
                match meta.tier {
                    BlockTier::Ram(slot) => {
                        self.ram_slots[slot] = None;
                        self.free_ram_slots.push(slot);
                        self.ram_lru.retain(|&bid| bid != id);
                    }
                    BlockTier::Ssd(offset) => {
                        self.free_swap_offsets.push(offset);
                    }
                }
            }
        }
    }

    pub fn block_meta(&self, id: BlockId) -> Option<&BlockMeta> {
        self.blocks.get(&id)
    }

    /// Keep a block in RAM (`true`) or let the pool evict it again (`false`).
    /// The inference engine pins a session's blocks while it reads and writes them.
    pub fn set_pinned(&mut self, id: BlockId, pinned: bool) {
        if let Some(meta) = self.blocks.get_mut(&id) {
            meta.pinned = pinned;
        }
    }

    /// The bytes of a block that is in RAM (`None` if it is swapped out or unknown).
    /// Unlike `read_block` this neither reloads nor touches the LRU order.
    pub fn block_bytes(&self, id: BlockId) -> Option<&[u8]> {
        match self.blocks.get(&id)?.tier {
            BlockTier::Ram(slot) => self.data(slot),
            BlockTier::Ssd(_) => None,
        }
    }

    /// Mutable bytes of a block that is in RAM. Call `ensure_writable` first if it may be shared.
    pub fn block_bytes_mut(&mut self, id: BlockId) -> Option<&mut [u8]> {
        match self.blocks.get(&id)?.tier {
            BlockTier::Ram(slot) => self.data_mut(slot),
            BlockTier::Ssd(_) => None,
        }
    }

    /// The RAM slot that holds a block (`None` if it is swapped out or unknown), for
    /// `ram_slot_bytes`. A block keeps its slot until the pool is changed, so a caller that
    /// holds the pool across many reads of pinned blocks can look each block up once.
    pub fn ram_slot_of(&self, id: BlockId) -> Option<usize> {
        match self.blocks.get(&id)?.tier {
            BlockTier::Ram(slot) => Some(slot),
            BlockTier::Ssd(_) => None,
        }
    }

    /// The bytes in a RAM slot from `ram_slot_of` (panics if the slot is empty).
    #[inline]
    pub fn ram_slot_bytes(&self, slot: usize) -> &[u8] {
        self.data(slot).expect("an empty RAM slot")
    }

    /// Mutable bytes in a RAM slot from `ram_slot_of`. Call `ensure_writable` on the block first if it may be shared.
    #[inline]
    pub fn ram_slot_bytes_mut(&mut self, slot: usize) -> &mut [u8] {
        self.data_mut(slot).expect("an empty RAM slot")
    }

    /// Whether some block is already registered under this prefix hash.
    pub fn has_prefix(&self, prefix_hash: u64) -> bool {
        self.prefix_index.contains_key(&prefix_hash)
    }

    pub fn stats(&self) -> KvStats {
        let mut ram_used = 0;
        let mut ssd_used = 0;
        for m in self.blocks.values() {
            match m.tier {
                BlockTier::Ram(_) => ram_used += 1,
                BlockTier::Ssd(_) => ssd_used += 1,
            }
        }
        KvStats {
            total_blocks: self.blocks.len(),
            ram_blocks_used: ram_used,
            ram_blocks_capacity: self.cfg.max_ram_blocks,
            ssd_blocks_swapped: ssd_used,
            prefix_cache_hits: self.prefix_cache_hits,
            cow_forks: self.cow_forks,
            ssd_evictions: self.ssd_evictions,
            ssd_reloads: self.ssd_reloads,
        }
    }

    fn acquire_ram_slot(&mut self) -> Result<usize, KvError> {
        if let Some(slot) = self.free_ram_slots.pop() {
            return Ok(slot);
        }
        // Evict the oldest unpinned block in RAM to NVMe SSD.
        let victim = self
            .ram_lru
            .iter()
            .copied()
            .find(|bid| self.blocks.get(bid).map(|m| !m.pinned).unwrap_or(false))
            .ok_or(KvError::OutOfRam)?;

        self.evict_block_to_ssd(victim)?;
        self.free_ram_slots.pop().ok_or(KvError::OutOfRam)
    }

    fn alloc_swap_offset(&mut self) -> u64 {
        if let Some(off) = self.free_swap_offsets.pop() {
            off
        } else {
            let off = self.next_swap_offset;
            self.next_swap_offset += self.cfg.block_bytes as u64;
            off
        }
    }

    fn touch_lru(&mut self, id: BlockId) {
        self.ram_lru.retain(|&bid| bid != id);
        self.ram_lru.push_back(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pool(name: &str, max_ram_blocks: usize) -> PagedKvPool {
        let swap_path = std::env::temp_dir().join(format!("airt_kv_test_{name}.swap"));
        PagedKvPool::new(KvConfig {
            tokens_per_block: 4,
            block_bytes: 64,
            max_ram_blocks,
            swap_path,
        })
        .unwrap()
    }

    #[test]
    fn ram_to_ssd_eviction_and_transparent_reload() {
        let mut pool = test_pool("evict_reload", 2);

        let b1 = pool.alloc_block(Some(&[0xAA; 64])).unwrap();
        let b2 = pool.alloc_block(Some(&[0xBB; 64])).unwrap();
        // Third block forces LRU eviction of b1 to NVMe swap file.
        let b3 = pool.alloc_block(Some(&[0xCC; 64])).unwrap();

        assert!(matches!(pool.block_meta(b1).unwrap().tier, BlockTier::Ssd(_)));
        assert!(matches!(pool.block_meta(b2).unwrap().tier, BlockTier::Ram(_)));
        assert!(matches!(pool.block_meta(b3).unwrap().tier, BlockTier::Ram(_)));
        assert_eq!(pool.stats().ssd_evictions, 1);

        // Reading b1 transparently reloads it from SSD with exact bit integrity.
        assert_eq!(pool.read_block(b1).unwrap(), &[0xAA; 64]);
        assert_eq!(pool.stats().ssd_reloads, 1);
        assert!(matches!(pool.block_meta(b1).unwrap().tier, BlockTier::Ram(_)));
    }

    #[test]
    fn cow_fork_and_prefix_deduplication() {
        let mut pool = test_pool("cow_prefix", 4);

        let b1 = pool.alloc_block(Some(&[1u8; 64])).unwrap();
        let ph = PagedKvPool::hash_prefix(0, &[10, 20, 30, 40]);
        pool.register_prefix(b1, ph, 4).unwrap();

        // Second session with identical prefix hits the cache (ref_count = 2).
        let reused = pool.lookup_or_reuse_prefix(ph).unwrap();
        assert_eq!(reused, b1);
        assert_eq!(pool.block_meta(b1).unwrap().ref_count, 2);

        // Forking increments ref_count to 3 with O(1) cost.
        let forked = pool.fork_blocks(&[b1]).unwrap();
        assert_eq!(forked, vec![b1]);
        assert_eq!(pool.block_meta(b1).unwrap().ref_count, 3);

        // Mutating a shared block triggers CoW -> fresh private block.
        let private = pool.ensure_writable(b1).unwrap();
        assert_ne!(private, b1);
        assert_eq!(pool.block_meta(b1).unwrap().ref_count, 2);
        assert_eq!(pool.block_meta(private).unwrap().ref_count, 1);
    }

    #[test]
    fn coloured_blocks_read_back_the_same_after_swapping_to_other_slots() {
        for colour in [false, true] {
            let swap_path = std::env::temp_dir().join(format!("airt_kv_test_colour_{colour}_{}.swap", std::process::id()));
            let mut pool = PagedKvPool::new(KvConfig { tokens_per_block: 4, block_bytes: 1000, max_ram_blocks: 3, swap_path }).unwrap();
            pool.set_colouring(colour);
            let pattern = |b: usize| -> Vec<u8> { (0..1000).map(|i| (i * 31 + b * 17 + 5) as u8).collect() };
            // Six blocks through three slots: every block goes to the swap file and back, mostly to another slot.
            let ids: Vec<BlockId> = (0..6).map(|b| pool.alloc_block(Some(&pattern(b))).unwrap()).collect();
            let mut slots_seen = std::collections::HashMap::new();
            for round in 0..4 {
                for b in (0..6).map(|i| (i * [1, 5, 2, 3][round] + round) % 6) {
                    let id = ids[b];
                    let slot = pool.ensure_in_ram(id).unwrap();
                    slots_seen.entry(b).or_insert_with(Vec::new).push(slot);
                    assert_eq!(pool.ram_slot_bytes(slot), &pattern(b)[..], "colour {colour} round {round} block {b}");
                    assert_eq!(pool.block_bytes(id).unwrap(), &pattern(b)[..]);
                    assert_eq!(pool.ram_slot_bytes(slot).len(), 1000);
                    if colour {
                        assert_eq!(pool.colour_offset(slot), slot * COLOUR_STEP);
                    }
                }
            }
            assert!(slots_seen.values().any(|s| s.windows(2).any(|w| w[0] != w[1])), "no block came back to another slot");
            assert!(pool.stats().ssd_reloads > 0);
            // A write through a slot survives a trip through the swap file.
            let slot = pool.ensure_in_ram(ids[0]).unwrap();
            pool.ram_slot_bytes_mut(slot)[999] = 0xee;
            for &id in &ids[1..4] {
                pool.ensure_in_ram(id).unwrap();
            }
            assert_eq!(pool.read_block(ids[0]).unwrap()[999], 0xee);
            // Copy-on-write of a shared block copies the block's bytes, not the slack.
            let shared = pool.fork_blocks(&[ids[2]]).unwrap()[0];
            let private = pool.ensure_writable(shared).unwrap();
            assert_ne!(private, shared);
            assert_eq!(pool.read_block(private).unwrap(), &pattern(2)[..]);
        }
    }

    #[test]
    fn ram_slots_hold_a_blocks_bytes_until_it_is_evicted() {
        let mut pool = test_pool("ram_slots", 2);
        let b1 = pool.alloc_block(Some(&[0x11; 64])).unwrap();
        let slot = pool.ram_slot_of(b1).unwrap();
        assert_eq!(pool.ram_slot_bytes(slot), &[0x11; 64]);
        pool.ram_slot_bytes_mut(slot)[0] = 0x22;
        assert_eq!(pool.block_bytes(b1).unwrap()[0], 0x22);
        // Two more blocks evict b1: it has no RAM slot any more.
        pool.alloc_block(None).unwrap();
        pool.alloc_block(None).unwrap();
        assert_eq!(pool.ram_slot_of(b1), None);
        assert_eq!(pool.ram_slot_of(9999), None);
    }
}
