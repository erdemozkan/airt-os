//! Tiered Paged KV-Cache Manager (RAM <-> NVMe SSD).
//!
//! Core OS-like primitives:
//! - Fixed-size KV blocks (`block_bytes` bytes per `tokens_per_block` tokens)
//! - Copy-on-Write (CoW) reference counting for O(1) `fork_session()`
//! - Content-addressed prefix deduplication across sessions
//! - Transparent LRU eviction from RAM to a backing NVMe/SSD swap file

use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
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
    #[error("the swap file is full ({0} bytes; AIRT_MAX_SWAP_BYTES sets the limit)")]
    SwapFull(u64),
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
    /// For a registered prefix block: the block before it in the chain that registered it
    /// (None for a chain's first block) and its tokens. A lookup must match both.
    pub prefix_parent: Option<BlockId>,
    pub prefix_tokens: Option<Box<[TokenId]>>,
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

/// `set_colouring`: successive superblocks (see `set_superblocks`; a single block each by
/// default) start this many bytes further into their buffers, wrapping after `COLOUR_SPAN`
/// (32 steps of a 128-byte cache line, so 4 KiB of slack at most per buffer).
pub const COLOUR_STEP: usize = 128;
pub const COLOUR_SPAN: usize = 4096;

/// Where a block that needs a RAM slot should go (`alloc_block_at`, `ensure_in_ram_at`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// Anywhere: an empty superblock's start, else the lowest free slot.
    Anywhere,
    /// Right after this block's slot, so a session's positions stay contiguous.
    After(BlockId),
    /// The first block of a session that will grow: the start of a superblock.
    ChainStart,
}

/// Manages a fixed-capacity RAM pool of KV blocks backed by an NVMe swap file.
///
/// RAM is held in superblocks of `run` slots (`set_superblocks`; 1 by default). A block's bytes
/// are `layers` equal pieces (a layer's slots for the block's tokens); inside a superblock each
/// layer's pieces for all `run` slots lie one after another, so the blocks of one session in
/// consecutive slots keep each layer's positions contiguous in memory. A piece can be held as
/// `rows` equal rows (a position's slot each) with `row_pad` unused bytes after each in RAM
/// (`set_row_pad`), so that the distance between positions is not a power of two. The block
/// stays the unit of everything else: reference counts, prefix sharing, copy-on-write, LRU,
/// eviction, and the swap file, which holds a block's pieces in layer order without any pad
/// (the canonical block bytes).
pub struct PagedKvPool {
    cfg: KvConfig,
    next_block_id: BlockId,
    /// Pieces per block (`set_superblocks`).
    layers: usize,
    /// Slots per superblock (`set_superblocks`).
    run: usize,
    /// Rows per piece and the unused bytes after each row in RAM (`set_row_pad`).
    rows: usize,
    row_pad: usize,
    /// One buffer per superblock, allocated when its first slot is taken and dropped when its
    /// last slot is freed; the superblock's data starts at `colour_offset`.
    superblocks: Vec<Option<Vec<u8>>>,
    /// Slots in use in each superblock.
    superblock_used: Vec<usize>,
    /// Whether a slot has held a block since its superblock's buffer was allocated (a fresh
    /// buffer is zero; a reused slot is zeroed when it is taken again).
    slot_dirty: Vec<bool>,
    /// Whether RAM buffers start at a superblock-dependent offset (`set_colouring`).
    colouring: bool,
    free_ram_slots: std::collections::BTreeSet<usize>,
    /// LRU queue of RAM-resident block IDs (front = oldest / eviction candidate).
    ram_lru: VecDeque<BlockId>,
    /// Metadata for every live block (RAM or SSD).
    blocks: HashMap<BlockId, BlockMeta>,
    /// Content-addressed prefix table: `prefix_hash -> BlockId`.
    prefix_index: HashMap<u64, BlockId>,
    /// Backing NVMe/SSD swap file (already unlinked: it lives only as this open handle).
    swap_file: File,
    /// Most bytes the swap file may grow to (`set_swap_limit`).
    max_swap_bytes: u64,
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
        let swap_file = open_swap(&cfg.swap_path)?;

        let n = cfg.max_ram_blocks;
        Ok(Self {
            next_block_id: 1,
            layers: 1,
            run: 1,
            rows: 1,
            row_pad: 0,
            superblocks: vec![None; n],
            superblock_used: vec![0; n],
            slot_dirty: vec![false; n],
            colouring: false,
            free_ram_slots: (0..n).collect(),
            ram_lru: VecDeque::new(),
            blocks: HashMap::new(),
            prefix_index: HashMap::new(),
            swap_file,
            max_swap_bytes: u64::MAX,
            next_swap_offset: 0,
            free_swap_offsets: Vec::new(),
            prefix_cache_hits: 0,
            cow_forks: 0,
            ssd_evictions: 0,
            ssd_reloads: 0,
            cfg,
        })
    }

    /// Hold RAM in superblocks of `run` slots, each block being `layers` equal pieces laid out
    /// piece-major inside the superblock (see the type's documentation). Call before any block
    /// is allocated (it panics otherwise).
    pub fn set_superblocks(&mut self, layers: usize, run: usize) {
        assert!(self.superblocks.iter().all(Option::is_none), "set_superblocks after blocks were allocated");
        assert!(layers > 0 && run > 0 && self.cfg.block_bytes.is_multiple_of(layers), "{} block bytes are not {layers} equal pieces", self.cfg.block_bytes);
        self.layers = layers;
        self.run = run;
        let n = self.cfg.max_ram_blocks.div_ceil(run);
        self.superblocks = vec![None; n];
        self.superblock_used = vec![0; n];
    }

    /// Hold each piece in RAM as `rows` equal rows with `pad` unused bytes after each, so that
    /// row r of a piece starts `r x row_stride()` bytes after the piece. Only the RAM buffers
    /// change: the swap file and every byte copy the pool hands out hold exactly the block's
    /// `block_bytes`, without the pad. Call after `set_superblocks` and before any block is
    /// allocated (it panics otherwise).
    pub fn set_row_pad(&mut self, rows: usize, pad: usize) {
        assert!(self.superblocks.iter().all(Option::is_none), "set_row_pad after blocks were allocated");
        assert!(rows > 0 && self.piece_bytes().is_multiple_of(rows), "{} piece bytes are not {rows} equal rows", self.piece_bytes());
        self.rows = rows;
        self.row_pad = pad;
    }

    /// The distance in RAM from one row of a piece to the next (`set_row_pad`): the row's bytes
    /// plus the pad.
    pub fn row_stride(&self) -> usize {
        self.piece_bytes() / self.rows + self.row_pad
    }

    /// Rows per piece and the pad after each (`set_row_pad`; 1 and 0 by default).
    pub fn row_shape(&self) -> (usize, usize) {
        (self.rows, self.row_pad)
    }

    /// A piece's bytes in RAM, pads included.
    fn ram_piece_bytes(&self) -> usize {
        self.piece_bytes() + self.rows * self.row_pad
    }

    /// Slots per superblock and pieces per block (`set_superblocks`).
    pub fn superblock_shape(&self) -> (usize, usize) {
        (self.run, self.layers)
    }

    /// Start each superblock at a different offset in its buffer (a multiple of 128 bytes, up
    /// to `COLOUR_SPAN`), so that the same place in different superblocks does not fall on the
    /// same cache sets. Only the RAM buffers change: the swap file and every byte copy the pool
    /// hands out hold exactly the block's `block_bytes`. Call before any block is allocated (it
    /// panics otherwise).
    pub fn set_colouring(&mut self, on: bool) {
        assert!(self.superblocks.iter().all(Option::is_none), "set_colouring after blocks were allocated");
        self.colouring = on;
    }

    /// Where a slot's superblock starts in its RAM buffer.
    #[inline]
    pub fn colour_offset(&self, slot: usize) -> usize {
        if self.colouring {
            ((slot / self.run) % (COLOUR_SPAN / COLOUR_STEP)) * COLOUR_STEP
        } else {
            0
        }
    }

    fn piece_bytes(&self) -> usize {
        self.cfg.block_bytes / self.layers
    }

    /// The byte offset of `slot`'s piece `layer` in its superblock's buffer.
    #[inline]
    fn piece_offset(&self, slot: usize, layer: usize) -> usize {
        self.colour_offset(slot) + (layer * self.run + slot % self.run) * self.ram_piece_bytes()
    }

    /// The runs of a slot's bytes: (offset in the superblock's buffer, offset in the canonical
    /// block bytes, length), one per piece, or one per row when rows are padded.
    fn runs(&self, slot: usize) -> Vec<(usize, usize, usize)> {
        let pb = self.piece_bytes();
        let (rows, rb, rs) = if self.row_pad == 0 { (1, pb, pb) } else { (self.rows, pb / self.rows, self.row_stride()) };
        let mut out = Vec::with_capacity(self.layers * rows);
        for l in 0..self.layers {
            let o = self.piece_offset(slot, l);
            for r in 0..rows {
                out.push((o + r * rs, l * pb + r * rb, rb));
            }
        }
        out
    }

    /// A block's canonical bytes (its pieces in layer order) from a RAM slot.
    fn gather(&self, slot: usize) -> Vec<u8> {
        let buf = self.superblocks[slot / self.run].as_deref().expect("an empty RAM slot");
        let mut out = Vec::with_capacity(self.cfg.block_bytes);
        for (o, _, n) in self.runs(slot) {
            out.extend_from_slice(&buf[o..o + n]);
        }
        out
    }

    /// Write canonical block bytes into a RAM slot (at most `block_bytes` of `src`).
    fn scatter(&mut self, slot: usize, src: &[u8]) {
        let runs = self.runs(slot);
        let buf = self.superblocks[slot / self.run].as_deref_mut().expect("an empty RAM slot");
        for (o, c, n) in runs {
            let from = c.min(src.len());
            let to = (c + n).min(src.len());
            buf[o..o + (to - from)].copy_from_slice(&src[from..to]);
        }
    }

    /// Where a RAM slot's block lives: a pointer to its piece 0 and the distance in bytes from
    /// one piece (layer) to the next. Piece `l` starts at `ptr + l * stride`, its row r (with
    /// `set_row_pad`) at `row_stride()` x r further.
    /// The pointer stays valid until the pool is changed (a block keeps its slot, and its
    /// superblock's buffer, while it is in RAM). Call `ensure_writable` on the block first if it
    /// may be shared and will be written.
    pub fn ram_slot_ptr(&mut self, slot: usize) -> (*mut u8, usize) {
        let off = self.piece_offset(slot, 0);
        let stride = self.run * self.ram_piece_bytes();
        let end = off + (self.layers - 1) * stride + self.ram_piece_bytes();
        let buf = self.superblocks[slot / self.run].as_deref_mut().expect("an empty RAM slot");
        assert!(end <= buf.len());
        // SAFETY: in bounds (checked above).
        (unsafe { buf.as_mut_ptr().add(off) }, stride)
    }

    /// Let the swap file grow to at most `bytes`; an eviction beyond that fails with `SwapFull`.
    pub fn set_swap_limit(&mut self, bytes: u64) {
        self.max_swap_bytes = bytes;
    }

    /// Unpin every block (after a request that failed half way).
    pub fn unpin_all(&mut self) {
        for meta in self.blocks.values_mut() {
            meta.pinned = false;
        }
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
        self.alloc_block_after(None, initial_data)
    }

    /// `alloc_block` for the block that follows `after` in a session: it takes the slot right
    /// after `after`'s when that is free and in the same superblock, so that the session's
    /// positions stay contiguous; otherwise the start of an empty superblock, or any free slot.
    pub fn alloc_block_after(&mut self, after: Option<BlockId>, initial_data: Option<&[u8]>) -> Result<BlockId, KvError> {
        self.alloc_block_at(after.map_or(Place::Anywhere, Place::After), false, initial_data)
    }

    /// `alloc_block` with a preferred place. With `evict_to_place` the pool may evict the least
    /// recently used block to put this one where it belongs instead of in a free slot elsewhere:
    /// for a caller that will need more blocks than `free_slots()` anyway (see `acquire_ram_slot`).
    pub fn alloc_block_at(&mut self, place: Place, evict_to_place: bool, initial_data: Option<&[u8]>) -> Result<BlockId, KvError> {
        let slot = self.acquire_ram_slot(place, evict_to_place)?;
        if let Some(src) = initial_data {
            self.scatter(slot, src);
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
                prefix_parent: None,
                prefix_tokens: None,
            },
        );
        self.ram_lru.push_back(id);
        Ok(id)
    }

    /// Look up an existing immutable prefix block, incrementing its ref_count on hit. The hash
    /// only finds the candidate: it is a hit only if the block was registered after the same
    /// `parent` block (None: a chain's first block) with the same `tokens`.
    pub fn lookup_or_reuse_prefix(&mut self, prefix_hash: u64, parent: Option<BlockId>, tokens: &[TokenId]) -> Option<BlockId> {
        let id = *self.prefix_index.get(&prefix_hash)?;
        let meta = self.blocks.get_mut(&id)?;
        if meta.prefix_parent != parent || meta.prefix_tokens.as_deref() != Some(tokens) {
            return None;
        }
        meta.ref_count += 1;
        self.prefix_cache_hits += 1;
        Some(id)
    }

    /// Register a filled block in the content-addressed prefix index for sharing: it holds
    /// `tokens` and follows `parent` in its chain (None for a chain's first block). A hash that
    /// is already registered keeps its block.
    pub fn register_prefix(&mut self, id: BlockId, prefix_hash: u64, parent: Option<BlockId>, tokens: &[TokenId]) -> Result<(), KvError> {
        if self.prefix_index.contains_key(&prefix_hash) {
            return Ok(());
        }
        let meta = self.blocks.get_mut(&id).ok_or(KvError::BlockNotFound(id))?;
        meta.prefix_hash = Some(prefix_hash);
        meta.token_count = tokens.len();
        meta.prefix_parent = parent;
        meta.prefix_tokens = Some(tokens.into());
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
        self.ensure_writable_after(id, None)
    }

    /// `ensure_writable`, placing a private copy after `after` as `alloc_block_after` does.
    pub fn ensure_writable_after(&mut self, id: BlockId, after: Option<BlockId>) -> Result<BlockId, KvError> {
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
        let cloned_bytes = self.read_block(id)?;
        let new_id = self.alloc_block_after(after, Some(&cloned_bytes))?;
        self.release_block(id);
        Ok(new_id)
    }

    /// Ensure a block is resident in RAM, transparently paging it back from NVMe SSD if needed.
    pub fn ensure_in_ram(&mut self, id: BlockId) -> Result<usize, KvError> {
        self.ensure_in_ram_after(id, None)
    }

    /// `ensure_in_ram`, a block paged back in going after `after` as `alloc_block_after` places
    /// it (a chain reloaded block by block stays contiguous).
    pub fn ensure_in_ram_after(&mut self, id: BlockId, after: Option<BlockId>) -> Result<usize, KvError> {
        self.ensure_in_ram_at(id, after.map_or(Place::Anywhere, Place::After), false)
    }

    /// `ensure_in_ram` with a preferred place for a block paged back in, `evict_to_place` as in
    /// `alloc_block_at` (see `acquire_ram_slot`).
    pub fn ensure_in_ram_at(&mut self, id: BlockId, place: Place, evict_to_place: bool) -> Result<usize, KvError> {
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
                let slot = self.acquire_ram_slot(place, evict_to_place)?;
                let mut buf = vec![0u8; self.cfg.block_bytes];
                if let Err(e) = self.swap_file.read_exact_at(&mut buf, offset) {
                    // The block stays in the swap file; the slot goes back.
                    self.free_slot(slot);
                    return Err(e.into());
                }
                self.scatter(slot, &buf);
                self.wipe_swap(offset);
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

    /// A copy of a block's bytes (reloading it from SSD transparently if swapped out).
    pub fn read_block(&mut self, id: BlockId) -> Result<Vec<u8>, KvError> {
        let slot = self.ensure_in_ram(id)?;
        Ok(self.gather(slot))
    }

    /// Write bytes into a block (reloading from SSD first if needed).
    pub fn write_block(&mut self, id: BlockId, data: &[u8]) -> Result<(), KvError> {
        let slot = self.ensure_in_ram(id)?;
        self.scatter(slot, &data[..data.len().min(self.cfg.block_bytes)]);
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

        let offset = self.alloc_swap_offset()?;
        if let Err(e) = self.swap_file.write_all_at(&self.gather(slot), offset) {
            self.free_swap_offsets.push(offset);
            return Err(e.into());
        }
        self.free_slot(slot);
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
                        self.free_slot(slot);
                        self.ram_lru.retain(|&bid| bid != id);
                    }
                    BlockTier::Ssd(offset) => {
                        self.wipe_swap(offset);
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

    /// A copy of the bytes of a block that is in RAM (`None` if it is swapped out or unknown).
    /// Unlike `read_block` this neither reloads nor touches the LRU order.
    pub fn block_bytes(&self, id: BlockId) -> Option<Vec<u8>> {
        match self.blocks.get(&id)?.tier {
            BlockTier::Ram(slot) => Some(self.gather(slot)),
            BlockTier::Ssd(_) => None,
        }
    }

    /// The RAM slot that holds a block (`None` if it is swapped out or unknown), for
    /// `ram_slot_ptr`. A block keeps its slot until the pool is changed, so a caller that
    /// holds the pool across many reads of pinned blocks can look each block up once.
    pub fn ram_slot_of(&self, id: BlockId) -> Option<usize> {
        match self.blocks.get(&id)?.tier {
            BlockTier::Ram(slot) => Some(slot),
            BlockTier::Ssd(_) => None,
        }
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

    /// A free slot for a new block, taken and zeroed. In order of preference: the slot right after
    /// `After(b)`'s block when it is free and in the same superblock; the first slot of an empty
    /// superblock; with `evict_to_place` (the caller needs more blocks than are free, so the pool
    /// will evict for it anyway), the slot of the least recently used unpinned block if that is
    /// where the block should go (right after b's, or else the first slot of a superblock),
    /// evicting that block; the lowest free slot; else the least recently used unpinned block's
    /// slot, evicting it (or the first slot of its superblock if that leaves the superblock
    /// empty). Only ever one block is evicted, the one plain LRU would evict next, so a full pool
    /// places a session's blocks one after another wherever the session it replaces lay that way.
    fn acquire_ram_slot(&mut self, place: Place, evict_to_place: bool) -> Result<usize, KvError> {
        let after = match place {
            Place::After(id) => Some(id),
            _ => None,
        };
        let after_slot = after.and_then(|id| self.ram_slot_of(id));
        // A chain's start, or a chain crossing into the next superblock, wants a superblock's first slot.
        let wants_start = place == Place::ChainStart || after_slot.is_some_and(|s| (s + 1) % self.run == 0);
        let want = after_slot.map(|s| s + 1).filter(|&s| s % self.run != 0 && s < self.cfg.max_ram_blocks);
        let empty = (0..self.superblock_used.len()).find(|&sb| self.superblock_used[sb] == 0).map(|sb| sb * self.run).filter(|s| self.free_ram_slots.contains(s));
        let slot = if let Some(s) = want.filter(|s| self.free_ram_slots.contains(s)) {
            s
        } else if let Some(s) = empty {
            s
        } else {
            let victim = self.lru_victim();
            let victim_slot = victim.and_then(|id| self.ram_slot_of(id));
            let placed = evict_to_place
                && match (victim_slot, want) {
                    // The slot after the chain is taken (by a block in use): start a superblock instead.
                    (Some(vs), Some(w)) => vs == w || (self.run > 1 && vs % self.run == 0),
                    (Some(vs), None) => wants_start && vs % self.run == 0,
                    (None, _) => false,
                };
            if let (true, Some(v), Some(vs)) = (placed, victim, victim_slot) {
                self.evict_block_to_ssd(v)?;
                vs
            } else if let Some(&s) = self.free_ram_slots.iter().next() {
                s
            } else {
                let v = victim.ok_or(KvError::OutOfRam)?;
                let vs = victim_slot.ok_or(KvError::OutOfRam)?;
                self.evict_block_to_ssd(v)?;
                let sb = vs / self.run;
                if self.superblock_used[sb] == 0 { sb * self.run } else { vs }
            }
        };
        self.take_slot(slot);
        Ok(slot)
    }

    /// RAM slots that hold no block.
    pub fn free_slots(&self) -> usize {
        self.free_ram_slots.len()
    }

    /// The least recently used block in RAM that is not pinned (the next one to evict).
    fn lru_victim(&self) -> Option<BlockId> {
        self.ram_lru.iter().copied().find(|bid| self.blocks.get(bid).is_some_and(|m| !m.pinned))
    }

    /// Mark a free slot used: its superblock's buffer is allocated if needed (zeroed, and only
    /// committed by the OS as it is written), and a slot used before is zeroed.
    fn take_slot(&mut self, slot: usize) {
        assert!(self.free_ram_slots.remove(&slot), "slot {slot} is not free");
        let sb = slot / self.run;
        if self.superblocks[sb].is_none() {
            let len = self.colour_offset(slot) + self.run * self.layers * self.ram_piece_bytes();
            self.superblocks[sb] = Some(vec![0u8; len]);
            for s in sb * self.run..((sb + 1) * self.run).min(self.slot_dirty.len()) {
                self.slot_dirty[s] = false;
            }
        }
        if self.slot_dirty[slot] {
            let pb = self.ram_piece_bytes();
            let offsets: Vec<usize> = (0..self.layers).map(|l| self.piece_offset(slot, l)).collect();
            let buf = self.superblocks[sb].as_deref_mut().unwrap();
            for o in offsets {
                buf[o..o + pb].fill(0);
            }
        }
        self.slot_dirty[slot] = true;
        self.superblock_used[sb] += 1;
    }

    /// Return a slot to the free set; a superblock with no slot in use gives its buffer back.
    fn free_slot(&mut self, slot: usize) {
        let sb = slot / self.run;
        self.free_ram_slots.insert(slot);
        self.superblock_used[sb] -= 1;
        if self.superblock_used[sb] == 0 {
            self.superblocks[sb] = None;
        }
    }

    /// Overwrite the block-sized place at `offset` in the swap file with zeros: a block's
    /// cache (chat state) does not stay on the disk once the pool lets it go. Best effort: a
    /// failed write leaves the place as it was (it is still reused, and overwritten, later).
    fn wipe_swap(&self, offset: u64) {
        let _ = self.swap_file.write_all_at(&vec![0u8; self.cfg.block_bytes], offset);
    }

    fn alloc_swap_offset(&mut self) -> Result<u64, KvError> {
        if let Some(off) = self.free_swap_offsets.pop() {
            return Ok(off);
        }
        let off = self.next_swap_offset;
        let end = off.saturating_add(self.cfg.block_bytes as u64);
        if end > self.max_swap_bytes {
            return Err(KvError::SwapFull(self.max_swap_bytes));
        }
        self.next_swap_offset = end;
        Ok(off)
    }

    fn touch_lru(&mut self, id: BlockId) {
        if self.ram_lru.back() == Some(&id) {
            return;
        }
        self.ram_lru.retain(|&bid| bid != id);
        self.ram_lru.push_back(id);
    }
}

/// When the pool goes (a model load replaces it, or the daemon ends normally), every block
/// still in the swap file is overwritten with zeros before the file is closed.
impl Drop for PagedKvPool {
    fn drop(&mut self) {
        let held: Vec<u64> = self.blocks.values().filter_map(|m| match m.tier {
            BlockTier::Ssd(off) => Some(off),
            BlockTier::Ram(_) => None,
        }).collect();
        for off in held {
            self.wipe_swap(off);
        }
        let _ = self.swap_file.sync_data();
    }
}

/// Open a new swap file at `path` for reading and writing, mode 0600, without following a
/// symlink, and unlink it at once: its bytes then live only as long as the open handle. A
/// regular file of this user already at `path` (left by a crash) is replaced; anything else
/// there is an error.
fn open_swap(path: &Path) -> Result<File, KvError> {
    use std::os::unix::fs::MetadataExt;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let open = || OpenOptions::new().read(true).write(true).create_new(true).mode(0o600).custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC).open(path);
    let file = match open() {
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let meta = std::fs::symlink_metadata(path)?;
            // SAFETY: geteuid has no preconditions.
            if !meta.file_type().is_file() || meta.uid() != unsafe { libc::geteuid() } {
                return Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, format!("{} exists and is not a swap file of this user", path.display())).into());
            }
            std::fs::remove_file(path)?;
            open()?
        }
        other => other?,
    };
    std::fs::remove_file(path)?;
    Ok(file)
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
        pool.register_prefix(b1, ph, None, &[10, 20, 30, 40]).unwrap();

        // Second session with identical prefix hits the cache (ref_count = 2).
        let reused = pool.lookup_or_reuse_prefix(ph, None, &[10, 20, 30, 40]).unwrap();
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

    /// A pool of `max` blocks of 1000 bytes in superblocks of `run` slots, each block 4 pieces.
    fn shaped_pool(name: &str, max: usize, run: usize, colour: bool) -> PagedKvPool {
        let swap_path = std::env::temp_dir().join(format!("airt_kv_test_{name}_{run}_{colour}_{}.swap", std::process::id()));
        let mut pool = PagedKvPool::new(KvConfig { tokens_per_block: 4, block_bytes: 1000, max_ram_blocks: max, swap_path }).unwrap();
        pool.set_superblocks(if run == 1 { 1 } else { 4 }, run);
        pool.set_colouring(colour);
        pool
    }

    /// `shaped_pool` with each piece held as 5 rows of 50 bytes and `pad` bytes after each row.
    fn padded_pool(name: &str, max: usize, run: usize, colour: bool, pad: usize) -> PagedKvPool {
        let mut pool = shaped_pool(name, max, run, colour);
        pool.set_row_pad(5, pad);
        pool
    }

    fn pattern(b: usize) -> Vec<u8> {
        (0..1000).map(|i| (i * 31 + b * 17 + 5) as u8).collect()
    }

    #[test]
    fn blocks_read_back_the_same_after_swapping_to_other_slots() {
        for (run, colour, pad) in [(1, false, 0), (1, true, 0), (3, false, 0), (3, true, 0), (3, false, 128), (3, true, 64), (1, false, 128)] {
            let mut pool = if pad == 0 { shaped_pool("swap", 3, run, colour) } else { padded_pool("swap_pad", 3, run, colour, pad) };
            // Six blocks through three slots: every block goes to the swap file and back, mostly to another slot.
            let ids: Vec<BlockId> = (0..6).map(|b| pool.alloc_block(Some(&pattern(b))).unwrap()).collect();
            let mut slots_seen = std::collections::HashMap::new();
            for round in 0..4 {
                for b in (0..6).map(|i| (i * [1, 5, 2, 3][round] + round) % 6) {
                    let id = ids[b];
                    let slot = pool.ensure_in_ram(id).unwrap();
                    slots_seen.entry(b).or_insert_with(Vec::new).push(slot);
                    assert_eq!(pool.block_bytes(id).unwrap(), pattern(b), "run {run} colour {colour} pad {pad} round {round} block {b}");
                    if colour {
                        assert_eq!(pool.colour_offset(slot), (slot / run) * COLOUR_STEP);
                    }
                }
            }
            assert!(slots_seen.values().any(|s| s.windows(2).any(|w| w[0] != w[1])), "no block came back to another slot: run {run} colour {colour} pad {pad} {slots_seen:?}");
            assert!(pool.stats().ssd_reloads > 0);
            // A write survives a trip through the swap file.
            pool.write_block(ids[0], &pattern(9)).unwrap();
            for &id in &ids[1..4] {
                pool.ensure_in_ram(id).unwrap();
            }
            assert_eq!(pool.read_block(ids[0]).unwrap(), pattern(9));
            // Copy-on-write of a shared block copies the block's bytes.
            let shared = pool.fork_blocks(&[ids[2]]).unwrap()[0];
            let private = pool.ensure_writable(shared).unwrap();
            assert_ne!(private, shared);
            assert_eq!(pool.read_block(private).unwrap(), pattern(2));
            assert_eq!(pool.read_block(shared).unwrap(), pattern(2));
        }
    }

    #[test]
    fn a_growing_chain_takes_consecutive_slots_and_falls_back_when_it_cannot() {
        let mut pool = shaped_pool("place", 12, 4, true);
        // One session's blocks fill a superblock in order, then start the next empty one.
        let mut chain = vec![pool.alloc_block(None).unwrap()];
        for _ in 0..4 {
            let after = *chain.last().unwrap();
            chain.push(pool.alloc_block_after(Some(after), None).unwrap());
        }
        let slots: Vec<usize> = chain.iter().map(|&id| pool.ram_slot_of(id).unwrap()).collect();
        assert_eq!(slots, vec![0, 1, 2, 3, 4]);
        // A new session starts in an empty superblock.
        let other = pool.alloc_block(None).unwrap();
        assert_eq!(pool.ram_slot_of(other), Some(8));
        // The slot after a block is taken: fall back to the lowest free slot.
        let behind = pool.alloc_block_after(Some(chain[1]), None).unwrap();
        assert_eq!(pool.ram_slot_of(behind), Some(5));
        // Following the other session again is consecutive.
        let next = pool.alloc_block_after(Some(other), None).unwrap();
        assert_eq!(pool.ram_slot_of(next), Some(9));
        // A fork shares the blocks; its copy of the last block follows its previous block when it can.
        let forked = pool.fork_blocks(&[other, next]).unwrap();
        pool.release_block(behind);
        let copy = pool.ensure_writable_after(forked[1], Some(chain[4])).unwrap();
        assert_ne!(copy, forked[1]);
        assert_eq!(pool.ram_slot_of(copy), Some(5));
        // A shared prefix: the second session continues right after it while the slot is free.
        let prefix = pool.alloc_block(Some(&pattern(1))).unwrap();
        pool.register_prefix(prefix, 77, None, &[1, 2, 3, 4]).unwrap();
        let reused = pool.lookup_or_reuse_prefix(77, None, &[1, 2, 3, 4]).unwrap();
        assert_eq!(reused, prefix);
        let after_prefix = pool.alloc_block_after(Some(reused), None).unwrap();
        assert_eq!(pool.ram_slot_of(after_prefix).unwrap(), pool.ram_slot_of(prefix).unwrap() + 1);
    }

    #[test]
    fn pieces_lie_layer_by_layer_across_a_superblock() {
        let mut pool = shaped_pool("pieces", 8, 4, true);
        let a = pool.alloc_block(None).unwrap();
        let b = pool.alloc_block_after(Some(a), None).unwrap();
        let (pa, stride) = pool.ram_slot_ptr(pool.ram_slot_of(a).unwrap());
        let (pb, stride_b) = pool.ram_slot_ptr(pool.ram_slot_of(b).unwrap());
        assert_eq!((stride, stride_b), (4 * 250, 4 * 250));
        // Block b's piece l follows block a's piece l directly.
        assert_eq!(pb as usize - pa as usize, 250);
        // Writing through the pointer lands in the block's canonical bytes.
        for l in 0..4 {
            // SAFETY: piece l of block b, 250 bytes, inside the superblock.
            unsafe { std::ptr::write_bytes(pb.add(l * stride), l as u8 + 1, 250) };
        }
        let bytes = pool.block_bytes(b).unwrap();
        for l in 0..4 {
            assert!(bytes[l * 250..(l + 1) * 250].iter().all(|&v| v == l as u8 + 1));
        }
        assert!(pool.block_bytes(a).unwrap().iter().all(|&v| v == 0));
    }

    #[test]
    fn a_superblock_gives_its_memory_back_and_a_reused_slot_starts_zeroed() {
        let mut pool = shaped_pool("memory", 8, 4, false);
        let a = pool.alloc_block(Some(&pattern(3))).unwrap();
        let b = pool.alloc_block_after(Some(a), Some(&pattern(4))).unwrap();
        pool.release_block(a);
        // b still holds the superblock; a's slot is taken again and reads as zeros.
        let c = pool.alloc_block(None).unwrap();
        let slot_c = pool.ram_slot_of(c).unwrap();
        assert!(slot_c == 0 || slot_c == 4);
        assert!(pool.block_bytes(c).unwrap().iter().all(|&v| v == 0));
        assert_eq!(pool.block_bytes(b).unwrap(), pattern(4));
        pool.release_block(b);
        pool.release_block(c);
        assert!(pool.superblocks.iter().all(Option::is_none));
    }

    #[test]
    fn padded_rows_keep_a_uniform_stride_and_the_pad_stays_out_of_the_block_bytes() {
        let mut pool = padded_pool("rows", 8, 4, false, 128);
        assert_eq!(pool.row_stride(), 50 + 128);
        let a = pool.alloc_block(Some(&pattern(1))).unwrap();
        let b = pool.alloc_block_after(Some(a), Some(&pattern(2))).unwrap();
        let (pa, stride) = pool.ram_slot_ptr(pool.ram_slot_of(a).unwrap());
        let (pb, _) = pool.ram_slot_ptr(pool.ram_slot_of(b).unwrap());
        // A layer's rows go on at the same stride from block a into block b.
        assert_eq!(pb as usize - pa as usize, 5 * 178);
        assert_eq!(stride, 4 * 5 * 178);
        // Row r of piece l holds canonical bytes l x 250 + r x 50 ..; the pad after it is not part of the block.
        let want = pattern(2);
        for l in 0..4 {
            for r in 0..5 {
                // SAFETY: row r of piece l of block b and its pad, inside the superblock.
                let row = unsafe { std::slice::from_raw_parts_mut(pb.add(l * stride + r * 178), 178) };
                assert_eq!(&row[..50], &want[l * 250 + r * 50..l * 250 + r * 50 + 50]);
                assert!(row[50..].iter().all(|&v| v == 0));
                row[50..].fill(0xEE);
            }
        }
        assert_eq!(pool.block_bytes(b).unwrap(), pattern(2));
        assert_eq!(pool.block_bytes(a).unwrap(), pattern(1));
        // Through the swap file and back (to another slot): the same bytes, no pad.
        pool.evict_block_to_ssd(b).unwrap();
        let BlockTier::Ssd(off) = pool.block_meta(b).unwrap().tier else { panic!("b is not in the swap file") };
        // The swap file has no name any more: read it through the pool's handle.
        assert!(!pool.swap_path().exists());
        let mut file = vec![0u8; pool.swap_file.metadata().unwrap().len() as usize];
        pool.swap_file.read_exact_at(&mut file, 0).unwrap();
        assert_eq!(file.len(), 1000);
        assert_eq!(&file[off as usize..off as usize + 1000], &pattern(2)[..]);
        assert_eq!(pool.read_block(b).unwrap(), pattern(2));
    }

    /// A chain of `n` new blocks, each after the last, with `pattern(base + i)` as its bytes,
    /// evicting to keep them together when it needs more blocks than are free (as airtd does).
    fn chain(pool: &mut PagedKvPool, n: usize, base: usize) -> Vec<BlockId> {
        let evict = n > pool.free_slots();
        let mut ids: Vec<BlockId> = Vec::new();
        for i in 0..n {
            let place = ids.last().map_or(Place::ChainStart, |&id| Place::After(id));
            ids.push(pool.alloc_block_at(place, evict, Some(&pattern(base + i))).unwrap());
        }
        ids
    }

    fn slots(pool: &PagedKvPool, ids: &[BlockId]) -> Vec<Option<usize>> {
        ids.iter().map(|&id| pool.ram_slot_of(id)).collect()
    }

    #[test]
    fn a_new_chain_in_a_full_pool_takes_the_place_of_the_least_recently_used_chain() {
        // Two superblocks of 4; chains of 3 leave one stray free slot in each.
        let mut pool = shaped_pool("lru_place", 8, 4, false);
        let a = chain(&mut pool, 3, 0);
        let b = chain(&mut pool, 3, 10);
        assert_eq!(slots(&pool, &a), vec![Some(0), Some(1), Some(2)]);
        assert_eq!(slots(&pool, &b), vec![Some(4), Some(5), Some(6)]);
        // The third chain evicts a's blocks one by one and lies where a lay, not in the stray slots 3 and 7.
        let c = chain(&mut pool, 3, 20);
        assert_eq!(slots(&pool, &c), vec![Some(0), Some(1), Some(2)]);
        assert_eq!(pool.stats().ssd_evictions, 3);
        assert!(a.iter().all(|&id| pool.ram_slot_of(id).is_none()));
        // A fourth block of c crosses into the next superblock: b's oldest block is at its start.
        let after = *c.last().unwrap();
        let c3 = pool.alloc_block_at(Place::After(after), true, Some(&pattern(23))).unwrap();
        assert_eq!(pool.ram_slot_of(c3), Some(3), "the stray slot right after c's last block is taken first");
        let c4 = pool.alloc_block_at(Place::After(c3), true, Some(&pattern(24))).unwrap();
        assert_eq!(pool.ram_slot_of(c4), Some(4));
        assert_eq!(pool.stats().ssd_evictions, 4);
        // Everything reads back: a and b's evicted block from the swap file, c from RAM.
        for (i, &id) in a.iter().enumerate() {
            assert_eq!(pool.read_block(id).unwrap(), pattern(i));
        }
        assert_eq!(pool.read_block(b[0]).unwrap(), pattern(10));
        assert_eq!(pool.read_block(c4).unwrap(), pattern(24));
    }

    #[test]
    fn pinned_blocks_are_never_evicted_for_placement_and_a_growing_chain_is_not_starved() {
        let mut pool = shaped_pool("lru_pinned", 8, 4, false);
        let a = chain(&mut pool, 3, 0);
        let b = chain(&mut pool, 3, 10);
        for &id in &a {
            pool.set_pinned(id, true);
        }
        // a is pinned: the new chain (3 blocks, more than the 2 free slots) goes where b lay.
        let c = chain(&mut pool, 3, 20);
        assert_eq!(slots(&pool, &c), vec![Some(4), Some(5), Some(6)]);
        assert!(a.iter().all(|&id| pool.ram_slot_of(id).is_some()));
        // A chain that pins its own blocks as it grows takes every unpinned slot, then runs out
        // of room without evicting itself.
        for &id in &c {
            pool.set_pinned(id, true);
        }
        let mut grown = c.clone();
        let mut err = None;
        for i in 0..4 {
            match pool.alloc_block_after(grown.last().copied(), Some(&pattern(30 + i))) {
                Ok(id) => {
                    pool.set_pinned(id, true);
                    grown.push(id);
                }
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        assert!(matches!(err, Some(KvError::OutOfRam)));
        assert_eq!(grown.len(), 5, "c grows into the two stray slots");
        assert!(grown.iter().chain(&a).all(|&id| pool.ram_slot_of(id).is_some()));
        assert!(b.iter().all(|&id| pool.ram_slot_of(id).is_none()));
        // b is in the swap file, and comes back intact once a's blocks are let go.
        assert!(b.iter().all(|&id| matches!(pool.block_meta(id).unwrap().tier, BlockTier::Ssd(_))));
        for &id in &a {
            pool.set_pinned(id, false);
        }
        for (i, &id) in b.iter().enumerate() {
            assert_eq!(pool.read_block(id).unwrap(), pattern(10 + i));
        }
    }

    #[test]
    fn a_chain_that_fits_in_the_free_slots_takes_them_without_evicting() {
        let mut pool = shaped_pool("lru_fits", 8, 4, false);
        let _a = chain(&mut pool, 3, 0);
        let _b = chain(&mut pool, 3, 10);
        // Two blocks, two free slots (3 and 7): no eviction, even though they are not together.
        let c = chain(&mut pool, 2, 20);
        assert_eq!(slots(&pool, &c), vec![Some(3), Some(7)]);
        assert_eq!(pool.stats().ssd_evictions, 0);
    }

    #[test]
    fn a_chain_whose_next_slot_is_in_use_starts_a_superblock_rather_than_a_stray_slot() {
        // a's first block is a shared prefix that b reuses; c then reuses it too while b's next slot is b's.
        let mut pool = shaped_pool("lru_busy", 12, 4, false);
        let a = chain(&mut pool, 3, 0);
        pool.register_prefix(a[0], 7, None, &[7; 4]).unwrap();
        let _b = chain(&mut pool, 4, 10);
        let _x = chain(&mut pool, 3, 20);
        assert_eq!(pool.free_slots(), 2);
        // c: the shared block (slot 0), then 3 blocks; slot 1 holds a[1], which is in use and not the oldest block.
        let shared = pool.lookup_or_reuse_prefix(7, None, &[7; 4]).unwrap();
        pool.ensure_in_ram_at(shared, Place::ChainStart, true).unwrap();
        pool.set_pinned(shared, true);
        pool.ensure_in_ram(a[1]).unwrap();
        pool.ensure_in_ram(a[2]).unwrap();
        let mut c = vec![shared];
        for i in 0..3 {
            let id = pool.alloc_block_at(Place::After(*c.last().unwrap()), true, Some(&pattern(30 + i))).unwrap();
            pool.set_pinned(id, true);
            c.push(id);
        }
        // b was the least recently used chain: c's own blocks take its superblock (4, 5, 6), not the stray slots.
        assert_eq!(slots(&pool, &c), vec![Some(0), Some(4), Some(5), Some(6)]);
        assert_eq!(pool.block_bytes(shared).unwrap(), pattern(0));
    }

    #[test]
    fn a_pool_with_room_does_not_evict_to_place_a_chain() {
        // Four superblocks of 4, none empty but 8 slots free: a new chain uses free slots.
        let mut pool = shaped_pool("lru_room", 16, 4, false);
        let mut chains = Vec::new();
        for c in 0..4 {
            chains.push(chain(&mut pool, 2, 10 * c));
        }
        let d = chain(&mut pool, 3, 50);
        assert_eq!(pool.stats().ssd_evictions, 0);
        assert!(slots(&pool, &d).iter().all(Option::is_some));
    }

    #[test]
    fn a_chain_paged_back_in_after_its_previous_block_stays_contiguous() {
        let mut pool = shaped_pool("lru_reload", 8, 4, false);
        let a = chain(&mut pool, 4, 0);
        let b = chain(&mut pool, 4, 10);
        for &id in &a {
            pool.evict_block_to_ssd(id).unwrap();
        }
        let c = chain(&mut pool, 4, 20);
        assert_eq!(slots(&pool, &c), vec![Some(0), Some(1), Some(2), Some(3)]);
        // a comes back block by block, each after the one before: it replaces b (the least recently used), in order.
        let mut place = Place::ChainStart;
        for &id in &a {
            pool.ensure_in_ram_at(id, place, true).unwrap();
            pool.set_pinned(id, true);
            place = Place::After(id);
        }
        assert_eq!(slots(&pool, &a), vec![Some(4), Some(5), Some(6), Some(7)]);
        for (i, &id) in a.iter().enumerate() {
            assert_eq!(pool.block_bytes(id).unwrap(), pattern(i));
        }
        assert!(b.iter().all(|&id| pool.ram_slot_of(id).is_none()));
    }

    #[test]
    fn a_shared_prefix_is_reused_while_its_neighbours_are_evicted() {
        let mut pool = shaped_pool("lru_prefix", 8, 4, false);
        let a = chain(&mut pool, 3, 0);
        pool.register_prefix(a[0], 501, None, &[5, 0, 1, 0]).unwrap();
        let _b = chain(&mut pool, 4, 10);
        // A new session reuses a's first block; its own blocks follow it while a's others go to the swap file.
        let shared = pool.lookup_or_reuse_prefix(501, None, &[5, 0, 1, 0]).unwrap();
        assert_eq!(shared, a[0]);
        pool.ensure_in_ram_at(shared, Place::ChainStart, true).unwrap();
        pool.set_pinned(shared, true);
        let mut s = vec![shared];
        for i in 0..3 {
            let id = pool.alloc_block_at(Place::After(*s.last().unwrap()), true, Some(&pattern(40 + i))).unwrap();
            pool.set_pinned(id, true);
            s.push(id);
        }
        assert_eq!(slots(&pool, &s), vec![Some(0), Some(1), Some(2), Some(3)]);
        assert_eq!(pool.block_bytes(shared).unwrap(), pattern(0));
        assert_eq!(pool.read_block(a[1]).unwrap(), pattern(1));
        assert_eq!(pool.read_block(a[2]).unwrap(), pattern(2));
        // Copy-on-write of the shared block (both sessions hold it) gives a private copy with the same bytes.
        let private = pool.ensure_writable_after(shared, None).unwrap();
        assert_ne!(private, shared);
        assert_eq!(pool.read_block(private).unwrap(), pattern(0));
    }

    #[test]
    fn a_prefix_hit_needs_the_same_tokens_and_parent_and_a_mismatch_keeps_the_block() {
        let mut pool = test_pool("prefix_exact", 8);
        let a = pool.alloc_block(None).unwrap();
        let b = pool.alloc_block(None).unwrap();
        let h = PagedKvPool::hash_prefix(0, &[1, 2, 3, 4]);
        pool.register_prefix(a, h, None, &[1, 2, 3, 4]).unwrap();
        // The same hash with other tokens, or after another block: a miss, nothing counted.
        assert_eq!(pool.lookup_or_reuse_prefix(h, None, &[9, 9, 9, 9]), None);
        assert_eq!(pool.lookup_or_reuse_prefix(h, Some(b), &[1, 2, 3, 4]), None);
        assert_eq!((pool.block_meta(a).unwrap().ref_count, pool.prefix_cache_hits), (1, 0));
        // Registering another block under the hash does not replace the first.
        pool.register_prefix(b, h, None, &[9, 9, 9, 9]).unwrap();
        assert_eq!(pool.lookup_or_reuse_prefix(h, None, &[9, 9, 9, 9]), None);
        assert_eq!(pool.lookup_or_reuse_prefix(h, None, &[1, 2, 3, 4]), Some(a));
        // A second block chained after a.
        let c = pool.alloc_block(None).unwrap();
        let h2 = PagedKvPool::hash_prefix(h, &[5, 6, 7, 8]);
        pool.register_prefix(c, h2, Some(a), &[5, 6, 7, 8]).unwrap();
        assert_eq!(pool.lookup_or_reuse_prefix(h2, Some(b), &[5, 6, 7, 8]), None);
        assert_eq!(pool.lookup_or_reuse_prefix(h2, Some(a), &[5, 6, 7, 8]), Some(c));
    }

    #[test]
    fn the_swap_file_is_private_unlinked_and_never_follows_a_symlink() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("airt_kv_swapfile_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("kv.swap");
        let cfg = |p: &Path| KvConfig { tokens_per_block: 4, block_bytes: 64, max_ram_blocks: 1, swap_path: p.to_path_buf() };
        // A file left at the path by an earlier run is replaced.
        std::fs::write(&path, b"old").unwrap();
        let mut pool = PagedKvPool::new(cfg(&path)).unwrap();
        assert!(!path.exists(), "the swap file keeps a name");
        assert_eq!(pool.swap_file.metadata().unwrap().permissions().mode() & 0o777, 0o600);
        let a = pool.alloc_block(Some(&[7; 64])).unwrap();
        pool.alloc_block(None).unwrap();
        assert_eq!(pool.read_block(a).unwrap(), &[7; 64]);
        // A symlink at the path is refused, and its target is left alone.
        let target = dir.join("target");
        std::fs::write(&target, b"keep").unwrap();
        let link = dir.join("link.swap");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(PagedKvPool::new(cfg(&link)).is_err());
        assert_eq!(std::fs::read(&target).unwrap(), b"keep");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The swap file's bytes, read through the pool's handle (it has no name).
    fn swap_bytes(file: &File) -> Vec<u8> {
        let mut all = vec![0u8; file.metadata().unwrap().len() as usize];
        file.read_exact_at(&mut all, 0).unwrap();
        all
    }

    #[test]
    fn a_block_let_go_is_wiped_from_the_swap_file() {
        let mut pool = test_pool("wipe", 1);
        let a = pool.alloc_block(Some(&[0xA1; 64])).unwrap();
        let b = pool.alloc_block(Some(&[0xB2; 64])).unwrap();
        let c = pool.alloc_block(Some(&[0xC3; 64])).unwrap();
        // a and b are in the swap file now.
        let BlockTier::Ssd(off_a) = pool.block_meta(a).unwrap().tier else { panic!() };
        let BlockTier::Ssd(off_b) = pool.block_meta(b).unwrap().tier else { panic!() };
        let at = |f: &File, off: u64| swap_bytes(f)[off as usize..off as usize + 64].to_vec();
        assert_eq!(at(&pool.swap_file, off_a), [0xA1; 64]);
        // Released while swapped out: its place is zeros.
        pool.release_block(a);
        assert_eq!(at(&pool.swap_file, off_a), [0u8; 64]);
        // Paged back in: the copy left on the disk is zeros too.
        assert_eq!(pool.read_block(b).unwrap(), [0xB2; 64]);
        assert_eq!(at(&pool.swap_file, off_b), [0u8; 64]);
        assert!(!swap_bytes(&pool.swap_file).iter().any(|&x| x == 0xA1 || x == 0xB2));
        // When the pool goes, what is still swapped out is wiped before the file closes.
        let BlockTier::Ssd(off_c) = pool.block_meta(c).unwrap().tier else { panic!() };
        assert_eq!(at(&pool.swap_file, off_c), [0xC3; 64]);
        let kept = pool.swap_file.try_clone().unwrap();
        drop(pool);
        assert!(swap_bytes(&kept).iter().all(|&x| x == 0));
    }

    #[test]
    fn the_swap_file_stops_at_its_limit() {
        let mut pool = test_pool("swap_limit", 1);
        pool.set_swap_limit(128);
        pool.alloc_block(None).unwrap();
        pool.alloc_block(None).unwrap();
        pool.alloc_block(None).unwrap();
        // Two blocks of 64 bytes fill the swap file: the third eviction fails.
        assert!(matches!(pool.alloc_block(None), Err(KvError::SwapFull(128))));
        assert_eq!(pool.stats().ssd_blocks_swapped, 2);
        assert_eq!(pool.free_slots(), 0);
    }

    #[test]
    fn a_failed_reload_gives_the_ram_slot_back() {
        let mut pool = test_pool("reload_fail", 2);
        let a = pool.alloc_block(Some(&[1; 64])).unwrap();
        pool.evict_block_to_ssd(a).unwrap();
        assert_eq!(pool.free_slots(), 2);
        // An empty swap file in its place: the read fails.
        let empty = std::env::temp_dir().join(format!("airt_kv_test_reload_fail_empty_{}", std::process::id()));
        pool.swap_file = open_swap(&empty).unwrap();
        assert!(pool.ensure_in_ram(a).is_err());
        assert_eq!(pool.free_slots(), 2);
        assert!(matches!(pool.block_meta(a).unwrap().tier, BlockTier::Ssd(_)));
        assert!(pool.superblocks.iter().all(Option::is_none));
    }

    #[test]
    fn ram_slots_hold_a_blocks_bytes_until_it_is_evicted() {
        let mut pool = test_pool("ram_slots", 2);
        let b1 = pool.alloc_block(Some(&[0x11; 64])).unwrap();
        assert_eq!(pool.block_bytes(b1).unwrap(), &[0x11; 64]);
        let (p, _) = pool.ram_slot_ptr(pool.ram_slot_of(b1).unwrap());
        // SAFETY: the block's first byte.
        unsafe { *p = 0x22 };
        assert_eq!(pool.block_bytes(b1).unwrap()[0], 0x22);
        // Two more blocks evict b1: it has no RAM slot any more.
        pool.alloc_block(None).unwrap();
        pool.alloc_block(None).unwrap();
        assert_eq!(pool.ram_slot_of(b1), None);
        assert_eq!(pool.ram_slot_of(9999), None);
    }
}
