//! Class 2 GPU-Resident Ownership (`VICTORY_GPU_RESIDENT=1`, enabled by default;
//! `VICTORY_GPU_RESIDENT=0` disables): keeps GPU-written `64 KiB` pieces of
//! local-VRAM (`Card`) title buffers authoritative in GDDR7 VRAM without periodic
//! GPU piece-hashing (`CARD_COMPARE`), PCIe readback, or CPU `land.rs` merges —
//! while arming a `PAGE_NOACCESS` VEH trap on the title-RAM mirror so any CPU
//! read or write automatically pulls that exact `64 KiB` piece from VRAM on
//! demand and permanently demotes that piece to Class 4 (shared).
//!
//! Piece-level (`64 KiB`) ownership isolates pure-GPU slices inside large mixed
//! title arenas without triggering false demotions on neighboring CPU-written
//! slices, and enforces a Dekker post-TLB-shootdown check + 4 MiB sub-region
//! circuit breakers so zero CPU writes are ever lost and hot mixed regions
//! batch-demote cleanly in one `FastCopy` submit.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock, Weak};

use crate::shadow::Shadow;

/// Ownership granularity (64 KiB), aligned with `watch::BLOCK` and `shadow::PIECE`.
pub(crate) const BLOCK: usize = 64 << 10;

/// Title buffers at or below this size stay eligible for fast readbacks
/// (e.g. `GetBVHCompactedSize` in 64 KiB buffers) and never enter Class 2.
const MIN_BUFFER_BYTES: u64 = 256 << 10;

/// Maximum distinct 64 KiB blocks in a single buffer (or in a `4 MiB` sub-region
/// chunk of a large `> 8 MiB` arena) that may trigger hardware VEH faults before
/// that buffer/chunk is classified as dynamic Class 4, pinned out of Class 2,
/// and batch-demoted on one `FastCopy` submit.
const MAX_BUFFER_VEH_FAULTS: u32 = 8;

/// Sub-region granularity (`4 MiB` = `64` blocks) for circuit-breaking large
/// multi-allocation arenas (`> 8 MiB`, e.g. `174 MiB` unified heap) without
/// demoting thousands of sibling pure-GPU blocks in other slices.
const CIRCUIT_CHUNK: usize = 4 << 20;
const SUBREGION_MIN_BYTES: u64 = 2 * CIRCUIT_CHUNK as u64;
/// Second-level safety net: if this many distinct `4 MiB` chunks in the same
/// arena trip their chunk circuit-breaker, retire the entire arena to Class 4.
const MAX_CHUNKS_PER_BUFFER: u32 = 6;

/// Distinct frames a watched/guarded block must be declared GPU-written without
/// intervening CPU writes before promoting to Class 2 `PAGE_NOACCESS`.
const WATCHED_WARMUP_FRAMES: u64 = 2;

const SHARDS: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockState {
    Owned,
    Materializing,
    Done,
}

struct OwnedEntry {
    shadow: Weak<Shadow>,
    shadow_id: u64,
    offset: usize,
    old_protect: u32,
    /// Set before waiting out `Materializing` on Dekker rollback / `forget_range`
    /// / `forget_shadow` so an in-flight VRAM readback never overwrites a fresh
    /// CPU write or freed address.
    cancelled: AtomicBool,
    state: Mutex<BlockState>,
    cv: Condvar,
}

/// Cache-line-padded VEH-safe shard (`std::sync::RwLock` = zero-alloc Win32 SRWLOCK).
#[repr(align(64))]
struct Shard {
    count: AtomicUsize,
    entries: RwLock<HashMap<usize, Arc<OwnedEntry>>>,
}

impl Shard {
    fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            entries: RwLock::new(HashMap::new()),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RetireTarget {
    WholeBuffer(u64),
    Chunk(u64, u32),
}

static OWNED_COUNT: AtomicUsize = AtomicUsize::new(0);
static SHARD_TABLE: OnceLock<[Shard; SHARDS]> = OnceLock::new();
static DEMOTED: OnceLock<[RwLock<HashSet<usize>>; SHARDS]> = OnceLock::new();
/// Buffers (`shadow_id`) that tripped whole-buffer circuit-breaker and are
/// permanently pinned to Class 4 so `promote_declared` skips them in O(1).
static DEMOTED_SHADOWS: OnceLock<RwLock<HashSet<u64>>> = OnceLock::new();
/// Large-arena `4 MiB` sub-regions `(shadow_id, chunk_idx)` pinned to Class 4.
static DEMOTED_CHUNKS: OnceLock<RwLock<HashSet<(u64, u32)>>> = OnceLock::new();
/// Per-buffer hardware VEH fault counter (distinct blocks faulted, buffers `<= 8 MiB`).
static BUFFER_VEH_FAULTS: OnceLock<Mutex<HashMap<u64, u32>>> = OnceLock::new();
/// Per-chunk hardware VEH fault counter (distinct blocks faulted, arenas `> 8 MiB`).
static CHUNK_VEH_FAULTS: OnceLock<Mutex<HashMap<(u64, u32), u32>>> = OnceLock::new();
/// Count of distinct `4 MiB` chunks tripped per `shadow_id` for whole-arena escalation.
static BUFFER_TRIPPED_CHUNKS: OnceLock<Mutex<HashMap<u64, u32>>> = OnceLock::new();
/// Buffers or `4 MiB` chunks queued by VEH for single-batch `FastCopy` demotion on `victory-submit`.
static RETIRE_TARGETS: OnceLock<Mutex<Vec<RetireTarget>>> = OnceLock::new();
static RETIRE_PENDING: AtomicUsize = AtomicUsize::new(0);
/// Warmup table for watched/guarded blocks: `block -> (shadow_id, first_frame, last_checked_frame, initial_copied_at)`.
static CANDIDATES: OnceLock<Mutex<HashMap<usize, (u64, u64, u64, u64)>>> = OnceLock::new();
/// Pre-allocated `64 KiB` scratch buffers so `demote_block` inside VEH avoids
/// heap allocation (`vec![0u8; BLOCK]`) on the fault path.
static VEH_SCRATCH: Mutex<Vec<Box<[u8; BLOCK]>>> = Mutex::new(Vec::new());

fn warm_veh_scratch() {
    static WARMED: OnceLock<()> = OnceLock::new();
    WARMED.get_or_init(|| {
        let mut pool = VEH_SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
        while pool.len() < 4 {
            pool.push(Box::new([0u8; BLOCK]));
        }
    });
}

fn take_veh_scratch() -> Box<[u8; BLOCK]> {
    if let Some(buf) = VEH_SCRATCH.lock().unwrap_or_else(|e| e.into_inner()).pop() {
        return buf;
    }
    Box::new([0u8; BLOCK])
}

fn return_veh_scratch(buf: Box<[u8; BLOCK]>) {
    let mut pool = VEH_SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    if pool.len() < 8 {
        pool.push(buf);
    }
}

/// Marks `entry` cancelled and waits for any in-flight `Materializing` readback
/// to reach `Done` (or immediately moves `Owned -> Done` + notifies waiters).
fn cancel_and_wait_entry(entry: &OwnedEntry) {
    entry.cancelled.store(true, Ordering::Release);
    let mut state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        match *state {
            BlockState::Owned => {
                *state = BlockState::Done;
                entry.cv.notify_all();
                break;
            }
            BlockState::Materializing => {
                state = entry.cv.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            BlockState::Done => break,
        }
    }
}

/// Telemetry counters:
/// 0: promoted blocks, 1: skipped compare pieces, 2: skipped refresh bytes,
/// 3: VEH read faults, 4: VEH write faults, 5: internal demotions, 6: freed blocks,
/// 7: circuit-breaker batch-demoted buffers.
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static DEMOTE_LOGS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn shard_index(block: usize) -> usize {
    // Mix upper and lower bits so contiguous 64 KiB blocks spread evenly.
    (block ^ (block >> 6) ^ (block >> 12)) & (SHARDS - 1)
}

#[inline]
fn shards() -> &'static [Shard; SHARDS] {
    SHARD_TABLE.get_or_init(|| std::array::from_fn(|_| Shard::new()))
}

#[inline]
fn demoted_shards() -> &'static [RwLock<HashSet<usize>>; SHARDS] {
    DEMOTED.get_or_init(|| std::array::from_fn(|_| RwLock::new(HashSet::new())))
}

#[inline]
fn demoted_shadows() -> &'static RwLock<HashSet<u64>> {
    DEMOTED_SHADOWS.get_or_init(|| RwLock::new(HashSet::new()))
}

#[inline]
fn demoted_chunks() -> &'static RwLock<HashSet<(u64, u32)>> {
    DEMOTED_CHUNKS.get_or_init(|| RwLock::new(HashSet::new()))
}

#[inline]
fn is_shadow_demoted(shadow_id: u64) -> bool {
    let Some(set) = DEMOTED_SHADOWS.get() else {
        return false;
    };
    set.read().unwrap_or_else(|e| e.into_inner()).contains(&shadow_id)
}

#[inline]
fn is_chunk_demoted(shadow_id: u64, chunk: u32) -> bool {
    let Some(set) = DEMOTED_CHUNKS.get() else {
        return false;
    };
    set.read()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&(shadow_id, chunk))
}

fn queue_retire(target: RetireTarget) {
    RETIRE_TARGETS
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(target);
    RETIRE_PENDING.fetch_add(1, Ordering::Release);
}

fn note_buffer_veh_fault(shadow_id: u64, span: (u64, u64), offset: usize) {
    if shadow_id == 0 || is_shadow_demoted(shadow_id) {
        return;
    }
    if span.1 > SUBREGION_MIN_BYTES {
        let chunk = (offset / CIRCUIT_CHUNK) as u32;
        if is_chunk_demoted(shadow_id, chunk) {
            return;
        }
        let count = {
            let mut map = CHUNK_VEH_FAULTS
                .get_or_init(|| Mutex::new(HashMap::new()))
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let c = map.entry((shadow_id, chunk)).or_insert(0);
            *c = c.saturating_add(1);
            *c
        };
        if count >= MAX_BUFFER_VEH_FAULTS {
            let inserted = demoted_chunks()
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert((shadow_id, chunk));
            if inserted {
                let tripped_chunks = {
                    let mut map = BUFFER_TRIPPED_CHUNKS
                        .get_or_init(|| Mutex::new(HashMap::new()))
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    let c = map.entry(shadow_id).or_insert(0);
                    *c = c.saturating_add(1);
                    *c
                };
                if tripped_chunks >= MAX_CHUNKS_PER_BUFFER {
                    if demoted_shadows()
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(shadow_id)
                    {
                        queue_retire(RetireTarget::WholeBuffer(shadow_id));
                        tracing::info!(
                            shadow_id,
                            buffer = format_args!("{:#x}+{:#x}", span.0, span.1),
                            tripped_chunks,
                            "Class 2 arena tripped whole-buffer chunk limit; pinning Class 4 and scheduling single-batch demotion"
                        );
                    }
                } else {
                    queue_retire(RetireTarget::Chunk(shadow_id, chunk));
                    tracing::info!(
                        shadow_id,
                        buffer = format_args!("{:#x}+{:#x}", span.0, span.1),
                        chunk_offset = format_args!("{:#x}+{:#x}", (chunk as usize) * CIRCUIT_CHUNK, CIRCUIT_CHUNK),
                        veh_blocks = count,
                        tripped_chunks,
                        "Class 2 4 MiB sub-region tripped VEH circuit-breaker; pinning chunk to Class 4 while preserving sibling slices"
                    );
                }
            }
        }
        return;
    }
    let count = {
        let mut map = BUFFER_VEH_FAULTS
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let c = map.entry(shadow_id).or_insert(0);
        *c = c.saturating_add(1);
        *c
    };
    if count >= MAX_BUFFER_VEH_FAULTS {
        let inserted = demoted_shadows()
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(shadow_id);
        if inserted {
            queue_retire(RetireTarget::WholeBuffer(shadow_id));
            tracing::info!(
                shadow_id,
                buffer = format_args!("{:#x}+{:#x}", span.0, span.1),
                veh_blocks = count,
                "Class 2 buffer tripped VEH circuit-breaker; pinning Class 4 and scheduling single-batch demotion"
            );
        }
    }
}

/// Whether Class 2 GPU-resident piece ownership is enabled
/// (ON by default; `VICTORY_GPU_RESIDENT=0` disables).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_GPU_RESIDENT").is_none_or(|v| v != "0")
            && crate::shadow::relay()
            && !crate::host::upcheck::on();
        if on {
            tracing::info!("Class 2 GPU-resident 64 KiB piece ownership enabled (VICTORY_GPU_RESIDENT=0 disables)");
        }
        on
    })
}

/// Fast lock-free check: whether any `64 KiB` block is currently Class 2 GPU-owned.
#[inline]
pub(crate) fn any_owned() -> bool {
    OWNED_COUNT.load(Ordering::Acquire) != 0
}

/// Returns `true` if `block` (`va / BLOCK`) is currently Class 2 GPU-owned.
#[inline]
pub(crate) fn is_owned_block(block: usize) -> bool {
    if !any_owned() {
        return false;
    }
    let shard = &shards()[shard_index(block)];
    if shard.count.load(Ordering::Acquire) == 0 {
        return false;
    }
    shard
        .entries
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&block)
}

/// Returns `true` if any `64 KiB` block overlapping `[from, to)` is Class 2 GPU-owned.
#[inline]
pub(crate) fn any_in(from: usize, to: usize) -> bool {
    if from >= to || !any_owned() {
        return false;
    }
    let first = from / BLOCK;
    let last = to.div_ceil(BLOCK);
    for block in first..last {
        if is_owned_block(block) {
            return true;
        }
    }
    false
}

#[inline]
fn is_demoted(block: usize) -> bool {
    demoted_shards()[shard_index(block)]
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&block)
}

#[inline]
fn mark_demoted(block: usize) {
    demoted_shards()[shard_index(block)]
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(block);
}

#[inline]
fn clear_demoted(block: usize) {
    let Some(table) = DEMOTED.get() else {
        return;
    };
    table[shard_index(block)]
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&block);
}

/// Records `pieces` GPU hash comparisons skipped because their `64 KiB` blocks
/// are Class 2 GPU-owned.
#[inline]
pub(crate) fn note_skipped_compare(pieces: u64) {
    STATS[1].fetch_add(pieces, Ordering::Relaxed);
}

/// Records `bytes` of redundant CPU->VRAM refresh copies skipped because their
/// `64 KiB` blocks are Class 2 GPU-owned.
#[inline]
pub(crate) fn note_skipped_refresh(bytes: u64) {
    STATS[2].fetch_add(bytes, Ordering::Relaxed);
}

/// Returns the sub-ranges of `[from, to)` that are NOT Class 2 GPU-owned.
pub(crate) fn unowned_subranges(from: usize, to: usize) -> Vec<(usize, usize)> {
    if from >= to {
        return Vec::new();
    }
    if !any_owned() {
        return vec![(from, to)];
    }
    let first = from / BLOCK;
    let last = to.div_ceil(BLOCK);
    let mut out = Vec::new();
    let mut run: Option<(usize, usize)> = None;
    for block in first..last {
        let lo = (block * BLOCK).max(from);
        let hi = ((block + 1) * BLOCK).min(to);
        if is_owned_block(block) {
            if let Some(r) = run.take() {
                out.push(r);
            }
        } else {
            match &mut run {
                Some((_, end)) if *end == lo => *end = hi,
                Some(r) => {
                    out.push(*r);
                    *r = (lo, hi);
                }
                None => run = Some((lo, hi)),
            }
        }
    }
    if let Some(r) = run {
        out.push(r);
    }
    out
}

/// Promotes eligible whole `64 KiB` blocks inside `[from, to)` of a `Card`-backed
/// title buffer to Class 2 GPU-resident ownership by arming `PAGE_NOACCESS` on
/// their title-RAM mirrors (guarded by `watch::install` VEH).
///
/// Must be called *after* any pending dirty CPU bytes for `shadow` have been
/// recorded for upload to VRAM so VRAM already holds the authoritative state.
pub(crate) fn promote_declared(shadow: &Arc<Shadow>, from: usize, to: usize) {
    if !enabled() {
        return;
    }
    promote_range_inner_with_warmup(shadow, from, to, true);
}

#[cfg(test)]
fn promote_range_inner(shadow: &Arc<Shadow>, from: usize, to: usize) {
    promote_range_inner_with_warmup(shadow, from, to, false);
}

fn promote_range_inner_with_warmup(shadow: &Arc<Shadow>, from: usize, to: usize, warmup: bool) {
    if from >= to || !shadow.carded() || shadow.is_window() {
        return;
    }
    let shadow_id = shadow.id();
    if is_shadow_demoted(shadow_id) {
        return;
    }
    let (start_u64, len_u64) = shadow.span();
    if len_u64 <= MIN_BUFFER_BYTES {
        return;
    }
    let start = start_u64 as usize;
    let end = start.saturating_add(len_u64 as usize);
    let first = from.max(start).div_ceil(BLOCK);
    let last = to.min(end) / BLOCK;
    if first >= last {
        return;
    }
    // Ensure the VEH fault handler and pre-allocated scratch buffers are ready
    // before arming any PAGE_NOACCESS.
    crate::watch::install();
    warm_veh_scratch();
    let watched = shadow.is_watched();
    let guarded = shadow.is_guarded();
    // Refuse Class 2 GPU-resident promotion on unwatched, unguarded memory:
    // without `MEM_WRITE_WATCH` or `watch` read-only guards, concurrent title
    // CPU writes in the `[Shadow::update, VirtualProtect]` window cannot be
    // detected or rolled back safely.
    if !watched && !guarded {
        return;
    }
    let subregion = len_u64 > SUBREGION_MIN_BYTES;
    let frame = crate::frame::current();
    // Pre-filter watched/guarded warmup blocks under ONE `CANDIDATES` lock
    // instead of locking per block, resetting any block whose `copied_at`
    // advanced due to an intervening CPU write during warmup.
    let ready_blocks: Vec<(usize, u64)> = if warmup {
        let mut cands = CANDIDATES
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut ready = Vec::new();
        for block in first..last {
            let va = block * BLOCK;
            if is_owned_block(block)
                || is_demoted(block)
                || (subregion && is_chunk_demoted(shadow_id, ((va - start) / CIRCUIT_CHUNK) as u32))
            {
                continue;
            }
            let copied_at = shadow.copied_at_piece(va);
            if copied_at == 0 {
                continue;
            }
            let page_at = shadow.page_copied_at(va);
            let mut promote_now = false;
            match cands.get_mut(&block) {
                Some(&mut (sid, ref mut first_frame, ref mut last_frame, ref mut init_page_at))
                    if sid == shadow_id =>
                {
                    if *init_page_at != page_at {
                        *first_frame = frame;
                        *last_frame = frame;
                        *init_page_at = page_at;
                    } else if *last_frame != frame {
                        *last_frame = frame;
                        if frame >= first_frame.saturating_add(WATCHED_WARMUP_FRAMES) {
                            promote_now = true;
                        }
                    }
                }
                _ => {
                    cands.insert(block, (shadow_id, frame, frame, page_at));
                }
            }
            if promote_now {
                cands.remove(&block);
                ready.push((block, copied_at));
            }
        }
        ready
    } else {
        let mut ready = Vec::new();
        for block in first..last {
            let va = block * BLOCK;
            if is_owned_block(block)
                || is_demoted(block)
                || (subregion && is_chunk_demoted(shadow_id, ((va - start) / CIRCUIT_CHUNK) as u32))
            {
                continue;
            }
            let copied_at = shadow.copied_at_piece(va);
            if copied_at != 0 {
                ready.push((block, copied_at));
            }
        }
        ready
    };
    for (block, copied_at) in ready_blocks {
        let va = block * BLOCK;
        let chunk = ((va - start) / CIRCUIT_CHUNK) as u32;
        if is_owned_block(block) || is_demoted(block) || (subregion && is_chunk_demoted(shadow_id, chunk)) {
            continue;
        }
        if crate::shadow::overlaps_gpu_readonly(va as u64, BLOCK as u64) {
            continue;
        }
        // Only protect non-aliased mappings so no secondary VA can bypass PAGE_NOACCESS
        // (including physical pages mapped in more than `watch::MANY_VIEWS` views).
        if crate::inplace::has_aliases(va, va + BLOCK) {
            continue;
        }
        // For guarded view memory, require the block to already be published
        // clean (`PAGE_READONLY`) so `PAGE_READONLY -> PAGE_NOACCESS` is atomic
        // with zero writable gap. For `MEM_WRITE_WATCH` memory, pre-check so we
        // do not churn `VirtualProtect` on actively CPU-written blocks.
        if guarded {
            if !crate::watch::is_published_block(block)
                || crate::watch::block_written_since(block, copied_at) == Some(true)
            {
                continue;
            }
        } else if watched && crate::watch::block_written_since(block, copied_at) == Some(true) {
            mark_demoted(block);
            continue;
        }
        let Some(old_protect) = verify_commit_rw(va, BLOCK) else {
            continue;
        };
        if !guarded {
            // Release any stale `watch::PROTECTED` guard bookkeeping before
            // arming `PAGE_NOACCESS` on non-guarded memory.
            crate::watch::release_guard_block(block);
        }
        let entry = Arc::new(OwnedEntry {
            shadow: Arc::downgrade(shadow),
            shadow_id,
            offset: va - start,
            old_protect,
            cancelled: AtomicBool::new(false),
            state: Mutex::new(BlockState::Owned),
            cv: Condvar::new(),
        });
        let shard = &shards()[shard_index(block)];
        {
            let mut map = shard.entries.write().unwrap_or_else(|e| e.into_inner());
            if map.contains_key(&block)
                || is_demoted(block)
                || is_shadow_demoted(shadow_id)
                || (subregion && is_chunk_demoted(shadow_id, chunk))
            {
                continue;
            }
            map.insert(block, entry.clone());
            shard.count.fetch_add(1, Ordering::Release);
            OWNED_COUNT.fetch_add(1, Ordering::Release);
            shadow.add_owned_blocks(1);
        }
        let Some(prev_prot) = protect_noaccess_old(va, BLOCK) else {
            {
                let mut map = shard.entries.write().unwrap_or_else(|e| e.into_inner());
                if map.remove(&block).is_some() {
                    shard.count.fetch_sub(1, Ordering::Release);
                    OWNED_COUNT.fetch_sub(1, Ordering::Release);
                    shadow.sub_owned_blocks(1);
                }
            }
            cancel_and_wait_entry(&entry);
            continue;
        };
        // Dekker post-TLB-shootdown check: `VirtualProtect(PAGE_NOACCESS)` has
        // serialized all CPUs, so no new CPU write can slip in after this point.
        // If a title CPU thread wrote between `Shadow::update()` and
        // `VirtualProtect`, roll back immediately and keep the block Class 4 so
        // zero CPU writes (e.g. dynamic meshes/skinning/instances) are ever lost.
        let raced_cpu_write = if guarded {
            use windows_sys::Win32::System::Memory::PAGE_READONLY;
            (prev_prot & 0xFF) != PAGE_READONLY
                || crate::watch::block_written_since(block, copied_at) == Some(true)
        } else if watched {
            crate::watch::block_written_since(block, copied_at) == Some(true)
        } else {
            true
        };
        if raced_cpu_write {
            mark_demoted(block);
            crate::watch::release_guard_block(block);
            {
                let mut map = shard.entries.write().unwrap_or_else(|e| e.into_inner());
                if map.remove(&block).is_some() {
                    shard.count.fetch_sub(1, Ordering::Release);
                    OWNED_COUNT.fetch_sub(1, Ordering::Release);
                    shadow.sub_owned_blocks(1);
                }
            }
            cancel_and_wait_entry(&entry);
            restore_rw_if_committed(va, BLOCK, old_protect);
            continue;
        }
        if guarded {
            // Only clear guard bookkeeping once `PAGE_READONLY -> PAGE_NOACCESS`
            // succeeded cleanly with zero intervening CPU write.
            crate::watch::release_guard_block(block);
        }
        STATS[0].fetch_add(1, Ordering::Relaxed);
    }
}

/// Handles a hardware `EXCEPTION_ACCESS_VIOLATION` from `watch.rs`'s VEH.
/// Returns `true` if `at` belonged to a Class 2 GPU-owned `64 KiB` block that
/// has now been pulled from VRAM, unprotected, and demoted to Class 4.
pub(crate) fn handle_fault(at: usize, is_write: bool, rip: usize) -> bool {
    if !any_owned() {
        return false;
    }
    let block = at / BLOCK;
    if !is_owned_block(block) {
        return false;
    }
    if is_write {
        STATS[4].fetch_add(1, Ordering::Relaxed);
    } else {
        STATS[3].fetch_add(1, Ordering::Relaxed);
    }
    demote_block(block, is_write, if is_write { "veh_write" } else { "veh_read" }, rip)
}

/// Demotes any Class 2 GPU-owned blocks overlapping `[at, at + len)` back to
/// Class 4 (pulling current VRAM bytes into title RAM and restoring `PAGE_READWRITE`).
pub(crate) fn demote_range(at: usize, len: usize, reason: &'static str) {
    if len == 0 || !any_owned() {
        return;
    }
    let first = at / BLOCK;
    let last = at.saturating_add(len).div_ceil(BLOCK);
    for block in first..last {
        if is_owned_block(block) {
            STATS[5].fetch_add(1, Ordering::Relaxed);
            demote_block(block, false, reason, 0);
        }
    }
}

/// Permanently pins `[at, at + len)`'s `64 KiB` blocks to Class 4 (preventing
/// future Class 2 `PAGE_NOACCESS` promotion) and immediately demotes them if
/// currently GPU-owned. Used for CPU-polled sync/barrier addresses (`ValueWait`,
/// bottom-of-pipe `Written::write`, and mirrored descriptor heaps).
pub(crate) fn pin_class4_range(at: usize, len: usize, reason: &'static str) {
    if len == 0 || (!cfg!(test) && !enabled() && !any_owned()) {
        return;
    }
    let first = at / BLOCK;
    let last = at.saturating_add(len).div_ceil(BLOCK);
    for block in first..last {
        if !is_demoted(block) {
            mark_demoted(block);
        }
        if is_owned_block(block) {
            STATS[5].fetch_add(1, Ordering::Relaxed);
            demote_block(block, false, reason, 0);
        }
    }
}

/// Drops Class 2 ownership without GPU readback when title memory `[at, at + len)`
/// is freed, unmapped, or remapped; also clears `DEMOTED` so a fresh allocation
/// at the recycled virtual address can be classified cleanly.
pub(crate) fn forget_range(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let first = at / BLOCK;
    let last = at.saturating_add(len).div_ceil(BLOCK);
    let any = any_owned();
    for block in first..last {
        clear_demoted(block);
        if !any {
            continue;
        }
        let shard = &shards()[shard_index(block)];
        if shard.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let removed = {
            let mut map = shard.entries.write().unwrap_or_else(|e| e.into_inner());
            let r = map.remove(&block);
            if r.is_some() {
                shard.count.fetch_sub(1, Ordering::Release);
                OWNED_COUNT.fetch_sub(1, Ordering::Release);
            }
            r
        };
        if let Some(entry) = removed {
            if let Some(shadow) = entry.shadow.upgrade() {
                shadow.sub_owned_blocks(1);
            }
            cancel_and_wait_entry(&entry);
            restore_rw_if_committed(block * BLOCK, BLOCK, entry.old_protect);
            STATS[6].fetch_add(1, Ordering::Relaxed);
        }
    }
    if let Some(cands) = CANDIDATES.get() {
        let mut map = cands.lock().unwrap_or_else(|e| e.into_inner());
        for block in first..last {
            map.remove(&block);
        }
    }
}

/// Drops any Class 2 blocks owned by `shadow_id` when that `Shadow` is dropped.
pub(crate) fn forget_shadow(shadow_id: u64, start: u64, len: u64) {
    if let Some(set) = DEMOTED_SHADOWS.get() {
        set.write().unwrap_or_else(|e| e.into_inner()).remove(&shadow_id);
    }
    if let Some(set) = DEMOTED_CHUNKS.get() {
        set.write().unwrap_or_else(|e| e.into_inner()).retain(|&(sid, _)| sid != shadow_id);
    }
    if let Some(map) = BUFFER_VEH_FAULTS.get() {
        map.lock().unwrap_or_else(|e| e.into_inner()).remove(&shadow_id);
    }
    if let Some(map) = CHUNK_VEH_FAULTS.get() {
        map.lock().unwrap_or_else(|e| e.into_inner()).retain(|&(sid, _), _| sid != shadow_id);
    }
    if let Some(map) = BUFFER_TRIPPED_CHUNKS.get() {
        map.lock().unwrap_or_else(|e| e.into_inner()).remove(&shadow_id);
    }
    if len == 0 {
        return;
    }
    let first = (start as usize) / BLOCK;
    let last = (start.saturating_add(len) as usize).div_ceil(BLOCK);
    if let Some(cands) = CANDIDATES.get() {
        let mut map = cands.lock().unwrap_or_else(|e| e.into_inner());
        for block in first..last {
            if map.get(&block).is_some_and(|v| v.0 == shadow_id) {
                map.remove(&block);
            }
        }
    }
    if !any_owned() {
        return;
    }
    for block in first..last {
        let shard = &shards()[shard_index(block)];
        if shard.count.load(Ordering::Acquire) == 0 {
            continue;
        }
        let removed = {
            let mut map = shard.entries.write().unwrap_or_else(|e| e.into_inner());
            if map.get(&block).is_some_and(|e| e.shadow_id == shadow_id) {
                let r = map.remove(&block);
                if r.is_some() {
                    shard.count.fetch_sub(1, Ordering::Release);
                    OWNED_COUNT.fetch_sub(1, Ordering::Release);
                }
                r
            } else {
                None
            }
        };
        if let Some(entry) = removed {
            cancel_and_wait_entry(&entry);
            restore_rw_if_committed(block * BLOCK, BLOCK, entry.old_protect);
            STATS[6].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Drains any Class 2 buffers that tripped [`MAX_BUFFER_VEH_FAULTS`], pulling
/// all remaining Class 2 blocks of each retired buffer in ONE `FastCopy` batch
/// (one GPU fence wait instead of per-block VEH stalls) and permanently demoting
/// them to Class 4. Called on `victory-submit` outside VEH handlers.
pub(crate) fn drain_retired_buffers() {
    if RETIRE_PENDING.load(Ordering::Acquire) == 0 {
        return;
    }
    let retired: Vec<RetireTarget> = {
        let Some(q) = RETIRE_TARGETS.get() else {
            RETIRE_PENDING.store(0, Ordering::Release);
            return;
        };
        let mut list = q.lock().unwrap_or_else(|e| e.into_inner());
        RETIRE_PENDING.store(0, Ordering::Release);
        std::mem::take(&mut *list)
    };
    if retired.is_empty() || !any_owned() {
        return;
    }
    let host = crate::host::host();
    for target in retired {
        let (shadow_id, target_chunk) = match target {
            RetireTarget::WholeBuffer(sid) => (sid, None),
            RetireTarget::Chunk(sid, chunk) => (sid, Some(chunk)),
        };
        let mut claimed: Vec<(usize, Arc<OwnedEntry>)> = Vec::new();
        for shard in shards() {
            if shard.count.load(Ordering::Acquire) == 0 {
                continue;
            }
            let candidates: Vec<(usize, Arc<OwnedEntry>)> = {
                let map = shard.entries.read().unwrap_or_else(|e| e.into_inner());
                map.iter()
                    .filter(|(_, e)| {
                        e.shadow_id == shadow_id
                            && target_chunk.is_none_or(|c| (e.offset / CIRCUIT_CHUNK) as u32 == c)
                    })
                    .map(|(&b, e)| (b, e.clone()))
                    .collect()
            };
            for (block, entry) in candidates {
                let mut state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
                if *state == BlockState::Owned && !entry.cancelled.load(Ordering::Acquire) {
                    *state = BlockState::Materializing;
                    claimed.push((block, entry.clone()));
                }
            }
        }
        if claimed.is_empty() {
            continue;
        }
        claimed.sort_unstable_by_key(|(b, _)| *b);
        let shadow = claimed.iter().find_map(|(_, e)| e.shadow.upgrade());
        let mut demoted_blocks = 0usize;
        if let Some(shadow) = shadow {
            let offsets: Vec<u64> = claimed.iter().map(|(_, e)| e.offset as u64).collect();
            let pulled = host
                .as_ref()
                .and_then(|h| h.readback_buffer_batch_now(&shadow.buffer, &offsets, BLOCK));
            let mut told_ranges: Vec<(usize, usize)> = Vec::with_capacity(claimed.len());
            for (idx, (block, entry)) in claimed.iter().enumerate() {
                if entry.cancelled.load(Ordering::Acquire) {
                    continue;
                }
                mark_demoted(*block);
                let va = block * BLOCK;
                if let Some(ref all_bytes) = pulled {
                    let slice = &all_bytes[idx * BLOCK..(idx + 1) * BLOCK];
                    let written = if let Some(alias) = crate::inplace::beside(va, BLOCK) {
                        // SAFETY: `beside` returns a live writable view of `BLOCK` bytes.
                        unsafe { std::ptr::copy_nonoverlapping(slice.as_ptr(), alias as *mut u8, BLOCK) };
                        restore_rw_if_committed(va, BLOCK, entry.old_protect);
                        true
                    } else {
                        restore_rw_if_committed(va, BLOCK, entry.old_protect);
                        write_committed(va, slice)
                    };
                    if written {
                        told_ranges.push((va, BLOCK));
                        shadow.write_cpu_mirror_and_invalidate(entry.offset, slice);
                    }
                } else {
                    restore_rw_if_committed(va, BLOCK, entry.old_protect);
                    shadow.invalidate_copied_piece(entry.offset);
                }
            }
            if !told_ranges.is_empty() {
                crate::watch::told(&told_ranges);
            }
            for (block, entry) in &claimed {
                let shard = &shards()[shard_index(*block)];
                let removed = {
                    let mut map = shard.entries.write().unwrap_or_else(|e| e.into_inner());
                    map.remove(block).is_some()
                };
                if removed {
                    shard.count.fetch_sub(1, Ordering::Release);
                    OWNED_COUNT.fetch_sub(1, Ordering::Release);
                    demoted_blocks += 1;
                }
                let mut state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
                *state = BlockState::Done;
                entry.cv.notify_all();
            }
            shadow.sub_owned_blocks(demoted_blocks);
            let span = shadow.span();
            STATS[5].fetch_add(demoted_blocks as u64, Ordering::Relaxed);
            STATS[7].fetch_add(1, Ordering::Relaxed);
            if let Some(chunk) = target_chunk {
                tracing::info!(
                    shadow_id,
                    buffer = format_args!("{:#x}+{:#x}", span.0, span.1),
                    chunk_offset = format_args!("{:#x}+{:#x}", (chunk as usize) * CIRCUIT_CHUNK, CIRCUIT_CHUNK),
                    blocks = demoted_blocks,
                    pulled_ok = pulled.is_some(),
                    "Class 2 circuit-breaker batch-demoted 4 MiB chunk to Class 4 in one FastCopy submit"
                );
            } else {
                tracing::info!(
                    shadow_id,
                    buffer = format_args!("{:#x}+{:#x}", span.0, span.1),
                    blocks = demoted_blocks,
                    pulled_ok = pulled.is_some(),
                    "Class 2 circuit-breaker batch-demoted buffer to Class 4 in one FastCopy submit"
                );
            }
        } else {
            for (block, entry) in &claimed {
                mark_demoted(*block);
                restore_rw_if_committed(block * BLOCK, BLOCK, entry.old_protect);
                let shard = &shards()[shard_index(*block)];
                if shard.entries.write().unwrap_or_else(|e| e.into_inner()).remove(block).is_some() {
                    shard.count.fetch_sub(1, Ordering::Release);
                    OWNED_COUNT.fetch_sub(1, Ordering::Release);
                }
                let mut state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
                *state = BlockState::Done;
                entry.cv.notify_all();
            }
        }
    }
}

fn demote_block(block: usize, is_write: bool, reason: &'static str, rip: usize) -> bool {
    let shard = &shards()[shard_index(block)];
    let entry = {
        let map = shard.entries.read().unwrap_or_else(|e| e.into_inner());
        map.get(&block).cloned()
    };
    let Some(entry) = entry else {
        return false;
    };
    {
        let mut state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match *state {
                BlockState::Owned => {
                    *state = BlockState::Materializing;
                    break;
                }
                BlockState::Materializing => {
                    state = entry.cv.wait(state).unwrap_or_else(|e| e.into_inner());
                }
                BlockState::Done => return true,
            }
        }
    }
    mark_demoted(block);
    let va = block * BLOCK;
    let mut pulled_ok = false;
    let mut shadow_span = (0u64, 0u64);
    let upgraded_shadow = entry.shadow.upgrade();
    if !entry.cancelled.load(Ordering::Acquire) {
        if let Some(ref shadow) = upgraded_shadow {
            shadow_span = shadow.span();
            let mut bytes = take_veh_scratch();
            if let Some(host) = crate::host::host() {
                pulled_ok = host.readback_buffer_now(&shadow.buffer, entry.offset as u64, &mut bytes[..]);
            }
            if !entry.cancelled.load(Ordering::Acquire) {
                if pulled_ok {
                    let written = if let Some(alias) = crate::inplace::beside(va, BLOCK) {
                        // SAFETY: `beside` returns a live writable view of `BLOCK` bytes.
                        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), alias as *mut u8, BLOCK) };
                        restore_rw_if_committed(va, BLOCK, entry.old_protect);
                        true
                    } else {
                        restore_rw_if_committed(va, BLOCK, entry.old_protect);
                        write_committed(va, &bytes[..])
                    };
                    if written {
                        crate::watch::told(&[(va, BLOCK)]);
                        shadow.write_cpu_mirror_and_invalidate(entry.offset, &bytes[..]);
                    }
                } else {
                    restore_rw_if_committed(va, BLOCK, entry.old_protect);
                    shadow.invalidate_copied_piece(entry.offset);
                }
            }
            return_veh_scratch(bytes);
        } else {
            restore_rw_if_committed(va, BLOCK, entry.old_protect);
        }
    }

    {
        let mut map = shard.entries.write().unwrap_or_else(|e| e.into_inner());
        if map.remove(&block).is_some() {
            shard.count.fetch_sub(1, Ordering::Release);
            OWNED_COUNT.fetch_sub(1, Ordering::Release);
            if let Some(ref shadow) = upgraded_shadow {
                shadow.sub_owned_blocks(1);
            }
        }
    }
    {
        let mut state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
        *state = BlockState::Done;
        entry.cv.notify_all();
    }
    if reason == "veh_read" || reason == "veh_write" {
        note_buffer_veh_fault(entry.shadow_id, shadow_span, entry.offset);
    }

    let n = DEMOTE_LOGS.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 32 || n.is_power_of_two() {
        tracing::info!(
            demoted_n = n,
            block_va = format_args!("{va:#x}"),
            buffer = format_args!("{:#x}+{:#x}", shadow_span.0, shadow_span.1),
            offset = format_args!("{:#x}", entry.offset),
            reason,
            is_write,
            pulled_ok,
            rip = format_args!("{rip:#x}"),
            "Class 2 GPU-owned 64 KiB piece demoted to Class 4"
        );
    }
    true
}

/// Logs per-frame Class 2 ownership stats when active.
pub(crate) fn report(frames: f64) {
    if !enabled() && !any_owned() {
        return;
    }
    let f = frames.max(1.0);
    let live_blocks = OWNED_COUNT.load(Ordering::Relaxed);
    let promoted = STATS[0].swap(0, Ordering::Relaxed);
    let skipped_cmp = STATS[1].swap(0, Ordering::Relaxed);
    let skipped_ref = STATS[2].swap(0, Ordering::Relaxed);
    let veh_r = STATS[3].swap(0, Ordering::Relaxed);
    let veh_w = STATS[4].swap(0, Ordering::Relaxed);
    let internal = STATS[5].swap(0, Ordering::Relaxed);
    let freed = STATS[6].swap(0, Ordering::Relaxed);
    let circuit_broken = STATS[7].swap(0, Ordering::Relaxed);
    tracing::info!(
        "Class 2 GPU-resident: live {} blocks ({:.1} MB VRAM-owned); per frame: \
         {:.0} compares skipped, {:.1} MB refreshes skipped; interval: +{} promoted, {} VEH-read / {} VEH-write / {} internal demoted, {} freed, {} chunks/buffers circuit-broken",
        live_blocks,
        (live_blocks * BLOCK) as f64 / 1e6,
        skipped_cmp as f64 / f,
        skipped_ref as f64 / 1e6 / f,
        promoted,
        veh_r,
        veh_w,
        internal,
        freed,
        circuit_broken
    );
}

fn verify_commit_rw(va: usize, len: usize) -> Option<u32> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
    };
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = unsafe { VirtualQuery(va as *const _, &mut info, size_of_val(&info)) };
    if n == 0 || info.State != MEM_COMMIT {
        return None;
    }
    let base = info.BaseAddress as usize;
    let region_end = base.saturating_add(info.RegionSize);
    if region_end < va.saturating_add(len) {
        return None;
    }
    if info.Protect & PAGE_GUARD != 0 {
        return None;
    }
    let base_prot = info.Protect & 0xFF;
    if base_prot == PAGE_READWRITE || base_prot == PAGE_READONLY {
        Some(PAGE_READWRITE)
    } else {
        None
    }
}

fn protect_noaccess_old(va: usize, len: usize) -> Option<u32> {
    use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, VirtualProtect};
    let mut old = 0u32;
    // SAFETY: verified committed RW/RO title allocation range of `len` bytes.
    if unsafe { VirtualProtect(va as *const _, len, PAGE_NOACCESS, &mut old) != 0 } {
        Some(old)
    } else {
        None
    }
}

fn restore_rw_if_committed(va: usize, len: usize, protect: u32) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualProtect, VirtualQuery,
    };
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = unsafe { VirtualQuery(va as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && info.State == MEM_COMMIT {
        let mut old = 0u32;
        let p = if protect == 0 { PAGE_READWRITE } else { protect };
        // SAFETY: committed pages previously protected by us.
        unsafe {
            VirtualProtect(va as *const _, len, p, &mut old);
        }
    }
}

fn write_committed(va: usize, bytes: &[u8]) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READWRITE, VirtualQuery,
    };
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = unsafe { VirtualQuery(va as *const _, &mut info, size_of_val(&info)) };
    if n == 0 || info.State != MEM_COMMIT || (info.Protect & PAGE_NOACCESS) != 0 {
        return false;
    }
    if (info.Protect & 0xFF) != PAGE_READWRITE {
        return false;
    }
    let region_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    if region_end < va.saturating_add(bytes.len()) {
        return false;
    }
    // SAFETY: verified committed PAGE_READWRITE region of at least `bytes.len()`.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), va as *mut u8, bytes.len());
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unowned_subranges_splits_around_owned_blocks() {
        let base = 0x7b00_0000_0000usize;
        let b0 = base / BLOCK;
        let b1 = b0 + 1;
        let b2 = b0 + 2;
        let b3 = b0 + 3;
        for b in [b1, b2] {
            let shard = &shards()[shard_index(b)];
            let entry = Arc::new(OwnedEntry {
                shadow: Weak::new(),
                shadow_id: 999_999,
                offset: 0,
                old_protect: 0,
                cancelled: AtomicBool::new(false),
                state: Mutex::new(BlockState::Owned),
                cv: Condvar::new(),
            });
            shard.entries.write().unwrap().insert(b, entry);
            shard.count.fetch_add(1, Ordering::Release);
            OWNED_COUNT.fetch_add(1, Ordering::Release);
        }
        assert!(is_owned_block(b1));
        assert!(is_owned_block(b2));
        assert!(!is_owned_block(b0));
        assert!(any_in(base + 100, base + 4 * BLOCK));
        assert_eq!(
            unowned_subranges(base + 128, base + 4 * BLOCK - 64),
            vec![(base + 128, b1 * BLOCK), (b3 * BLOCK, base + 4 * BLOCK - 64)]
        );
        assert_eq!(unowned_subranges(b1 * BLOCK, b3 * BLOCK), Vec::<(usize, usize)>::new());

        forget_shadow(999_999, base as u64, (4 * BLOCK) as u64);
        assert!(!is_owned_block(b1));
        assert!(!is_owned_block(b2));
    }

    #[test]
    fn veh_read_and_write_fault_pulls_real_gpu_bytes_and_demotes_piece() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 device; Class 2 VEH hardware test skipped");
            return;
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let len: usize = (crate::shadow::card_min_bytes() as usize).max(8 * BLOCK);
        let mem = unsafe {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        };
        assert!(!mem.is_null());
        let base = mem as usize;
        assert_eq!(base % BLOCK, 0);
        struct Guard(usize, usize);
        impl Drop for Guard {
            fn drop(&mut self) {
                forget_range(self.0, self.1);
                crate::shadow::unregister(self.0, self.0 as u64);
                unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
            }
        }
        let _guard = Guard(base, len);

        unsafe { std::ptr::write_bytes(base as *mut u8, 0xAA, 8 * BLOCK) };
        crate::shadow::register(base, base as u64, len as u64);
        let shadow = crate::shadow::find(base as u64, len as u64).expect("host shadow");
        assert!(shadow.carded(), "buffer >= card_min_bytes should be Card-backed in VRAM");
        shadow.update(base, 8 * BLOCK);
        let va1 = base + BLOCK;
        let va2 = base + 2 * BLOCK;
        let b1 = va1 / BLOCK;
        let b2 = va2 / BLOCK;
        assert!(shadow.has_initialized_piece(va1));
        assert!(shadow.has_initialized_piece(va2));

        let gpu_word_1: u64 = 0xDEAD_BEEF_CAFE_BABEu64;
        let gpu_word_2: u64 = 0x1234_5678_9ABC_DEF0u64;
        let (upload, upload_ptr) = host.upload_buffer(2 * BLOCK as u64).expect("upload buffer");
        unsafe {
            std::ptr::write_bytes(upload_ptr, 0x55, 2 * BLOCK);
            upload_ptr.cast::<u64>().write_volatile(gpu_word_1);
            upload_ptr.add(BLOCK).cast::<u64>().write_volatile(gpu_word_2);
        }
        let list = host.new_list().expect("host list");
        unsafe {
            list.list.CopyBufferRegion(&shadow.buffer, BLOCK as u64, &upload, 0, (2 * BLOCK) as u64);
        }
        list.close();
        host.execute(&[&list]);

        promote_range_inner(&shadow, va1, va2 + BLOCK);
        assert!(is_owned_block(b1));
        assert!(is_owned_block(b2));
        assert!(!is_owned_block(base / BLOCK));

        let read_val = unsafe { (va1 as *const u64).read_volatile() };
        assert_eq!(read_val, gpu_word_1, "VEH read fault must materialize real VRAM bytes");
        assert!(!is_owned_block(b1));
        assert!(is_demoted(b1));
        assert!(is_owned_block(b2));

        promote_range_inner(&shadow, va1, va1 + BLOCK);
        assert!(!is_owned_block(b1));

        let cpu_word_2: u64 = 0x5555_AAAA_5555_AAAAu64;
        unsafe { ((va2 + 16) as *mut u64).write_volatile(cpu_word_2) };
        assert_eq!(unsafe { (va2 as *const u64).read_volatile() }, gpu_word_2);
        assert_eq!(unsafe { ((va2 + 16) as *const u64).read_volatile() }, cpu_word_2);
        assert!(!is_owned_block(b2));
        assert!(is_demoted(b2));

        let va3 = base + 3 * BLOCK;
        let b3 = va3 / BLOCK;
        promote_range_inner(&shadow, va3, va3 + BLOCK);
        assert!(is_owned_block(b3));
        assert!(crate::texture::committed(va3 as *const u8, BLOCK));
        assert!(is_owned_block(b3), "texture::committed must not demote Class 2 blocks");

        let mut probed = [0u8; 8];
        assert!(crate::host::read_into(va3 as *const u8, &mut probed));
        assert!(!is_owned_block(b3));
        assert!(is_demoted(b3));

        let va4 = base + 4 * BLOCK;
        let b4 = va4 / BLOCK;
        pin_class4_range(va4, 8, "test_pin");
        promote_range_inner(&shadow, va4, va4 + BLOCK);
        assert!(!is_owned_block(b4));

        forget_range(base, len);
        assert!(!is_demoted(b1));
        assert!(!is_demoted(b2));
        assert!(!is_demoted(b3));
        assert!(!is_demoted(b4));
    }

    #[test]
    fn dekker_check_refuses_promotion_and_preserves_cpu_write_after_update() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let Some(_host) = crate::host::host() else {
            return;
        };
        let len: usize = (crate::shadow::card_min_bytes() as usize).max(8 * BLOCK);
        let mem = unsafe {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        };
        assert!(!mem.is_null());
        let base = mem as usize;
        struct Guard(usize, usize);
        impl Drop for Guard {
            fn drop(&mut self) {
                forget_range(self.0, self.1);
                crate::shadow::unregister(self.0, self.0 as u64);
                unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
            }
        }
        let _guard = Guard(base, len);

        unsafe { std::ptr::write_bytes(base as *mut u8, 0x11, 8 * BLOCK) };
        crate::shadow::register(base, base as u64, len as u64);
        let shadow = crate::shadow::find(base as u64, len as u64).expect("host shadow");
        assert!(shadow.carded());
        shadow.update(base, 8 * BLOCK);
        assert!(shadow.is_watched());

        let va1 = base + BLOCK;
        let va2 = base + 2 * BLOCK;
        let b1 = va1 / BLOCK;
        let b2 = va2 / BLOCK;
        let cpu_mesh_word: u64 = 0xCAFE_F00D_1234_5678u64;
        unsafe { (va1 as *mut u64).write_volatile(cpu_mesh_word) };

        promote_range_inner(&shadow, va1, va2 + BLOCK);
        assert!(!is_owned_block(b1));
        assert!(is_demoted(b1));
        assert_eq!(unsafe { (va1 as *const u64).read_volatile() }, cpu_mesh_word);
        assert!(is_owned_block(b2));

        let before_copied = shadow.copied_at_piece(va1);
        let updated = shadow.update(base, 8 * BLOCK);
        assert!(updated >= 4096);
        assert!(shadow.copied_at_piece(va1) > before_copied);
        assert!(is_owned_block(b2));
    }

    #[test]
    fn veh_circuit_breaker_batch_demotes_remaining_blocks_on_one_fast_copy() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(host) = crate::host::host() else {
            return;
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        const BLOCKS: usize = 12;
        let len: usize = (crate::shadow::card_min_bytes() as usize).max(BLOCKS * BLOCK);
        let mem = unsafe {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        };
        assert!(!mem.is_null());
        let base = mem as usize;
        struct Guard(usize, usize);
        impl Drop for Guard {
            fn drop(&mut self) {
                forget_range(self.0, self.1);
                crate::shadow::unregister(self.0, self.0 as u64);
                unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
            }
        }
        let _guard = Guard(base, len);

        unsafe { std::ptr::write_bytes(base as *mut u8, 0x22, BLOCKS * BLOCK) };
        crate::shadow::register(base, base as u64, len as u64);
        let shadow = crate::shadow::find(base as u64, len as u64).expect("host shadow");
        assert!(shadow.carded());
        shadow.update(base, BLOCKS * BLOCK);

        let (upload, upload_ptr) = host.upload_buffer((BLOCKS * BLOCK) as u64).expect("upload");
        for i in 0..BLOCKS {
            unsafe {
                std::ptr::write_bytes(upload_ptr.add(i * BLOCK), 0x33, BLOCK);
                upload_ptr
                    .add(i * BLOCK)
                    .cast::<u64>()
                    .write_volatile(0xBEEF_0000_0000_0000u64 | (i as u64));
            }
        }
        let list = host.new_list().expect("list");
        unsafe { list.list.CopyBufferRegion(&shadow.buffer, 0, &upload, 0, (BLOCKS * BLOCK) as u64) };
        list.close();
        host.execute(&[&list]);

        promote_range_inner(&shadow, base, base + BLOCKS * BLOCK);
        assert!(shadow.has_owned());
        for i in 0..BLOCKS {
            assert!(is_owned_block(base / BLOCK + i));
        }

        for i in 0..(MAX_BUFFER_VEH_FAULTS as usize) {
            let v = unsafe { ((base + i * BLOCK) as *const u64).read_volatile() };
            assert_eq!(v, 0xBEEF_0000_0000_0000u64 | (i as u64));
        }
        if (len as u64) > SUBREGION_MIN_BYTES {
            assert!(is_chunk_demoted(shadow.id(), 0));
        } else {
            assert!(is_shadow_demoted(shadow.id()));
        }

        drain_retired_buffers();
        assert!(!shadow.has_owned());
        for i in (MAX_BUFFER_VEH_FAULTS as usize)..BLOCKS {
            assert!(!is_owned_block(base / BLOCK + i));
            let v = unsafe { ((base + i * BLOCK) as *const u64).read_volatile() };
            assert_eq!(v, 0xBEEF_0000_0000_0000u64 | (i as u64));
        }
        promote_range_inner(&shadow, base, base + BLOCKS * BLOCK);
        assert!(!shadow.has_owned());
    }

    #[test]
    fn warmup_resets_when_cpu_writes_intervene_between_frames() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let Some(_host) = crate::host::host() else {
            return;
        };
        let len: usize = (crate::shadow::card_min_bytes() as usize).max(8 * BLOCK);
        let mem = unsafe {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        };
        assert!(!mem.is_null());
        let base = mem as usize;
        struct Guard(usize, usize);
        impl Drop for Guard {
            fn drop(&mut self) {
                forget_range(self.0, self.1);
                crate::shadow::unregister(self.0, self.0 as u64);
                unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
            }
        }
        let _guard = Guard(base, len);

        unsafe { std::ptr::write_bytes(base as *mut u8, 0x44, 8 * BLOCK) };
        crate::shadow::register(base, base as u64, len as u64);
        let shadow = crate::shadow::find(base as u64, len as u64).expect("host shadow");
        assert!(shadow.carded());
        shadow.update(base, 8 * BLOCK);
        assert!(shadow.is_watched());

        let va1 = base + BLOCK;
        let va2 = base + 2 * BLOCK;
        let b1 = va1 / BLOCK;
        let b2 = va2 / BLOCK;

        promote_range_inner_with_warmup(&shadow, va1, va2 + BLOCK, true);
        assert!(!is_owned_block(b1));
        assert!(!is_owned_block(b2));

        crate::frame::test_advance();
        unsafe { (va1 as *mut u64).write_volatile(0x1122_3344_5566_7788) };
        shadow.update(base, 8 * BLOCK);
        promote_range_inner_with_warmup(&shadow, va1, va2 + BLOCK, true);
        assert!(!is_owned_block(b1));
        assert!(!is_owned_block(b2));

        crate::frame::test_advance();
        promote_range_inner_with_warmup(&shadow, va1, va2 + BLOCK, true);
        assert!(is_owned_block(b2));
        assert!(!is_owned_block(b1));
    }

    #[test]
    fn subregion_circuit_breaker_retires_faulting_chunk_and_preserves_siblings() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(host) = crate::host::host() else {
            return;
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let len: usize = (crate::shadow::card_min_bytes() as usize).max(3 * CIRCUIT_CHUNK);
        let mem = unsafe {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        };
        assert!(!mem.is_null());
        let base = mem as usize;
        struct Guard(usize, usize);
        impl Drop for Guard {
            fn drop(&mut self) {
                forget_range(self.0, self.1);
                crate::shadow::unregister(self.0, self.0 as u64);
                unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
            }
        }
        let _guard = Guard(base, len);

        unsafe { std::ptr::write_bytes(base as *mut u8, 0x11, 12 * BLOCK) };
        unsafe { std::ptr::write_bytes((base + CIRCUIT_CHUNK) as *mut u8, 0x11, 2 * BLOCK) };
        unsafe { std::ptr::write_bytes((base + 2 * CIRCUIT_CHUNK) as *mut u8, 0x11, 2 * BLOCK) };
        crate::shadow::register(base, base as u64, len as u64);
        let shadow = crate::shadow::find(base as u64, len as u64).expect("host shadow");
        assert!(shadow.carded());
        shadow.update(base, 12 * BLOCK);
        shadow.update(base + CIRCUIT_CHUNK, 2 * BLOCK);
        shadow.update(base + 2 * CIRCUIT_CHUNK, 2 * BLOCK);

        let (upload, upload_ptr) = host.upload_buffer(12 * BLOCK as u64).expect("upload");
        for i in 0..10 {
            unsafe {
                std::ptr::write_bytes(upload_ptr.add(i * BLOCK), 0x44, BLOCK);
                upload_ptr.add(i * BLOCK).cast::<u64>().write_volatile(0xC000_0000_0000_0000u64 | i as u64);
            }
        }
        unsafe {
            std::ptr::write_bytes(upload_ptr.add(10 * BLOCK), 0x55, BLOCK);
            upload_ptr.add(10 * BLOCK).cast::<u64>().write_volatile(0xC111_1111_1111_1111u64);
            std::ptr::write_bytes(upload_ptr.add(11 * BLOCK), 0x66, BLOCK);
            upload_ptr.add(11 * BLOCK).cast::<u64>().write_volatile(0xC222_2222_2222_2222u64);
        }
        let list = host.new_list().expect("list");
        unsafe {
            list.list.CopyBufferRegion(&shadow.buffer, 0, &upload, 0, (10 * BLOCK) as u64);
            list.list.CopyBufferRegion(&shadow.buffer, CIRCUIT_CHUNK as u64, &upload, (10 * BLOCK) as u64, BLOCK as u64);
            list.list.CopyBufferRegion(&shadow.buffer, (2 * CIRCUIT_CHUNK) as u64, &upload, (11 * BLOCK) as u64, BLOCK as u64);
        }
        list.close();
        host.execute(&[&list]);

        promote_range_inner(&shadow, base, base + 10 * BLOCK);
        promote_range_inner(&shadow, base + CIRCUIT_CHUNK, base + CIRCUIT_CHUNK + BLOCK);
        promote_range_inner(&shadow, base + 2 * CIRCUIT_CHUNK, base + 2 * CIRCUIT_CHUNK + BLOCK);
        let c1_block = (base + CIRCUIT_CHUNK) / BLOCK;
        let c2_block = (base + 2 * CIRCUIT_CHUNK) / BLOCK;
        assert!(is_owned_block(c1_block));
        assert!(is_owned_block(c2_block));

        for i in 0..(MAX_BUFFER_VEH_FAULTS as usize) {
            let v = unsafe { ((base + i * BLOCK) as *const u64).read_volatile() };
            assert_eq!(v, 0xC000_0000_0000_0000u64 | i as u64);
        }
        assert!(is_chunk_demoted(shadow.id(), 0));
        assert!(!is_shadow_demoted(shadow.id()));

        drain_retired_buffers();
        for i in (MAX_BUFFER_VEH_FAULTS as usize)..10 {
            assert!(!is_owned_block(base / BLOCK + i));
            let v = unsafe { ((base + i * BLOCK) as *const u64).read_volatile() };
            assert_eq!(v, 0xC000_0000_0000_0000u64 | i as u64);
        }
        assert!(is_owned_block(c1_block));
        assert!(is_owned_block(c2_block));
        assert!(shadow.has_owned());

        promote_range_inner(&shadow, base, base + 12 * BLOCK);
        assert!(!is_owned_block(base / BLOCK + 10));
        promote_range_inner(&shadow, base + CIRCUIT_CHUNK + BLOCK, base + CIRCUIT_CHUNK + 2 * BLOCK);
        assert!(is_owned_block(c1_block + 1));
    }

    #[test]
    fn unwatched_unguarded_buffer_is_refused_promotion() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(_host) = crate::host::host() else {
            return;
        };
        const LEN: usize = 8 * BLOCK;
        let mem = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!mem.is_null());
        let base = mem as usize;
        struct Guard(usize, usize);
        impl Drop for Guard {
            fn drop(&mut self) {
                forget_range(self.0, self.1);
                crate::shadow::unregister(self.0, self.0 as u64);
                unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
            }
        }
        let _guard = Guard(base, LEN);

        unsafe { std::ptr::write_bytes(base as *mut u8, 0x33, LEN) };
        crate::shadow::register(base, base as u64, LEN as u64);
        let shadow = crate::shadow::find(base as u64, LEN as u64).expect("host shadow");
        shadow.update(base, LEN);
        assert!(!shadow.is_watched() && !shadow.is_guarded());

        let va1 = base + BLOCK;
        let b1 = va1 / BLOCK;
        promote_range_inner(&shadow, va1, va1 + BLOCK);
        assert!(!is_owned_block(b1));
        assert!(!shadow.has_owned());

        for _ in 0..=WATCHED_WARMUP_FRAMES {
            promote_range_inner_with_warmup(&shadow, va1, va1 + BLOCK, true);
            crate::frame::test_advance();
        }
        assert!(!is_owned_block(b1));
    }

    #[test]
    fn many_views_aliased_block_is_refused_promotion() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let Some(_host) = crate::host::host() else {
            return;
        };
        const LEN: usize = 8 * BLOCK;
        let mem = unsafe {
            VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        };
        assert!(!mem.is_null());
        let base = mem as usize;
        let va1 = base + BLOCK;
        let va2 = base + 2 * BLOCK;
        let b1 = va1 / BLOCK;
        let b2 = va2 / BLOCK;
        let alias_base = 0x7_a000_0000usize;
        let extra_aliases = crate::watch::MANY_VIEWS + 1;
        let section = 0x51a7_0008usize;
        struct Guard {
            base: usize,
            len: usize,
            va1: usize,
            alias_base: usize,
            extra_aliases: usize,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                crate::inplace::views_gone(self.va1, BLOCK);
                crate::inplace::views_gone(self.alias_base, self.extra_aliases * BLOCK);
                forget_range(self.base, self.len);
                crate::shadow::unregister(self.base, self.base as u64);
                unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
            }
        }
        let _guard = Guard { base, len: LEN, va1, alias_base, extra_aliases };

        unsafe { std::ptr::write_bytes(base as *mut u8, 0x55, LEN) };
        crate::shadow::register(base, base as u64, LEN as u64);
        let shadow = crate::shadow::find(base as u64, LEN as u64).expect("host shadow");
        if !shadow.carded() {
            return;
        }
        shadow.update(base, LEN);
        assert!(shadow.is_watched());

        crate::inplace::title_memory_view(va1, BLOCK, section, 0);
        for i in 0..extra_aliases {
            crate::inplace::title_memory_view(alias_base + i * BLOCK, BLOCK, section, 0);
        }
        assert!(crate::inplace::shown_elsewhere(va1, va1 + BLOCK).is_empty());
        assert!(crate::inplace::has_aliases(va1, va1 + BLOCK));

        promote_range_inner(&shadow, va1, va2 + BLOCK);
        assert!(!is_owned_block(b1));
        assert!(is_owned_block(b2));
    }
}
