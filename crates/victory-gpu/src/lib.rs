//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
mod ahead;
#[cfg(windows)]
mod alias_rt;
mod ambient;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
mod compose;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;

/// Which allocator our own blocks come from when built with `mimalloc`:
/// mimalloc (per-thread caches, ~8-10 ms faster per frame under multi-threaded
/// recording) by default, or the Windows process heap (`VICTORY_HEAP=system`).
/// Decided once at the first allocation without allocating by reading the
/// environment into the stack so every block returns to the allocator that made it.
#[cfg(feature = "mimalloc")]
#[inline]
pub(crate) fn use_mimalloc() -> bool {
    #[cfg(windows)]
    {
        use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
        static WHICH: AtomicU8 = AtomicU8::new(0);
        match WHICH.load(Relaxed) {
            1 => false,
            2 => true,
            _ => {
                #[link(name = "kernel32")]
                unsafe extern "system" {
                    fn GetEnvironmentVariableW(name: *const u16, buffer: *mut u16, size: u32) -> u32;
                }
                const NAME: [u16; 13] = [
                    b'V' as u16, b'I' as u16, b'C' as u16, b'T' as u16, b'O' as u16, b'R' as u16,
                    b'Y' as u16, b'_' as u16, b'H' as u16, b'E' as u16, b'A' as u16, b'P' as u16, 0,
                ];
                let mut value = [0u16; 16];
                // SAFETY: NUL-terminated name and valid stack buffer.
                let n = unsafe {
                    GetEnvironmentVariableW(NAME.as_ptr(), value.as_mut_ptr(), value.len() as u32)
                } as usize;
                let system = n == 6
                    && value[..6].iter().zip(b"system").all(|(&w, &b)| w == u16::from(b));
                WHICH.store(if system { 1 } else { 2 }, Relaxed);
                !system
            }
        }
    }
    #[cfg(not(windows))]
    {
        true
    }
}

/// Apply 32 GiB Windows commit-charge-safe mimalloc purging options once at startup:
/// real `MEM_DECOMMIT` on purge, 25 ms purge delay (configurable via
/// `VICTORY_HEAP_PURGE_MS`), no pinned 2 MiB large OS pages, no eager arena commit.
pub(crate) fn tune_mimalloc_for_host() {
    #[cfg(feature = "mimalloc")]
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            if !use_mimalloc() {
                return;
            }
            let purge_ms: std::ffi::c_long = std::env::var("VICTORY_HEAP_PURGE_MS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(25);
            // mimalloc v2 mi_option_e enum indices (libmimalloc-sys v0.1.49):
            // 4 = arena_eager_commit, 5 = purge_decommits,
            // 6 = allow_large_os_pages, 15 = purge_delay.
            const MI_OPTION_ARENA_EAGER_COMMIT: libmimalloc_sys::mi_option_t = 4;
            const MI_OPTION_PURGE_DECOMMITS: libmimalloc_sys::mi_option_t = 5;
            const MI_OPTION_PURGE_DELAY: libmimalloc_sys::mi_option_t = 15;
            // SAFETY: libmimalloc-sys option setters are thread-safe C entry points.
            unsafe {
                libmimalloc_sys::mi_option_set(MI_OPTION_ARENA_EAGER_COMMIT, 0);
                libmimalloc_sys::mi_option_set(MI_OPTION_PURGE_DECOMMITS, 1);
                libmimalloc_sys::mi_option_set(libmimalloc_sys::mi_option_large_os_pages, 0);
                libmimalloc_sys::mi_option_set(MI_OPTION_PURGE_DELAY, purge_ms);
            }
            tracing::info!(
                purge_delay_ms = purge_ms,
                "mimalloc configured for 32 GiB commit-safe decommit purging"
            );
        });
    }
}

/// Ask mimalloc to collect and decommit idle segments back to Windows commit charge.
pub(crate) fn collect_heap(force: bool) {
    #[cfg(feature = "mimalloc")]
    if use_mimalloc() {
        // SAFETY: `mi_collect` is thread-safe and reclaims unused heap segments.
        unsafe { libmimalloc_sys::mi_collect(force) };
    }
    #[cfg(not(feature = "mimalloc"))]
    let _ = force;
}

/// Allocator delegating permanently to `mimalloc::MiMalloc` or `std::alloc::System`.
#[cfg(feature = "mimalloc")]
pub(crate) struct SwitchAlloc;

// SAFETY: every call forwards unchanged to one fixed allocator chosen once for
// the lifetime of the process by `use_mimalloc()`.
#[cfg(feature = "mimalloc")]
unsafe impl std::alloc::GlobalAlloc for SwitchAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        if use_mimalloc() {
            unsafe { mimalloc::MiMalloc.alloc(layout) }
        } else {
            unsafe { std::alloc::System.alloc(layout) }
        }
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        if use_mimalloc() {
            unsafe { mimalloc::MiMalloc.alloc_zeroed(layout) }
        } else {
            unsafe { std::alloc::System.alloc_zeroed(layout) }
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        if use_mimalloc() {
            unsafe { mimalloc::MiMalloc.dealloc(ptr, layout) };
        } else {
            unsafe { std::alloc::System.dealloc(ptr, layout) };
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        if use_mimalloc() {
            unsafe { mimalloc::MiMalloc.realloc(ptr, layout, new_size) }
        } else {
            unsafe { std::alloc::System.realloc(ptr, layout, new_size) }
        }
    }
}

#[cfg(all(feature = "mimalloc", not(all(windows, feature = "diagnostics"))))]
#[global_allocator]
static HEAP: SwitchAlloc = SwitchAlloc;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
#[cfg(windows)]
mod cores;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
#[cfg(windows)]
pub mod dxr;
pub mod dxgi;
#[cfg(windows)]
mod external;
pub mod fence;
pub mod frame;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
mod gpudetile;
#[cfg(windows)]
mod gpu_owned;
#[cfg(windows)]
mod heap_marks;
#[cfg(windows)]
mod host;
/// The F1 settings menu is shown (`host/menu.rs`): the title gets no keyboard meanwhile
/// (read by the input module).
pub static SETTINGS_MENU_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Counts the times F1's KEY BINDINGS wrote the mouse and keyboard bindings file: the input
/// module reads the file again when it changes.
pub static MNK_BINDINGS_CHANGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod hlsl;
mod mesh_rest;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod port;
#[cfg(windows)]
mod land;
pub mod list;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod picked;
#[cfg(windows)]
mod pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
#[cfg(windows)]
mod residency;
pub mod resource;
pub mod save_share;
pub mod root;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
mod sampled;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod tiles;
pub mod signature;
#[cfg(windows)]
pub mod streamline;
mod switch;
#[cfg(all(windows, feature = "diagnostics"))]
mod ab;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texture;
pub mod timeline;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod texback;

#[cfg(windows)]
pub use host::on_failure;
pub use host::log_defrag_counters;
/// Reserves the address space for memory shaders read by address; call it
/// first thing, before the process's other allocations can fill [4 GiB, 2^37).
#[cfg(windows)]
pub use upload::reserve_space as reserve_upload_space;

/// Whether `switch` is on now, if it is one of those `VICTORY_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}

/// For a run of the title, not for the tools: the process on the cores with the larger
/// last-level cache, where a processor has them on one half (`VICTORY_CACHE_CORES`).
#[cfg(windows)]
pub fn place_process() {
    cores::place_process();
}

/// For a thread of another crate below the frame's in priority (DirectStorage's): on the
/// half the process was not placed on ([`place_process`]); nothing where it was not.
#[cfg(windows)]
pub fn keep_off_the_frames_cores(what: &str) {
    cores::keep_off_the_frames_cores(what);
}

/// The logical processors [`keep_off_the_frames_cores`] leaves a thread on.
pub fn off_the_frames_cores() -> usize {
    #[cfg(windows)]
    {
        cores::off_the_frames_cores()
    }
    #[cfg(not(windows))]
    {
        std::thread::available_parallelism().map_or(4, |n| n.get())
    }
}

/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_section_gone, title_memory_view};
#[cfg(windows)]
pub use shadow::{
    title_memory_gpu_readonly, title_memory_gpu_writable, title_memory_write_combined,
};
#[cfg(windows)]
pub use watch::{
    SoftViews, kernel_writing, soft_view_guards, title_memory_allocated, title_memory_freed, title_memory_made_real,
    title_memory_reading, title_memory_remapped, title_memory_remapping, title_memory_splitting, title_memory_unmapping,
    title_memory_written, use_lazy_views, use_soft_views, writing as kernel_will_write,
};
