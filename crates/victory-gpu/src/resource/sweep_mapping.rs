//! A streaming estimate is not proof that an entire placed resource is unmapped.
use crate::watch::Reading;

/// Keep the mapping read guard until the caller detaches the copy. Don't wait
/// behind a remap while the resource table / host-copy lock is held.
fn unmapped(start: usize, len: usize) -> Option<Reading> {
    let guard = crate::watch::title_memory_reading_now()?;
    absent(start, len).then_some(guard)
}

fn absent(start: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    if start == 0 || len == 0 {
        return false;
    }
    if crate::inplace::shown_bytes(start, len).is_some()
        || !crate::watch::soft_runs(start, len).is_empty()
    {
        return false;
    }
    let mut at = start;
    while at < end {
        // SAFETY: VirtualQuery writes the description, not the memory queried.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) }
            != size_of_val(&info)
            || !matches!(info.State, MEM_RESERVE | MEM_FREE)
        {
            return false;
        }
        let Some(next) = (info.BaseAddress as usize).checked_add(info.RegionSize) else {
            return false;
        };
        if next <= at {
            return false;
        }
        at = next;
    }
    true
}

pub(super) fn of(r: &super::Resource) -> Option<Reading> {
    let len = usize::try_from(super::footprint(&r.desc)?.size).ok()?;
    unmapped(r.data() as usize, len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::*;

    #[test]
    fn pressure_sweep_keeps_an_interior_page_between_unmapped_ends() {
        const LEN: usize = 3 << 16;
        // SAFETY: only reserve/commit/query our own reservation; never read or write its pages.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE, PAGE_NOACCESS);
            assert!(!base.is_null());
            struct Reservation(*mut std::ffi::c_void);
            impl Drop for Reservation {
                fn drop(&mut self) {
                    unsafe {
                        VirtualFree(self.0, 0, MEM_RELEASE);
                    }
                }
            }
            let _reservation = Reservation(base);
            let start = base as usize;
            assert!(absent(start, LEN));
            {
                let _moving = crate::watch::title_memory_remapping();
                assert!(unmapped(start, LEN).is_none());
            }
            let middle = (start + (1 << 16) + 4096) as *mut _;
            assert_eq!(
                VirtualAlloc(middle, 4096, MEM_COMMIT, PAGE_NOACCESS),
                middle
            );
            assert!(!absent(start, LEN));
            let mut old = 0;
            assert_ne!(VirtualProtect(middle, 4096, PAGE_READWRITE, &mut old), 0);
            assert!(!absent(start, LEN));
            assert!(absent(start, (1 << 16) + 4096));
            assert!(!absent(middle as usize + 1, 1));
            assert!(!absent(usize::MAX, LEN));
            assert!(!absent(start, 0));
            assert_ne!(VirtualFree(middle, 4096, MEM_DECOMMIT), 0);
            assert!(absent(start, LEN));
        }
    }
}
