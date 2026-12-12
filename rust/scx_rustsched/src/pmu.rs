// SPDX-License-Identifier: GPL-2.0-only

//! Hardware performance counters, read on the CPU a callback runs on.
//!
//! A BPF program cannot open a counter. The loader opens one per CPU with
//! perf_event_open() and stores each in a perf event array map, at the
//! CPU's number. The counter then runs freely, and the program reads its
//! current value where it likes, such as when a task starts and stops
//! running, and takes the difference.
//!
//! ```ignore
//! scx::counter_map!(pub fill_counters: FillCounters);
//!
//! let Some(count) = pmu::read::<FillCounters>() else { return };
//! ```
//!
//! A read is of the CPU the callback runs on, which is not always the CPU
//! of the task the callback is about.

use core::ffi::c_void;
use core::mem::MaybeUninit;

use crate::helpers;

/// bpf_perf_event_read_value()'s index for the CPU the program runs on,
/// BPF_F_CURRENT_CPU.
const CURRENT_CPU: u64 = 0xffff_ffff;

/// What bpf_perf_event_read_value() fills in, struct bpf_perf_event_value.
#[repr(C)]
struct Value {
    counter: u64,
    enabled: u64,
    running: u64,
}

/// A perf event array map, as `counter_map!` declares one.
pub trait CounterMap {
    fn map() -> *mut Self;
}

/// The value of the counter that the map `M` holds for the CPU this
/// callback runs on. None if the loader stored no counter for that CPU, or
/// the kernel could not read it.
#[inline(always)]
pub fn read<M: CounterMap>() -> Option<u64> {
    let mut value = MaybeUninit::<Value>::uninit();
    let result = unsafe {
        helpers::perf_event_read_value(
            M::map(),
            CURRENT_CPU,
            value.as_mut_ptr().cast::<c_void>(),
            size_of::<Value>() as u32,
        )
    };
    if result != 0 {
        return None;
    }
    // Since the helper returned 0, it filled the structure in.
    Some(unsafe { (*value.as_ptr()).counter })
}

/// Declare the perf event array map `$map`, of the type `$type` this
/// declares, with room for 1024 CPUs. The loader finds it by the name
/// `$map` and stores a counter for each CPU in it.
#[macro_export]
macro_rules! counter_map {
    ($vis:vis $map:ident: $type:ident) => {
        // The members are libbpf's encoding of a map definition: the
        // length of each array is the value. 4 is
        // BPF_MAP_TYPE_PERF_EVENT_ARRAY, and its keys and values are 4
        // bytes each.
        #[repr(C)]
        $vis struct $type {
            r#type: *const [u32; 4],
            key_size: *const [u32; 4],
            value_size: *const [u32; 4],
            max_entries: *const [u32; 1024],
        }

        #[unsafe(no_mangle)]
        #[unsafe(link_section = ".maps")]
        #[allow(non_upper_case_globals)]
        $vis static mut $map: $type = $type {
            r#type: core::ptr::null(),
            key_size: core::ptr::null(),
            value_size: core::ptr::null(),
            max_entries: core::ptr::null(),
        };

        impl $crate::pmu::CounterMap for $type {
            #[inline(always)]
            fn map() -> *mut $type {
                &raw mut $map
            }
        }
    };
}
