//! Where the blocks of memory come from: `Allocator`, the global allocator
//! the Python module, the C library, the CLI, and the crate's tests set,
//! serves every request from the system's allocator, counts the bytes it
//! holds (`held`), which the memory ceiling bounds, raises a flag where they
//! pass the least limit of the calls that run (`over`), and makes the large,
//! the refused, and the unannounced requests lines of the call report. A
//! request of `ANNOUNCED` bytes or more asks `room` first, which refuses it
//! past its call's limit. A program that sets no
//! global allocator runs the crate under its own, and its call reports
//! then have no `alloc` line, and a memory ceiling refuses to start.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
#[cfg(all(target_os = "linux", target_env = "gnu"))]
use std::ffi::{CStr, c_void};
use std::fmt::{self, Write as _};
#[cfg(all(target_os = "linux", target_env = "gnu"))]
use std::ptr;
#[cfg(debug_assertions)]
use std::sync::Arc;
#[cfg(all(target_os = "linux", target_env = "gnu"))]
use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

#[cfg(all(target_os = "linux", target_env = "gnu"))]
use libc::c_int;

use crate::report::{Opt, Secs};
use crate::{ReportSink, Stop};

// small-block-time.4 design-checked -- the crate exports the allocator and the Python module, the C library, the CLI, and the crate's tests set it as their global allocator, not the crate setting it for every program that links it (not measured)
/// A global allocator: the system's allocator, `System`, serves every
/// request, and a request of `REPORTED` bytes or more, or a refused one, is
/// a line of the call report (`hear`). A program sets it by
///
/// ```
/// #[global_allocator]
/// static GLOBAL: grobx::Allocator = grobx::Allocator;
/// # fn main() {}
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct Allocator;

// SAFETY: `System` serves, frees, and resizes every block, and it keeps
// `GlobalAlloc`'s contract.
unsafe impl GlobalAlloc for Allocator {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's layout, handed on.
        let p = unsafe { System.alloc(layout) };
        took(layout.size(), p);
        hear("alloc", layout.size(), None, p)
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's layout, handed on.
        let p = unsafe { System.alloc_zeroed(layout) };
        took(layout.size(), p);
        hear("zeroed", layout.size(), None, p)
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `System` served the block at this layout.
        unsafe { System.dealloc(ptr, layout) };
        HELD.0.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: `System` served the block at this layout; the caller's
        // new size, handed on.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        moved(layout.size(), new_size, p);
        hear("realloc", new_size, Some(layout.size()), p)
    }
}

// hard-memory-ceiling.1 design-checked -- the allocator counts the bytes it holds in one atomic of the process, added at each request it serves and taken off at each free, not counters per thread summed at the checks, nor glibc's mallinfo2, which locks every arena at each call (not measured)
/// The bytes the process holds from `Allocator`, on a cache line of their
/// own.
#[repr(align(128))]
struct Held(AtomicUsize);

static HELD: Held = Held(AtomicUsize::new(0));

/// Whether `Allocator` has served a request.
static SERVED: AtomicBool = AtomicBool::new(false);

/// Counts the block of `bytes` served at `p` (`passed`); a refused
/// request, null, holds nothing.
#[inline]
fn took(bytes: usize, p: *mut u8) {
    if !p.is_null() {
        passed(
            HELD.0
                .fetch_add(bytes, Ordering::Relaxed)
                .wrapping_add(bytes),
        );
        if !SERVED.load(Ordering::Relaxed) {
            SERVED.store(true, Ordering::Relaxed);
        }
    }
}

/// Counts the block at `p` that a resize took from `old` bytes to `new`
/// (`passed`); a refused resize, null, leaves the old block held.
#[inline]
fn moved(old: usize, new: usize, p: *mut u8) {
    if p.is_null() {
        return;
    }
    if new >= old {
        let grown = new - old;
        passed(
            HELD.0
                .fetch_add(grown, Ordering::Relaxed)
                .wrapping_add(grown),
        );
    } else {
        HELD.0.fetch_sub(old - new, Ordering::Relaxed);
    }
}

/// Raises `OVER` where `held`, the bytes held after a request, pass
/// `LIMIT`.
#[inline]
fn passed(held: usize) {
    if held > LIMIT.load(Ordering::Relaxed) && !OVER.load(Ordering::Relaxed) {
        OVER.store(true, Ordering::Relaxed);
    }
}

/// The bytes the process holds from `Allocator`, the program's global
/// allocator: what `Options::memory` bounds. 0 in a program whose global
/// allocator is another.
#[must_use]
pub fn held() -> u64 {
    u64::try_from(HELD.0.load(Ordering::Relaxed)).unwrap_or(u64::MAX)
}

// hard-memory-ceiling.2 design-checked -- a program whose global allocator is another is told by a block of one byte asked for and dropped, which Allocator marks where it serves it, not by a registration the program makes (not measured)
/// Whether `Allocator` is the program's global allocator: it served the
/// block of one byte this asks for.
pub(crate) fn installed() -> bool {
    drop(std::hint::black_box(Box::new(0_u8)));
    SERVED.load(Ordering::Relaxed)
}

// hard-memory-ceiling.5 design-checked -- the allocator compares the bytes held after each request it serves with the least limit of the calls that run, kept in one atomic, and raises OVER past it, which the budget reads at each tick and spend, not the limit of the requesting thread's call read from its locals at each request, nor the full checks alone (not measured)
/// The least limit of the calls that run (`limited`), `usize::MAX` where
/// none has one.
static LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Whether the bytes held passed `LIMIT` since `settle` last found them at
/// or below it.
static OVER: AtomicBool = AtomicBool::new(false);

/// The limits of the calls that run, one entry a call.
static LIMITS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// While it lives, a call's limit takes part in `LIMIT`.
pub(crate) struct Limited(usize);

/// Enters `limit`, a call's memory ceiling less its slack, into `LIMIT`
/// while the guard lives.
pub(crate) fn limited(limit: u64) -> Limited {
    let limit = usize::try_from(limit).unwrap_or(usize::MAX);
    let mut limits = LIMITS.lock().unwrap_or_else(PoisonError::into_inner);
    limits.push(limit);
    LIMIT.store(least(&limits), Ordering::Relaxed);
    Limited(limit)
}

impl Drop for Limited {
    fn drop(&mut self) {
        let mut limits = LIMITS.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(at) = limits.iter().position(|&l| l == self.0) {
            limits.swap_remove(at);
        }
        LIMIT.store(least(&limits), Ordering::Relaxed);
        drop(limits);
        settle();
    }
}

/// The least of `limits`, `usize::MAX` where there is none.
fn least(limits: &[usize]) -> usize {
    limits.iter().copied().min().unwrap_or(usize::MAX)
}

/// Whether the bytes held passed the least limit of the calls that run.
#[inline]
pub(crate) fn over() -> bool {
    OVER.load(Ordering::Relaxed)
}

/// Sets `OVER` to whether the bytes held lie past `LIMIT` now.
pub(crate) fn settle() {
    let over = HELD.0.load(Ordering::Relaxed) > LIMIT.load(Ordering::Relaxed);
    if OVER.load(Ordering::Relaxed) != over {
        OVER.store(over, Ordering::Relaxed);
    }
}

// hard-memory-ceiling.6 design-checked -- a request that may take ANNOUNCED bytes or more is announced by `room` before it is made, which refuses it with Stop::Memory where the bytes held and the request would pass the call's limit, not let through and stopped at the next tick (not measured)
/// The bytes from which a request takes `room` first: 1 MiB.
pub(crate) const ANNOUNCED: usize = 1 << 20;

// hard-memory-ceiling.12 design-checked -- room adds to the thread's credit and checks the bytes held, the credit, and the request together, so that a step that grows several vectors asks for all of them before it changes any, not a credit each room replaces, which holds one request at a time (not measured)
/// Room for a request that takes `bytes` more on this thread:
/// `Stop::Memory` where the bytes held, the room announced before and not
/// taken yet, and `bytes` would pass the limit of the call the thread
/// watches for; else `bytes` of `ANNOUNCED` or more join the announced
/// room, which the allocator's requests take (`announced`). A smaller
/// request needs no announcing, and takes no room.
pub(crate) fn room(bytes: usize) -> Result<(), Stop> {
    fits(bytes)?;
    announce(bytes);
    Ok(())
}

// hard-memory-ceiling.14 design-checked -- a crew task whose parts carry no stop out of it has its growth checked on the call's thread before the task by `fits`, against a bound on every part's growth, and each helper announces its own requests unchecked by `announce`, as the credit is a thread's own, not room asked on each helper, whose part would have to carry the stop out of the task; a part that carries a stop out asks room on its own thread (hard-memory-ceiling.15) (not measured)
/// Whether `bytes` more fit: `Stop::Memory` where the bytes held, this
/// thread's announced room, and `bytes` would pass the limit of the call
/// the thread watches for. It announces nothing.
pub(crate) fn fits(bytes: usize) -> Result<(), Stop> {
    let limit = WATCHED.with_borrow(|w| w.as_ref().and_then(|w| w.limit));
    if let Some(limit) = limit {
        let held = HELD.0.load(Ordering::Relaxed).saturating_add(CREDIT.get());
        if held.saturating_add(bytes) > limit {
            return Err(Stop::Memory);
        }
    }
    Ok(())
}

/// Announces a request of `bytes` with no check: one that `fits` checked
/// on the call's thread, as part of a crew task's bound. A request below
/// `ANNOUNCED` needs no announcing, and takes no room.
#[inline]
pub(crate) fn announce(bytes: usize) {
    if bytes >= ANNOUNCED && WATCHED.with_borrow(|w| w.as_ref().is_some_and(|w| w.limit.is_some()))
    {
        CREDIT.set(CREDIT.get().saturating_add(bytes));
    }
}

/// Room for a block of `n` elements of `T`, as `Vec::with_capacity(n)`,
/// `vec![x; n]`, and a collect of `n` elements ask for it.
#[inline]
pub(crate) fn room_of<T>(n: usize) -> Result<(), Stop> {
    room(n.saturating_mul(size_of::<T>()))
}

// hard-memory-ceiling.11 design-checked -- the room for a vector's growth is the bytes its reserve asks the allocator for, the doubling RawVec takes, max(2·capacity, length + more), not the elements asked for, which the allocator would find unannounced where the doubling asks for more (not measured)
/// Room for `vec` to take `more` elements by its amortized growth, as
/// `reserve(more)`, `resize`, `extend`, and a push grow it: `room` of the
/// bytes the growth asks for, none where its capacity holds them.
#[inline]
pub(crate) fn room_for<T>(vec: &Vec<T>, more: usize) -> Result<(), Stop> {
    match growth(vec, more) {
        0 => Ok(()),
        bytes => room(bytes),
    }
}

/// `room_for`, and the growth itself, so that the room is taken at once
/// even where the step goes on to write fewer than `more` elements.
#[inline]
pub(crate) fn reserve<T>(vec: &mut Vec<T>, more: usize) -> Result<(), Stop> {
    room_for(vec, more)?;
    vec.reserve(more);
    Ok(())
}

/// The bytes `vec`'s amortized growth asks the allocator for where it takes
/// `more` elements (`room_for`), 0 where its capacity holds them.
#[inline]
pub(crate) fn growth<T>(vec: &Vec<T>, more: usize) -> usize {
    growth_of(vec.len(), vec.capacity(), more, size_of::<T>())
}

/// The bytes of a `HashMap`'s control group past its buckets, and the
/// alignment its entries are rounded up to: the widest of the standard
/// library's groups, so that `table_bytes` bounds every target's table.
pub(crate) const GROUP: usize = 16;

/// Room for `map` to take `more` new keys, as `reserve(more)` and an insert
/// grow it: `room` of the whole new table, which is allocated beside the old
/// one, none where its capacity holds them. For a map no key is removed
/// from, whose capacity never lies below what it was made for.
#[inline]
pub(crate) fn room_for_map<K, V, S>(map: &HashMap<K, V, S>, more: usize) -> Result<(), Stop> {
    let need = map.len().saturating_add(more);
    if need <= map.capacity() {
        return Ok(());
    }
    room(table_bytes::<(K, V)>(
        need.max(map.capacity().saturating_add(1)),
    ))
}

/// Room for a `HashMap` of entries `T` made with the capacity `n`.
#[inline]
pub(crate) fn room_of_map<T>(n: usize) -> Result<(), Stop> {
    match n {
        0 => Ok(()),
        n => room(table_bytes::<T>(n)),
    }
}

/// The entries below which hashbrown takes a table's buckets from a minimum
/// that grows as its entries shrink: 4, 8, or 16 buckets.
const SMALL_TABLE: usize = 15;

/// The most buckets hashbrown gives a table below `SMALL_TABLE` entries.
const SMALL_BUCKETS: usize = 16;

/// The bytes of a `HashMap`'s table for `n` entries `T`: a power of two of
/// buckets, filled to seven eighths at most, `SMALL_BUCKETS` below
/// `SMALL_TABLE` entries, an entry and a control byte each, and a group of
/// control bytes past them.
pub(crate) fn table_bytes<T>(n: usize) -> usize {
    let buckets = if n < SMALL_TABLE {
        SMALL_BUCKETS
    } else {
        (n.saturating_mul(8) / 7)
            .checked_next_power_of_two()
            .unwrap_or(usize::MAX)
    };
    buckets
        .saturating_mul(size_of::<T>())
        .saturating_add(GROUP - 1)
        / GROUP
        * GROUP
        + buckets.saturating_add(GROUP)
}

/// Room for `text` to take `more` bytes by its amortized growth, as
/// `String::reserve` and a push grow it (`room_for`).
#[inline]
#[allow(clippy::ptr_arg, reason = "the capacity is a String's; a str has none")]
pub(crate) fn room_for_text(text: &String, more: usize) -> Result<(), Stop> {
    match growth_of(text.len(), text.capacity(), more, 1) {
        0 => Ok(()),
        bytes => room(bytes),
    }
}

/// Announces the growth of `text` by `more` bytes with no check, as
/// `announce` does: for a text that has no way to return a stop, whose
/// growth the call's next tick meets by `OVER` (`room_for_text` where the
/// writer has one).
#[inline]
#[allow(clippy::ptr_arg, reason = "the capacity is a String's; a str has none")]
pub(crate) fn announce_text(text: &String, more: usize) {
    announce(growth_of(text.len(), text.capacity(), more, 1));
}

/// The bytes the amortized growth of a buffer of `len` elements of `size`
/// bytes in room for `capacity` asks for where it takes `more` elements.
#[inline]
fn growth_of(len: usize, capacity: usize, more: usize, size: usize) -> usize {
    let need = len.saturating_add(more);
    if need <= capacity {
        return 0;
    }
    let to = need.max(capacity.saturating_mul(2));
    (to - capacity).saturating_mul(size)
}

// hard-memory-ceiling.13 design-checked -- a request a constant bounds at BOUNDED bytes or fewer is announced unchecked by `bounded`, which the slack holds, not checked by room, where its step, a crew task's piece or a function of no stop, would have to carry the stop out (not measured)
/// The most bytes a request `bounded` announces may take: 4 MiB.
pub(crate) const BOUNDED: usize = 4 << 20;

/// Announces a request of `bytes`, which a constant bounds at `BOUNDED` or
/// fewer, with no check against the limit: the call's slack holds it
/// (`budget::SLACK`).
#[inline]
pub(crate) fn bounded(bytes: usize) {
    debug_assert!(
        bytes <= BOUNDED,
        "a bounded request of {bytes} bytes past {BOUNDED}"
    );
    announce(bytes);
}

/// Room for `vec` to take `more` elements exactly, as `reserve_exact(more)`
/// grows it.
#[inline]
pub(crate) fn room_exact_for<T>(vec: &Vec<T>, more: usize) -> Result<(), Stop> {
    let need = vec.len().saturating_add(more);
    room_to(vec.capacity(), need, need, size_of::<T>())
}

/// Room for a capacity of `cap` elements of `size` bytes grown to `to`,
/// where `need` passes it.
#[inline]
fn room_to(cap: usize, to: usize, need: usize, size: usize) -> Result<(), Stop> {
    if need <= cap {
        return Ok(());
    }
    room((to - cap).saturating_mul(size))
}

/// Whether the `grown` bytes a request takes on this thread were announced:
/// by `room`, whose credit they then take, or with no need, where the thread
/// watches for no call with a limit.
#[cold]
#[inline(never)]
fn announced(grown: usize) -> bool {
    let limited = WATCHED
        .try_with(|w| {
            w.try_borrow()
                .is_ok_and(|w| w.as_ref().is_some_and(|w| w.limit.is_some()))
        })
        .unwrap_or(false);
    if !limited {
        return true;
    }
    let announced = CREDIT
        .try_with(|c| {
            let have = c.get();
            c.set(have.saturating_sub(grown));
            have >= grown
        })
        .unwrap_or(true);
    #[cfg(debug_assertions)]
    if !announced {
        note_missed(grown);
    }
    announced
}

/// Notes a request of `grown` bytes that no room announced on this thread's
/// call (`Missed`).
#[cfg(debug_assertions)]
fn note_missed(grown: usize) {
    #[allow(
        clippy::let_underscore_must_use,
        reason = "a thread's locals torn down, or a borrow in progress, hold no call to note it for"
    )]
    let _: Result<(), _> = WATCHED.try_with(|w| {
        if let Ok(w) = w.try_borrow()
            && let Some(w) = w.as_ref()
        {
            w.missed.largest.fetch_max(grown, Ordering::Relaxed);
        }
    });
}

// error-report.4 design-checked -- a request of REPORTED bytes or more, and every request the allocator refuses, is a line of the call report on its sink, written by the allocator, not try_reserve at each site that may make one, nor a line on standard error, which an aborted trial's harness does not keep (not measured)
// A refused request ends in handle_alloc_error, which aborts; the line
// before it is the only trace of its size and its site.
/// The bytes from which a served request is a line of the call report:
/// 1 GiB.
pub const REPORTED: usize = 1 << 30;

/// The bytes of an `alloc` line: its fields and `FRAMES` frames of at most
/// `NAME` bytes and an offset each fit. The longest line of the call report.
pub(crate) const LINE: usize = 4096;

/// The return addresses an `alloc` line gives.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
const FRAMES: usize = 32;

/// The bytes of an object's file name a frame gives at most.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
const NAME: usize = 64;

/// What a thread's requests are watched for (`watch`): the call's start
/// and the sink of its report, where the call reports, the call's limit,
/// where it has a memory ceiling (`room`), and in a debug build the
/// requests under the limit that no room announced.
#[derive(Clone, Default)]
pub(crate) struct Watched {
    pub(crate) report: Option<(Instant, ReportSink)>,
    pub(crate) limit: Option<usize>,
    #[cfg_attr(
        not(debug_assertions),
        allow(
            dead_code,
            reason = "only the debug build's `note_missed` reads it; a release build notes no request"
        )
    )]
    pub(crate) missed: Missed,
}

// hard-memory-ceiling.21 design-checked -- in a debug build the allocator notes the largest request of ANNOUNCED bytes or more under a limit that no room announced, in a count the call's threads share, and the call fails at its end, on its own thread, not a panic in the allocator, which `GlobalAlloc` may not unwind from, nor the report's `announced=no` line alone, which no test reads (not measured)
/// The largest request of `ANNOUNCED` bytes or more that no room announced
/// on the threads of a call with a limit: noted by the allocator, read at
/// the call's end (`check`). A release build notes none.
#[derive(Clone, Default)]
pub(crate) struct Missed {
    #[cfg(debug_assertions)]
    largest: Arc<AtomicUsize>,
}

impl Missed {
    /// Fails where a request of `ANNOUNCED` bytes or more under the call's
    /// limit was made that no room announced: the call's report then holds
    /// its `alloc` line, `announced=no`, with its site. A release build
    /// never fails.
    #[allow(
        clippy::unused_self,
        reason = "a release build notes no request, and the call checks all the same"
    )]
    pub(crate) fn check(&self) {
        #[cfg(debug_assertions)]
        {
            let bytes = self.largest.load(Ordering::Relaxed);
            debug_assert!(
                bytes == 0,
                "a request of {bytes} bytes under the memory ceiling that no `blocks::room` announced; the call report's `alloc` line, `announced=no`, names its site"
            );
        }
    }
}

thread_local! {
    /// What the call this thread runs watches for (`watch`).
    static WATCHED: RefCell<Option<Watched>> = const { RefCell::new(None) };
    /// Whether this thread writes a request's line, so that a request the
    /// writing makes is not heard in turn.
    static HEARING: Cell<bool> = const { Cell::new(false) };
    /// The bytes `room` announced on this thread that no request has taken
    /// yet.
    static CREDIT: Cell<usize> = const { Cell::new(0) };
}

// hard-memory-ceiling.16 design-checked -- a watch gives the thread back, as it ends, the credit the thread held as it began, so that the room a stopped step announced and no request took ends with its call, not the credit left as it stands, which the thread's next call would count as held and a request of its own that no room announced would take unseen, nor the credit set to 0 as a watch begins, which would take an outer watch's credit (not measured)
/// While it lives, this thread's requests are watched for the call `watch`
/// named; dropped, the watch before it stands again, and so does the
/// thread's credit as the watch began.
pub(crate) struct Watch {
    before: Option<Watched>,
    credit: usize,
}

/// Watches this thread's requests for a call: `hear` reports them where
/// `watched` holds a report, and `room` checks them against its limit.
pub(crate) fn watch(watched: Watched) -> Watch {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    warm_backtrace();
    Watch {
        before: WATCHED.with(|w| w.replace(Some(watched))),
        credit: CREDIT.get(),
    }
}

/// What this thread's watch watches for, None where it watches for no
/// call: for a thread of the same call to watch its own requests
/// (`watch`).
pub(crate) fn watched() -> Option<Watched> {
    WATCHED.with_borrow(Clone::clone)
}

impl Drop for Watch {
    fn drop(&mut self) {
        let before = self.before.take();
        WATCHED.with(|w| w.replace(before));
        CREDIT.set(self.credit);
    }
}

/// `p`, the block served for a request of `bytes`, null where the request
/// was refused; `from` is the bytes of the block a resize moves. A request
/// of `REPORTED` bytes or more, a refused one, and one that takes
/// `ANNOUNCED` bytes or more that `room` did not announce are heard
/// (`heard`).
#[inline]
fn hear(kind: &str, bytes: usize, from: Option<usize>, p: *mut u8) -> *mut u8 {
    let grown = bytes.saturating_sub(from.unwrap_or(0));
    let unannounced = grown >= ANNOUNCED && !p.is_null() && !announced(grown);
    if bytes >= REPORTED || p.is_null() || unannounced {
        heard(kind, bytes, from, !p.is_null(), unannounced);
    }
    p
}

/// Writes the request's `alloc` line where this thread's call watches
/// (`watch`), and does nothing else. A request while the thread's locals
/// are torn down comes after its last call, so no report hears it. A
/// writer that is busy or fails takes no line here: the report's next line
/// meets the failure and ends the writing (`Options::report_sink`).
#[cold]
#[inline(never)]
fn heard(kind: &str, bytes: usize, from: Option<usize>, served: bool, unannounced: bool) {
    let Ok(again) = HEARING.try_with(|h| h.replace(true)) else {
        return;
    };
    if again {
        return;
    }
    let Ok(()) = WATCHED.try_with(|w| {
        if let Ok(w) = w.try_borrow()
            && let Some(Watched {
                report: Some((start, sink)),
                ..
            }) = &*w
        {
            let mut line = Line::new();
            let request = (kind, bytes, from, served, unannounced);
            if write_heard(&mut line, *start, request).is_ok() {
                match sink.try_put(line.as_str()) {
                    None | Some(Ok(()) | Err(_)) => {}
                }
            } else {
                debug_assert!(false, "an alloc line past {LINE} bytes");
            }
        }
    }) else {
        return;
    };
    HEARING.with(|h| h.set(false));
}

/// The `alloc` line of a request: its kind, its bytes, the bytes of the
/// block it resizes, whether it was served, and whether `room` did not
/// announce it.
fn write_heard(
    out: &mut Line,
    start: Instant,
    (kind, bytes, from, served, unannounced): (&str, usize, Option<usize>, bool, bool),
) -> fmt::Result {
    write!(
        out,
        "{time} alloc kind={kind} bytes={bytes}{from} result={result}{announced}",
        time = Secs(start.elapsed()),
        from = Opt("from", from),
        result = if served { "served" } else { "refused" },
        announced = if unannounced { " announced=no" } else { "" }
    )?;
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    write_stack(out)?;
    out.write_char('\n')
}

/// A line written on the stack, since the allocator that writes it may not
/// ask itself for memory.
struct Line {
    bytes: [u8; LINE],
    len: usize,
}

impl Line {
    fn new() -> Line {
        Line {
            bytes: [0; LINE],
            len: 0,
        }
    }

    #[allow(
        clippy::expect_used,
        reason = "write_str appends whole strs alone, so the bytes are UTF-8"
    )]
    fn as_str(&self) -> &str {
        std::str::from_utf8(&self.bytes[..self.len]).expect("a Line holds whole strs alone")
    }
}

impl fmt::Write for Line {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let end = self.len + s.len();
        let to = self.bytes.get_mut(self.len..end).ok_or(fmt::Error)?;
        to.copy_from_slice(s.as_bytes());
        self.len = end;
        Ok(())
    }
}

// error-report.6 design-checked -- an alloc line gives its request's return addresses as an object's file name and the offset into it, which addr2line maps to a function, not the symbols backtrace_symbols names, which it allocates for, nor no addresses (not measured)
/// ` stack=` and the return addresses of the request, each its object's
/// file name, at most `NAME` bytes of it, and `+0x` its offset into the
/// object, or the address alone where no object holds it.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn write_stack(out: &mut Line) -> fmt::Result {
    let mut frames = [ptr::null_mut::<c_void>(); FRAMES];
    let size = c_int::try_from(FRAMES).map_err(|_| fmt::Error)?;
    // SAFETY: backtrace writes at most `size` addresses into `frames`.
    let n = unsafe { libc::backtrace(frames.as_mut_ptr(), size) };
    out.write_str(" stack=")?;
    for (i, &frame) in frames
        .iter()
        .take(usize::try_from(n).unwrap_or(0))
        .enumerate()
    {
        if i > 0 {
            out.write_char(',')?;
        }
        // SAFETY: Dl_info is plain data, for which zeroes are valid.
        let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
        // SAFETY: dladdr writes `info`, whose name points into the loader's
        // tables, which stay while the object is loaded.
        let found = unsafe { libc::dladdr(frame, &raw mut info) } != 0;
        if found && !info.dli_fname.is_null() {
            // SAFETY: dli_fname is a NUL-terminated string of the loader's.
            let path = unsafe { CStr::from_ptr(info.dli_fname) }.to_bytes();
            let name = path.rsplit(|&b| b == b'/').next().unwrap_or(path);
            for &b in name.iter().take(NAME) {
                let c = if b.is_ascii_graphic() && b != b'=' && b != b',' {
                    char::from(b)
                } else {
                    '_'
                };
                out.write_char(c)?;
            }
            let offset = (frame as usize).wrapping_sub(info.dli_fbase as usize);
            write!(out, "+0x{offset:x}")?;
        } else {
            write!(out, "0x{address:x}", address = frame as usize)?;
        }
    }
    Ok(())
}

// error-report.7 practice-checked: libgcc preloaded by a first backtrace(), as backtrace(3) advises -- libgcc is loaded by a first backtrace as a call starts to watch, not left to the first request heard (not measured)
// backtrace(3), NOTES: backtrace does not call malloc itself, but libgcc,
// which it loads at its first use, does as it loads.
/// Calls `backtrace` once a process, so that libgcc is loaded before a
/// request that the system refuses has to write its stack.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn warm_backtrace() {
    static WARM: Once = Once::new();
    WARM.call_once(|| {
        let mut frame = [ptr::null_mut::<c_void>(); 1];
        // SAFETY: backtrace writes at most one address into `frame`.
        unsafe { libc::backtrace(frame.as_mut_ptr(), 1) };
    });
}
