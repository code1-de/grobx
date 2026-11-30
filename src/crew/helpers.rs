//! Every thread the crate starts, in a build with the feature `threads`:
//! the helpers of the call's crew, and the workers of the lift's replays
//! (`spawn_scoped`).

use std::any::Any;
use std::hint;
use std::io;
use std::iter;
use std::mem;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle, Scope, ScopedJoinHandle};

use crate::blocks;
#[cfg(test)]
use crate::crew::CLAIM_CAP;
use crate::crew::{Part, Wait, lock};
use crate::halt::Halt;

// reduce-threads.17 practice-checked: spin-then-park waiting -- between two tasks a helper spins SPIN, 2^14, turns before it parks, not parking at once, where the wake would add to the next sweep, nor spinning until the call ends; 2^6, 2^10, and 2^18 ran within the noise of it (log 0185-4)
/// Turns a helper spins on its slot after a task before it parks.
const SPIN: u32 = 1 << 14;

/// The helpers one word of the idle helpers holds, a bit each.
const WORD: usize = u64::BITS as usize;

// reduce-threads.20 cited-checked: drepper-2007 §6.4.1 -- threads that write distinct values on one cache line pay a large overhead, and the fix is every variable on its own cache line; §6.3.1 -- Intel processors prefetch the adjacent cache line, a prefetch an MSR bit disables alone
/// One helper's slot, alone on 128 bytes: its cache line and the line
/// beside it, which the hardware prefetches with it. The claimant that
/// holds the helper alone writes it: the task and the part's number, then
/// the epoch.
#[repr(align(128))]
struct Slot {
    /// The epoch of the last task handed to the helper.
    epoch: AtomicU64,
    /// The last task handed to the helper: a pointer to the `Task` on
    /// `Claim::run`'s frame.
    task: AtomicPtr<()>,
    /// The number of the helper's part of the last task, from 1.
    part: AtomicUsize,
}

/// One word of the idle helpers, alone on 128 bytes as the slots stand
/// (reduce-threads.20): bit b of word w is set where helper 64·w + b is
/// idle.
#[repr(align(128))]
struct Idle(AtomicU64);

/// What the claimants and the helpers share.
struct Shared {
    // reduce-threads.19 design-checked -- each helper takes its task from a slot of its own, the task's epoch, and only a helper handed the epoch reads the part, not one epoch shared by every helper with the count of the parts beside it, which a helper the task is not for would read while the next task writes it, nor a channel per helper, whose receive parks at once (not measured)
    /// Per helper, its slot.
    slots: Box<[Slot]>,
    // crew-tasks-at-once.4 design-checked -- the idle helpers are a bitmask of words, each alone on 128 bytes, claimed by a compare and swap of each word from the lowest, not a list of them behind a mutex, whose lock each claim and each helper's return would take (not measured)
    /// The idle helpers, `WORD` a word, every one set at the spawn.
    idle: Box<[Idle]>,
    /// Whether the crew ends (`Crew`'s drop).
    end: AtomicBool,
    /// The helpers parked on `wake`, or about to park.
    parked: AtomicUsize,
    /// The lock `wake` parks on.
    lock: Mutex<()>,
    wake: Condvar,
}

// crew-tasks-at-once.5 design-checked -- a task's part, its parts that have not returned, and its first panic stand on Claim::run's frame, and each helper's slot names its task and its part's number, not one part, one count, and one panic in the crew's shared state, which keep one task at a time (not measured)
/// A task over a claim, on its run's frame, which the slots of the claim's
/// helpers point to, alone on 128 bytes as the slots stand
/// (reduce-threads.20): the counts of the helpers' parts share no line
/// with the claimant's locals.
#[repr(align(128))]
struct Task<'a> {
    part: &'a Part<'a>,
    /// The parts that have not returned.
    left: AtomicUsize,
    /// The payload of the first panic a part raised.
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

// reduce-threads.7 cited-checked: martani-2012 §Using a thread pool -- threads created at the beginning of the computation keep waiting for tasks, which avoids the overhead of thread creation and destruction
/// The helper threads of a call, which run the parts of the tasks a thread
/// runs over the helpers it claims (`claim`), and end with the crew's drop.
/// Each helper watches its requests for the call report where the thread
/// that spawned the crew watches its own (`blocks::watch`).
pub(crate) struct Crew {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

// crew-tasks-at-once.1 design-checked -- a task runs over the helpers it claims, and several tasks run over one crew at once, each over helpers of its own, as the tasks of several masters share one pool (martani-2012 §Using a thread pool), not one task at a time behind the crew's lock (not measured)
/// Helpers of a crew a thread holds for a task (`Crew::claim`): no other
/// claim takes one of them before it has returned its part of the claim's
/// run, or before the claim's drop gives it back. Several claims of one
/// crew run their tasks at once, each over helpers of its own.
#[must_use = "a claim's helpers stay held until its run or its drop"]
pub(crate) struct Claim<'a> {
    shared: &'a Shared,
    /// The helpers held of the first word of the idle helpers, a bit each.
    first: u64,
    /// The helpers held of each later word: empty, with no allocation, on
    /// a crew of `WORD` helpers or fewer.
    rest: Vec<u64>,
    /// The helpers held.
    helpers: usize,
}

impl Crew {
    /// A crew of `helpers` threads, `Halt::Threads` where the system refuses
    /// one, every helper spawned before it joined.
    pub(crate) fn spawn(helpers: usize) -> Result<Crew, Halt> {
        let idle = (0..helpers.div_ceil(WORD))
            .map(|w| {
                let count = (helpers - w * WORD).min(WORD);
                Idle(AtomicU64::new(u64::MAX >> (WORD - count)))
            })
            .collect();
        let shared = Arc::new(Shared {
            slots: (0..helpers)
                .map(|_| Slot {
                    epoch: AtomicU64::new(0),
                    task: AtomicPtr::new(std::ptr::null_mut()),
                    part: AtomicUsize::new(0),
                })
                .collect(),
            idle,
            end: AtomicBool::new(false),
            parked: AtomicUsize::new(0),
            lock: Mutex::new(()),
            wake: Condvar::new(),
        });
        let mut crew = Crew {
            shared,
            threads: Vec::with_capacity(helpers),
        };
        let watched = blocks::watched();
        for h in 0..helpers {
            let (shared, watched) = (Arc::clone(&crew.shared), watched.clone());
            // The crew's drop on the way out ends and joins the helpers
            // spawned before.
            let thread = thread::Builder::new()
                .spawn(move || help(&shared, h, watched))
                .map_err(|_| Halt::Threads)?;
            crew.threads.push(thread);
        }
        Ok(crew)
    }

    /// The crew's helpers.
    pub(crate) fn helpers(&self) -> usize {
        self.shared.slots.len()
    }

    // crew-tasks-at-once.2 design-checked -- a claim takes up to want of the helpers idle now and never waits, and may take none, not a claim that waits until want helpers are idle, where a task run from a part or from own of another task would wait forever for the helpers that task holds, and the wait checks no bound (not measured)
    // crew-tasks-at-once.3 design-checked -- a claim takes the lowest idle helpers first, and its i-th helper by number runs part i, not any idle helpers nor the helpers last used first, so that where one task runs at a time each task runs on helpers 0 to k − 1 as every task ran before tasks ran at once (not measured)
    /// Up to `want` of the helpers idle now, the lowest first, without a
    /// wait: as many as are idle where fewer are, every helper of the crew
    /// at most, and none where none is.
    /// In the test profile `CLAIM_CAP` bounds what a claim on its thread
    /// takes.
    pub(crate) fn claim(&self, want: usize) -> Claim<'_> {
        #[cfg(test)]
        let want = CLAIM_CAP.get().map_or(want, |cap| want.min(cap));
        let shared = &*self.shared;
        let mut claim = Claim {
            shared,
            first: 0,
            rest: Vec::new(),
            helpers: 0,
        };
        for (w, word) in shared.idle.iter().enumerate() {
            let need = want - claim.helpers;
            if need == 0 {
                break;
            }
            let taken = take_lowest(&word.0, need);
            claim.helpers += taken.count_ones() as usize;
            if w == 0 {
                claim.first = taken;
            } else if taken != 0 {
                if claim.rest.is_empty() {
                    claim.rest = vec![0; shared.idle.len() - 1];
                }
                claim.rest[w - 1] = taken;
            }
        }
        claim
    }
}

impl Claim<'_> {
    /// The helpers claimed.
    pub(crate) fn helpers(&self) -> usize {
        self.helpers
    }

    // reduce-threads.14 practice-checked: panic propagation -- a part's panic is caught in its helper and resumed on the call's thread once every part has returned, and the call's thread's own panic waits for the parts too, not the helper's thread ended by its panic and found at the crew's join (not measured)
    /// Runs `part(i)` on the claim's i-th helper by number, for every i in
    /// 1..=`helpers()`, while the calling thread runs `own`, and returns
    /// `own`'s result once every part has returned. A panic of `own`, or
    /// else the first of a part, resumes on the calling thread once every
    /// part has returned. A part or `own` may claim and run a task of its
    /// own over the helpers idle then.
    pub(crate) fn run<R>(mut self, part: &Part<'_>, own: impl FnOnce() -> R) -> R {
        // crew-tasks-at-once.9 design-checked -- a claim of no helper is a claim, whose run runs own alone on the calling thread, not no claim where no helper is idle, so that each site takes and runs its claim one way whatever it holds (not measured)
        if self.helpers == 0 {
            return own();
        }
        let shared = self.shared;
        let task = Task {
            part,
            left: AtomicUsize::new(self.helpers),
            panic: Mutex::new(None),
        };
        let pointer = std::ptr::from_ref(&task).cast::<()>().cast_mut();
        // Each helper handed its part is the task's from here: it gives
        // itself back as its part returns, so the claim's drop gives back
        // none.
        let rest = mem::take(&mut self.rest);
        let mut number = 0;
        for (w, mut bits) in iter::once(mem::take(&mut self.first))
            .chain(rest)
            .enumerate()
        {
            while bits != 0 {
                let slot = &shared.slots[w * WORD + bits.trailing_zeros() as usize];
                bits &= bits - 1;
                number += 1;
                slot.task.store(pointer, Ordering::Relaxed);
                slot.part.store(number, Ordering::Relaxed);
                // The claim's Acquire of the helper's idle bit saw the
                // helper's return of its last part, which came after its
                // read of the slot's last epoch.
                let epoch = slot.epoch.load(Ordering::Relaxed) + 1;
                slot.epoch.store(epoch, Ordering::SeqCst);
            }
        }
        // A helper that parks counts itself before it reads its slot, and
        // this reads the count after the slots: either the helper reads its
        // new epoch, or this wakes it.
        if shared.parked.load(Ordering::SeqCst) > 0 {
            let _parking = lock(&shared.lock);
            shared.wake.notify_all();
        }
        let own = panic::catch_unwind(AssertUnwindSafe(own));
        wait_until(|| task.left.load(Ordering::Acquire) == 0);
        let theirs = lock(&task.panic).take();
        let r = match own {
            Ok(r) => r,
            Err(payload) => panic::resume_unwind(payload),
        };
        if let Some(payload) = theirs {
            panic::resume_unwind(payload);
        }
        r
    }
}

impl Drop for Claim<'_> {
    /// Gives back the helpers no run handed a part.
    fn drop(&mut self) {
        let words = iter::once(self.first).chain(self.rest.iter().copied());
        for (word, bits) in self.shared.idle.iter().zip(words) {
            if bits != 0 {
                word.0.fetch_or(bits, Ordering::Release);
            }
        }
    }
}

impl Drop for Crew {
    #[allow(
        clippy::expect_used,
        reason = "a helper runs every part inside catch_unwind, and nothing else it runs panics"
    )]
    fn drop(&mut self) {
        let shared = &*self.shared;
        shared.end.store(true, Ordering::SeqCst);
        {
            let _parking = lock(&shared.lock);
            shared.wake.notify_all();
        }
        for thread in self.threads.drain(..) {
            thread
                .join()
                .expect("a helper catches the panics of its parts");
        }
    }
}

/// Takes the lowest `need` of the idle helpers `word` holds, or every one
/// where fewer are idle, by a compare and swap that clears their bits, again
/// from the word as it stands where another thread changed it; the bits
/// taken.
fn take_lowest(word: &AtomicU64, need: usize) -> u64 {
    let mut idle = word.load(Ordering::Relaxed);
    loop {
        let taken = lowest(idle, need);
        if taken == 0 {
            return 0;
        }
        match word.compare_exchange_weak(idle, idle & !taken, Ordering::Acquire, Ordering::Relaxed)
        {
            Ok(_) => return taken,
            Err(now) => idle = now,
        }
    }
}

/// The lowest `n` set bits of `bits`, or every one where fewer are set.
fn lowest(bits: u64, n: usize) -> u64 {
    let mut rest = bits;
    for _ in 0..n {
        if rest == 0 {
            break;
        }
        rest &= rest - 1;
    }
    bits & !rest
}

/// Helper h's loop: each task handed to it runs its part and counts the part
/// returned, until the crew ends. A part's panic is kept for the thread that
/// runs the task (`Claim::run`).
fn help(shared: &Shared, h: usize, watched: Option<blocks::Watched>) {
    let _watch = watched.map(blocks::watch);
    let slot = &shared.slots[h];
    let (word, bit) = (&shared.idle[h / WORD].0, 1 << (h % WORD));
    let mut seen = 0;
    while let Some(epoch) = next(shared, &slot.epoch, seen) {
        seen = epoch;
        // SAFETY: the claimant stored the pointer to the task on its run's
        // frame before it handed the epoch to this slot, which the Acquire
        // load of the epoch saw, and the run keeps the task until every part
        // it handed out has counted itself returned in `left`, which this
        // part does after its last use of the task.
        let task = unsafe { &*slot.task.load(Ordering::Relaxed).cast::<Task<'_>>() };
        let number = slot.part.load(Ordering::Relaxed);
        if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(|| (task.part)(number))) {
            lock(&task.panic).get_or_insert(payload);
        }
        // crew-tasks-at-once.6 design-checked -- a helper is idle again as its part returns: it sets its idle bit before it counts its part returned, not the helpers given back once the whole task has returned, so that a second task may take it while the first task's other parts run, and every helper of a claim is idle to the claimant's next claim once its run has returned (not measured)
        word.fetch_or(bit, Ordering::Release);
        task.left.fetch_sub(1, Ordering::Release);
    }
}

/// The next epoch of `slot` past `seen`, or None once the crew ends: `SPIN`
/// turns spun on the slot, then parked until a claim's run or the crew's
/// drop wakes the helper.
fn next(shared: &Shared, slot: &AtomicU64, seen: u64) -> Option<u64> {
    for _ in 0..SPIN {
        let epoch = slot.load(Ordering::Acquire);
        if epoch != seen {
            return Some(epoch);
        }
        if shared.end.load(Ordering::Relaxed) {
            return None;
        }
        hint::spin_loop();
    }
    let mut parking = lock(&shared.lock);
    shared.parked.fetch_add(1, Ordering::SeqCst);
    let next = loop {
        let epoch = slot.load(Ordering::SeqCst);
        if epoch != seen {
            break Some(epoch);
        }
        if shared.end.load(Ordering::SeqCst) {
            break None;
        }
        parking = shared
            .wake
            .wait(parking)
            .unwrap_or_else(PoisonError::into_inner);
    };
    shared.parked.fetch_sub(1, Ordering::SeqCst);
    next
}

/// Waits until `done` holds (`Wait`).
fn wait_until(done: impl Fn() -> bool) {
    let mut wait = Wait::new();
    while !done() {
        wait.turn();
    }
}

/// Starts `f` on a thread of `scope`, a worker of the lift's replays
/// (`lift::Jobs`); the error where the system refuses the thread.
pub(crate) fn spawn_scoped<'scope, 'env, T: Send + 'scope>(
    scope: &'scope Scope<'scope, 'env>,
    f: impl FnOnce() -> T + Send + 'scope,
) -> io::Result<ScopedJoinHandle<'scope, T>> {
    thread::Builder::new().spawn_scoped(scope, f)
}
