//! The call's crew: helper threads that run the parts of a task beside the
//! thread that runs it, for the sweeps of a round's reduction shared over
//! the call's threads (reduce-threads.1), the batches of symbolic
//! preprocessing (`waves`), the jobs of a batch (`fanout`): a block's
//! combinations, a signature round's reductants, the bands of a
//! back-substitution and of a run's last inter-reduction, and a plain
//! round's blocks at once, the batches of a round in packed rows
//! (`packed`), the chunks of a batch
//! of pair updates and the index over their kept pairs (`pairs::update_all`,
//! `Bitmap::fill`), the elements of a window of the lift's attempts
//! (`lift`), the pieces of the basis text over ℚ (`pieces`), and the pieces
//! of a task's steps (`tasks`). A task runs over the helpers its thread
//! claims (`Crew::claim`), and several tasks run at once over helpers of
//! their own: a part or `own` of a task may claim and run a task of its
//! own. Every task is sized by its claim, taken right before the task is
//! sized. The crew and the workers of the lift's replays start their threads
//! in `helpers`, which a build without the feature `threads` replaces by
//! `no_helpers`.

#[cfg(test)]
use std::cell::Cell;
use std::hint;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread;

#[cfg(feature = "threads")]
mod helpers;
#[cfg(not(feature = "threads"))]
mod no_helpers;

// crew-tasks-at-once.12 design-checked -- Crew::run goes, and every site that runs a task claims its helpers and sizes the task by its claim, not Crew::run(used, …) kept beside the claims, as a task sized by the crew's size breaks where a claim falls short (not measured)
#[cfg(test)]
pub(crate) use gate::hold;
#[cfg(feature = "threads")]
pub(crate) use helpers::{Claim, Crew, spawn_scoped};
#[cfg(not(feature = "threads"))]
pub(crate) use no_helpers::{Claim, Crew, spawn_scoped};

// crew-tasks-at-once.11 design-checked -- in the test profile the thread-local CLAIM_CAP bounds the helpers a claim on its thread takes, not a parameter of the call nor each site's short claim tested at that site alone, so that the test code runs whole calls with every task short of helpers, as SPREAD_FORCED and the other switches force a step (not measured)
#[cfg(test)]
thread_local! {
    /// Where Some, the most helpers a claim on this thread takes
    /// (`Crew::claim`).
    pub(crate) static CLAIM_CAP: Cell<Option<usize>> = const { Cell::new(None) };
}

// reduce-threads.22 practice-checked: spin-then-yield backoff -- a waiting thread spins 2^10 turns, then yields at each further turn, not a yield at every turn, nor a spin without a yield, which on fewer cores than the call's threads keeps the thread waited for off its core (not measured)
/// Turns a waiting thread spins before it yields at each further turn
/// (`Wait`).
const SPIN_WAIT: u32 = 1 << 10;

/// The part of a task a helper runs, by its number from 1.
type Part<'a> = dyn Fn(usize) + Sync + 'a;

/// The abort flag of a task over the crew, alone on 128 bytes, as the
/// slots stand (reduce-threads.20): whether the task's parts leave it.
#[repr(align(128))]
pub(crate) struct Flag(pub(crate) AtomicBool);

/// A count the parts of a task over the crew share, of the pieces taken or
/// of the parts finished, alone on 128 bytes as the slots stand
/// (reduce-threads.20).
#[repr(align(128))]
pub(crate) struct Count(pub(crate) AtomicUsize);

// gf2-pair-update-threads.21 practice-checked: scope guard -- a helper's part counts itself finished as it leaves, by a return or a panic, not after its chunks alone, as the lift's window counts (q-combine-threads.11), where a part's panic leaves the call's thread waiting for it forever and the panic never resumed (not measured)
/// A helper's part of a task that counts itself finished as it leaves, by
/// a return or a panic: the calling thread's wait for the helpers then ends
/// at a panic too, which the crew resumes on the calling thread
/// (`Claim::run`).
pub(crate) struct Finished<'a>(pub(crate) &'a AtomicUsize);

impl Drop for Finished<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

// gf2-packed-reach-threads.14 practice-checked: scope guard -- a job of a task over the crew that leaves by a panic raises the task's abort flag as it leaves, so that the jobs waiting for its results leave too and the crew resumes the panic, not the waiting jobs left to wait forever for the rows the panicked job never publishes (not measured)
/// A job of a task over the crew that raises the task's abort flag where
/// it leaves by a panic: the jobs that wait for its results then leave,
/// and the crew resumes the panic on the calling thread (`Claim::run`).
pub(crate) struct Raise<'a>(pub(crate) &'a AtomicBool);

impl Drop for Raise<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.store(true, Ordering::Relaxed);
        }
    }
}

/// The guard of `m`, its poison ignored: no section under a lock of the
/// crew, of its tasks, or of the sections they share leaves its data half
/// written.
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

// reduce-threads.16 cited-checked: martani-2012 §Note on synchronization -- with spin locks the threads simply spin waiting for the lock to be released instead of enduring a context switch
/// A thread's wait for another thread's progress, turn by turn: a spin for
/// the first `SPIN_WAIT` turns, then a yield of the thread at each further
/// turn. A wait that sees progress starts again (`Wait::new`).
pub(crate) struct Wait {
    turns: u32,
}

impl Wait {
    /// A wait of no turn yet.
    pub(crate) fn new() -> Wait {
        Wait { turns: 0 }
    }

    /// One turn of the wait.
    #[inline]
    pub(crate) fn turn(&mut self) {
        if self.turns < SPIN_WAIT {
            self.turns += 1;
            hint::spin_loop();
        } else {
            thread::yield_now();
        }
    }
}

/// The test profile's hold of the machine's cores by the calls that run at
/// once. The test binary runs many tests at once, and the threads of a
/// call wait for each other by spinning and yielding (`Wait`), so calls on
/// more threads than the cores left take the cores from every test beside
/// them: a test of calls on threads then took many times as long as it
/// takes alone. A call waits before its budget starts, so no bound of the
/// call counts the wait.
#[cfg(test)]
mod gate {
    use std::cell::Cell;
    use std::num::NonZeroUsize;
    use std::sync::{Condvar, Mutex, PoisonError};

    /// The helpers the calls that run now hold, over every thread.
    static HELD: Mutex<usize> = Mutex::new(0);
    static FREED: Condvar = Condvar::new();

    thread_local! {
        /// The calls on this thread that run now, one inside another: the
        /// outermost alone holds, so that an inner call never waits for
        /// the helpers its own thread holds.
        static DEPTH: Cell<usize> = const { Cell::new(0) };
    }

    /// A call's hold, given back at its drop.
    #[must_use = "the hold ends at its drop"]
    pub(crate) struct Held(usize);

    /// Holds `helpers` helpers, at most the machine's cores, once they fit
    /// beside those the calls that run now hold, and waits until they do.
    /// A call of no helper neither waits nor holds.
    pub(crate) fn hold(helpers: usize) -> Held {
        let depth = DEPTH.get();
        DEPTH.set(depth + 1);
        if depth > 0 || helpers == 0 {
            return Held(0);
        }
        let cores = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
        let want = helpers.min(cores);
        let mut held = HELD.lock().unwrap_or_else(PoisonError::into_inner);
        while *held + want > cores {
            held = FREED.wait(held).unwrap_or_else(PoisonError::into_inner);
        }
        *held += want;
        Held(want)
    }

    impl Drop for Held {
        fn drop(&mut self) {
            DEPTH.set(DEPTH.get() - 1);
            if self.0 > 0 {
                let mut held = HELD.lock().unwrap_or_else(PoisonError::into_inner);
                *held -= self.0;
                FREED.notify_all();
            }
        }
    }
}
