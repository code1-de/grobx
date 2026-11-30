//! A text in pieces: a text cut into pieces of consecutive parts, each
//! written on its own into a buffer on a spend, and the pieces joined in
//! order into the text. The basis text over ℚ is cut so (`lift`). On one
//! thread the call's thread writes the pieces in order straight into the
//! text. A text that spreads over the call's crew has its helpers write
//! pieces into a ring of slots, which the call's thread joins in order while
//! it writes pieces itself (`spread`).

// q-text-threads.14 design-checked -- the join of a text's pieces is a module of its own over a trait the basis text over ℚ implements, reading no type of the lift's, not the join in lift.rs beside the text's writer (not measured)

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::Stop;
use crate::budget::{Budget, Site, Spend, Spent, Units};
use crate::crew::{Claim, Count, Crew, Flag, Raise, Wait, lock};

/// A text cut into pieces, each written on its own.
pub(crate) trait Pieces: Sync {
    /// A writer's buffers, kept from piece to piece.
    type Scratch: Default;

    /// The pieces.
    fn count(&self) -> usize;

    /// Appends piece `k`'s text to `out`, its buffers in `scratch`,
    /// spending on `spend`; a stop where the spend stops the text, the
    /// piece then cut short.
    fn write<S: Spend>(
        &self,
        k: usize,
        out: &mut Vec<u8>,
        scratch: &mut Self::Scratch,
        spend: &mut S,
    ) -> Result<(), Stop>;
}

/// Writes every piece of `pieces` in order into `out`, spending on
/// `budget`: over a claim of `over`'s helpers, the call's crew, where it is
/// given, the text holds two pieces or more, and the claim holds a helper
/// (`spread`), and otherwise on the call's thread, each piece straight into
/// the text (crew-tasks-at-once.7). A stop where the budget's check stops
/// the call, the text then cut short.
pub(crate) fn join<P: Pieces>(
    pieces: &P,
    over: Option<&Crew>,
    out: &mut Vec<u8>,
    budget: &mut Budget,
) -> Result<(), Stop> {
    if let Some(crew) = over
        && pieces.count() >= 2
    {
        let claim = crew.claim(pieces.count() - 1);
        if claim.helpers() > 0 {
            return spread(pieces, claim, out, budget);
        }
    }
    let mut scratch = P::Scratch::default();
    for k in 0..pieces.count() {
        pieces.write(k, out, &mut scratch, budget)?;
    }
    Ok(())
}

// q-text-threads.6 design-checked -- the ring holds RING_PER_JOB, 4, slots a job, not one slot a job, which would hold the jobs behind a piece that finishes late, nor 16, which would hold bytes no join needs yet (not measured)
/// The slots of a spread text's ring per job (`spread`).
const RING_PER_JOB: usize = 4;

/// A slot of a spread text's ring, alone on 128 bytes as the crew's slots
/// stand (reduce-threads.20): the piece it holds, which the job that took
/// it writes and the call's thread joins.
#[repr(align(128))]
struct Slot {
    /// The piece the slot holds plus 1 once its text is written, and 0
    /// before the first.
    ready: AtomicUsize,
    held: Mutex<Held>,
}

/// A piece's text in its slot: its bytes, the units a helper counted as it
/// wrote them, and how the writing ended.
struct Held {
    bytes: Vec<u8>,
    spent: Spent,
    ended: Result<(), Stop>,
}

// q-text-threads.1 practice-checked: dynamic scheduling (self-scheduling) -- on more than one thread the basis text over Q is written over the call's crew, a piece of consecutive terms a job's unit, each job taking the lowest piece no job has taken, not the elements as the jobs' unit, a static split of the pieces among the jobs, nor the text left on the call's thread (log 0191-1)
// q-text-threads.5 cited-checked: monagan-2009 §2 -- each thread writes its result to a finite circular buffer that is read by the global merge
/// Writes the pieces of `pieces`, two or more, into `out` over `claim`, of
/// one helper or more: J jobs, the claim's helpers and the call's thread,
/// job 0 on the call's thread and job i on the claim's helper i, each
/// taking the lowest piece no job has taken while its slot in a ring of
/// `RING_PER_JOB`·J slots is free,
/// piece k's slot k mod the ring's. A helper writes its piece into its slot
/// on a `Units` that reads the text's abort flag. The call's thread joins
/// the pieces in order (`own`). A stop of `budget`, with the abort flag
/// raised, returned once every helper has left. A job that panics raises
/// the flag as it leaves, and the crew resumes the panic
/// (gf2-packed-reach-threads.14).
fn spread<P: Pieces>(
    pieces: &P,
    claim: Claim<'_>,
    out: &mut Vec<u8>,
    budget: &mut Budget,
) -> Result<(), Stop> {
    let count = pieces.count();
    debug_assert!(count >= 2, "a spread text of two pieces or more");
    debug_assert!(
        (1..count).contains(&claim.helpers()),
        "a claim of {helpers} helpers for {count} pieces",
        helpers = claim.helpers()
    );
    let jobs = claim.helpers() + 1;
    let ring = RING_PER_JOB * jobs;
    let slots: Vec<Slot> = (0..ring)
        .map(|_| Slot {
            ready: AtomicUsize::new(0),
            held: Mutex::new(Held {
                bytes: Vec::new(),
                spent: Spent::default(),
                ended: Ok(()),
            }),
        })
        .collect();
    let taken = Count(AtomicUsize::new(0));
    let joined = Count(AtomicUsize::new(0));
    // q-text-threads.7 practice-checked: cooperative cancellation -- the call's thread, where it can neither join nor take a piece, waits while it ticks its budget at each turn, and a stop raises the text's abort flag, which a helper reads at each spend and each turn of its wait, and the text returns the stop once every helper has left, not the crew's wait, which checks nothing, nor the helpers left to finish their pieces (not measured)
    let abort = Flag(AtomicBool::new(false));
    // Piece k, the lowest no job has taken, taken by this job where no
    // other took it first.
    let take = |k: usize| {
        taken
            .0
            .compare_exchange(k, k + 1, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    };
    let part = |_: usize| {
        let _raise = Raise(&abort.0);
        let mut scratch = P::Scratch::default();
        let mut wait = Wait::new();
        while !abort.0.load(Ordering::Relaxed) {
            let k = taken.0.load(Ordering::Relaxed);
            if k == count {
                return;
            }
            if k >= joined.0.load(Ordering::Acquire) + ring {
                wait.turn();
                continue;
            }
            if !take(k) {
                continue;
            }
            wait = Wait::new();
            let slot = &slots[k % ring];
            let mut held = lock(&slot.held);
            let Held {
                bytes,
                spent,
                ended,
            } = &mut *held;
            bytes.clear();
            let mut units = Units::new(&abort.0);
            *ended = pieces.write(k, bytes, &mut scratch, &mut units);
            *spent = units.spent();
            drop(held);
            slot.ready.store(k + 1, Ordering::Release);
        }
    };
    let own = || {
        let _raise = Raise(&abort.0);
        let mut scratch = P::Scratch::default();
        let mut wait = Wait::new();
        // The next piece to join.
        let mut next = 0;
        let done = loop {
            if next == count {
                break Ok(());
            }
            let slot = &slots[next % ring];
            if slot.ready.load(Ordering::Acquire) == next + 1 {
                // q-text-threads.9 design-checked -- a helper's piece counts its units, which the call's thread spends on its budget as it joins the piece, and the call's thread's own pieces spend on the budget as written, not every job on a budget of its own nor every piece's units spent after the last (not measured)
                let held = lock(&slot.held);
                // A helper's piece stops only at the abort flag, which only
                // a stop of the call's thread or a job's panic raises.
                let joined_piece = held.ended.and_then(|()| {
                    out.extend_from_slice(&held.bytes);
                    held.spent.spend(Site::Text, budget)
                });
                drop(held);
                if let Err(why) = joined_piece {
                    break Err(why);
                }
                next += 1;
                joined.0.store(next, Ordering::Release);
                wait = Wait::new();
                continue;
            }
            // q-text-threads.8 cited-checked: monagan-2009 §2 -- if a separate thread were used for the merge it would expose the program to context switches, so the task is shared among the threads
            let k = taken.0.load(Ordering::Relaxed);
            if k < count && k < next + ring {
                if !take(k) {
                    continue;
                }
                wait = Wait::new();
                // The next piece to join goes straight into the text.
                let wrote = if k == next {
                    pieces.write(k, out, &mut scratch, budget)
                } else {
                    let slot = &slots[k % ring];
                    let mut held = lock(&slot.held);
                    let Held {
                        bytes,
                        spent,
                        ended,
                    } = &mut *held;
                    bytes.clear();
                    *ended = pieces.write(k, bytes, &mut scratch, budget);
                    *spent = Spent::default();
                    let wrote = *ended;
                    drop(held);
                    slot.ready.store(k + 1, Ordering::Release);
                    wrote
                };
                if let Err(why) = wrote {
                    break Err(why);
                }
                if k == next {
                    next += 1;
                    joined.0.store(next, Ordering::Release);
                }
                continue;
            }
            // q-text-threads.7 practice-checked: cooperative cancellation -- the call's thread, where it can neither join nor take a piece, waits while it ticks its budget at each turn, and a stop raises the text's abort flag, which a helper reads at each spend and each turn of its wait, and the text returns the stop once every helper has left, not the crew's wait, which checks nothing, nor the helpers left to finish their pieces (not measured)
            // A helper that panicked never writes the piece waited for.
            if abort.0.load(Ordering::Relaxed) {
                break Err(Stop::Cancel);
            }
            wait.turn();
            if let Err(why) = budget.tick(Site::Text) {
                break Err(why);
            }
        };
        if done.is_err() {
            abort.0.store(true, Ordering::Relaxed);
        }
        done
    };
    claim.run(&part, own)
}
