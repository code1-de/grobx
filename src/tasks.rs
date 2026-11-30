//! A task of pieces over the call's crew: every piece run once, the call's
//! thread and each helper it claims taking the lowest piece no part has
//! taken from a counter they share (`run`). The keyed sort of a round's columns runs its
//! phases so (`sort::keyed_decreasing`), the map of its matrix's entries
//! its pieces (`matrix::map_entries`), the split back-substitution in
//! packed rows its three tasks (`packed::split`), and the signature run its
//! assessment of a new element's S-pairs (`f4::SigRun::assess_all`).

// columns-eight-threads.4 design-checked -- the task's run is one function of a module of its own over a trait Work the numbering's steps implement, not the run in sort.rs and a copy in matrix.rs, nor the pair updates' run_task, whose chunks go to jobs by their index (not measured)

#[cfg(test)]
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::Stop;
use crate::budget::{Budget, Site, Spend, Spent, Units};
use crate::crew::{Count, Crew, Finished, Flag, lock};

// columns-eight-threads.13 design-checked -- in the test profile the thread-local switches SPREAD_FORCED and TASK_PIECE spread every step that may spread and set the pieces' size, and SPREAD_TASKS counts the tasks run over a crew, not parameters of the call nor the constants lowered in the test profile (not measured)
#[cfg(test)]
thread_local! {
    /// Whether every step that may spread over a crew spreads on this
    /// thread, whatever its size (`reaches`).
    pub(crate) static SPREAD_FORCED: Cell<bool> = const { Cell::new(false) };
    /// Where Some, the size of a spread step's pieces on this thread, in
    /// place of the step's own (`piece`).
    pub(crate) static TASK_PIECE: Cell<Option<usize>> = const { Cell::new(None) };
    /// The tasks run over a crew on this thread, two parts or more each.
    pub(crate) static SPREAD_TASKS: Cell<usize> = const { Cell::new(0) };
}

/// A task of pieces, each run on its own.
pub(crate) trait Work: Sync {
    /// The pieces.
    fn count(&self) -> usize;

    /// Runs piece `k`, spending on `spend`; a stop where the spend stops
    /// the task.
    fn run<S: Spend>(&self, k: usize, spend: &mut S) -> Result<(), Stop>;
}

/// The size of a spread step's pieces: `size`, or in the test profile what
/// `TASK_PIECE` holds.
pub(crate) fn piece(size: usize) -> usize {
    debug_assert!(size > 0, "a piece of {size}");
    #[cfg(test)]
    if let Some(forced) = TASK_PIECE.get() {
        return forced;
    }
    size
}

/// Whether a step of `size` keys or entries spreads over a crew: `size`
/// reaches `min`, or `forced` holds.
pub(crate) fn reaches(size: usize, min: usize) -> bool {
    forced() || size >= min
}

/// Whether every step that may spread over a crew spreads: in the test
/// profile where `SPREAD_FORCED` holds on this thread, and else never.
fn forced() -> bool {
    #[cfg(test)]
    return SPREAD_FORCED.get();
    #[cfg(not(test))]
    false
}

/// How a helper's part ended, and the units it counted.
type End = (Result<(), Stop>, Spent);

// columns-eight-threads.2 cited-checked: pearce-2026 §2.2 -- threads acquire work from a global structure as opposed to being assigned work in advance, which is key to good timings on small problems and small steps
// columns-eight-threads.3 design-checked -- the call's thread spends its pieces on the budget as it runs them and ticks it while it waits for the helpers, each helper counts its units in Units, which read the task's abort flag, a stop raises the flag and is returned once every helper has left, and the helpers' units are spent after the task, not every part on Units and the units spent after the task (symbolic-threads.18), nor each helper on a budget of its own (not measured)
/// Runs every piece of `work` once over a claim of `crew`'s helpers: J
/// parts, the calling thread and the helpers of a claim of up to the pieces
/// after the first, part 0 on the calling thread and part i on the claim's
/// helper i, each taking the lowest piece
/// no part has taken. The calling thread spends its pieces on `budget` as
/// it runs them, and then waits for the helpers while it ticks the budget
/// at `site` at each turn. A helper counts its units on a `Units` that
/// reads the task's abort flag, which a stop of the calling thread raises,
/// and leaves its pieces once the flag is raised. Every helper's units are
/// spent at `site` after the task. Every piece runs on the calling thread
/// where J is 1. The helpers the task ran on, J − 1; a stop where the
/// budget's check stops the call, or where `blocks::room` refuses a
/// helper's growth, returned once every helper has left.
pub(crate) fn run<W: Work>(
    work: &W,
    crew: &Crew,
    site: Site,
    budget: &mut Budget,
) -> Result<usize, Stop> {
    let next = Count(AtomicUsize::new(0));
    let abort = Flag(AtomicBool::new(false));
    // crew-tasks-at-once.7 design-checked -- the task is sized by its claim, taken right before it: J parts, the claim's helpers and the calling thread, and the pieces on the calling thread alone where the claim holds no helper, not the parts past the claim queued for the next helper to become idle nor run on the calling thread after its own, as the calling thread waits for every part inside its own and a part queued behind it would never run (not measured)
    let claim = crew.claim(work.count().saturating_sub(1));
    let helping = claim.helpers();
    if helping == 0 {
        return pieces(work, &next, &abort.0, budget).map(|()| 0);
    }
    #[cfg(test)]
    SPREAD_TASKS.set(SPREAD_TASKS.get() + 1);
    let finished = Count(AtomicUsize::new(0));
    let ends: Vec<Mutex<End>> = (0..helping)
        .map(|_| Mutex::new((Ok(()), Spent::default())))
        .collect();
    let part = |i: usize| {
        let _done = Finished(&finished.0);
        let mut units = Units::new(&abort.0);
        let ended = pieces(work, &next, &abort.0, &mut units);
        *lock(&ends[i - 1]) = (ended, units.spent());
    };
    let ran = claim.run(&part, || {
        let done = pieces(work, &next, &abort.0, budget);
        budget.wait_helpers(done, (&finished.0, helping), &abort.0, site)
    });
    ran?;
    for end in &ends {
        let (ended, spent) = *lock(end);
        // A helper's pieces stop at the abort flag, which a stop of the
        // calling thread raises, and where `blocks::room` refuses a growth
        // on the helper's thread.
        ended?;
        spent.spend(site, budget)?;
    }
    Ok(helping)
}

// columns-eight-threads.21 design-checked -- a part reads the abort flag before it takes each piece and leaves the task once the flag is raised, not at its spends alone (columns-eight-threads.3), as the pieces of a spread sort's count and scatter spend nothing (not measured)
/// The pieces of `work` one part runs on `spend`, each the lowest that
/// `next` has not handed out, until none is left; `Stop::Cancel` once
/// `abort` is raised, and a stop where the spend stops the task.
fn pieces<W: Work, S: Spend>(
    work: &W,
    next: &Count,
    abort: &AtomicBool,
    spend: &mut S,
) -> Result<(), Stop> {
    while !abort.load(Ordering::Relaxed) {
        let k = next.0.fetch_add(1, Ordering::Relaxed);
        if k >= work.count() {
            return Ok(());
        }
        work.run(k, spend)?;
    }
    Err(Stop::Cancel)
}
