//! The sweeps of a round's reduction shared over the call's threads
//! (reduce-threads.1): a long sweep of a row or a band cut into the round's
//! ranges of columns, a thread to a range, in a pipeline that makes every
//! entry as the sweep on one thread makes it. The module reads a matrix
//! through `Rows` and a reducer's pivots through `Pivots`.

#[cfg(test)]
use std::cell::Cell;
use std::cell::UnsafeCell;
use std::mem::{self, MaybeUninit};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;

use crate::Stop;
use crate::blocks;
use crate::budget::{Budget, PROBE, Site};
use crate::columns::{Row, by_width};
use crate::crew::{Claim, Crew, Flag, Wait, lock};
use crate::field::{BAND, Field};
use crate::id::{Column, MonoId, Pivot, RowId};
use crate::narrow::Narrow;
use crate::sort::RUN;

// reduce-threads.6 tuned-checked -- a sweep is shared where the reducer shares, the sweep takes the dense scan, and the lengths of the reducer rows leading at its first column and right of it, times its rows, reach SHARE_WORK, 2^16, not 2^12, 2^14, or 2^18, which ran within the noise of it, nor 2^20, 2^22, or 2^24, which ran slower, nor every sweep shared, nor a sweep shared where the sweep before it reached the bound (log 0185-4)
/// The entries a sweep's estimate must reach for the sweep to be shared
/// (`Share::shares`): 2^16.
pub(crate) const SHARE_WORK: u64 = 1 << 16;

// reduce-threads.29 tuned-checked -- a round's reducer shares only where its matrix's rows hold SHARE_ENTRIES, 32, entries a range in the mean, not 16, which ran within the noise of it, nor 64, which ran slower, nor by the sweeps' work alone, as each stage a posted row reaches reads the row again, which the rounds of short rows paid more for than their sweeps' work saved (log 0185-4); a plain round whose run combines rows and whose matrix takes bands takes BLOCK_SHARE_ENTRIES instead (shared-round-setup.1)
/// The entries a range of each of a matrix's rows must hold in the mean
/// for the round's reducer to share (`long`), save in the rounds that take
/// `BLOCK_SHARE_ENTRIES`: 32.
pub(crate) const SHARE_ENTRIES: u64 = 1 << 5;

// shared-round-setup.2 tuned-checked -- a plain round whose run combines rows and whose matrix takes bands shares where its rows hold BLOCK_SHARE_ENTRIES, 128, entries a range in the mean, not 64 or 96, which saved less of the calls' time over GF(65521), nor SHARE_ENTRIES, the share's own (log 0203-1)
/// The entries a range of each of a matrix's rows must hold in the mean
/// for the reducer of a plain round whose run combines rows and whose
/// matrix takes bands to share (`long`, `matrix::Reducer::share_round`):
/// 128.
pub(crate) const BLOCK_SHARE_ENTRIES: u64 = 1 << 7;

// reduce-threads.4 design-checked -- the cuts are the round's, T ranges of as many entries each of a sample of the matrix's rows, every ⌈rows / CUT_ROWS⌉-th, from column 0, and a sweep from column c takes the ranges from c's on, not each sweep's own cuts from its first column, each sweep's cuts snapped to 32 of the round's, nor every row's entries counted (log 0185-1)
/// The rows of a matrix whose entries the cuts count at most, about: every
/// ⌈rows / `CUT_ROWS`⌉-th row (`cuts`).
const CUT_ROWS: usize = 1024;

#[cfg(test)]
thread_local! {
    // reduce-threads.23 design-checked -- in the test profile a thread-local switch shares every sweep that may share, whatever its estimate, so that the test code shares the sweeps of small matrices, not a parameter of the call nor SHARE_WORK lowered (not measured)
    /// Whether every sweep on this thread that may share does, whatever its
    /// estimate (`Share::shares`).
    pub(crate) static SHARE_FORCED: Cell<bool> = const { Cell::new(false) };
}

/// The rows of a round's matrix as a share reads them.
pub(crate) trait Rows: Sync {
    /// The matrix's columns.
    fn width(&self) -> usize;
    /// The matrix's rows, the given rows first and the reducer rows after.
    fn count(&self) -> usize;
    /// The given rows.
    fn given(&self) -> usize;
    /// The matrix's nonzero entries.
    fn entries(&self) -> usize;
    /// Row r's columns, increasing.
    fn cols(&self, r: RowId) -> Row<'_>;
}

/// The pivots a shared sweep reduces by: a reducer's.
pub(crate) trait Pivots<F: Field>: Sync {
    /// The pivot of column c, which lies below the matrix's width.
    fn at(&self, c: usize) -> Pivot;
    /// The columns and the coefficients of the pivot row `p`, a row of the
    /// matrix or a made row, its leading entry first; no entry where `p` is
    /// `Pivot::None`.
    fn row(&self, p: Pivot) -> (Row<'_>, &[F::Coef]);
}

/// Whether the test profile's `SHARE_FORCED` holds on this thread; never
/// outside it.
fn forced() -> bool {
    #[cfg(test)]
    let forced = SHARE_FORCED.get();
    #[cfg(not(test))]
    let forced = false;
    forced
}

/// Whether a sweep of `rows` rows over reducer rows of `mass` entries is
/// shared: `mass` times `rows` reaches `SHARE_WORK`; in the test profile
/// always where the thread's `SHARE_FORCED` holds.
fn reaches(mass: u64, rows: usize) -> bool {
    forced() || mass.saturating_mul(rows as u64) >= SHARE_WORK
}

// shared-round-setup.4 design-checked -- the bound counts entries a range, a range a thread, so that on T threads a matrix's rows reach it at T times its entries a row, not entries a row whatever the thread count (not measured)
// shared-round-setup.7 design-checked -- in the test profile SHARE_FORCED makes a matrix's rows long at either bound, so that the earlier items' test code shares the sweeps of small systems' plain rounds, not the bound kept under SHARE_FORCED (not measured)
/// Whether the rows of `matrix` are long enough for its reducer to share
/// its sweeps over `threads` threads, two or more: they hold `entries`
/// entries a range in the mean, a range a thread, `entries` 1 or more; in
/// the test profile always where the thread's `SHARE_FORCED` holds.
pub(crate) fn long(matrix: &impl Rows, threads: usize, entries: u64) -> bool {
    debug_assert!(threads >= 2, "a share over {threads} threads");
    debug_assert!(entries >= 1, "a bound of {entries} entries a range");
    let wanted = (matrix.count() as u64)
        .saturating_mul(threads as u64)
        .saturating_mul(entries);
    forced() || matrix.entries() as u64 >= wanted
}

// reduce-threads.26 design-checked -- a round's reducer makes its share where a band's sweep from column 0 would be shared, the reducer rows' lengths times BAND reaching SHARE_WORK, not where their lengths alone reach it, which would leave a band's sweep that reaches it on one thread (not measured)
/// Whether a sweep of the matrix whose `mass` this is may be shared: a
/// band's from column 0 would be (`Share::shares`).
pub(crate) fn worth(mass: &[u64]) -> bool {
    reaches(mass[0], BAND)
}

/// Per column of a matrix and one past its last, the lengths of the
/// matrix's reducer rows that lead at the column or right of it. The
/// reducer rows spend `PROBE` units each and the columns a unit each,
/// `RUN` at a time, at `Site::Setup`; a stop where the budget's check
/// stops the call.
pub(crate) fn mass(matrix: &impl Rows, budget: &mut Budget) -> Result<Vec<u64>, Stop> {
    let (width, rows) = (matrix.width(), matrix.count());
    blocks::room_of::<u64>(width + 1)?;
    let mut mass = vec![0u64; width + 1];
    for start in (matrix.given()..rows).step_by(RUN) {
        let end = (start + RUN).min(rows);
        for r in (start..end).map(RowId::at) {
            let cols = matrix.cols(r);
            mass[cols.lead().index()] += cols.len() as u64;
        }
        budget.spend((end - start) * PROBE, Site::Setup)?;
    }
    let mut end = width;
    while end > 0 {
        let start = end.saturating_sub(RUN);
        for c in (start..end).rev() {
            mass[c] += mass[c + 1];
        }
        budget.spend(end - start, Site::Setup)?;
        end = start;
    }
    Ok(mass)
}

// reduce-threads.1 design-checked -- a round's reduction shares its sweeps over the call's threads by column ranges, thread t owning range t of the dense row or band, as faugere-2010 §4.5 works by column blocks, not the rows or combinations reduced in parallel, a row on each thread, with new pivots inserted by compare and swap (monagan-2015 §2.2), nor each row waiting for the pivots before it (martani-2012 §2.2, boyer-2016 §5.1) (log 0185-1, 0185-4)
/// The shared sweeps of a round's reducer over the call's T threads, the
/// crew's helpers and the call's thread. The round's columns are cut into
/// T ranges (`cuts`). A sweep from column c runs a stage for each range
/// from c's on that holds a column: stage 0, the first, on the call's
/// thread, and stage i on helper i. Each stage owns its range's slice of
/// the dense row or the band.
pub(crate) struct Share<F: Field> {
    crew: Arc<Crew>,
    /// T.
    threads: usize,
    /// T + 1 columns: range t holds the columns `cuts[t]..cuts[t + 1]`,
    /// `cuts[0]` is 0 and `cuts[T]` the matrix's width.
    cuts: Vec<usize>,
    // reduce-threads.5 design-checked -- each pivot row's offsets at the cuts are found once, the matrix's rows' when the round's reducer starts to share, over the crew by chunks of rows, and a made row's at its keep, not a binary search of the row's columns at each application (not measured)
    /// Per matrix row, T offsets: at r·T + t − 1 the offset in row r's
    /// columns of its first column at or past cut t, for 1 ≤ t ≤ T, the
    /// row's length at t = T.
    rows: Vec<u32>,
    /// Per made row, alike, pushed at its keep (`keep`).
    made: Vec<u32>,
    /// The matrix's `mass`.
    mass: Vec<u64>,
    /// The sweeps shared.
    pub(crate) sweeps: u64,
    /// Per range, what its stage publishes in a sweep.
    controls: Box<[Control]>,
    /// Per range, its stage's log in a row's sweep, and in a band's: none
    /// until the share's first sweep of the kind.
    row_logs: Vec<Log<RowPost<F::Coef>>>,
    band_logs: Vec<Log<BandPost<F::Coef>>>,
    /// Per range, its stage's parts of the results, a band row's each; a
    /// row's sweep takes the first.
    parts: Vec<[Part<F::Coef>; BAND]>,
    // reduce-threads.24 design-checked -- a band's state at the end of a stage passes to the next stage in a slot under a lock, written before the stage's done flag, not a slot without a lock that the flag alone publishes, whose reader would read it uninitialized after a stage that aborted (not measured)
    /// Per range, the band's state at its stage's end in a band's sweep.
    states: Box<[Mutex<BandState<F>>]>,
    /// The sweep's abort flag: whether the sweep stops, at a stop of the
    /// budget, or a stage that unwinds.
    abort: Flag,
}

/// What one range's stage publishes in a sweep, alone on 128 bytes, as the
/// crew's slots stand (reduce-threads.20): the rows it posted, the units of
/// the rows it subtracted, and whether it has left the sweep.
#[repr(align(128))]
struct Control {
    posted: AtomicUsize,
    units: AtomicUsize,
    done: AtomicBool,
}

// reduce-threads.15 design-checked -- each range's posted rows go to a log of its own, written by its thread alone and read by the later ranges' threads up to the length it publishes, not one queue under a lock (not measured)
/// A range's log of the rows its stage posted in a sweep, a slot a column
/// of the range: written by that stage alone, each slot before the count of
/// the posted rows that covers it is stored, and read by the later stages
/// below a count they loaded.
struct Log<T> {
    slots: Box<[UnsafeCell<MaybeUninit<T>>]>,
}

// SAFETY: a slot is written by one thread, its range's stage, before it
// stores with Release the count that covers it, and is not written again
// within the sweep; a reader reads a slot below a count it loaded with
// Acquire. The next sweep's writes come after `Claim::run` has seen every
// part of this one return.
unsafe impl<T: Send> Sync for Log<T> {}

impl<T: Copy> Log<T> {
    /// A log of `len` slots, none written.
    fn new(len: usize) -> Log<T> {
        let slots = Box::new_uninit_slice(len);
        // SAFETY: an `UnsafeCell<MaybeUninit<T>>` holds no invariant on its
        // bytes, so uninitialized ones are one.
        let slots = unsafe { slots.assume_init() };
        Log { slots }
    }

    /// Writes slot i.
    ///
    /// # Safety
    ///
    /// i lies below the slots, and the log's stage alone writes, before it
    /// publishes the slot.
    #[inline]
    unsafe fn put(&self, i: usize, value: T) {
        debug_assert!(
            i < self.slots.len(),
            "slot {i} of {len}",
            len = self.slots.len()
        );
        // SAFETY: the caller's guarantee: i lies below the slots, and no
        // reader reads slot i before its count is published.
        unsafe { (*self.slots.get_unchecked(i).get()).write(value) };
    }

    /// Slot i.
    ///
    /// # Safety
    ///
    /// Slot i was written in this sweep, and the count that covers it
    /// loaded with Acquire.
    #[inline]
    unsafe fn get(&self, i: usize) -> T {
        debug_assert!(
            i < self.slots.len(),
            "slot {i} of {len}",
            len = self.slots.len()
        );
        // SAFETY: the caller's guarantee: the write happened before.
        unsafe { (*self.slots.get_unchecked(i).get()).assume_init() }
    }
}

/// A row a stage of a row's sweep posted: the pivot, its multiplier, and
/// the last range it reaches (`Share::reach`).
#[derive(Clone, Copy)]
struct RowPost<C> {
    pivot: Pivot,
    v: C,
    reach: usize,
}

/// A row a stage of a band's sweep posted: the pivot, its multiplier for
/// each band row, the band rows with a multiplier other than 0, and the
/// last range it reaches (`Share::reach`).
#[derive(Clone, Copy)]
struct BandPost<C> {
    pivot: Pivot,
    a: [C; BAND],
    nonzero: usize,
    reach: usize,
}

/// A stage's part of a row's result: its columns and coefficients.
struct Part<C> {
    cols: Vec<MonoId>,
    coefs: Vec<C>,
}

impl<C> Part<C> {
    fn new() -> Part<C> {
        Part {
            cols: Vec::new(),
            coefs: Vec::new(),
        }
    }
}

/// One stage of a sweep: its range, and its columns, `lo..hi`.
#[derive(Clone, Copy)]
struct Stage {
    range: usize,
    lo: usize,
    hi: usize,
}

impl<F: Field> Share<F> {
    /// The share of `matrix`'s reducer over `crew` and the call's thread:
    /// the cuts (`cuts`), each row's offsets at them, found over the crew
    /// (`splits`), and the matrix's `mass`, each spent at `Site::Setup`; a
    /// stop where the budget's check stops the call.
    pub(crate) fn new(
        crew: Arc<Crew>,
        matrix: &impl Rows,
        mass: Vec<u64>,
        budget: &mut Budget,
    ) -> Result<Share<F>, Stop> {
        let threads = crew.helpers() + 1;
        debug_assert_eq!(mass.len(), matrix.width() + 1, "a mass a column and one");
        let cuts = cuts(matrix, threads, budget)?;
        let rows = splits(&crew, matrix, &cuts, budget)?;
        Ok(Share {
            crew,
            threads,
            cuts,
            rows,
            made: Vec::new(),
            mass,
            sweeps: 0,
            controls: (0..threads).map(|_| Control::new()).collect(),
            row_logs: Vec::new(),
            band_logs: Vec::new(),
            parts: (0..threads)
                .map(|_| std::array::from_fn(|_| Part::new()))
                .collect(),
            states: (0..threads)
                .map(|_| Mutex::new(BandState::new(false)))
                .collect(),
            abort: Flag(AtomicBool::new(false)),
        })
    }

    /// The cuts.
    #[cfg(test)]
    pub(crate) fn cuts(&self) -> &[usize] {
        &self.cuts
    }

    /// The offset in the columns of pivot row `p` of its first column at
    /// or past cut t, t ≤ T: 0 at t = 0, the row's length at t = T, and 0
    /// where `p` is `Pivot::None`. The reads have no bounds check outside
    /// the test profile, whose debug assertions check them.
    #[inline]
    pub(crate) fn split(&self, p: Pivot, t: usize) -> usize {
        debug_assert!(
            t <= self.threads,
            "cut {t} of {threads}",
            threads = self.threads
        );
        match t.checked_sub(1) {
            None => 0,
            Some(at) => self.offsets(p).get(at).map_or(0, |&o| o as usize),
        }
    }

    /// The T offsets of pivot row `p` at cuts 1 to T (`split`), none where
    /// `p` is `Pivot::None`. The reads have no bounds check outside the
    /// test profile, whose debug assertions check them.
    #[inline]
    fn offsets(&self, p: Pivot) -> &[u32] {
        let (offsets, i) = match p {
            Pivot::None => return &[],
            Pivot::Row(r) => (&self.rows, r.index()),
            Pivot::New(k) => (&self.made, k.index()),
        };
        let at = i * self.threads;
        debug_assert!(
            at + self.threads <= offsets.len(),
            "offsets {at} of {len}",
            len = offsets.len()
        );
        // SAFETY: `new` holds T offsets per matrix row, `keep` per made row,
        // and every pivot names one of them.
        unsafe { offsets.get_unchecked(at..at + self.threads) }
    }

    // reduce-threads.28 design-checked -- a stage posts a pivot row only where it reaches a later range, with the last range it reaches, and a later stage passes over a post short of its range before it reads the row, not every row the stage subtracts posted and read by every later stage, whose short rows' reads cost the sparse matrices more than one thread's sweep (log 0185-4)
    /// The last range that holds an entry of pivot row `p`: the cuts from
    /// cut 1 on that lie at or before its last column, counted; 0 where `p`
    /// is `Pivot::None`.
    #[inline]
    fn reach(&self, p: Pivot) -> usize {
        let offsets = self.offsets(p);
        let Some((&len, cuts)) = offsets.split_last() else {
            return 0;
        };
        cuts.iter().take_while(|&&o| o < len).count()
    }

    /// Adds the made row of columns `cols`, the reducer's next, its offsets
    /// at the cuts (reduce-threads.5).
    pub(crate) fn keep(&mut self, cols: &[MonoId]) {
        let len = self.made.len();
        self.made.resize(len + self.threads, 0);
        offsets(cols, &self.cuts, &mut self.made[len..]);
    }

    // reduce-threads.6 tuned-checked -- a sweep is shared where the reducer shares, the sweep takes the dense scan, and the lengths of the reducer rows leading at its first column and right of it, times its rows, reach SHARE_WORK, 2^16, not 2^12, 2^14, or 2^18, which ran within the noise of it, nor 2^20, 2^22, or 2^24, which ran slower, nor every sweep shared, nor a sweep shared where the sweep before it reached the bound (log 0185-4)
    /// Whether a sweep of `rows` rows from column `from` is shared: the
    /// lengths of the reducer rows that lead at `from` or right of it,
    /// times `rows`, reach `SHARE_WORK`; in the test profile always where
    /// the thread's `SHARE_FORCED` holds.
    pub(crate) fn shares(&self, from: MonoId, rows: usize) -> bool {
        reaches(self.mass[from.index()], rows)
    }

    /// The stages of a sweep from column `from`, each range from the one
    /// that holds `from` on that holds a column; None where they are fewer
    /// than two, a sweep the call's thread runs alone.
    fn stages(&self, from: usize) -> Option<Vec<Stage>> {
        let stages: Vec<Stage> = (0..self.threads)
            .map(|range| Stage {
                range,
                lo: self.cuts[range].max(from),
                hi: self.cuts[range + 1],
            })
            .filter(|s| s.lo < s.hi)
            .collect();
        (stages.len() >= 2).then_some(stages)
    }

    /// Makes `logs` a log a range, a slot a column of the range, where it
    /// holds none; a stop where `blocks::room` refuses the slots.
    fn ready<T: Copy>(logs: &mut Vec<Log<T>>, cuts: &[usize]) -> Result<(), Stop> {
        if logs.is_empty() {
            blocks::room_of::<T>(cuts.windows(2).map(|w| w[1] - w[0]).sum())?;
            *logs = cuts.windows(2).map(|w| Log::new(w[1] - w[0])).collect();
        }
        Ok(())
    }

    /// Reduces the dense row `dense` by the pivots in every column from
    /// `from` on, shared over the stages, as `Reducer::cancel`'s dense scan
    /// reduces it with no cofactor tracked: an entry at a column with a
    /// pivot is cancelled, and one at a column without joins the result,
    /// whose entries `give` hears, a part at a time in increasing column
    /// order, as `give(0, cols, coefs)`. Each subtraction spends the
    /// subtracted row's length at `Site::Row`, counted as subtracted, on
    /// the call's thread. False, and nothing done, where the sweep has
    /// fewer than two stages or a claim of the crew's helpers holds fewer
    /// than its stages after the first (`claim_stages`). A stop where the
    /// budget's check stops the call, the dense row then not zero.
    pub(crate) fn sweep_row(
        &mut self,
        field: &F,
        pivots: &impl Pivots<F>,
        dense: &mut [F::Acc],
        from: MonoId,
        budget: &mut Budget,
        give: impl FnMut(usize, &[MonoId], &[F::Coef]),
    ) -> Result<bool, Stop> {
        let Some(stages) = self.stages(from.index()) else {
            return Ok(false);
        };
        let crew = Arc::clone(&self.crew);
        let Some(claim) = claim_stages(&crew, stages.len()) else {
            return Ok(false);
        };
        Self::ready(&mut self.row_logs, &self.cuts)?;
        let slice = &mut dense[from.index()..];
        self.shared(
            claim,
            (field, pivots),
            &stages,
            (slice, 1),
            (budget, Site::Row),
            give,
            |sweep, i, slice, parts, counter| sweep.row_stage(i, slice, &mut parts[0], counter),
        )?;
        Ok(true)
    }

    /// Reduces band rows 0 to n − 1 of `band` by the pivots in every column
    /// from `from` on, shared over the stages, as `Reducer::sweep_band`
    /// reduces them where no band row has its lead yet: by the pivots set
    /// before the band and by the band rows before each, made monic. Each
    /// row's result `give` hears, a part at a time in increasing column
    /// order, as `give(k, cols, coefs)` for band row k. Each pivot row
    /// subtracted spends its length once per band row it is subtracted from
    /// at `site`, counted as subtracted, on the call's thread. False, and
    /// nothing done, where the sweep has fewer than two stages or a claim
    /// of the crew's helpers holds fewer than its stages after the first
    /// (`claim_stages`). A stop where the budget's check stops the call, the
    /// band then not zero.
    pub(crate) fn sweep_band(
        &mut self,
        field: &F,
        pivots: &impl Pivots<F>,
        (band, n): (&mut [[F::Acc; BAND]], usize),
        from: MonoId,
        budget: (&mut Budget, Site),
        give: impl FnMut(usize, &[MonoId], &[F::Coef]),
    ) -> Result<bool, Stop> {
        debug_assert!((2..=BAND).contains(&n), "a band of {n} rows");
        let Some(stages) = self.stages(from.index()) else {
            return Ok(false);
        };
        let crew = Arc::clone(&self.crew);
        let Some(claim) = claim_stages(&crew, stages.len()) else {
            return Ok(false);
        };
        Self::ready(&mut self.band_logs, &self.cuts)?;
        let slice = &mut band[from.index()..];
        self.shared(
            claim,
            (field, pivots),
            &stages,
            (slice, n),
            budget,
            give,
            |sweep, i, slice, parts, counter| sweep.band_stage(i, n, slice, parts, counter),
        )?;
        Ok(true)
    }

    /// Runs the stages of a sweep over `slice`, the dense row's or the
    /// band's columns from the first stage's on: stage 0 on the call's
    /// thread, which then spends the later stages' units as they count them
    /// until each leaves the sweep (reduce-threads.9), and stage i on the
    /// helper i of `claim`, a helper a stage after the first, each by
    /// `stage` on its slice and its parts. Then `give` hears the parts of
    /// the first `lanes` band rows, stage by stage. A stop where the
    /// budget's check stops the call, the sweep aborted and nothing given.
    #[allow(
        clippy::too_many_arguments,
        reason = "the claim, what the stages read, the stages, the slice, the budget, the results' hearer, and the stage's run, none of which belongs with another"
    )]
    fn shared<E: Send, P: Pivots<F>>(
        &mut self,
        claim: Claim<'_>,
        (field, pivots): (&F, &P),
        stages: &[Stage],
        (slice, lanes): (&mut [E], usize),
        (budget, site): (&mut Budget, Site),
        mut give: impl FnMut(usize, &[MonoId], &[F::Coef]),
        stage: impl Fn(
            &Sweep<'_, F, P>,
            usize,
            &mut [E],
            &mut [Part<F::Coef>; BAND],
            &mut Counter<'_>,
        ) -> bool
        + Sync,
    ) -> Result<(), Stop> {
        debug_assert_eq!(
            slice.len(),
            stages[stages.len() - 1].hi - stages[0].lo,
            "a slice of the stages' columns"
        );
        debug_assert_eq!(
            claim.helpers() + 1,
            stages.len(),
            "a claim of a helper a stage after the first"
        );
        self.sweeps += 1;
        self.abort.0.store(false, Ordering::Relaxed);
        for s in stages {
            self.controls[s.range].clear();
        }
        // Each stage's slice and parts, the parts emptied.
        let mut owns = Vec::with_capacity(stages.len());
        let mut rest = slice;
        for s in stages {
            let (head, tail) = mem::take(&mut rest).split_at_mut(s.hi - s.lo);
            rest = tail;
            let mut parts = mem::replace(
                &mut self.parts[s.range],
                std::array::from_fn(|_| Part::new()),
            );
            for part in &mut parts {
                part.cols.clear();
                part.coefs.clear();
            }
            owns.push(Mutex::new((head, parts)));
        }
        let swept = {
            let sweep = Sweep {
                field,
                pivots,
                share: &*self,
                stages,
            };
            let (abort, controls) = (&self.abort.0, &self.controls);
            let part = |i: usize| {
                let mut own = lock(&owns[i]);
                let (slice, parts) = &mut *own;
                let control = &controls[stages[i].range];
                let _leave = Leave { control, abort };
                let mut counter = Counter::Units(control, abort, 0);
                stage(&sweep, i, slice, parts, &mut counter);
            };
            claim.run(&part, || {
                {
                    let mut own = lock(&owns[0]);
                    let (slice, parts) = &mut *own;
                    let control = &controls[stages[0].range];
                    let _leave = Leave { control, abort };
                    let mut counter = Counter::Spend(&mut *budget, site, abort, None);
                    stage(&sweep, 0, slice, parts, &mut counter);
                    if let Some(stop) = counter.stopped() {
                        return Err(stop);
                    }
                }
                // reduce-threads.9 design-checked -- the call's thread spends every subtracted row's length times its band rows on the budget, its own range's as it subtracts them and the helpers' as they count them, and a stop raises the sweep's abort flag, which the helpers read at each row they apply or post and in their waits, the sweep returning the stop once every helper has left it, not a budget of each helper's own, nor the helpers' spends after the sweep (not measured)
                for s in &stages[1..] {
                    let control = &controls[s.range];
                    let (mut spent, mut wait) = (0, Wait::new());
                    loop {
                        let done = control.done.load(Ordering::Acquire);
                        let units = control.units.load(Ordering::Acquire);
                        if units > spent {
                            if let Err(stop) = budget.spend_subtracted(units - spent, site) {
                                abort.store(true, Ordering::Relaxed);
                                return Err(stop);
                            }
                            spent = units;
                            wait = Wait::new();
                        }
                        if done {
                            break;
                        }
                        wait.turn();
                    }
                }
                Ok(())
            })
        };
        for (own, s) in owns.into_iter().zip(stages) {
            let (_, parts) = own.into_inner().unwrap_or_else(PoisonError::into_inner);
            if swept.is_ok() {
                for (k, part) in parts.iter().enumerate().take(lanes) {
                    give(k, &part.cols, &part.coefs);
                }
            }
            self.parts[s.range] = parts;
        }
        swept
    }
}

// crew-tasks-at-once.8 design-checked -- a shared sweep runs only on a claim of a helper for each stage after the first, and else on the call's thread, not the sweep's ranges joined into fewer stages, as a stage's control, parts, and log are a range's, and the sweep on one thread exists and serves a sweep of fewer than two stages (not measured)
/// A claim of `crew`'s helpers for each of a sweep's `stages` stages after
/// the first; None, every helper it took given back, where fewer are idle.
fn claim_stages(crew: &Crew, stages: usize) -> Option<Claim<'_>> {
    debug_assert!(stages >= 2, "a shared sweep of {stages} stages");
    let claim = crew.claim(stages - 1);
    (claim.helpers() == stages - 1).then_some(claim)
}

impl Control {
    fn new() -> Control {
        Control {
            posted: AtomicUsize::new(0),
            units: AtomicUsize::new(0),
            done: AtomicBool::new(false),
        }
    }

    /// Readies the control for its stage's next sweep, before the crew's
    /// task hands it to a helper.
    fn clear(&self) {
        self.posted.store(0, Ordering::Relaxed);
        self.units.store(0, Ordering::Relaxed);
        self.done.store(false, Ordering::Relaxed);
    }
}

/// The round's cuts over T = `threads` ranges: cut t, 0 < t < T, the
/// first column where the entries before it of a sample of the matrix's
/// rows, every ⌈rows / `CUT_ROWS`⌉-th from row 0, reach t/T of the
/// sample's entries (reduce-threads.4), by `cut_weights`; cut 0 is 0 and
/// cut T the width. Each sampled row spends its length, and the columns a
/// unit each, `RUN` at a time, at `Site::Setup`; a stop where the budget's
/// check stops the call.
fn cuts(matrix: &impl Rows, threads: usize, budget: &mut Budget) -> Result<Vec<usize>, Stop> {
    let (width, rows) = (matrix.width(), matrix.count());
    let mut entries = vec![0u32; width];
    for r in (0..rows).step_by(rows.div_ceil(CUT_ROWS).max(1)) {
        let cols = matrix.cols(RowId::at(r));
        by_width!(cols, |cols| {
            for &c in cols {
                entries[c.column()] += 1;
            }
        });
        budget.spend(cols.len(), Site::Setup)?;
    }
    cut_weights(&entries, threads, |n| budget.spend(n, Site::Setup))
}

/// The cut of `weights` into `parts` ranges of about equal weight: T + 1
/// places, T = `parts`, cut t, 0 < t < T, the first place where the weights
/// before it reach t/T of their sum, cut 0 at 0 and cut T at the length.
/// A range thus weighs less than its share of the sum plus the largest
/// weight. The places, one more than the weights, are spent `RUN` at a time
/// by `spend`; a stop where the spend stops the call. The round's cuts of
/// its columns take it (`cuts`), and the split back-substitution in packed
/// rows its cuts of the words and the rows (`packed::split`).
pub(crate) fn cut_weights<W: Copy + Into<u64>>(
    weights: &[W],
    parts: usize,
    mut spend: impl FnMut(usize) -> Result<(), Stop>,
) -> Result<Vec<usize>, Stop> {
    debug_assert!(parts > 0, "a cut into {parts} ranges");
    let len = weights.len();
    // The products below hold a sum of u64 weights times the parts, which
    // a u64 may not.
    let total: u128 = weights.iter().map(|&w| u128::from(w.into())).sum();
    let mut cuts = Vec::with_capacity(parts + 1);
    cuts.push(0);
    let (mut seen, ranges) = (0u128, parts as u128);
    // Cut t is the first place at which the weights before it reach t/T:
    // the cuts left at the length, which every weight lies before.
    for start in (0..=len).step_by(RUN) {
        let end = (start + RUN).min(len + 1);
        for c in start..end {
            while cuts.len() < parts && seen * ranges >= cuts.len() as u128 * total {
                cuts.push(c);
            }
            if let Some(&w) = weights.get(c) {
                seen += u128::from(w.into());
            }
        }
        spend(end - start)?;
    }
    cuts.push(len);
    Ok(cuts)
}

// reduce-threads.27 design-checked -- the call's thread spends the offsets of its own chunk of rows and of the rows the crew's chunks hold beside them, as the chunks are as long, not its own chunk's alone, nor units the helpers count for the call's thread to spend, as the shared sweeps' stages do (not measured)
/// Each row's T offsets at the cuts (`Share::rows`), found over a claim of
/// the crew's helpers, a chunk of as many rows on the call's thread and on
/// each helper of the claim, J chunks or fewer for the claim's J − 1
/// helpers (reduce-threads.5, crew-tasks-at-once.7). The call's thread
/// spends, for each row of its own chunk, `PROBE` units a cut for the row
/// and the rows the other chunks hold at its place, `RUN` rows at a time,
/// at `Site::Setup`. A stop where the budget's check stops the call, once
/// the other chunks are done.
fn splits(
    crew: &Crew,
    matrix: &impl Rows,
    cuts: &[usize],
    budget: &mut Budget,
) -> Result<Vec<u32>, Stop> {
    let (threads, rows) = (cuts.len() - 1, matrix.count());
    blocks::room_of::<u32>(rows.saturating_mul(threads))?;
    let mut out = vec![0u32; rows * threads];
    let claim = crew.claim(rows.saturating_sub(1));
    let chunk = rows.div_ceil(claim.helpers() + 1).max(1);
    let pieces: Vec<Mutex<&mut [u32]>> = out.chunks_mut(chunk * threads).map(Mutex::new).collect();
    let chunks = pieces.len();
    // The offsets of the rows whose T offsets `piece` holds, from `first`.
    let fill = |piece: &mut [u32], first: usize| {
        for (k, row) in piece.chunks_mut(threads).enumerate() {
            let cols = matrix.cols(RowId::at(first + k));
            by_width!(cols, |cols| offsets(cols, cuts, row));
        }
    };
    // A claim of J − 1 helpers cuts the rows into J chunks or fewer: a
    // helper past the chunks finds none.
    let part = |i: usize| {
        if let Some(piece) = pieces.get(i) {
            fill(&mut lock(piece), i * chunk);
        }
    };
    let own = || -> Result<(), Stop> {
        let Some(piece) = pieces.first() else {
            return Ok(());
        };
        let mut piece = lock(piece);
        for (b, block) in piece.chunks_mut(RUN * threads).enumerate() {
            fill(block, b * RUN);
            budget.spend(block.len() * chunks * PROBE, Site::Setup)?;
        }
        Ok(())
    };
    claim.run(&part, own)?;
    drop(pieces);
    Ok(out)
}

/// The offset in `cols` of its first column at or past each of the cuts
/// from cut 1 on, into `out`, an offset a cut.
fn offsets<I: Column>(cols: &[I], cuts: &[usize], out: &mut [u32]) {
    let mut at = 0;
    for (o, &cut) in out.iter_mut().zip(&cuts[1..]) {
        at += cols[at..].partition_point(|c| c.column() < cut);
        *o = at.narrow();
    }
}

/// What the stages of one sweep read: the field, the pivots, the share,
/// and the stages.
struct Sweep<'s, F: Field, P> {
    field: &'s F,
    pivots: &'s P,
    share: &'s Share<F>,
    stages: &'s [Stage],
}

/// Where a stage counts the units of the rows it subtracts in its range,
/// each row's length times the band rows it is subtracted from.
enum Counter<'a> {
    /// On the call's thread: spent on the budget at the site; a stop raises
    /// the abort flag, before the stage leaves the sweep, and is kept.
    Spend(&'a mut Budget, Site, &'a AtomicBool, Option<Stop>),
    /// On a helper: added to its range's units, which the call's thread
    /// spends; the sweep goes on while no abort is raised.
    Units(&'a Control, &'a AtomicBool, usize),
}

impl Counter<'_> {
    /// Counts `units`: whether the sweep goes on.
    #[inline]
    fn count(&mut self, units: usize) -> bool {
        match self {
            Counter::Spend(budget, site, abort, stop) => {
                match budget.spend_subtracted(units, *site) {
                    Ok(()) => true,
                    Err(s) => {
                        abort.store(true, Ordering::Relaxed);
                        *stop = Some(s);
                        false
                    }
                }
            }
            Counter::Units(control, abort, total) => {
                *total += units;
                control.units.store(*total, Ordering::Release);
                !abort.load(Ordering::Relaxed)
            }
        }
    }

    /// The stop the budget gave, where it gave one.
    fn stopped(&self) -> Option<Stop> {
        match self {
            Counter::Spend(.., stop) => *stop,
            Counter::Units(..) => None,
        }
    }
}

// reduce-threads.14 practice-checked: panic propagation -- a part's panic is caught in its helper and resumed on the call's thread once every part has returned, and the call's thread's own panic waits for the parts too, not the helper's thread ended by its panic and found at the crew's join (not measured)
/// A stage's leave of the sweep, at its drop: where the stage unwinds, the
/// abort flag raised first, and then its done flag set, so that no later
/// stage and no wait of the call's thread waits on it.
struct Leave<'a> {
    control: &'a Control,
    abort: &'a AtomicBool,
}

impl Drop for Leave<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.abort.store(true, Ordering::Relaxed);
        }
        self.control.done.store(true, Ordering::Release);
    }
}

impl<F: Field, P: Pivots<F>> Sweep<'_, F, P> {
    /// Whether the sweep aborts.
    #[inline]
    fn aborts(&self) -> bool {
        self.share.abort.0.load(Ordering::Relaxed)
    }

    // reduce-threads.2 practice-checked: pipelined Gaussian elimination -- the ranges' threads form a pipeline, thread t applying each earlier range's posted rows to its range as they come, and sweeping its own range once the range before it is swept and every earlier range's rows are applied, not a barrier after each range, its thread sweeping while the others wait and every thread applying its rows after (log 0185-1)
    // reduce-threads.25 design-checked -- a wait that sees a row posted starts its turns again, not one count of turns over the stage's whole wait, past which the stage would yield its thread between rows that come every few microseconds (not measured)
    /// Hands `apply` each row stage s posts, in the order posted, as the
    /// stage publishes them, waiting between them (`Wait`), until stage s
    /// has left the sweep: true once every row it posted is applied, false
    /// where the sweep aborts.
    fn follow<T: Copy>(&self, s: usize, log: &Log<T>, mut apply: impl FnMut(T)) -> bool {
        let control = &self.share.controls[self.stages[s].range];
        let (mut applied, mut wait) = (0, Wait::new());
        loop {
            // The flag first: where it is set, the count after it is final.
            let done = control.done.load(Ordering::Acquire);
            let posted = control.posted.load(Ordering::Acquire);
            if applied < posted {
                while applied < posted {
                    if self.aborts() {
                        return false;
                    }
                    // SAFETY: the stage published every slot below `posted`.
                    apply(unsafe { log.get(applied) });
                    applied += 1;
                }
                wait = Wait::new();
            }
            if done || self.aborts() {
                return !self.aborts();
            }
            wait.turn();
        }
    }

    /// Stage i of a row's sweep over its columns, `slice` holding them:
    /// each earlier stage's posted rows that reach its range subtracted in
    /// it, the stages in turn; then the range swept, an entry at a column
    /// with a pivot cancelled, the pivot row posted where it reaches a later
    /// stage's range and its length counted, and one at a column without a
    /// pivot joining `part`. False where the sweep aborts.
    fn row_stage(
        &self,
        i: usize,
        slice: &mut [F::Acc],
        part: &mut Part<F::Coef>,
        counter: &mut Counter<'_>,
    ) -> bool {
        let (field, pivots, share) = (self.field, self.pivots, self.share);
        let Stage { range, lo, hi } = self.stages[i];
        // reduce-threads.3 design-checked -- each thread applies the posted rows in the order of their columns, the earlier ranges' logs in turn, so that every entry takes its subtractions in the order of the sweep on one thread, not each posted row applied as it comes, from any range (not measured)
        for (s, earlier) in self.stages[..i].iter().enumerate() {
            let log = &share.row_logs[earlier.range];
            let applied = self.follow(s, log, |post: RowPost<F::Coef>| {
                if post.reach < range {
                    return;
                }
                let (pc, pv) = pivots.row(post.pivot);
                let (a, b) = (
                    share.split(post.pivot, range),
                    share.split(post.pivot, range + 1),
                );
                // SAFETY: the offsets at the cuts lie within the row, and
                // its columns between them in the stage's range, which the
                // slice holds from `lo` on.
                by_width!(pc, |pc| unsafe {
                    field.sub_mul_at(
                        slice,
                        pc.get_unchecked(a..b),
                        pv.get_unchecked(a..b),
                        post.v,
                        lo,
                    );
                });
            });
            if !applied {
                return false;
            }
        }
        let (log, control) = (&share.row_logs[range], &share.controls[range]);
        let posts = i + 1 < self.stages.len();
        let mut posted = 0;
        for c in lo..hi {
            // SAFETY: c lies in the stage's columns, which the slice holds
            // from `lo` on.
            let v = field.take(unsafe { slice.get_unchecked_mut(c - lo) });
            if v == F::Coef::default() {
                continue;
            }
            let p = pivots.at(c);
            if p.is_none() {
                part.cols.push(MonoId::at(c));
                part.coefs.push(v);
                continue;
            }
            if posts {
                let reach = share.reach(p);
                if reach > range {
                    // SAFETY: a stage posts at most once a column of its
                    // range, which has a slot a column.
                    unsafe { log.put(posted, RowPost { pivot: p, v, reach }) };
                    posted += 1;
                    control.posted.store(posted, Ordering::Release);
                }
            }
            let (pc, pv) = pivots.row(p);
            let b = share.split(p, range + 1);
            // SAFETY: as above, the pivot row's tail after its lead at c
            // lies right of c, and up to the offset at the range's end in
            // the stage's columns.
            by_width!(pc, |pc| unsafe {
                field.sub_mul_at(slice, pc.get_unchecked(1..b), pv.get_unchecked(1..b), v, lo);
            });
            if !counter.count(pc.len()) {
                return false;
            }
        }
        true
    }

    /// Stage i of a band's sweep of band rows 0 to n − 1 over its columns,
    /// `slice` holding them, as `row_stage` runs a row's: the band's state
    /// at the columns without a pivot taken from the stage before at its
    /// end (`BandState`), and handed to the stage after at this one's end.
    /// Each band row's entries at those columns join its part. False where
    /// the sweep aborts.
    fn band_stage(
        &self,
        i: usize,
        n: usize,
        slice: &mut [[F::Acc; BAND]],
        parts: &mut [Part<F::Coef>; BAND],
        counter: &mut Counter<'_>,
    ) -> bool {
        let (field, pivots, share) = (self.field, self.pivots, self.share);
        let Stage { range, lo, hi } = self.stages[i];
        // reduce-threads.3 design-checked -- each thread applies the posted rows in the order of their columns, the earlier ranges' logs in turn, so that every entry takes its subtractions in the order of the sweep on one thread, not each posted row applied as it comes, from any range (not measured)
        for (s, earlier) in self.stages[..i].iter().enumerate() {
            let log = &share.band_logs[earlier.range];
            let applied = self.follow(s, log, |post: BandPost<F::Coef>| {
                if post.reach < range {
                    return;
                }
                let (pc, pv) = pivots.row(post.pivot);
                let (a, b) = (
                    share.split(post.pivot, range),
                    share.split(post.pivot, range + 1),
                );
                // SAFETY: as in `row_stage`.
                by_width!(pc, |pc| unsafe {
                    sub_mul_band_rows(
                        field,
                        slice,
                        lo,
                        (pc.get_unchecked(a..b), pv.get_unchecked(a..b)),
                        &post.a,
                        post.nonzero,
                    );
                });
            });
            if !applied {
                return false;
            }
        }
        // The stage before left the sweep with its state written, since it
        // did not abort (`follow`).
        let mut state = match i {
            0 => BandState::new(false),
            _ => *lock(&share.states[self.stages[i - 1].range]),
        };
        let (log, control) = (&share.band_logs[range], &share.controls[range]);
        let posts = i + 1 < self.stages.len();
        let mut posted = 0;
        for column in lo..hi {
            // SAFETY: as in `row_stage`.
            let (a, nonzero) = take_band(field, unsafe { slice.get_unchecked_mut(column - lo) });
            if nonzero == 0 {
                continue;
            }
            let pivot = pivots.at(column);
            if pivot.is_none() {
                state.unpivoted(field, n, &a, |row, value| {
                    parts[row].cols.push(MonoId::at(column));
                    parts[row].coefs.push(value);
                });
                continue;
            }
            if posts {
                let reach = share.reach(pivot);
                if reach > range {
                    // SAFETY: as in `row_stage`.
                    unsafe {
                        log.put(
                            posted,
                            BandPost {
                                pivot,
                                a,
                                nonzero,
                                reach,
                            },
                        );
                    };
                    posted += 1;
                    control.posted.store(posted, Ordering::Release);
                }
            }
            let (pc, pv) = pivots.row(pivot);
            let end = share.split(pivot, range + 1);
            // SAFETY: as in `row_stage`.
            by_width!(pc, |pc| unsafe {
                sub_mul_band_rows(
                    field,
                    slice,
                    lo,
                    (pc.get_unchecked(1..end), pv.get_unchecked(1..end)),
                    &a,
                    nonzero,
                );
            });
            if !counter.count(pc.len() * nonzero) {
                return false;
            }
        }
        if posts {
            *lock(&share.states[range]) = state;
        }
        true
    }
}

/// The band's entries at one column, `entry`, each band row's value in [0,
/// p) and the entry set to zero, and how many of the values are not 0.
#[inline(always)]
pub(crate) fn take_band<F: Field>(
    field: &F,
    entry: &mut [F::Acc; BAND],
) -> ([F::Coef; BAND], usize) {
    let zero = F::Coef::default();
    let mut a = [zero; BAND];
    let mut nonzero = 0;
    for (a, entry) in a.iter_mut().zip(entry) {
        *a = field.take(entry);
        nonzero += usize::from(*a != zero);
    }
    (a, nonzero)
}

/// For every band row k, `a[k]` times the pivot row's entries `cols`,
/// `coefs` subtracted from `band`, which holds the columns from `at` on:
/// where one band row alone, `nonzero` 1, has a multiplier other than 0,
/// from that row alone.
///
/// # Safety
///
/// As `Field::sub_mul_band_at`.
#[inline(always)]
pub(crate) unsafe fn sub_mul_band_rows<F: Field, I: Column>(
    field: &F,
    band: &mut [[F::Acc; BAND]],
    at: usize,
    (cols, coefs): (&[I], &[F::Coef]),
    a: &[F::Coef; BAND],
    nonzero: usize,
) {
    debug_assert!(F::BANDS, "a field with bands");
    if nonzero == 1
        && let Some(k) = a.iter().position(|&v| v != F::Coef::default())
    {
        // row-traffic-time.5 cited-checked: boyer-2016 §4.2 -- where only one of a multiline's rows has an entry, a specialized AXPY reduces one row, and lightweight tests before the loop run it only on nonzero multipliers
        // SAFETY: the caller's guarantee, and k < BAND.
        unsafe { field.sub_mul_band_row_at(band, k, cols, coefs, a[k], at) };
    } else {
        // SAFETY: the caller's guarantee.
        unsafe { field.sub_mul_band_at(band, cols, coefs, a, at) };
    }
}

/// A band's state in a sweep at the columns without a pivot: which band
/// rows have taken their leading column, the inverse of each one's entry
/// there, and the relations between the band rows. The sweep on one thread
/// keeps it through its columns, and a shared sweep hands it from stage to
/// stage.
#[derive(Clone, Copy)]
pub(crate) struct BandState<F: Field> {
    // back-substitution-time.4 design-checked -- each band row's lead goes to its result and its tail into the band before the sweep, which starts after the band's least leading column, not each row loaded whole and its lead taken by the sweep as a column without a pivot
    // A made row's leading column is its own pivot, which a whole row
    // would meet in the sweep.
    /// Whether band row k has taken its leading column, and the inverse of
    /// its entry there.
    led: [bool; BAND],
    inv: [F::Coef; BAND],
    // row-traffic-time.4 cited-checked: faugere-2010 §4.4 -- the row operations done on the blocks are kept in a matrix P, and each later block is updated by a left product by P before it is reduced
    // Band row k as the one-row reduction holds it is its accumulator
    // less Σ_{i<k} rel[k][i] times band row i as it holds it: rel[k][i]
    // is band row k's multiplier of band row i as it holds it, the
    // multiples of band row i made monic it subtracted times the inverse
    // of band row i's entry at the column it took as its lead.
    rel: [[F::Coef; BAND]; BAND],
    has_rel: [bool; BAND],
}

impl<F: Field> BandState<F> {
    /// The state before a sweep's first column: where `led` holds, every
    /// band row's leading entry is in its result already
    /// (`sweep::load_led`), and no column becomes a band row's lead.
    pub(crate) fn new(led: bool) -> BandState<F> {
        let zero = F::Coef::default();
        BandState {
            led: [led; BAND],
            inv: [zero; BAND],
            rel: [[zero; BAND]; BAND],
            has_rel: [false; BAND],
        }
    }

    /// The column of band rows 0 to n − 1 whose accumulator values are `a`,
    /// a column without a pivot: each band row's value is its accumulator
    /// value less its relations' multiples of the values of the rows before
    /// it. The first band row with a value other than 0 that has not taken
    /// its lead takes the column as its lead, and every later band row with
    /// a value there subtracts it; each other value goes to `push(k, v)`, k
    /// the band row, as the lead does.
    #[inline(always)]
    #[allow(
        clippy::many_single_char_names,
        reason = "n, k, i, a, v are the notation of the comments' formulas, after faugere-2010 §4.4"
    )]
    pub(crate) fn unpivoted(
        &mut self,
        field: &F,
        n: usize,
        a: &[F::Coef; BAND],
        mut push: impl FnMut(usize, F::Coef),
    ) {
        let zero = F::Coef::default();
        let mut values = [zero; BAND];
        // The band row that took this column as its leading column.
        let mut claimed: Option<usize> = None;
        for k in 0..n {
            let mut v = a[k];
            if self.has_rel[k] {
                for (&r, &x) in self.rel[k][..k].iter().zip(&values[..k]) {
                    if r != zero && x != zero {
                        v = field.sub(v, field.mul(r, x));
                    }
                }
            }
            if v == zero {
                continue;
            }
            // The one-row reduction subtracts v times band row i made
            // monic, and the value here becomes zero.
            if let Some(i) = claimed {
                self.rel[k][i] = field.add(self.rel[k][i], field.mul(v, self.inv[i]));
                self.has_rel[k] = true;
                continue;
            }
            values[k] = v;
            if !self.led[k] {
                self.led[k] = true;
                #[allow(
                    clippy::expect_used,
                    reason = "v is nonzero, and bands run only over fields of one lane, Gf31, Gf8, and Gf2"
                )]
                let inverse = field.inv(v).expect("a value is nonzero");
                self.inv[k] = inverse;
                claimed = Some(k);
            }
            push(k, v);
        }
    }
}
