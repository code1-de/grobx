//! The jobs of a batch over the call's crew: on more than one thread a plain
//! round's block that shares no sweep reduces its next combinations in
//! batches, and a signature round its runs' next reductants, each job its
//! combinations of the block's rows or its own rows loaded and swept in a
//! lane of its own by the pivots set before the batch (`sweep`), job 0 on
//! the call's thread and job i on helper i, and the call's thread finishes
//! each by the pivots the batch made before it. A round's back-substitution
//! runs its bands of made rows
//! in batches too, each job its own made rows swept by the made rows as
//! they stand, whose results the call's thread then moves into the made
//! rows, and a run's last inter-reduction its bands of given rows, each
//! job its own given rows swept by the matrix's rows as they stand, whose
//! results the call's thread then moves into its output. A job of either
//! names its rows by their pivots. A block's counts follow the one rule of
//! its take (`Tally`). A plain round's blocks at
//! once run in the lanes too (`at_once`): each thread of the call takes its
//! blocks from the round's rows to reduce (`Supply`), reduces their
//! combinations by the pivots set before the blocks and those the threads
//! publish on the round's board meanwhile (`board`), and publishes its own
//! there.

// unshared-reduce-threads.1 design-checked -- on more than one thread a plain round's block reduces its combinations in batches over the crew, up to T jobs swept by the pivots set before the batch and each finished in order by the pivots the batch made (martani-2012 §2.2, boyer-2016 §5.1), not the rows inserted by compare and swap and reduced again where it fails, each thread a block of its own, nor the share's column ranges for short rows (log 0189-1, 0189-3)

#[cfg(test)]
use std::cell::Cell;
use std::mem;
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::Stop;
use crate::blocks;
use crate::board::Board;
use crate::budget::{Budget, Site, Spend, Spent, Units};
use crate::columns::{Row, by_width};
use crate::crew::{Claim, Count, Finished, Flag, Raise, Wait, lock};
use crate::field::{BAND, Field, monic};
use crate::halt::Halt;
use crate::id::{KeepId, MonoId, Pivot, RowId};
use crate::share::Pivots;
use crate::sweep::{self, MARK_BITS, Reduced, mark};

// unshared-reduce-threads.5 tuned-checked -- a round fans out where its matrix holds 2^16 entries or more, not every round on more than one thread, nor a bound of 2^14 or 2^18 entries, nor a bound on the block's sweep from the matrix's mass (log 0189-3)
/// The fewest entries a round's matrix holds for its blocks to fan out
/// (`reaches`).
pub(crate) const FANOUT_ENTRIES: usize = 1 << 16;

#[cfg(test)]
thread_local! {
    // unshared-reduce-threads.15 design-checked -- in the test profile a thread-local switch fans out every round that may fan out, whatever its entries, so that the test code fans out the blocks of small systems, not a parameter of the call nor FANOUT_ENTRIES lowered (not measured)
    /// Whether every round on this thread that may fan out does, whatever
    /// its entries (`reaches`).
    pub(crate) static FANOUT_FORCED: Cell<bool> = const { Cell::new(false) };
    /// Whether every helper of a round's blocks at once that a call on
    /// this thread starts stops with `Memory` at its first band or
    /// combination: a helper's memory stop inside a block it holds, which
    /// a real ceiling meets on the call's thread first in every system
    /// small enough for the test code.
    pub(crate) static HELPER_STOP_FORCED: Cell<bool> = const { Cell::new(false) };
}

/// Whether a round whose matrix holds `entries` entries fans out where it
/// may: `FANOUT_ENTRIES` entries or more, and always where the test
/// profile's `FANOUT_FORCED` holds on this thread.
pub(crate) fn reaches(entries: usize) -> bool {
    #[cfg(test)]
    if FANOUT_FORCED.get() {
        return true;
    }
    entries >= FANOUT_ENTRIES
}

// unshared-reduce-threads.7 design-checked -- in a round that takes bands each job is a band of BAND lanes, in a round that takes none a single combination, not single combinations in every round, T at a time, nor the one-thread layout, bands of min(BAND, rows less pivots) lanes until the block's first zero and single combinations after it (log 0106-1, 0189-1)
/// The kind of a batch's jobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Job {
    /// `BAND` combinations of the block's rows, swept in one pass over the
    /// lane's band.
    Band,
    /// One combination, the coefficients' lane 0, swept in the lane's dense
    /// row.
    Single,
}

impl Job {
    /// The kind of a job of `n` own rows (`Load::Own`): a band of 2 to
    /// `BAND` rows, or a single row.
    pub(crate) fn of_rows(n: usize) -> Job {
        debug_assert!((1..=BAND).contains(&n), "a job of {n} rows");
        if n >= 2 { Job::Band } else { Job::Single }
    }

    /// The combinations a job of the kind holds.
    pub(crate) fn lanes(self) -> usize {
        match self {
            Job::Band => BAND,
            Job::Single => 1,
        }
    }

    /// Where the reducer spends the rest of a job's units beside its
    /// entries (`Spent::spend`): a single combination's or row's scan,
    /// `Site::Scan`, or a band's sweep, `Site::Row`.
    pub(crate) fn site(self) -> Site {
        match self {
            Job::Band => Site::Row,
            Job::Single => Site::Scan,
        }
    }
}

/// The arrays one job of a batch, or one thread of a round's blocks at once,
/// runs in, and what it made.
pub(crate) struct Lane<F: Field> {
    /// A single combination's dense row, an entry per column of the matrix
    /// once `Lanes::ready` zeroed it for single combinations, zero between
    /// two jobs.
    dense: Vec<F::Acc>,
    /// Its marks, a word per `MARK_BITS` columns, every mark clear between
    /// two jobs.
    marks: Vec<u64>,
    /// A band's dense rows, interleaved by column as the reducer's band, an
    /// element per column once `Lanes::ready` zeroed it for bands, zero
    /// between two jobs.
    band: Vec<[F::Acc; BAND]>,
    /// `BAND` results, each built in vectors kept from job to job: the
    /// first `made` are the last job's.
    results: Vec<Reduced<F>>,
    made: usize,
    /// The job's coefficients, an entry a block row: a band's, one for each
    /// band row side by side, and a single combination's at index 0.
    pub(crate) coefs: Vec<[F::Coef; BAND]>,
    /// The job's own rows under `Load::Own` (`own`): a band's, a band row
    /// each in order, or a single row.
    rows: Vec<RowId>,
    /// The job's own rows under `Load::Led` (`led`), each by its pivot, a
    /// band row each in order.
    led: Vec<Pivot>,
    /// The last `Load::Led` job's results, each copied at its length, in
    /// band order (`take_copy`).
    copies: Vec<Reduced<F>>,
    /// The units the job counted where a helper ran it, none where the
    /// call's thread did.
    units: Spent,
    /// How the job ended where a helper ran it.
    ended: Result<(), Stop>,
    /// What the lane's thread took in the last round's blocks at once
    /// (`at_once`).
    took: Took,
}

impl<F: Field> Lane<F> {
    fn new() -> Lane<F> {
        Lane {
            dense: Vec::new(),
            marks: Vec::new(),
            band: Vec::new(),
            results: (0..BAND)
                .map(|_| Reduced {
                    row: RowId::NONE,
                    cols: Vec::new(),
                    coefs: Vec::new(),
                    kept: KeepId::NONE,
                })
                .collect(),
            made: 0,
            coefs: Vec::new(),
            rows: Vec::new(),
            led: Vec::new(),
            copies: Vec::new(),
            units: Spent::default(),
            ended: Ok(()),
            took: Took::default(),
        }
    }

    /// The last job's results, not monic, each empty where its combination
    /// or row reduced to zero: under `Load::Block` as made from the block's
    /// first row, or a band's as `finish` left them, `BAND` for a band and
    /// one for a single combination; under `Load::Own` each as made from its
    /// own row, a band's in band order; under `Load::Led` each led by its
    /// row's leading entry, in band order, its source row a given row's own
    /// and not set for a made row's.
    pub(crate) fn results(&self) -> &[Reduced<F>] {
        &self.results[..self.made]
    }

    /// Sets the job's own rows under `Load::Own`, 1 to `BAND` of them: a
    /// band's where they are two or more (`Job::of_rows`).
    pub(crate) fn own(&mut self, rows: &[RowId]) {
        debug_assert!(
            (1..=BAND).contains(&rows.len()),
            "a job of {n} rows",
            n = rows.len()
        );
        self.rows.clear();
        self.rows.extend_from_slice(rows);
    }

    /// Sets the job's own rows under `Load::Led`, 2 to `BAND` of them, a
    /// band row each, each by its pivot: `Pivot::New` for a made row and
    /// `Pivot::Row` for a given row of the matrix.
    pub(crate) fn led(&mut self, rows: impl IntoIterator<Item = Pivot>) {
        self.led.clear();
        self.led.extend(rows);
        debug_assert!(
            (2..=BAND).contains(&self.led.len()),
            "a job of {n} rows",
            n = self.led.len()
        );
        debug_assert!(
            self.led.iter().all(|p| !p.is_none()),
            "a job's rows each a pivot"
        );
    }

    /// Copy b of the last `Load::Led` job's results, moved out of the lane:
    /// band row b's result, copied at its length.
    pub(crate) fn take_copy(&mut self, b: usize) -> Reduced<F> {
        debug_assert!(
            b < self.copies.len(),
            "copy {b} of {len}",
            len = self.copies.len()
        );
        let copy = &mut self.copies[b];
        Reduced {
            row: copy.row,
            cols: mem::take(&mut copy.cols),
            coefs: mem::take(&mut copy.coefs),
            kept: copy.kept,
        }
    }

    /// The units the last job counted where a helper ran it.
    pub(crate) fn units(&self) -> Spent {
        self.units
    }

    // fanned-blocks-eight-threads.8 design-checked -- the band finish runs in the job's lane's band, zero after the job's sweep, and in the reducer's marks, not the reducer's own band nor a band of the finish's own (not measured)
    /// Finishes the last job's results, a band's (`Job::Band`), each swept
    /// by `pivots` as they stood before the batch, when the reduction had
    /// made `made` rows, by the pivots the batch has made since, together in
    /// the lane's band and `marks` (`sweep::finish_band`): each then the
    /// reduction of its combination by every pivot set now and by the
    /// results before it, not monic, empty where it reduced to zero. The
    /// lane's band is zero, as the job's sweep leaves it, and `marks` hold a
    /// word per `MARK_BITS` columns of the matrix, clear. Both are zero
    /// after. Every unit is spent on `spend`. A stop where the spend stops
    /// the call, the band and the marks then not zero.
    pub(crate) fn finish<P: Pivots<F>>(
        &mut self,
        field: &F,
        pivots: &P,
        made: usize,
        marks: &mut [u64],
        spend: &mut impl Spend,
    ) -> Result<(), Stop> {
        let results = &mut self.results[..self.made];
        sweep::finish_band(field, pivots, made, (&mut self.band, marks), results, spend)?;
        Ok(())
    }

    /// The arrays `job` takes, zeroed whole to `width` columns: the units
    /// of the fill; a stop where `blocks::room` refuses the arrays' growth,
    /// before they change.
    fn zero(&mut self, job: Job, width: usize) -> Result<usize, Stop> {
        match job {
            Job::Band => {
                blocks::room_for(&self.band, width.saturating_sub(self.band.len()))?;
                self.band.clear();
                self.band.resize(width, [F::Acc::default(); BAND]);
                Ok(BAND * width)
            }
            Job::Single => {
                let words = width.div_ceil(MARK_BITS);
                blocks::room_for(&self.dense, width.saturating_sub(self.dense.len()))?;
                blocks::room_for(&self.marks, words.saturating_sub(self.marks.len()))?;
                self.dense.clear();
                self.dense.resize(width, F::Acc::default());
                self.marks.clear();
                self.marks.resize(words, 0);
                Ok(width + words)
            }
        }
    }
}

/// A block's counts in its batches by the one rule of its take
/// (`matrix::Reducer::fan_block`): its rows, the pivots and the zeros its
/// combinations have made, whether it has grown past its round's base rows,
/// the zeros that end it (`matrix::ZEROS`), and the pivots past which a
/// grown block stops before its next job (`matrix::GROWN_PIVOTS`).
#[derive(Clone, Copy)]
pub(crate) struct Tally {
    rows: usize,
    grown: bool,
    pivots: usize,
    zeros: usize,
    zeros_end: usize,
    grown_pivots: usize,
}

impl Tally {
    /// The counts of a block of `rows` rows, grown where `grown` holds, that
    /// has made `pivots` pivots, fewer than its rows, and `zeros` zeros,
    /// fewer than `zeros_end`, at which it ends; grown, it stops before its
    /// next job past `grown_pivots` pivots.
    pub(crate) fn new(
        rows: usize,
        grown: bool,
        (pivots, zeros): (usize, usize),
        (zeros_end, grown_pivots): (usize, usize),
    ) -> Tally {
        debug_assert!(
            pivots < rows && zeros < zeros_end,
            "a block of {rows} rows that has ended at {pivots} pivots and {zeros} zeros"
        );
        Tally {
            rows,
            grown,
            pivots,
            zeros,
            zeros_end,
            grown_pivots,
        }
    }

    /// Whether the block has ended: as many pivots as rows, or the zeros
    /// that end it.
    #[inline]
    pub(crate) fn ended(&self) -> bool {
        self.pivots >= self.rows || self.zeros >= self.zeros_end
    }

    /// Whether the block, grown and past its pivots, stops before its next
    /// job.
    #[inline]
    pub(crate) fn stops(&self) -> bool {
        self.grown && self.pivots > self.grown_pivots
    }

    /// Whether the block takes job i of a batch, the counts those after the
    /// jobs before it, where it has not ended: job 0 always, as a batch
    /// begins only where the block does not stop, and a later job where the
    /// block does not stop.
    #[inline]
    pub(crate) fn takes(&self, i: usize) -> bool {
        i == 0 || !self.stops()
    }

    /// Counts a result the block takes, a zero where `zero` holds and else
    /// a pivot: whether the block has ended then.
    #[inline]
    pub(crate) fn count(&mut self, zero: bool) -> bool {
        if zero {
            self.zeros += 1;
        } else {
            self.pivots += 1;
        }
        self.ended()
    }

    /// The pivots the block's combinations have made.
    #[inline]
    pub(crate) fn pivots(&self) -> usize {
        self.pivots
    }

    /// The block's combinations that have reduced to zero.
    #[inline]
    pub(crate) fn zeros(&self) -> usize {
        self.zeros
    }

    /// Whether the block's next combinations form a band, where its matrix
    /// takes bands: none has reduced to zero, and two pivots or more are left
    /// to make.
    #[inline]
    pub(crate) fn bands(&self) -> bool {
        self.zeros == 0 && self.rows - self.pivots >= 2
    }

    /// The combinations of the block's next band: `BAND`, or the pivots left
    /// to make where they are fewer.
    #[inline]
    pub(crate) fn band_lanes(&self) -> usize {
        BAND.min(self.rows - self.pivots)
    }
}

/// The rows of the block after a block of `rows` rows, of a round whose
/// first block holds `base` rows, that has made `pivots` pivots and has
/// stopped grown where `stopped` holds: `base` after a stop or a pivot, and
/// twice its rows after a block that made none. A block is cut at the rows
/// left.
pub(crate) fn next_rows(rows: usize, (pivots, stopped): (usize, bool), base: usize) -> usize {
    if !stopped && pivots == 0 {
        // plain-zero-time.1 transferred-checked: search algorithms, exponential search -- carried into the sizes of the blocks: a block after a block that made no pivot holds twice that block's rows, not every block BLOCK rows (log 0077-1)
        // plain-zero-time.2 design-checked -- the grown block is a block, its combinations making its pivots until ZEROS reduce to zero, not a test group of two combinations that rules it zero or hands its rows to blocks of BLOCK (log 0077-1)
        // plain-zero-time.4 tuned-checked -- twice the rows, not four times (log 0077-1)
        // plain-zero-time.5 design-checked -- a block holds at most the rows left, not at most 1024 rows (log 0077-1)
        2 * rows
    } else {
        // plain-zero-time.7 design-checked -- a block after a block that made a pivot holds BLOCK rows, not twice the rows where the block made one or two pivots; in a round whose blocks fan out and whose matrix takes bands it holds FAN_BLOCK rows by fanned-blocks-eight-threads.1, which supersedes this decision there (log 0077-1)
        base
    }
}

/// `out` begun again as made from `row`: no entry, its vectors kept, and
/// no keeping.
fn begin<F: Field>(out: &mut Reduced<F>, row: RowId) {
    out.row = row;
    out.kept = KeepId::NONE;
    out.cols.clear();
    out.coefs.clear();
}

// unshared-reduce-threads.13 cited-checked: monagan-2007 §2.2 -- to further amortize the cost of memory allocation the merge buffers are reused in the next call rather than freed each time
/// The lanes of a reduction's batches and blocks at once, kept from
/// reduction to reduction, and their abort flag.
pub(crate) struct Lanes<F: Field> {
    /// Lane i, which job i of a batch runs in.
    each: Vec<Lane<F>>,
    /// The lanes the reduction that holds them has zeroed for bands, and
    /// for single combinations (`ready`).
    bands: usize,
    singles: usize,
    // unshared-reduce-threads.10 design-checked -- a stop of the call's budget in job 0 raises the batch's abort flag, which a helper reads at each block row it loads and each pivot row it subtracts, and the batch returns the stop once every helper has left, not each helper on a budget of its own, nor the helpers left to finish their jobs (not measured)
    /// Whether the batch's helpers leave their jobs: raised at a stop of
    /// job 0.
    abort: Flag,
}

impl<F: Field> Lanes<F> {
    /// No lane.
    pub(crate) fn new() -> Lanes<F> {
        Lanes {
            each: Vec::new(),
            bands: 0,
            singles: 0,
            abort: Flag(AtomicBool::new(false)),
        }
    }

    /// Begins a reduction: no lane is zeroed for it yet, and none that a
    /// reduction before left is trusted to be zero.
    pub(crate) fn begin(&mut self) {
        self.bands = 0;
        self.singles = 0;
    }

    // unshared-reduce-threads.16 design-checked -- a lane is zeroed at a reduction's first batch of a kind for the arrays the kind takes, a band for bands and a dense row and its marks for single combinations, not every array of the lane, which would fill a band of BAND entries a column for a round of single combinations (not measured)
    /// Readies `lanes` lanes for jobs of `job` over a matrix of `width`
    /// columns: each lane the reduction has not zeroed for the kind yet gets
    /// the arrays the kind takes zeroed whole to the width, a band's `BAND`
    /// units a column, a single combination's dense row a unit a column and
    /// its marks a unit a word, each lane's spent at `Site::Setup` once
    /// filled, as `Reducer::widen_band` spends the band's
    /// (call-stop-latency.53). A stop where the budget's check stops the
    /// call.
    pub(crate) fn ready(
        &mut self,
        lanes: usize,
        job: Job,
        width: usize,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        if self.each.len() < lanes {
            self.each.resize_with(lanes, Lane::new);
        }
        let zeroed = match job {
            Job::Band => &mut self.bands,
            Job::Single => &mut self.singles,
        };
        while *zeroed < lanes {
            let units = self.each[*zeroed].zero(job, width)?;
            *zeroed += 1;
            budget.spend(units, Site::Setup)?;
        }
        Ok(())
    }

    /// Lane i.
    pub(crate) fn lane(&self, i: usize) -> &Lane<F> {
        &self.each[i]
    }

    /// Lane i, to write its coefficients.
    pub(crate) fn lane_mut(&mut self, i: usize) -> &mut Lane<F> {
        &mut self.each[i]
    }
}

// unshared-rounds-eight-threads.4 design-checked -- a signature round's job loads its own rows as they stand, a band's rows each in its own band row, and sweeps them from their least leading column by the pivots set before the batch, not the rows as combinations of a block by unit coefficients, the block's load, which forms BAND products a row, three of four by zero (not measured)
/// What a batch's jobs load and sweep.
#[derive(Clone, Copy)]
pub(crate) enum Load<'b> {
    /// Each job's combinations of the block `rows` by its lane's
    /// coefficients, every job of the kind `job`, swept from `from`.
    Block {
        rows: &'b [RowId],
        job: Job,
        from: MonoId,
    },
    /// Each job's own rows as they stand (`Lane::own`), a band's rows each
    /// in its own band row, swept from their least leading column.
    Own,
    // backsub-eight-threads.9 design-checked -- a job of the back-substitution is a load of fanout::run, run in the reduction's lanes, its made rows read through the pivots and swept by sweep::sweep_band_from with LED, not a run of the back-substitution's own beside fanout::run (not measured)
    // final-inter-threads.3 design-checked -- a job of Load::Led names its rows by their pivots, Pivot::New for a made row of the back-substitution and Pivot::Row for a given row of the inter-reduction, each the pivot of its leading column, and the load carries the site its sweep spends at, not the reducer's own naming of the two moved into fanout, nor a load of its own for given rows (not measured)
    /// Each job's own rows (`Lane::led`), 2 to `BAND` of them, each the
    /// pivot of its leading column, a made row or a given row of the
    /// matrix: each row's leading entry its result's first and its tail
    /// loaded into its own band row, swept from the column after their least
    /// leading column by the pivots alone, the rows among them as they
    /// stand, the sweep spent at the site, and each result copied at its
    /// length into the lane's copies (`Lane::take_copy`).
    Led(Site),
}

/// What a thread of a round's blocks at once took (`at_once`): its blocks,
/// the combinations it reduced, and those of them that reduced to zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Took {
    pub(crate) blocks: u64,
    pub(crate) reductions: u64,
    pub(crate) zeros: u64,
}

impl Took {
    /// Counts a combination that reduced, published as a pivot where
    /// `pivot` holds and else a zero.
    fn count(&mut self, pivot: bool) {
        self.reductions += 1;
        if !pivot {
            self.zeros += 1;
        }
    }
}

/// A plain round's rows to reduce as its blocks at once take them
/// (`at_once`): the rows, by decreasing leading column; the rows of a
/// thread's first block, and of each block after one that made a pivot or
/// stopped; whether the blocks take bands; the zeros that end a block and
/// the pivots past which a grown block stops (`Tally`); the board the
/// threads publish their pivots on; and the draw of a coefficient from a
/// thread's generator.
pub(crate) struct AtOnce<'a, F: Field, D> {
    pub(crate) rows: &'a [RowId],
    pub(crate) base: usize,
    pub(crate) bands: bool,
    pub(crate) ends: (usize, usize),
    pub(crate) board: &'a Board<F>,
    pub(crate) draw: &'a D,
}

// blocks-at-once-threads.21 design-checked -- the rows of a stopped grown block go back to the round's supply, which every thread takes from before the cursor, and a thread that finds no row to take waits while another holds a block, not the stopped block's rows taken again by its own thread alone, with which a thread whose grown block passed the cursor's end held the round's rest and its helper took no block (log 0224-3)
/// The rows of a round's blocks at once and who holds them (`at_once`):
/// the cursor over the rows to reduce; the rows of the stopped blocks,
/// ranges of them, which every thread takes before the cursor's, and how
/// many they are, read beside the lock; and the threads that hold a block.
struct Supply {
    cursor: Count,
    stopped: Mutex<Vec<Range<usize>>>,
    left: Count,
    holding: Count,
}

impl Supply {
    fn new() -> Supply {
        Supply {
            cursor: Count(AtomicUsize::new(0)),
            stopped: Mutex::new(Vec::new()),
            left: Count(AtomicUsize::new(0)),
            holding: Count(AtomicUsize::new(0)),
        }
    }

    /// The next block of at most `size` rows of a round of `n` rows to
    /// reduce, held until `release`: the first rows of the last stopped
    /// block's rows where some are left, else the next rows the cursor hands
    /// out, at most the rows left; None where neither holds a row.
    fn take(&self, size: usize, n: usize) -> Option<Range<usize>> {
        if self.left.0.load(Ordering::Acquire) > 0 {
            let mut stopped = lock(&self.stopped);
            if let Some(rows) = stopped.pop() {
                let block = rows.start..rows.end.min(rows.start + size);
                if block.end < rows.end {
                    stopped.push(block.end..rows.end);
                }
                self.holding.0.fetch_add(1, Ordering::Relaxed);
                self.left.0.fetch_sub(block.len(), Ordering::Relaxed);
                return Some(block);
            }
        }
        if self.cursor.0.load(Ordering::Relaxed) < n {
            let start = self.cursor.0.fetch_add(size, Ordering::Relaxed);
            if start < n {
                self.holding.0.fetch_add(1, Ordering::Relaxed);
                return Some(start..n.min(start + size));
            }
        }
        None
    }

    /// Releases a block `take` handed out, its rows given back where it
    /// stopped.
    fn release(&self, block: Range<usize>, stopped: bool) {
        if stopped {
            let mut rows = lock(&self.stopped);
            self.left.0.fetch_add(block.len(), Ordering::Relaxed);
            rows.push(block);
        }
        self.holding.0.fetch_sub(1, Ordering::Release);
    }

    /// Whether the supply is spent for a thread that `take` handed nothing:
    /// no thread holds a block that may stop and give its rows back, and no
    /// stopped block's row is left.
    fn spent(&self) -> bool {
        self.holding.0.load(Ordering::Acquire) == 0 && self.left.0.load(Ordering::Acquire) == 0
    }

    /// The rows of a round of `n` rows to reduce the cursor has handed out.
    fn handed(&self, n: usize) -> usize {
        n.min(self.cursor.0.load(Ordering::Relaxed))
    }
}

/// The next block of at most `size` of a round's `n` rows to reduce that
/// `supply` hands a thread (`Supply::take`), waiting where it hands none and
/// is not spent, `idle` run at each turn of the wait, and `abort` read: None
/// once it is spent. `Stop::Cancel` where `abort` is raised while the thread
/// waits, and what `idle` returns where it fails.
fn next<Sp, E: From<Stop>>(
    supply: &Supply,
    (size, n): (usize, usize),
    abort: &AtomicBool,
    spend: &mut Sp,
    idle: &impl Fn(&mut Sp) -> Result<(), E>,
) -> Result<Option<Range<usize>>, E> {
    let mut wait = Wait::new();
    loop {
        if let Some(block) = supply.take(size, n) {
            return Ok(Some(block));
        }
        if supply.spent() {
            return Ok(None);
        }
        if abort.load(Ordering::Relaxed) {
            return Err(Stop::Cancel.into());
        }
        idle(spend)?;
        wait.turn();
    }
}

/// What every job of a batch and every thread of a round's blocks at once
/// reads: whether a single combination or row takes the marked scan, the
/// field, the pivots, and each row's columns and coefficients.
struct Task<'t, F: Field, P, S> {
    marked: bool,
    field: &'t F,
    pivots: &'t P,
    source: &'t S,
}

impl<'r, F: Field, P: Pivots<F>, S: Fn(RowId) -> (Row<'r>, &'r [F::Coef]) + Sync>
    Task<'_, F, P, S>
{
    /// Runs the job of `load` in `lane` (`combine`, `own`, `led`), its
    /// results in the lane's results. A stop where the spend stops the job,
    /// the lane's arrays then not zero.
    fn work(&self, lane: &mut Lane<F>, load: Load<'_>, spend: &mut impl Spend) -> Result<(), Stop> {
        match load {
            Load::Block { rows, job, from } => self.combine(lane, (rows, job, from), spend),
            Load::Own => self.own(lane, spend),
            Load::Led(site) => self.led(lane, site, spend),
        }
    }

    /// Runs a job of `job` over the block `rows` in `lane`: its combinations
    /// of the block's rows by the lane's coefficients loaded into the lane's
    /// band or its dense row, marked where the job takes the marked scan
    /// (`sweep::load_band`, `sweep::load_row`), and swept from `from` by the
    /// pivots (`sweep::sweep_band_from`, `sweep::sweep_row_from`), every
    /// unit spent on `spend`. The results, each as made from the block's
    /// first row, in the lane's results. A stop where the spend stops the
    /// job, the lane's arrays then not zero.
    fn combine(
        &self,
        lane: &mut Lane<F>,
        (rows, job, from): (&[RowId], Job, MonoId),
        spend: &mut impl Spend,
    ) -> Result<(), Stop> {
        let (field, pivots) = (self.field, self.pivots);
        debug_assert_eq!(
            lane.coefs.len(),
            rows.len(),
            "a lane's coefficients for every block row"
        );
        let Lane {
            dense,
            marks,
            band,
            results,
            made,
            coefs,
            ..
        } = lane;
        let first = rows[0];
        *made = job.lanes();
        for out in &mut results[..*made] {
            begin(out, first);
        }
        match job {
            Job::Band => {
                for (&r, k) in rows.iter().zip(coefs.iter()) {
                    sweep::load_band(field, band, (self.source)(r), k, spend)?;
                }
                sweep::sweep_band_from::<false, false, F, P, _>(
                    field,
                    pivots,
                    (&mut band[..], &mut [], BAND, from),
                    &mut results[..BAND],
                    (spend, Site::Row),
                )
            }
            Job::Single => {
                for (&r, k) in rows.iter().zip(coefs.iter()) {
                    let marks = self.marked.then_some(&mut marks[..]);
                    sweep::load_row(field, (dense, marks), (self.source)(r), k[0], spend)?;
                }
                let row = (&mut dense[..], &mut marks[..]);
                self.sweep_single(row, from, &mut results[0], spend)
            }
        }
    }

    /// Runs a job of the lane's own rows (`Lane::own`) in `lane`: a band's
    /// rows each loaded into its own band row and swept from their least
    /// leading column (`sweep::sweep_band_from`), each row reduced by the
    /// pivots and by the band rows before it, as `Reducer::reduce_band`
    /// reduces a band; a single row loaded into the lane's dense row, its
    /// columns marked where the job takes the marked scan, and swept from
    /// its leading column (`sweep::sweep_row_from`), as `Reducer::reduce`
    /// reduces a row. The loads spend nothing, as those of the two
    /// reductions, and every other unit is spent on `spend`. Each result,
    /// made from its own row, in the lane's results in the rows' order. A
    /// stop where the spend stops the job, the lane's arrays then not zero.
    fn own(&self, lane: &mut Lane<F>, spend: &mut impl Spend) -> Result<(), Stop> {
        let field = self.field;
        let Lane {
            dense,
            marks,
            band,
            results,
            made,
            rows,
            ..
        } = lane;
        let n = rows.len();
        *made = n;
        for (out, &r) in results.iter_mut().zip(rows.iter()) {
            begin(out, r);
        }
        match Job::of_rows(n) {
            Job::Band => {
                debug_assert!(F::BANDS, "a field with bands");
                let mut from = MonoId::NONE;
                for (k, &r) in rows.iter().enumerate() {
                    let (cols, coefs) = (self.source)(r);
                    from = from.min(cols.lead());
                    // SAFETY: a matrix's columns lie below its width, the
                    // band's length (`Lanes::ready`), the row has a
                    // coefficient per column, and k < n ≤ BAND.
                    by_width!(cols, |c| unsafe { field.load_band(band, k, c, coefs) });
                }
                sweep::sweep_band_from::<false, false, F, P, _>(
                    field,
                    self.pivots,
                    (&mut band[..], &mut [], n, from),
                    &mut results[..n],
                    (spend, Site::Row),
                )
            }
            Job::Single => {
                let (cols, coefs) = (self.source)(rows[0]);
                // SAFETY: a matrix's columns lie below its width, the dense
                // row's length (`Lanes::ready`), and the row has a
                // coefficient per column.
                by_width!(cols, |c| unsafe { field.load(dense, c, coefs) });
                if self.marked {
                    by_width!(cols, |c| mark(marks, c));
                }
                let row = (&mut dense[..], &mut marks[..]);
                self.sweep_single(row, cols.lead(), &mut results[0], spend)
            }
        }
    }

    /// Runs a job of the lane's own rows (`Lane::led`) in `lane`, 2 to
    /// `BAND` of them, made rows or given rows of the matrix: each read
    /// through the pivots by its pivot, its leading entry its result's first
    /// and its tail loaded into its own band row (`sweep::load_led`), and the
    /// band swept from the column after their least leading column
    /// (`sweep::sweep_band_from` with `LED`), each row reduced by the pivots
    /// alone, as `Reducer::sweep_led` sweeps a band. Each result then copied
    /// at its length into the lane's copies, in band order. The loads and the
    /// copies spend nothing, as the reducer's, and the sweep is spent on
    /// `spend` at `site`. A result's source row is a given row's own, and
    /// not set for a made row. A stop where the spend stops the job, the
    /// lane's band then not zero and its copies none.
    fn led(&self, lane: &mut Lane<F>, site: Site, spend: &mut impl Spend) -> Result<(), Stop> {
        let (field, pivots) = (self.field, self.pivots);
        let Lane {
            band,
            results,
            made,
            led,
            copies,
            ..
        } = lane;
        let n = led.len();
        debug_assert!((2..=BAND).contains(&n), "a job of {n} rows");
        *made = n;
        copies.clear();
        let mut from = MonoId::NONE;
        for (k, (out, &p)) in results.iter_mut().zip(led.iter()).enumerate() {
            let source = match p {
                Pivot::Row(r) => r,
                Pivot::New(_) | Pivot::None => RowId::NONE,
            };
            begin(out, source);
            let row = pivots.row(p);
            debug_assert!(
                pivots.at(row.0.lead().index()) == p,
                "row {p:?} the pivot of its leading column"
            );
            from = from.min(sweep::load_led(field, (&mut band[..], k), row, out));
        }
        sweep::sweep_band_from::<true, false, F, P, _>(
            field,
            pivots,
            (&mut band[..], &mut [], n, from),
            &mut results[..n],
            (spend, site),
        )?;
        // backsub-eight-threads.7 design-checked -- each job copies its results at their length on its own thread, and the call's thread moves them into made after the batch, not the call's thread copying each result out of its lane after the batch, as fan_block takes a job's results and end_band a band's on one thread (not measured)
        copies.extend(results[..n].iter().cloned());
        Ok(())
    }

    // blocks-at-once-threads.6 design-checked -- a thread's block holds the base rows after its last block made a pivot and twice its last block's rows after one that made none, at most the rows left, and a grown block past GROWN_PIVOTS pivots stops, not a size shared by every thread, set by the last block any thread ended, nor no growth, as a thread's own last block is the one its size follows without a wait on the others; the stopped block's rows go to the round's supply by blocks-at-once-threads.21, which supersedes the part of this decision that had its own thread take them again (not measured)
    /// One thread's blocks of a round's blocks at once (`at_once`) in
    /// `lane`, its coefficients drawn from `rng`: each block the next rows of
    /// `supply`, at most `size` (`Supply::take`), its combinations reduced
    /// and their results published (`block`), until the supply is spent
    /// (`next`). The size starts at the round's base rows and follows the
    /// thread's own last block (`next_rows`), and a stopped block's rows go
    /// back to the supply (`Supply::release`). The blocks the thread took,
    /// its combinations, and those that reduced to zero are counted in the
    /// lane's `took`. Before each band or combination `bound` reads the spend
    /// and the rows the supply's cursor has handed out, and `idle` runs at
    /// each turn of a wait for rows. What `bound` or `idle` returns where it
    /// fails, `Stop::Cancel` where `abort` is raised while the thread waits
    /// for rows or for another thread's row, and a stop where the spend
    /// stops the thread, the lane's arrays then not zero. A block that
    /// fails gives its hold back without its rows and raises `abort`, so
    /// the other threads end at their next wait or check.
    #[allow(
        clippy::too_many_arguments,
        reason = "the lane, the generator, the round and its supply, the spend, the bound, and the wait's turn, none of which belongs with another"
    )]
    fn blocks<G, D, Sp, E>(
        &self,
        lane: &mut Lane<F>,
        rng: &mut G,
        (round, supply, abort): (&AtOnce<'_, F, D>, &Supply, &AtomicBool),
        spend: &mut Sp,
        bound: &impl Fn(&Sp, usize) -> Result<(), E>,
        idle: &impl Fn(&mut Sp) -> Result<(), E>,
    ) -> Result<(), E>
    where
        D: Fn(&mut G) -> F::Coef,
        Sp: Spend,
        E: From<Stop>,
    {
        let n = round.rows.len();
        let mut size = round.base;
        while let Some(block) = next(supply, (size, n), abort, spend, idle)? {
            lane.took.blocks += 1;
            let rows = &round.rows[block.clone()];
            let (pivots, stopped) =
                match self.block(lane, rng, (round, rows, supply, abort), spend, bound) {
                    Ok(ended) => ended,
                    Err(e) => {
                        // A hold kept past the failure leaves `Supply::spent` false, and every
                        // other thread then waits in `next` for good: a helper's memory stop
                        // raises no abort of its own.
                        supply.release(block, false);
                        abort.store(true, Ordering::Relaxed);
                        return Err(e);
                    }
                };
            supply.release(block, stopped);
            size = next_rows(rows.len(), (pivots, stopped), round.base);
        }
        Ok(())
    }

    // blocks-at-once-threads.9 design-checked -- a thread reduces its block as one thread reduces a block, bands of min(BAND, n − pivots) combinations while none has reduced to zero and two pivots or more are left, where the matrix takes bands, then single combinations in the scan the reducer's counts chose when the blocks began, until ZEROS reduce to zero or the pivots number the block's rows, not single combinations alone in every block, nor the counts of the scan kept per lane (not measured)
    /// The random combinations of the block `rows`, of `round`'s rows to
    /// reduce, reduced in `lane` as one thread reduces a block
    /// (`matrix::Reducer::reduce_blocks`), by the block's counts (`Tally`):
    /// bands of `Tally::band_lanes` combinations while the block takes bands,
    /// where the round's blocks take them, then single combinations, until
    /// the block ends, or, grown past the round's base rows, it stops past
    /// its pivots before its next band or combination. Each band or
    /// combination ticks `spend` once a combination and runs `bound` first
    /// with the rows the supply's cursor has handed out, its coefficients
    /// drawn from `rng` a block row at a time, and it is swept from the block's last row's leading column by the pivots, each
    /// result published on the board or counted a zero (`settle`). The
    /// pivots the block made, and whether it stopped; the failures of
    /// `blocks`.
    fn block<G, D, Sp, E>(
        &self,
        lane: &mut Lane<F>,
        rng: &mut G,
        (round, rows, supply, abort): (&AtOnce<'_, F, D>, &[RowId], &Supply, &AtomicBool),
        spend: &mut Sp,
        bound: &impl Fn(&Sp, usize) -> Result<(), E>,
    ) -> Result<(usize, bool), E>
    where
        D: Fn(&mut G) -> F::Coef,
        Sp: Spend,
        E: From<Stop>,
    {
        let (field, pivots) = (self.field, self.pivots);
        let n = round.rows.len();
        let first = rows[0];
        // Every row of the block leads at or right of its last.
        let from = (self.source)(rows[rows.len() - 1]).0.lead();
        let grown = rows.len() > round.base;
        let mut counts = Tally::new(rows.len(), grown, (0, 0), round.ends);
        while round.bands && counts.bands() {
            if counts.stops() {
                return Ok((counts.pivots(), true));
            }
            let lanes = counts.band_lanes();
            for _ in 0..lanes {
                spend.tick(Site::Row)?;
            }
            bound(spend, supply.handed(n))?;
            let Lane { band, results, .. } = &mut *lane;
            for &r in rows {
                // plain-reduction-time.3 design-checked -- a block row's coefficients are drawn together, one for each band row in band-row order, not combination by combination (not measured)
                let k: [F::Coef; BAND] = std::array::from_fn(|j| {
                    if j < lanes {
                        (round.draw)(rng)
                    } else {
                        F::Coef::default()
                    }
                });
                sweep::load_band(field, band, (self.source)(r), &k, spend)?;
            }
            for out in &mut results[..lanes] {
                begin(out, first);
            }
            sweep::sweep_band_from::<false, false, F, P, _>(
                field,
                pivots,
                (&mut band[..], &mut [], lanes, from),
                &mut results[..lanes],
                (spend, Site::Row),
            )?;
            for k in 0..lanes {
                let pivot = self.settle(lane, k, (round.board, abort), spend)?;
                lane.took.count(pivot);
                counts.count(!pivot);
            }
        }
        while !counts.ended() {
            if counts.stops() {
                return Ok((counts.pivots(), true));
            }
            spend.tick(Site::Row)?;
            bound(spend, supply.handed(n))?;
            let Lane {
                dense,
                marks,
                results,
                ..
            } = &mut *lane;
            for &r in rows {
                let marks = self.marked.then_some(&mut marks[..]);
                let k = (round.draw)(rng);
                sweep::load_row(field, (dense, marks), (self.source)(r), k, spend)?;
            }
            begin(&mut results[0], first);
            let row = (&mut dense[..], &mut marks[..]);
            self.sweep_single(row, from, &mut results[0], spend)?;
            let pivot = self.settle(lane, 0, (round.board, abort), spend)?;
            lane.took.count(pivot);
            counts.count(!pivot);
        }
        Ok((counts.pivots(), false))
    }

    // blocks-at-once-threads.2 cited-checked: monagan-2015 §2.2, via pearce-2026 §2.2 -- a non-zero result is added to the pivots array using an atomic compare and swap, and should the compare and swap fail, the row is copied back to the buffer and reduced again
    /// Settles result k of the lane's last band or combination as its sweep
    /// left it: where it is nonzero, made monic and its leading column
    /// claimed on `board`; where the claim wins, a copy of it at its length
    /// published there, with no spend and no check between the claim and the
    /// publish; where the claim loses, a wait until the winner's row is
    /// published, `abort` read at every turn, then the result loaded into
    /// the lane's dense row with its columns marked, the load spent its
    /// length at `Site::Scan`, swept from that column by the pivots in the
    /// marked scan (`sweep::sweep_row_from`), which hold the winner's row, so
    /// that it leads past the column or is zero, and settled again. Whether
    /// it was published, false where it is zero. `Stop::Cancel` where
    /// `abort` is raised while the thread waits, and a stop where the spend
    /// stops the thread, the dense row and the marks then not zero.
    #[allow(
        clippy::expect_used,
        reason = "a round reduces its blocks at once over a field of one lane alone (matrix::Reducer::at_once_round, blocks-at-once-threads.19), at which a nonzero leading entry has an inverse"
    )]
    fn settle<Sp: Spend>(
        &self,
        lane: &mut Lane<F>,
        k: usize,
        (board, abort): (&Board<F>, &AtomicBool),
        spend: &mut Sp,
    ) -> Result<bool, Stop> {
        let field = self.field;
        let Lane {
            dense,
            marks,
            results,
            ..
        } = lane;
        let out = &mut results[k];
        while let Some(&lead) = out.cols.first() {
            monic(field, &mut out.coefs).expect("a nonzero leading entry over one lane is a unit");
            let c = lead.index();
            if board.claim(c) {
                board.publish(c, out.clone());
                return Ok(true);
            }
            let mut wait = Wait::new();
            while !board.settled(c) {
                if abort.load(Ordering::Relaxed) {
                    return Err(Stop::Cancel);
                }
                wait.turn();
            }
            spend.spend(out.cols.len(), Site::Scan)?;
            // SAFETY: a result's columns lie below the matrix's width, the
            // dense row's length (`Lanes::ready`), a coefficient each.
            unsafe { field.load(dense, &out.cols[..], &out.coefs) };
            mark(marks, &out.cols[..]);
            let row = out.row;
            begin(out, row);
            sweep::sweep_row_from::<true, F, P, Sp>(
                field,
                self.pivots,
                (&mut dense[..], &mut marks[..]),
                lead,
                out,
                &mut |_, _, _| Ok(()),
                spend,
            )?;
        }
        Ok(false)
    }

    /// The single combination or row loaded into `dense` swept from `from`
    /// by the pivots into `out`, in the marked scan of `marks` where the job
    /// takes it (`sweep::sweep_row_from`), every unit spent on `spend`. A
    /// stop where the spend stops the job.
    fn sweep_single(
        &self,
        (dense, marks): (&mut [F::Acc], &mut [u64]),
        from: MonoId,
        out: &mut Reduced<F>,
        spend: &mut impl Spend,
    ) -> Result<(), Stop> {
        let (field, pivots) = (self.field, self.pivots);
        let row = (dense, marks);
        if self.marked {
            sweep::sweep_row_from::<true, F, P, _>(
                field,
                pivots,
                row,
                from,
                out,
                &mut |_, _, _| Ok(()),
                spend,
            )
        } else {
            sweep::sweep_row_from::<false, F, P, _>(
                field,
                pivots,
                row,
                from,
                out,
                &mut |_, _, _| Ok(()),
                spend,
            )
        }
    }
}

/// Runs `jobs` jobs of `load`, each row's columns and coefficients by
/// `source`, in lanes 0 to `jobs` − 1, which `Lanes::ready` readied for
/// their kinds: each job's combinations of a block by its lane's
/// coefficients, its own rows (`Lane::own`), or its own rows by their
/// pivots (`Lane::led`), these read through the pivots, loaded and swept by
/// `pivots` in its lane (`Task::work`), a single combination or row in the
/// marked scan where `marked` holds. Job 0 runs on the call's thread and
/// spends on `budget` as it runs, and job i on helper i of `claim`, a
/// helper a job after the first, its units counted in its lane
/// (`Lane::units`); one job runs on the call's thread alone, with no claim
/// or a claim of no helper. Every job's results in its lane. A stop
/// where the budget's check stops job 0, the batch's abort flag raised,
/// returned once every helper has left its job.
#[allow(
    clippy::too_many_arguments,
    reason = "the claim, the lanes, the jobs, their load and scan, the field, the pivots, the rows' source, and the budget, none of which belongs with another"
)]
pub(crate) fn run<'r, F: Field, P: Pivots<F>>(
    claim: Option<Claim<'_>>,
    lanes: &mut Lanes<F>,
    jobs: usize,
    (load, marked): (Load<'_>, bool),
    field: &F,
    pivots: &P,
    source: &(impl Fn(RowId) -> (Row<'r>, &'r [F::Coef]) + Sync),
    budget: &mut Budget,
) -> Result<(), Stop> {
    debug_assert!(
        (1..=lanes.each.len()).contains(&jobs),
        "{jobs} jobs of {len} lanes",
        len = lanes.each.len()
    );
    debug_assert!(
        claim
            .as_ref()
            .map_or(jobs == 1, |claim| claim.helpers() + 1 == jobs),
        "{jobs} jobs for a claim of {helpers:?} helpers and the call's thread",
        helpers = claim.as_ref().map(Claim::helpers)
    );
    debug_assert!(
        match load {
            Load::Block { rows, .. } => !rows.is_empty(),
            Load::Own => lanes.each[..jobs].iter().all(|lane| !lane.rows.is_empty()),
            Load::Led(_) => lanes.each[..jobs].iter().all(|lane| !lane.led.is_empty()),
        },
        "a block of one row or more, or own rows or made rows in every job"
    );
    let task = Task {
        marked,
        field,
        pivots,
        source,
    };
    let Lanes { each, abort, .. } = lanes;
    let abort = &abort.0;
    let (first, rest) = each[..jobs].split_at_mut(1);
    let first = &mut first[0];
    first.units = Spent::default();
    if rest.is_empty() {
        return task.work(first, load, budget);
    }
    #[allow(
        clippy::expect_used,
        reason = "the caller hands a claim of a helper a job after the first with every batch of more than one job"
    )]
    let claim = claim.expect("a claim for a batch of more than one job");
    abort.store(false, Ordering::Relaxed);
    let helpers: Vec<Mutex<&mut Lane<F>>> = rest.iter_mut().map(Mutex::new).collect();
    let part = |i: usize| {
        let mut lane = lock(&helpers[i - 1]);
        let mut units = Units::new(abort);
        lane.ended = task.work(&mut lane, load, &mut units);
        lane.units = units.spent();
    };
    let own = claim.run(&part, || {
        // unshared-reduce-threads.9 design-checked -- job 0 spends on the call's budget as it runs, and a helper counts its job's units, which the call's thread spends at the job's first combination taken, a job not taken never spent, not every job's units spent after the batch, nor every job spent whether taken or not (not measured)
        let done = task.work(first, load, budget);
        if done.is_err() {
            abort.store(true, Ordering::Relaxed);
        }
        done
    });
    drop(helpers);
    own?;
    // A helper's job stops at the abort flag, which job 0's stop raises,
    // and where `blocks::room` refuses its growth on the helper's thread.
    rest.iter().try_for_each(|lane| lane.ended)
}

// blocks-at-once-threads.5 cited-checked: pearce-2026 §2.2 -- threads acquire work from a global structure as opposed to being assigned work in advance, which is key to good timings on small problems and small steps
/// Reduces `round`'s rows to reduce in blocks at once over `claim`, of one
/// helper or more: as many threads as `gens` holds generators, the claim's
/// helpers and the call's thread, thread 0 the call's and thread i the
/// claim's helper i, each in lane i, which `Lanes::ready` readied for single
/// combinations and, where the blocks take bands, for bands, its
/// coefficients drawn from generator i. Each thread takes its blocks from
/// the round's supply, a stopped block's rows before the cursor's, waits
/// for rows while another thread holds a block, and reduces their
/// combinations by `pivots`, the pivots set before the blocks joined with
/// the board's, publishing each nonzero result on the board
/// (`Task::blocks`), a single combination or a result reduced further in
/// the marked scan where `marked` holds.
/// Thread 0 spends on `budget` as it runs, `outworked` read before each of
/// its bands and combinations with the rows the cursor has handed out, and
/// the budget ticked at each turn of its wait for rows; once its blocks are
/// done it waits for the helpers, the budget ticked at each turn
/// (`Budget::wait_helpers`). A helper counts its units in its lane,
/// which are spent at `Site::Row` once every helper has left. What the
/// threads took: the blocks the helpers took, and every thread's
/// combinations and zeros. `Halt::Outworked` where `outworked` holds, and a
/// stop where the budget's check stops the call, the abort flag raised and
/// either returned once every helper has left, the lanes' arrays then not
/// zero.
#[allow(
    clippy::too_many_arguments,
    reason = "the claim, the lanes, the round, the threads' task, their generators, the budget, and the bound, none of which belongs with another"
)]
pub(crate) fn at_once<'r, F, P, S, G, D>(
    claim: Claim<'_>,
    lanes: &mut Lanes<F>,
    round: &AtOnce<'_, F, D>,
    (marked, field, pivots, source): (bool, &F, &P, &S),
    gens: &mut [G],
    budget: &mut Budget,
    outworked: &impl Fn(&Budget, usize) -> bool,
) -> Result<Took, Halt>
where
    F: Field,
    P: Pivots<F>,
    S: Fn(RowId) -> (Row<'r>, &'r [F::Coef]) + Sync,
    G: Send,
    D: Fn(&mut G) -> F::Coef + Sync,
{
    let threads = gens.len();
    debug_assert!(
        threads >= 2 && threads <= lanes.each.len() && threads == claim.helpers() + 1,
        "{threads} threads of {len} lanes and a claim of {helpers} helpers",
        len = lanes.each.len(),
        helpers = claim.helpers()
    );
    debug_assert_eq!(F::LANES, 1, "blocks at once over a field of one lane");
    let task = Task {
        marked,
        field,
        pivots,
        source,
    };
    let Lanes { each, abort, .. } = lanes;
    let abort = &abort.0;
    abort.store(false, Ordering::Relaxed);
    let each = &mut each[..threads];
    for lane in each.iter_mut() {
        lane.took = Took::default();
        lane.units = Spent::default();
        lane.ended = Ok(());
    }
    let supply = Supply::new();
    // The helpers whose blocks are done, or that have left by a panic.
    let finished = Count(AtomicUsize::new(0));
    let shared = (round, &supply, abort);
    let (first, rest) = each.split_at_mut(1);
    let (own, theirs) = gens.split_at_mut(1);
    let helping = rest.len();
    #[cfg(test)]
    let refused = HELPER_STOP_FORCED.get();
    #[cfg(not(test))]
    let refused = false;
    let helpers: Vec<Mutex<(&mut Lane<F>, &mut G)>> = rest
        .iter_mut()
        .zip(theirs.iter_mut())
        .map(Mutex::new)
        .collect();
    let part = |i: usize| {
        let _done = Finished(&finished.0);
        let _raise = Raise(abort);
        let mut held = lock(&helpers[i - 1]);
        let (lane, rng) = &mut *held;
        let mut units = Units::new(abort);
        let bound = &|_: &Units<'_>, _| {
            if refused {
                return Err(Stop::Memory);
            }
            Ok(())
        };
        let idle = &|_: &mut Units<'_>| Ok(());
        lane.ended = task.blocks(lane, &mut **rng, shared, &mut units, bound, idle);
        lane.units = units.spent();
    };
    let ran = claim.run(&part, || {
        let _raise = Raise(abort);
        let bound = |b: &Budget, taken: usize| {
            if outworked(b, taken) {
                return Err(Halt::Outworked);
            }
            Ok(())
        };
        let idle = |b: &mut Budget| b.tick(Site::Row).map_err(Halt::from);
        let done = task.blocks(&mut first[0], &mut own[0], shared, budget, &bound, &idle);
        // blocks-at-once-threads.10 design-checked -- the call's thread takes blocks as lane 0, ticking and spending on the call's budget as it runs, each helper counts its units, spent once every thread has left, and once the cursor is spent the call's thread waits for the helpers with ticks of its budget, raising the abort flag at a stop, not the call's thread's wait inside Claim::run alone, where a stop lands only once every helper has ended its last block (not measured)
        // blocks-at-once-threads.20 design-checked -- the call's thread ticks its budget at each turn of its wait for the helpers, by Budget::wait_helpers, which the pair update's tasks and tasks::run share, not every AT_ONCE_WAIT turns, a constant of the blocks' own (not measured)
        budget.wait_helpers(done, (&finished.0, helping), abort, Site::Row)
    });
    drop(helpers);
    // A thread whose block fails raises the abort flag, at which the others
    // stop with `Cancel`, the call's thread among them or ending as the
    // supply runs out: the call stops for a helper's own stop where one has
    // it, not for the cancel it caused.
    let own = rest.iter().find_map(|lane| match lane.ended {
        Err(stop @ (Stop::Deadline | Stop::Memory)) => Some(stop),
        Ok(()) | Err(Stop::Cancel) => None,
    });
    if let Some(stop) = own {
        return Err(stop.into());
    }
    ran?;
    let mut took = Took {
        blocks: 0,
        ..first[0].took
    };
    for lane in rest.iter() {
        // A helper stops at the abort flag, which a stop of any thread
        // raises, or at a memory stop of its own.
        lane.ended?;
        lane.units.spend(Site::Row, budget)?;
        took.blocks += lane.took.blocks;
        took.reductions += lane.took.reductions;
        took.zeros += lane.took.zeros;
    }
    Ok(took)
}
