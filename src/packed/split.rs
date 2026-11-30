//! The back-substitution of a round's made rows in packed rows split over the call's crew
//! (gf2-packed-backsub-threads.1 to .4, .6 to .9, .13, .16, .17): each part back-substitutes every
//! made row over a range of the K columns' words, in a panel of its own, by the blocks and tables
//! of the back-substitution on one thread (`Panel::blocks`). The rows' bits at the leading columns
//! of the rows before them, which name the rows and the sums each row adds, are read off the made
//! rows' packed rows before the parts begin, and the results are read off the panels over the crew,
//! a range of the made rows a part.

#[cfg(test)]
use std::cell::Cell;
use std::sync::Mutex;

use crate::Stop;
use crate::blocks;
use crate::budget::{Budget, Site, Spend};
use crate::crew::{Crew, lock};
use crate::id::MonoId;
use crate::packed::{Leads, Panel, Rows, TABLE_ROWS, Tables, bit_at};
use crate::share::cut_weights;
use crate::tasks::{self, Work};

// gf2-packed-backsub-threads.5 design-checked -- a round's back-substitution in packed rows splits where it made SPLIT_ROWS = 256 rows or more, not every one on more than one thread, nor 128, 512, or 1024 rows (log 0207-3)
/// The fewest made rows for a round's back-substitution in packed rows to split over the call's
/// crew (`spreads`, `matrix::Reducer::back_round`). In session 0207-3 a bound of 1024 rows left
/// rounds on the call's thread that the split ran faster, and bounds of 0, 128, and 512 rows, which
/// split a few rounds of the tuning set otherwise than 256, ran alike within the noise.
pub(crate) const SPLIT_ROWS: usize = 256;

// gf2-packed-backsub-threads.12 design-checked -- in the test profile a thread-local switch splits every back-substitution in packed rows on more than one thread, whatever its made rows, as BACK_FORCED spreads the banded ones, not SPLIT_ROWS lowered nor a parameter of the call (not measured)
#[cfg(test)]
thread_local! {
    /// Whether every round's back-substitution in packed rows on this thread splits over the
    /// call's crew where the call may use more than one thread, whatever its made rows (`spreads`).
    pub(crate) static SPLIT_FORCED: Cell<bool> = const { Cell::new(false) };
}

/// Whether a round's back-substitution in packed rows of `made` made rows splits over the call's
/// crew on `threads` threads: on more than one thread, where the made rows number `SPLIT_ROWS` or
/// more, and in the test profile wherever `SPLIT_FORCED` holds on this thread.
pub(crate) fn spreads(threads: usize, made: usize) -> bool {
    debug_assert!(threads > 0, "{threads} threads");
    threads > 1 && (made >= SPLIT_ROWS || forced())
}

/// Whether the test profile's `SPLIT_FORCED` holds on this thread; never outside the test profile.
fn forced() -> bool {
    #[cfg(test)]
    return SPLIT_FORCED.get();
    #[cfg(not(test))]
    false
}

/// What the split back-substitution hands back (`Rows::back_substitute_split`).
pub(crate) struct Split {
    /// Per made row whose result differs from its packed row, by increasing index in the leads:
    /// its index and its result's matrix columns, increasing, its leading column first.
    pub(crate) rows: Vec<Changed>,
    /// The parts the helpers ran: one a helper a task over the crew.
    pub(crate) helped: u64,
}

/// A made row whose result differs from its packed row: its index in the leads and its result's
/// matrix columns, increasing.
type Changed = (usize, Vec<MonoId>);

// gf2-packed-backsub-threads.13 design-checked -- the indices stand in one array, by row, row r's byte for each block up to its own, not per block a byte for each row after it, nor each part reading the bits off the packed rows itself (not measured)
/// The made rows' indices into the tables: per row r, a byte for each block b up to its own,
/// `Leads::index` of its packed row, row r's bytes at `at(r)`.
struct Indices {
    bytes: Vec<u8>,
    rows: usize,
}

impl Indices {
    /// Where row r's bytes begin.
    fn at(&self, r: usize) -> usize {
        debug_assert!(r < self.rows, "row {r} past the {n} rows", n = self.rows);
        offset(r)
    }

    /// Row r's index of block b.
    fn get(&self, r: usize, b: usize) -> u8 {
        debug_assert!(b <= r / TABLE_ROWS, "block {b} after row {r}'s");
        self.bytes[self.at(r) + b]
    }

    /// Whether row r adds a row or a sum: some index of it is not 0.
    fn changed(&self, r: usize) -> bool {
        let at = self.at(r);
        self.bytes[at..=at + r / TABLE_ROWS].iter().any(|&x| x != 0)
    }
}

/// Where row r's indices begin among every row's: Σ (⌊r′/k⌋ + 1) over the rows r′ < r, k =
/// `TABLE_ROWS`. With q = ⌊r/k⌋ and m = r − qk, that is r, plus k·(0 + 1 + … + (q − 1)) for the
/// rows of the blocks before row r's, plus q for each of the m rows before row r in its block.
fn offset(r: usize) -> usize {
    let (q, m) = (r / TABLE_ROWS, r % TABLE_ROWS);
    r + TABLE_ROWS * (q * q.saturating_sub(1) / 2) + m * q
}

// gf2-packed-backsub-threads.4 design-checked -- the words are cut into ranges of equal work, a word's work the rows after each block whose table reaches it and the tables' sums, not ranges of equal words, which leave the last range most of the work, nor ranges of words handed out from a shared count, which reads every row's indices once a range (not measured)
/// The work of each of the K columns' `words` words in the split of the made rows whose leading
/// columns lie in the words `first`, by decreasing column: at each word the rows that hold it, and
/// for each block of `TABLE_ROWS` rows but the last whose table's sums reach the word, the rows
/// after the block and the table's 2^k sums.
fn work(first: &[usize], words: usize) -> Vec<u64> {
    let n = first.len();
    // Per word, what the work gains there: a row holds its words, and a table's sums reach the
    // words, from its first on.
    let mut step = vec![0u64; words];
    for &f in first {
        step[f] += 1;
    }
    for b in (0..n).step_by(TABLE_ROWS) {
        let e = n.min(b + TABLE_ROWS);
        if e < n {
            step[first[e - 1]] += (n - e + (1 << (e - b))) as u64;
        }
    }
    let mut sum = 0;
    step.iter()
        .map(|&s| {
            sum += s;
            sum
        })
        .collect()
}

// gf2-packed-backsub-threads.2 design-checked -- each part reads a row's indices, its bits at the leading columns of the rows before it, off the made rows' packed rows, which no part writes, as A is only read in B ← A⁻¹B (faugere-2010 §3.3), not off the rows as it back-substitutes them, where the bits lie in another part's words (not measured)
/// Task A: part p copies its range of the K columns' words into its panel, and reads the indices
/// of its range of the made rows off their packed rows, which a back-substituted row's sums leave
/// as they are at the leading columns of other rows. It spends nothing, as the copy and the bits of
/// the back-substitution on one thread spend nothing.
struct Copies<'a> {
    tables: &'a Tables,
    led: &'a Leads,
    /// Per part, its range of the words.
    words: &'a [(usize, usize)],
    /// The cuts of the rows whose indices each part reads.
    rows: &'a [usize],
    parts: Vec<Mutex<(&'a mut Panel, &'a mut [u8])>>,
}

impl Work for Copies<'_> {
    fn count(&self) -> usize {
        self.parts.len()
    }

    fn run<S: Spend>(&self, p: usize, _: &mut S) -> Result<(), Stop> {
        let mut part = lock(&self.parts[p]);
        let (panel, bytes) = &mut *part;
        **panel = Panel::new(self.tables, self.led, self.words[p])?;
        let (from, to) = (self.rows[p], self.rows[p + 1]);
        let base = offset(from);
        for r in from..to {
            let (row, _) = self.led.packed(self.tables, r);
            let lo = self.led.first[r];
            let at = offset(r) - base;
            for (b, byte) in bytes[at..=at + r / TABLE_ROWS].iter_mut().enumerate() {
                *byte = self.led.index(r, b, |j| bit_at(row, lo, j));
            }
        }
        Ok(())
    }
}

/// Task B: part p back-substitutes every made row over its panel's words, each row's indices read
/// from `indices`.
struct Blocks<'a> {
    led: &'a Leads,
    indices: &'a Indices,
    panels: Vec<Mutex<&'a mut Panel>>,
}

impl Work for Blocks<'_> {
    fn count(&self) -> usize {
        self.panels.len()
    }

    fn run<S: Spend>(&self, p: usize, spend: &mut S) -> Result<(), Stop> {
        let mut panel = lock(&self.panels[p]);
        panel.blocks(&self.led.first, |_, r, b| self.indices.get(r, b), spend)
    }
}

// gf2-packed-backsub-threads.7 design-checked -- the results are read off over the crew, each part the changed rows of a range of the made rows into a vector of columns each, the call's thread taking them in increasing order, not the call's thread reading every result off the panels (not measured)
/// Task C: part p reads the result of each made row of its range that changed off every panel
/// that holds it, by increasing word, each a tick at `Site::Row`.
struct Results<'a> {
    tables: &'a Tables,
    indices: &'a Indices,
    panels: &'a [Panel],
    /// The cuts of the rows each part reads.
    rows: &'a [usize],
    outs: Vec<Mutex<&'a mut Vec<Changed>>>,
}

impl Work for Results<'_> {
    fn count(&self) -> usize {
        self.outs.len()
    }

    fn run<S: Spend>(&self, p: usize, spend: &mut S) -> Result<(), Stop> {
        let mut out = lock(&self.outs[p]);
        for i in self.rows[p]..self.rows[p + 1] {
            if !self.indices.changed(i) {
                continue;
            }
            spend.tick(Site::Row)?;
            let entries = self.panels.iter().map(|q| q.entries(i)).sum();
            blocks::room_of::<MonoId>(entries)?;
            let mut cols = Vec::with_capacity(entries);
            for panel in self.panels {
                panel.read_off(self.tables, i, &mut cols)?;
            }
            blocks::room_for(&**out, 1)?;
            out.push((i, cols));
        }
        Ok(())
    }
}

impl Rows {
    // gf2-packed-backsub-threads.1 cited-checked: faugere-2010 §4.5, via martani-2012 §1.5 -- during the computation of B ← A⁻¹B the operations on the columns of B are independent and can be realized in parallel
    // gf2-packed-backsub-threads.6 design-checked -- three tasks over the crew, the panels and the indices, the blocks, and the results, not one task whose parts wait for each other at barriers between its steps, as the steps cut the work three ways (not measured)
    // gf2-packed-backsub-threads.8 design-checked -- each part spends, per addition and per table, the entries of the rows it sums in its panel and the words it adds, the call's thread on the call's budget as it runs, a stop raising the task's abort flag, each helper in its units, spent after the task, and each changed row ticks Site::Row in task C, not the spends of the whole computed after the tasks from the indices and the rows' entries, nor helpers on budgets of their own (not measured)
    // gf2-packed-backsub-threads.16 design-checked -- the three tasks run by tasks::run, each part a piece the call's thread and the helpers take from a counter they share, the call's thread ticking the budget at Site::Row while it waits for the helpers, not a runner of the split's own that hands part p to helper p, as Rows::work_on hands its lanes (not measured)
    // gf2-packed-backsub-threads.9 design-checked -- the parts' tables sum TABLE_ROWS, eight, rows, the trade-off of the back-substitution on one thread holding on each part, not tables of 4 rows, which paid in probe C2 only as the call's thread built every table (log 0207-1)
    /// The back-substitution of the made rows that lead the matrix columns `leads`, in decreasing
    /// order, each of which holds its packed row (`keep`), split over `crew`: the rows
    /// `back_substitute` makes, by three tasks over the crew (`tasks::run`). The K columns' words
    /// are cut into T ranges of equal work (`work`), T the crew's threads, and each range of work a
    /// part; the made rows are cut into as many ranges of equal bit reads, row r reading r, and of
    /// equal words. Task A copies each part's range of the words into a panel of its own and reads
    /// each range of the rows' indices off their packed rows (`Copies`); task B back-substitutes
    /// every row over each panel's words by `back_substitute`'s blocks and tables, each table of
    /// `TABLE_ROWS` rows (`Blocks`); task C reads each changed row's result off the panels, a range
    /// of the rows a part (`Results`). The parts' spends of the entries and the words sum to those
    /// of `back_substitute`, and each changed row ticks the budget at `Site::Row`, the call's
    /// thread's on the budget and each helper's after its task. The rows that changed, in
    /// increasing order, each with its result's columns, and the parts the helpers ran, each task's
    /// as `tasks::run` counts them (crew-tasks-at-once.10). A stop
    /// where the budget's check stops the call, once every helper has left.
    pub(crate) fn back_substitute_split(
        &self,
        leads: &[MonoId],
        crew: &Crew,
        budget: &mut Budget,
    ) -> Result<Split, Stop> {
        debug_assert!(
            leads.windows(2).all(|w| w[0] > w[1]),
            "the leading columns by decreasing column"
        );
        let n = leads.len();
        if n == 0 {
            return Ok(Split {
                rows: Vec::new(),
                helped: 0,
            });
        }
        let (t, words) = (&self.tables, self.words());
        let led = Leads::new(t, leads)?;
        // The cuts spend nothing, so that the parts' spends sum to those of one thread.
        let none = |_: usize| Ok::<(), Stop>(());
        let cuts = cut_weights(&work(&led.first, words), crew.helpers() + 1, none)?;
        // gf2-packed-backsub-threads.17 design-checked -- the parts are the ranges of words that hold work, and the made rows are cut into as many ranges for the indices and the results, not the rows cut into T ranges whatever the words' ranges (not measured)
        // A range of no work takes no part: every word from the least leading column's on has
        // some, so the empty ranges are those of no word.
        let ranges: Vec<(usize, usize)> = cuts
            .windows(2)
            .filter(|w| w[0] < w[1])
            .map(|w| (w[0], w[1]))
            .collect();
        let parts = ranges.len();
        blocks::room_of::<u64>(n)?;
        let reads: Vec<u64> = (0..n as u64).collect();
        let index_rows = cut_weights(&reads, parts, none)?;
        blocks::room_of::<u64>(n)?;
        let held: Vec<u64> = led.first.iter().map(|&f| (words - f) as u64).collect();
        let result_rows = cut_weights(&held, parts, none)?;
        blocks::room_of::<u8>(offset(n))?;
        let mut indices = Indices {
            bytes: vec![0; offset(n)],
            rows: n,
        };
        let mut panels: Vec<Panel> = (0..parts).map(|_| Panel::default()).collect();
        let mut slices = Vec::with_capacity(parts);
        let mut rest: &mut [u8] = &mut indices.bytes;
        for w in index_rows.windows(2) {
            let (slice, after) =
                std::mem::take(&mut rest).split_at_mut(offset(w[1]) - offset(w[0]));
            slices.push(slice);
            rest = after;
        }
        let copies = Copies {
            tables: t,
            led: &led,
            words: &ranges,
            rows: &index_rows,
            parts: panels.iter_mut().zip(slices).map(Mutex::new).collect(),
        };
        let mut helped = tasks::run(&copies, crew, Site::Row, budget)?;
        drop(copies);
        let blocks = Blocks {
            led: &led,
            indices: &indices,
            panels: panels.iter_mut().map(Mutex::new).collect(),
        };
        helped += tasks::run(&blocks, crew, Site::Row, budget)?;
        drop(blocks);
        let mut outs: Vec<Vec<Changed>> = (0..parts).map(|_| Vec::new()).collect();
        let results = Results {
            tables: t,
            indices: &indices,
            panels: &panels,
            rows: &result_rows,
            outs: outs.iter_mut().map(Mutex::new).collect(),
        };
        helped += tasks::run(&results, crew, Site::Row, budget)?;
        drop(results);
        let changed: usize = outs.iter().map(Vec::len).sum();
        blocks::room_of::<Changed>(changed)?;
        let mut rows = Vec::with_capacity(changed);
        rows.extend(outs.into_iter().flatten());
        Ok(Split {
            rows,
            helped: helped as u64,
        })
    }
}
