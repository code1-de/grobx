//! The matrix of a round: its rows t·g, symbolic preprocessing, the columns,
//! the pivots, and the reduction of the rows that are no pivot.

#[cfg(test)]
use std::cell::Cell;
use std::cmp::Ordering;
use std::mem;
use std::sync::atomic::{self, AtomicUsize};
use std::sync::{Arc, Mutex};

use rand_core::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::Stop;
use crate::blocks;
use crate::board::{Board, Joined};
use crate::budget::{Budget, Site, Spend};
use crate::cofactors::{Cofactors, NoCofactors};
use crate::columns::{Columns, NARROW_COLUMNS, Row, by_width};
use crate::crew::{Claim, Crew, lock};
use crate::fanout::{self, Job, Lanes, Load};
use crate::field::{BAND, Field, monic};
use crate::halt::Halt;
use crate::id::{Column, KeepId, MadeId, MonoId, Pivot, RowId, RowSource};
use crate::module::Module;
use crate::monomial::{Format, PAYLOAD_BITS};
use crate::narrow;
use crate::order::Order;
use crate::packed::{self, Rows};
use crate::poly::{Basis, Poly};
use crate::report::{RoundMode, Stage};
use crate::share::{self, BLOCK_SHARE_ENTRIES, Pivots, SHARE_ENTRIES, Share};
use crate::sig::Sig;
use crate::sketch::{self, Sketch};
use crate::sort::{
    self, KEY, RUN, SORT_MIN, by_signature, keyed_decreasing, no_piece, payload, sort_decreasing,
};
use crate::sweep::{
    MARK_BITS, Reduced, band_swept, cancel_at, first_word, load_band, load_led, load_row, mark,
    next_marked, scanned, sweep_band_from, sweep_row_from,
};
use crate::table::{PLACE, Table};
use crate::tasks::{self, Work};

// f4-gfp.20 cited-checked: faugere-1999 §3.4 -- coefficients are not duplicated, since some rows are just term multiples of others; demin-2024 §4.1 -- the arrays of coefficients are used both as polynomials and as matrix rows
/// A matrix: its rows t·g, each with its columns, and the monomial of each
/// column. A row's coefficients are its element's. The columns fill the
/// vector the build was handed: in a run's rounds the one the run's buffers
/// kept (`Buffers`), behind the rows of the matrix before where the build
/// holds them, in the inter-reduction a new one.
pub(crate) struct Matrix {
    /// The rows given, then the reducers symbolic preprocessing added.
    pub(crate) rows: Vec<RowSource>,
    /// How many rows were given.
    pub(crate) given: usize,
    // matrix-slack.5 design-checked -- a matrix's columns stay one array, not blocks of 4096 to 2^20 entries with each row in one block (log 0041-1)
    /// Every row's columns, increasing, in the column vector the build was
    /// handed, which a run's buffers keep for its next matrix
    /// (`Buffers::keep`), save where a replay keeps the matrix in its shape.
    pub(crate) cols: Columns,
    // rebuilt-reducer-time.4 design-checked -- the kept rows stay in the one column vector, the next matrix's rows appended behind them, each row addressed by a span (start, end), not the kept rows copied into a second column vector, nor the matrix before kept whole beside the next
    /// Row r's columns are `cols[spans[r].0..spans[r].1]`. While a build
    /// holds rows of the matrix before, the vector holds them at its front,
    /// taken or dead, and the rows built behind them. The compaction
    /// (`drop_kept`) leaves the vector tight: the rows taken at its front,
    /// in the order they landed (`front`), the rest behind in row order.
    /// Until `columns` numbers the round's columns, a taken row's entries
    /// are the matrix before's columns (sort-share-time.1) and every other
    /// row's are local columns (`Table::row_products`).
    pub(crate) spans: Vec<(usize, usize)>,
    /// The monomial of each column, decreasing; until `columns` numbers
    /// them, the round's monomials in the order they entered, a monomial's
    /// local column its index.
    pub(crate) monomials: Vec<MonoId>,
    // column-index-peak.5 design-checked -- the column slot's value before the round is kept per local column in `previous`, a vector of the matrix, not in a third field per monomial in the table nor the local column in a field of its own beside the slot (not measured)
    /// Per local column, the column slot its monomial held before the
    /// round, which `take_kept` and the merge read: the monomial's column in
    /// the last matrix it entered. Empty once `columns` has numbered the
    /// round's monomials.
    pub(crate) previous: Vec<MonoId>,
    /// The reducer rows taken from the matrix before.
    kept: usize,
    // rebuilt-reducer-time.14 design-checked -- the compaction records the taken rows in the order they landed, and the next build derives the kept matrix's rows in the order of their columns from that in one pass, not the kept rows sorted by their spans at each build, nor the order of every row stored per matrix
    /// The rows taken from the matrix before, in the order of their
    /// columns, which lie before every other row's; empty where none was
    /// taken.
    front: Vec<RowId>,
    /// The matrix before, while the build holds its rows.
    before: Option<Kept>,
    /// The monomial of each column of the matrix before, from the
    /// compaction (`drop_kept`), which drops the rest of that matrix, to
    /// the numbering (`columns`), which maps the taken rows' entries
    /// through them; empty where the build holds no matrix before.
    before_columns: Vec<MonoId>,
}

impl share::Rows for Matrix {
    fn width(&self) -> usize {
        self.columns()
    }

    fn count(&self) -> usize {
        self.rows.len()
    }

    fn given(&self) -> usize {
        self.given
    }

    fn entries(&self) -> usize {
        Matrix::entries(self)
    }

    fn cols(&self, r: RowId) -> Row<'_> {
        self.row(r)
    }
}

/// What a build holds of the matrix before, beside the column vector,
/// whose first `len` entries are that matrix's rows at their spans
/// (`Buffers::take_last`).
pub(crate) struct Kept {
    rows: Vec<RowSource>,
    spans: Vec<(usize, usize)>,
    monomials: Vec<MonoId>,
    /// The entries of the kept matrix: its rows lie in `cols[..len]`.
    len: usize,
    /// The kept matrix's rows in the order of their columns.
    order: Vec<RowId>,
    /// Per column of the kept matrix, the reducer row that leads at it, or
    /// `RowId::NONE`.
    by_col: Vec<RowId>,
    /// Per kept row, the row of the new matrix that took it, or
    /// `RowId::NONE`.
    taken: Vec<RowId>,
    /// The words past which the build drops the kept rows (`Matrix::room`).
    bound: usize,
}

impl Kept {
    /// The reducer row a row of the new matrix takes, where this matrix
    /// holds one under the same (element, multiplier) as `row`, whose lead
    /// is `u`, a monomial of the new matrix's round: the lead's column here
    /// is the slot it held before the round, `previous` at its local column.
    fn row_of<M: Format>(
        &self,
        previous: &[MonoId],
        table: &Table<M>,
        u: MonoId,
        row: RowSource,
    ) -> Option<Taken> {
        let column = previous[table.column(u).index()];
        if column.index() >= self.monomials.len() || self.monomials[column.index()] != u {
            return None;
        }
        let old = self.by_col[column.index()];
        if old == RowId::NONE || self.rows[old.index()] != row {
            return None;
        }
        let (from, to) = self.spans[old.index()];
        debug_assert!(
            to <= self.len,
            "the kept row's span {from} to {to} past the kept region's {len}",
            len = self.len
        );
        Some(Taken { old, from, to })
    }

    /// The monomial of column `col` of this matrix, with no bounds check
    /// outside the test profile, whose debug assertions check it.
    ///
    /// # Safety
    ///
    /// `col` is a column of this matrix: an entry of its rows, which lie in
    /// the column vector's kept region.
    unsafe fn monomial(&self, col: usize) -> MonoId {
        debug_assert!(
            col < self.monomials.len(),
            "column {col} past the kept matrix's {columns}",
            columns = self.monomials.len()
        );
        // SAFETY: a column of the matrix lies below its monomials' length,
        // which its `columns` asserted, by the caller's guarantee.
        unsafe { *self.monomials.get_unchecked(col) }
    }
}

/// The marks of the rows a batch of symbolic preprocessing takes from the
/// matrix before, which the parts of its lookups' run write, each row's by
/// the part that plans the row taking it (`Matrix::marks`).
#[derive(Clone, Copy)]
pub(crate) struct Marks {
    at: *mut RowId,
    len: usize,
}

// SAFETY: the parts of a batch write through one `Marks` each at the marks of
// the rows they take, no two parts the same row's, while no thread reads the
// marks and the build neither drops nor moves the matrix before
// (`Marks::mark`).
unsafe impl Sync for Marks {}

impl Marks {
    /// Marks `taken`'s row of the matrix before as taken by the new
    /// matrix's row `row`.
    ///
    /// # Safety
    ///
    /// `Matrix::kept_row` found `taken` in the matrix before of the matrix
    /// whose `marks` gave these, the build has neither dropped nor moved
    /// that matrix since, and no other thread reads or writes its mark
    /// meanwhile.
    pub(crate) unsafe fn mark(self, taken: Taken, row: usize) {
        debug_assert!(
            taken.old.index() < self.len,
            "kept row {old} of {len}",
            old = taken.old,
            len = self.len
        );
        // SAFETY: the kept row lies below the marks, one per kept row, by the
        // caller's guarantee.
        unsafe { self.at.add(taken.old.index()).write(RowId::at(row)) };
    }
}

/// A reducer row of the matrix before that a row of the new matrix takes
/// (`Matrix::kept_row`): its row there, and its entries, `from` to `to` of
/// the column vector's kept region.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Taken {
    old: RowId,
    pub(crate) from: usize,
    pub(crate) to: usize,
}

impl Taken {
    /// Its entries.
    pub(crate) fn len(self) -> usize {
        self.to - self.from
    }
}

impl Matrix {
    /// A matrix of the rows `given`, all of them given, with no columns yet:
    /// its rows' columns are to fill `cols`, cleared and made narrow, or,
    /// where the build holds the matrix before, `before`, holding that
    /// matrix's rows at its front at that matrix's width. A narrow build
    /// widens before a row that could take it past what its entries hold
    /// (`fit`).
    pub(crate) fn new(given: Vec<RowSource>, mut cols: Columns, before: Option<Kept>) -> Matrix {
        debug_assert!(
            before
                .as_ref()
                .map_or(cols.is_empty(), |k| k.len == cols.len()),
            "the column vector holds the kept matrix's entries, or none"
        );
        // column-index-peak.8 design-checked -- a build that holds the rows of the matrix before runs at that matrix's width, wide where it was wide, not its kept region narrowed at the build's start where it fits: the high-water mark a wide matrix set stays, and a narrow matrix after it lowers no peak (not measured)
        // column-index-peak.16 design-checked -- every build starts narrow where it holds no matrix before, the plain run's, the signature run's, the replays', and the inter-reduction's, not the run's rounds alone (not measured)
        // A bound of 0, the test profile's, admits no narrow column.
        if before.is_none() {
            cols.set_narrow(narrow_bound() > 0);
        }
        Matrix {
            given: given.len(),
            rows: given,
            cols,
            spans: Vec::new(),
            monomials: Vec::new(),
            previous: Vec::new(),
            kept: 0,
            front: Vec::new(),
            before,
            before_columns: Vec::new(),
        }
    }

    pub(crate) fn columns(&self) -> usize {
        self.monomials.len()
    }

    // table-read-time.6 design-checked -- a matrix's row reads its span and slices its columns, and the reduction reads a row's source, with no bounds check outside the test profile, not a bounds check per read (log 0045-1)
    /// Row r's columns, at the column vector's width. The reads have no
    /// bounds check outside the test profile, whose debug assertions check
    /// them.
    pub(crate) fn row(&self, r: RowId) -> Row<'_> {
        debug_assert!(
            r.index() < self.spans.len(),
            "row {r} past the matrix's {rows}",
            rows = self.spans.len()
        );
        // SAFETY: a row index lies below the rows, `spans` holds an entry per
        // row, and each span lies within the vector.
        unsafe {
            let (a, b) = *self.spans.get_unchecked(r.index());
            self.cols.row_unchecked(a, b)
        }
    }

    /// Gives back the slack of the growable arrays.
    pub(crate) fn shrink_to_fit(&mut self) {
        self.rows.shrink_to_fit();
        self.cols.shrink_to_fit();
        self.spans.shrink_to_fit();
        self.monomials.shrink_to_fit();
        self.front.shrink_to_fit();
    }

    // call-stop-latency.41 design-checked -- a walk of the ids spends a unit an id after each chunk of PLACE ids of a vector, not a count per id in the caller's closure, which made the compaction's walks of ccode-cooper45t4-p65521 cost more instructions (log 0138-2)
    /// Every monomial id the built matrix holds to `f`: each row's
    /// multiplier, then the columns' monomials. `cols`, `spans`, and
    /// `front` hold columns and rows, and no monomial. A unit an id is
    /// spent at `site` after each chunk of `PLACE` rows or monomials, and
    /// a stop where the budget's check stops the call ends the walk.
    fn ids_mut(
        &mut self,
        mut f: impl FnMut(&mut MonoId),
        budget: &mut Budget,
        site: Site,
    ) -> Result<(), Stop> {
        debug_assert!(
            self.before.is_none() && self.previous.is_empty() && self.before_columns.is_empty(),
            "a built matrix"
        );
        for chunk in self.rows.chunks_mut(PLACE) {
            for r in chunk.iter_mut() {
                f(&mut r.multiplier);
            }
            budget.spend(chunk.len(), site)?;
        }
        for chunk in self.monomials.chunks_mut(PLACE) {
            chunk.iter_mut().for_each(&mut f);
            budget.spend(chunk.len(), site)?;
        }
        Ok(())
    }

    /// The column vector, the rest of the matrix dropped.
    pub(crate) fn into_cols(self) -> Columns {
        self.cols
    }

    /// Row r's leading column.
    fn lead(&self, r: RowId) -> MonoId {
        MonoId::at(self.cols.entry(self.spans[r.index()].0))
    }

    /// The column vector's capacity, in words.
    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.cols.capacity()
    }

    /// The entries of every row's columns, once the build has compacted
    /// the vector.
    pub(crate) fn entries(&self) -> usize {
        self.cols.len()
    }

    /// The words the column vector's entries fill.
    pub(crate) fn words(&self) -> usize {
        self.cols.words().len()
    }

    /// The bytes of an entry of the column vector, 2 or 4.
    pub(crate) fn index(&self) -> usize {
        self.cols.entry_bytes()
    }

    /// The matrix with its column vector narrow; None where a column passes
    /// `u16`. The matrix is built: it holds no matrix before.
    #[cfg(test)]
    pub(crate) fn narrowed(&self) -> Option<Matrix> {
        debug_assert!(self.before.is_none(), "a built matrix");
        Some(Matrix {
            rows: self.rows.clone(),
            given: self.given,
            cols: self.cols.narrowed()?,
            spans: self.spans.clone(),
            monomials: self.monomials.clone(),
            previous: self.previous.clone(),
            kept: self.kept,
            front: self.front.clone(),
            before: None,
            before_columns: self.before_columns.clone(),
        })
    }

    /// The reducer rows taken from the matrix before.
    pub(crate) fn kept(&self) -> usize {
        self.kept
    }

    // call-stop-latency.15 design-checked -- the pair rows, the columns' permutation and merge, the kept matrix's moves, the decode loops, the entering sort, the sugars, the monic inputs, and push_min spend per element, term, or entry visited, as they go, not unspent between the round's spends (not measured)
    /// The column vector, and what the next build holds of the matrix
    /// (`Kept`), its rows at their spans at the vector's front, where the
    /// matrix has a reducer row; else the vector cleared and nothing.
    /// `bound` is the words past which that build drops the rows. Spent at
    /// `Site::Kept` as it goes, `RUN` at a time: the maps a unit an entry,
    /// a reducer row's lead `budget::PROBE` units, read and mapped, and the order a
    /// unit a row. A stop where the budget's check stops the call, the
    /// matrix dropped.
    fn into_kept(self, bound: usize, budget: &mut Budget) -> Result<(Columns, Option<Kept>), Stop> {
        let Matrix {
            rows,
            given,
            mut cols,
            spans,
            monomials,
            front,
            ..
        } = self;
        if rows.len() == given {
            cols.clear();
            return Ok((cols, None));
        }
        // rebuilt-reducer-time.12 design-checked -- the kept matrix's reducer rows alone are taken, its given rows not, so the map of its columns names no given row
        let mut by_col = filled(monomials.len(), RowId::NONE, budget, Site::Kept)?;
        for (k, chunk) in spans[given..].chunks(RUN).enumerate() {
            for (j, &(start, _)) in chunk.iter().enumerate() {
                let c = MonoId::at(cols.entry(start));
                debug_assert!(
                    by_col[c.index()] == RowId::NONE,
                    "two reducer rows lead at column {c}"
                );
                by_col[c.index()] = RowId::at(given + k * RUN + j);
            }
            budget.spend(chunk.len() * crate::budget::PROBE, Site::Kept)?;
        }
        // The rows taken lie at the front, the rest follow in row order.
        let taken_end = front.last().map_or(0, |r| spans[r.index()].1);
        let mut order = front;
        for start in (0..rows.len()).step_by(RUN) {
            let end = (start + RUN).min(rows.len());
            blocks::room_for(&order, end - start)?;
            order.reserve(end - start);
            order.extend(
                (start..end)
                    .map(RowId::at)
                    .filter(|r| spans[r.index()].0 >= taken_end),
            );
            budget.spend(end - start, Site::Kept)?;
        }
        debug_assert_eq!(
            order.len(),
            rows.len(),
            "every row in the order of its columns"
        );
        let kept = Kept {
            len: cols.len(),
            taken: filled(rows.len(), RowId::NONE, budget, Site::Kept)?,
            rows,
            spans,
            monomials,
            order,
            by_col,
            bound,
        };
        Ok((cols, Some(kept)))
    }

    // rebuilt-reducer-time.1 invented-checked -- a reducer row the matrix before holds under the same (element, multiplier) is taken from it as built, its columns that matrix's, read through its monomials, in place of its products, not every row built from the basis alone (f4-gfp.4), nor Simplify (faugere-1999 §2.4), which replaces a product by an equivalent reduced row and gave monagan-2015 §2 no speedup, nor the kept matrix decoded whole after its reduction
    // rebuilt-reducer-time.2 design-checked -- a kept row is taken only where the search names its (element, multiplier), not for its lead alone with the search skipped, so that every matrix is row for row the one the build without kept rows makes
    // rebuilt-reducer-time.3 design-checked -- the kept row is found through the table's column slot of the lead, which the kept matrix's `columns` wrote, checked against the kept matrix's monomial at that column and the reducer row leading there, not a hash map from (element, multiplier) to the row, nor a search over the kept rows
    // sort-share-time.1 design-checked -- a kept row's entries stay the matrix before's columns through the build, and `columns` maps them to the round's columns through a table over the matrix before's columns, read at indices that increase within a row, not decoded to monomial ids here and mapped through the table's column slots as every other entry, which wrote every kept entry once and gathered it again at random over the table's size
    /// Takes `row`, the row last pushed, whose lead is `u`, a monomial of
    /// the round, from the matrix before where the build holds it under the
    /// same (element, multiplier) (`kept_row`): its columns, that matrix's,
    /// become the row's as they stand, to be mapped to the round's columns
    /// at the numbering (`columns`), and each monomial among them enters
    /// the round where it was new to it, as the products would have entered
    /// it (`Table::enter`); a narrow vector widens first where they could
    /// pass what its entries hold (`fit`). Then spends `PRODUCT` units an
    /// entry. Whether the row was taken; a stop where the budget's check
    /// stops the call.
    pub(crate) fn take_kept<M: Format>(
        &mut self,
        table: &mut Table<M>,
        u: MonoId,
        row: RowSource,
        round: u32,
        budget: &mut Budget,
    ) -> Result<bool, Stop> {
        let Some(kept) = &self.before else {
            return Ok(false);
        };
        let Some(taken) = kept.row_of(&self.previous, table, u, row) else {
            return Ok(false);
        };
        fit(&mut self.cols, self.monomials.len(), taken.len(), budget)?;
        by_width!(
            self.cols.row(taken.from, taken.to),
            |cols| for &col in cols {
                // SAFETY: the entries of a row the kept matrix holds are its
                // columns.
                let id = unsafe { kept.monomial(col.column()) };
                table.enter(id, round, &mut self.monomials, &mut self.previous)?;
            }
        );
        blocks::room_for(&self.spans, 1)?;
        self.took(taken);
        // rebuilt-reducer-time.7 design-checked -- a kept row ticks and spends what a built row ticks and spends, not a smaller spend for the copy, so that the budget's checks fall where they fall without kept rows
        budget.spend(taken.len() * PRODUCT, Site::Products)?;
        Ok(true)
    }

    /// The row of the matrix before that `row`, whose lead is `u`, a
    /// monomial of the round, takes (`Kept::row_of`), where the build holds
    /// that matrix. It reads the matrix alone.
    pub(crate) fn kept_row<M: Format>(
        &self,
        table: &Table<M>,
        u: MonoId,
        row: RowSource,
    ) -> Option<Taken> {
        self.before.as_ref()?.row_of(&self.previous, table, u, row)
    }

    /// Whether the build holds the rows of the matrix before, which `room`
    /// and the compaction drop.
    pub(crate) fn holds_before(&self) -> bool {
        self.before.is_some()
    }

    /// The writer of the marks of the rows a batch of symbolic preprocessing
    /// takes from the matrix before, where the build holds it (`Marks`).
    pub(crate) fn marks(&mut self) -> Option<Marks> {
        let kept = self.before.as_mut()?;
        Some(Marks {
            at: kept.taken.as_mut_ptr(),
            len: kept.taken.len(),
        })
    }

    /// Counts `n` rows taken from the matrix before, which a batch of
    /// symbolic preprocessing pushed with their spans and marked (`Marks`).
    pub(crate) fn took_rows(&mut self, n: usize) {
        self.kept += n;
    }

    /// Records `taken`, which `kept_row` found, as the row last pushed: its
    /// span, the kept matrix's mark of the row that took it, and the count
    /// of rows taken. The monomials of its entries are the caller's to
    /// enter.
    #[allow(
        clippy::expect_used,
        reason = "a row is found to take only in a matrix before, which no build drops between the find and the take"
    )]
    pub(crate) fn took(&mut self, taken: Taken) {
        let kept = self
            .before
            .as_mut()
            .expect("a row is found to take only in a matrix before");
        kept.taken[taken.old.index()] = RowId::at(self.rows.len() - 1);
        self.spans.push((taken.from, taken.to));
        self.kept += 1;
    }

    /// The monomials of entries `k0` to `k1` of `taken`, in order: the kept
    /// matrix's monomial at the column each entry holds, with no bounds
    /// check outside the test profile, whose debug assertions check it.
    ///
    /// # Safety
    ///
    /// `kept_row` found `taken` in this build's matrix before, which the
    /// build still holds, and k0 ≤ k1 ≤ `taken.len()`.
    #[allow(
        clippy::expect_used,
        reason = "a row is found to take only in a matrix before, which no build drops between the find and the take"
    )]
    pub(crate) unsafe fn kept_monomials(
        &self,
        taken: Taken,
        k0: usize,
        k1: usize,
    ) -> impl Iterator<Item = MonoId> + '_ {
        let kept = self
            .before
            .as_ref()
            .expect("a row is found to take only in a matrix before");
        debug_assert!(
            k0 <= k1 && k1 <= taken.len(),
            "entries {k0} to {k1} of a row of {len}",
            len = taken.len()
        );
        (taken.from + k0..taken.from + k1).map(move |i| {
            // SAFETY: entry i lies in the span of a row of the kept matrix, by
            // the caller's guarantee, and its entries are that matrix's
            // columns.
            unsafe { kept.monomial(self.cols.entry(i)) }
        })
    }

    // rebuilt-reducer-time.5 design-checked -- where a row would take the vector past the most words a matrix of the run has held plus KEPT_SLACK, 2^20 words, past RESERVE_PAST while it holds no reservation, or past its capacity while it holds one, the untaken kept rows are dropped and the vector compacted before the growth, which is then decided on the compacted length, not the kept rows held whatever the length, a slack of 2^18 or 2^22 words, the growth decided on the length with the kept rows, nor the rows dropped before a doubling below the reservation, which stays below 2 MiB and turns no huge page on, as the build without kept rows grows (log 0102-1, _Step 0_, _The memory a design may hold_; log 0102-2, _Step 6_)
    /// Drops the rows of the matrix before, where the build holds them,
    /// before a row of `need` entries that would take the vector's words
    /// past its bound, past `RESERVE_PAST` while it holds no reservation,
    /// or past its capacity while it holds one, spent as `drop_kept`
    /// spends; a stop where the budget's check stops the call.
    pub(crate) fn room(&mut self, need: usize, budget: &mut Budget) -> Result<(), Stop> {
        if self.drops(self.cols.len(), need) {
            self.drop_kept(budget)?;
        }
        Ok(())
    }

    /// Whether `room` drops the rows of the matrix before at a row of `need`
    /// entries where the vector holds `len` entries, at or past its length.
    pub(crate) fn drops(&self, len: usize, need: usize) -> bool {
        self.drop_bound().is_some_and(|bound| len + need > bound)
    }

    // symbolic-eight-threads-wall.4 design-checked -- the drop of the matrix before is one bound on the entries the column vector may reach, the most whose words stay within the kept bound and within RESERVE_PAST while the vector holds no reservation, else within its capacity, which `drops` reads and a batch's cut compares its rows' ends with, not the three tests asked of each built row's end (not measured)
    /// The most entries the column vector may reach before `room` drops the
    /// rows of the matrix before, at the vector's width and capacity now;
    /// None where the build holds no matrix before. A row ending past it
    /// drops them (`drops`).
    pub(crate) fn drop_bound(&self) -> Option<usize> {
        let kept = self.before.as_ref()?;
        let capacity = self.cols.capacity();
        let room = if capacity < RESERVATION {
            RESERVE_PAST
        } else {
            capacity
        };
        Some(self.cols.entries_in(kept.bound.min(room)))
    }

    /// The words past which the build drops the rows of the matrix before
    /// whatever the capacity (`Kept::bound`), None where it holds none.
    #[cfg(test)]
    pub(crate) fn kept_words(&self) -> Option<usize> {
        self.before.as_ref().map(|kept| kept.bound)
    }

    // rebuilt-reducer-time.6 design-checked -- the untaken kept rows are dropped and the vector compacted at the end of every build, the taken rows slid down in the order of their columns and the new rows behind them, not the dead rows left as holes from round to round, nor the rows compacted into row order, which needs a permutation of segments of unequal length
    /// Drops the rows of the matrix before and compacts the vector: the
    /// taken rows slide down in the order of their columns, a run of
    /// adjacent ones as one copy, the rows built behind the kept region
    /// follow, and the dead entries go. The matrix before's monomials stay
    /// as `before_columns`, for the numbering. Nothing where the build
    /// holds none. Spent at `Site::Kept` as it goes: a unit a kept row and
    /// a span, `RUN` at a time, and the entries slid as `slide` spends. A
    /// stop where the budget's check stops the call, the matrix then part
    /// compacted, which the stopped build drops.
    pub(crate) fn drop_kept(&mut self, budget: &mut Budget) -> Result<(), Stop> {
        let Some(kept) = self.before.take() else {
            return Ok(());
        };
        debug_assert!(self.front.is_empty(), "the compaction runs once a build");
        let mut write = 0;
        // The adjacent taken rows not yet slid.
        let mut run: Option<(usize, usize)> = None;
        for chunk in kept.order.chunks(RUN) {
            for &r in chunk {
                let new = kept.taken[r.index()];
                if new == RowId::NONE {
                    continue;
                }
                let (a, b) = kept.spans[r.index()];
                debug_assert!(
                    run.is_none_or(|(_, e)| e <= a),
                    "kept row {r} out of the order of its columns"
                );
                let start = match run {
                    Some((s, e)) if e == a => s,
                    Some((s, e)) => {
                        write = self.slide(s, e, write, budget)?;
                        a
                    }
                    None => a,
                };
                run = Some((start, b));
                self.spans[new.index()] = (write + a - start, write + b - start);
                blocks::room_for(&self.front, 1)?;
                self.front.push(new);
            }
            budget.spend(chunk.len(), Site::Kept)?;
        }
        if let Some((s, e)) = run {
            write = self.slide(s, e, write, budget)?;
        }
        let dead = kept.len - write;
        if dead > 0 {
            self.slide(kept.len, self.cols.len(), write, budget)?;
            for chunk in self.spans.chunks_mut(RUN) {
                for span in chunk.iter_mut() {
                    if span.0 >= kept.len {
                        span.0 -= dead;
                        span.1 -= dead;
                    }
                }
                budget.spend(chunk.len(), Site::Kept)?;
            }
            self.cols.truncate(self.cols.len() - dead);
        }
        debug_assert!(
            self.spans
                .iter()
                .all(|&(a, b)| a <= b && b <= self.cols.len()),
            "a span past the vector"
        );
        debug_assert_eq!(
            self.spans.iter().map(|&(a, b)| b - a).sum::<usize>(),
            self.cols.len(),
            "the spans' lengths and the vector's"
        );
        self.before_columns = kept.monomials;
        Ok(())
    }

    /// Slides `cols[s..e]` down to `write`, at or below s: the end of the
    /// slid run. The entries move `RUN` at a time from the first on, each
    /// piece's place below its source and below every later piece's, a
    /// unit an entry spent at `Site::Kept` after each piece; a stop where
    /// the budget's check stops the call, the run then part slid.
    fn slide(
        &mut self,
        s: usize,
        e: usize,
        write: usize,
        budget: &mut Budget,
    ) -> Result<usize, Stop> {
        debug_assert!(write <= s, "a slide up, from {s} to {write}");
        if write < s {
            for from in (s..e).step_by(RUN) {
                let to = (from + RUN).min(e);
                self.cols.copy_within(from..to, write + (from - s));
                budget.spend(to - from, Site::Kept)?;
            }
        }
        Ok(write + (e - s))
    }
}

// column-index-peak.10 design-checked -- the bounds RESERVE_PAST, RESERVATION, and KEPT_SLACK, and the most a matrix of the run has held, count the column vector's words of 4 bytes, not its entries of either width, so that a narrow vector reserves and drops its kept rows at the bytes a wide one does (not measured)
// matrix-slack.2 tuned-checked -- a matrix's columns take a reservation once they would pass 2^18 words, not before every matrix's first row, nor past 2^16 or 2^20 words (log 0041-1)
/// The words past which a matrix's column vector takes a reservation:
/// 2^18, 1 MiB.
pub(crate) const RESERVE_PAST: usize = 1 << 18;

// matrix-slack.3 design-checked -- a reservation holds 2^23 words, 32 MiB, which glibc's malloc maps outside its heap where its free memory cannot serve it, whatever its dynamic threshold, not a smaller one it may serve from its heap (not measured)
/// The words a reservation holds: 2^23, 32 MiB.
pub(crate) const RESERVATION: usize = 1 << 23;

/// The words the column vector may hold past the most a matrix of the run
/// has held while it holds rows of the matrix before: 2^20, 4 MiB
/// (rebuilt-reducer-time.5, `Matrix::room`).
pub(crate) const KEPT_SLACK: usize = 1 << 20;

#[cfg(test)]
thread_local! {
    // rebuilt-reducer-time.13 design-checked -- in the test profile a thread-local bound stands in for KEPT_SLACK and another turns the keeping off, so that the test code compares a call with kept rows against the same call without, not a parameter of the call nor the slack alone lowered
    /// The test profile's slack on this thread, where Some; None leaves
    /// `KEPT_SLACK`.
    pub(crate) static KEPT_BOUND: Cell<Option<usize>> = const { Cell::new(None) };
    /// Whether the builds on this thread take no row of the matrix before:
    /// `Buffers::take_last` then gives the column vector alone.
    pub(crate) static KEPT_OFF: Cell<bool> = const { Cell::new(false) };
    // short-row-reduce-time.7 design-checked -- in the test profile a thread-local forced mode stands in for the probe's decision in every no-band round of BLOCK + PROBE rows to reduce or more that takes no blocks at once, not a parameter of the call nor the probe's constants lowered
    /// The test profile's mode on this thread, where Some: what every
    /// round of `BLOCK + PROBE` rows to reduce or more whose matrix takes
    /// no bands and that takes no blocks at once (`Reducer::at_once_round`)
    /// reduces the rows after its first block in, in place of the
    /// probe, the run's decision, and the blocks' mode of a round whose
    /// blocks fan out (`forced_mode`, `reduce`).
    pub(crate) static MODE_FORCED: Cell<Option<RoundMode>> = const { Cell::new(None) };
    // column-index-peak.15 design-checked -- in the test profile a thread-local bound stands in for NARROW_COLUMNS, Some(0) building every matrix wide, so that the test code compares a call with narrow matrices against the same call wide and widens builds at small rounds, not a parameter of the call nor the constant lowered (not measured)
    /// The test profile's bound on this thread, where Some: the round's
    /// monomials a narrow build may hold, in place of `NARROW_COLUMNS`.
    pub(crate) static NARROW_BOUND: Cell<Option<usize>> = const { Cell::new(None) };
    // gf2-forced-zeros-time.15 design-checked -- in the test profile a thread-local stands in for the rule on the rows' entries, and another for the echelon's cap, so that the test code takes the sketches on small systems and fills the echelon, not parameters of the call nor the constants lowered (not measured)
    /// The test profile's choice on this thread, where Some: whether a
    /// plain round over a field that packs, whose run may rule rows zero,
    /// takes the sketches, in place of `SKETCH_ROW_ENTRIES` (`sketches`).
    pub(crate) static SKETCH_FORCED: Cell<Option<bool>> = const { Cell::new(None) };
    /// The test profile's cap on this thread, where Some: the residues the
    /// echelon holds before the sketch is drawn again, in place of
    /// `SKETCH_ECHELON`.
    pub(crate) static ECHELON_FORCED: Cell<Option<usize>> = const { Cell::new(None) };
    // backsub-eight-threads.11 design-checked -- in the test profile a thread-local switch spreads every back-substitution on more than one thread that may spread, whatever its made rows and its rows that need it, as FANOUT_FORCED fans out the blocks, not BACK_ROWS lowered nor a parameter of the call (not measured)
    // final-inter-threads.9 design-checked -- in the test profile BACK_FORCED makes the last inter-reduction on more than one thread run its batches whatever its rows, as it does the back-substitution, not a switch of its own (not measured)
    /// Whether every round's back-substitution, and every last
    /// inter-reduction, on this thread that may run in batches over the
    /// call's crew does, whatever its made rows and its rows that need it
    /// (`back_spreads`).
    pub(crate) static BACK_FORCED: Cell<bool> = const { Cell::new(false) };
    // blocks-at-once-threads.15 design-checked -- in the test profile the thread-local AT_ONCE_FORCED makes every plain round that may take blocks at once take them, whatever its rows, and FANOUT_FORCED alone fans a round's blocks out in the batches of one block, whatever its rows, not the bound lowered in the test profile nor a parameter of the call, as the earlier items' test code fans small systems' blocks out under FANOUT_FORCED and asserts the batches of one block (not measured)
    /// Whether every plain round on this thread that may take blocks at once
    /// takes them, whatever its rows (`takes_at_once`).
    pub(crate) static AT_ONCE_FORCED: Cell<bool> = const { Cell::new(false) };
}

/// The slack past the most words a matrix of the run has held:
/// `KEPT_SLACK`, or in the test profile what `KEPT_BOUND` holds.
fn kept_slack() -> usize {
    #[cfg(test)]
    if let Some(bound) = KEPT_BOUND.get() {
        return bound;
    }
    KEPT_SLACK
}

/// The round's monomials a narrow build may hold: `NARROW_COLUMNS`, or in
/// the test profile what `NARROW_BOUND` holds.
pub(crate) fn narrow_bound() -> usize {
    #[cfg(test)]
    if let Some(bound) = NARROW_BOUND.get() {
        return bound;
    }
    NARROW_COLUMNS
}

// column-index-peak.7 design-checked -- the bound is checked before each row, the round's monomials plus the row's terms against it, not at each product new to the round, which would stand in the products' loop and stop and resume it mid-row (not measured)
/// Widens `cols`, a build's column vector, where it is narrow and the
/// round's `columns` monomials and `terms` more, the most a row of `terms`
/// entries enters, would pass the monomials a narrow build may hold
/// (`narrow_bound`): every column the numbering gives a narrow matrix then
/// lies below them. The widening spends a unit an entry at
/// `Site::Products` after each `RUN` entries; a stop where the budget's
/// check stops the call.
pub(crate) fn fit(
    cols: &mut Columns,
    columns: usize,
    terms: usize,
    budget: &mut Budget,
) -> Result<(), Stop> {
    if cols.is_narrow() && columns + terms > narrow_bound() {
        cols.widen(RUN, |entries| budget.spend(entries, Site::Products))?;
    }
    Ok(())
}

/// `n` copies of `value`, filled `RUN` at a time, a unit each spent at
/// `site` after each chunk; a stop where the budget's check stops the call.
pub(crate) fn filled<T: Copy>(
    n: usize,
    value: T,
    budget: &mut Budget,
    site: Site,
) -> Result<Vec<T>, Stop> {
    blocks::room_of::<T>(n)?;
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        let filled = RUN.min(n - v.len());
        v.resize(v.len() + filled, value);
        budget.spend(filled, site)?;
    }
    Ok(v)
}

/// Makes room for `need` more columns: where `cols` would pass
/// `RESERVE_PAST` words and holds less than `RESERVATION` words of
/// capacity, reserves `RESERVATION` words, or the words of `cols.len() +
/// need` entries where those are more. Else it leaves `cols` as it is, and
/// `Table::row_products`, which reserves room for each row, grows it by
/// doubling. A stop where `blocks::room` refuses the reservation.
pub(crate) fn make_room(cols: &mut Columns, need: usize) -> Result<(), Stop> {
    make_room_at(cols, cols.len(), need)
}

/// `make_room` where `cols` holds `len` entries, at or past its length: the
/// room a batch of symbolic preprocessing makes at a row whose entries
/// before it are not yet written (symbolic-threads.13).
pub(crate) fn make_room_at(cols: &mut Columns, len: usize, need: usize) -> Result<(), Stop> {
    debug_assert!(
        len >= cols.len(),
        "a length of {len} entries below the vector's {held}",
        held = cols.len()
    );
    let words = cols.words_for(len + need);
    if cols.capacity() < RESERVATION && words > RESERVE_PAST {
        cols.reserve_exact(RESERVATION.max(words) - cols.words().len())?;
    }
    Ok(())
}

// symbolic-eight-threads-wall.5 design-checked -- a batch's room is made at the points where the loop's room changes the capacity alone, the reservation at the first built row past RESERVE_PAST words while the capacity lies below RESERVATION and the growth at each first target past the capacity, each found by binary search over the rows' ends, not the room made row by row, nor the batch's end reserved once, which leaves another capacity where the end passes twice the capacity (not measured)
/// The room the loop makes over the rows of a batch's `n` events, made at
/// the points where it changes the capacity alone. Event i's row holds the
/// entries from `end(i − 1)` to `end(i)`, `end(−1)` being `start`, the ends
/// do not decrease, and an event of no entry builds no row and makes no
/// room. The loop makes a built row's room by `make_room_at`, then by
/// `reserve_to` at every `RUN` entries past its start and at its end, and
/// each takes effect only past a bound: the reservation at the first row
/// whose end passes `RESERVE_PAST` words while the capacity lies below
/// `RESERVATION`, and the growth at the first target past the capacity.
/// The replay makes the earlier of the two, the reservation where both
/// fall in one row, each found by binary search over the ends, until
/// neither is left. `start` lies at or past the vector's length, and its
/// entries fit the capacity. A stop where `blocks::room` refuses a growth.
pub(crate) fn replay_room(
    cols: &mut Columns,
    start: usize,
    n: usize,
    end: impl Fn(usize) -> usize,
) -> Result<(), Stop> {
    debug_assert!(
        start >= cols.len() && cols.words_for(start) <= cols.capacity(),
        "a batch from entry {start}, the vector's {len} entries in {capacity} words of room",
        len = cols.len(),
        capacity = cols.capacity()
    );
    let row_start = |i: usize| if i == 0 { start } else { end(i - 1) };
    // A row of entries ends past `start`, so the first end past both
    // `start` and the bound closes the first row of entries past the bound.
    let reserve_past = cols.entries_in(RESERVE_PAST).max(start);
    loop {
        // The first end past the capacity closes a row of entries, as
        // `start` lies within the capacity.
        let capacity = cols.entries_in(cols.capacity());
        let grown = least(n, |i| end(i) > capacity);
        let reserved = if cols.capacity() < RESERVATION {
            least(n, |i| end(i) > reserve_past)
        } else {
            n
        };
        if reserved < n && reserved <= grown {
            let at = row_start(reserved);
            make_room_at(cols, at, end(reserved) - at)?;
        } else if grown < n {
            let at = row_start(grown);
            let target = at + ((capacity - at) / RUN + 1) * RUN;
            cols.reserve_to(target.min(end(grown)))?;
        } else {
            return Ok(());
        }
    }
}

/// The least i below n where `past(i)` holds, else n, by binary search:
/// `past` fails below some i and holds from it on.
fn least(n: usize, past: impl Fn(usize) -> bool) -> usize {
    let (mut lo, mut hi) = (0, n);
    while lo < hi {
        let mid = usize::midpoint(lo, hi);
        if past(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

// matrix-stop-latency.5 design-checked -- symbolic preprocessing spends 16 units a product, every row it multiplies, the given rows included, not ticks per reducer row alone nor 8 units a product (log 0055-2, 0056-1)
/// Units of work per product of symbolic preprocessing.
pub(crate) const PRODUCT: usize = 16;

// call-stop-latency.72 design-checked -- a reducer the search finds spends FORMED, 3 · PROBE, units for its multiplier's quotient, its signature's product, and their comparison with the largest, before the tests that may reject it, not the tick of the row it adds alone, which a reducer rejected never reaches (log 0138-8)
/// Units of work of a reducer the signature run's build finds: its
/// multiplier's quotient, its signature's product, and their comparison
/// with the largest reductant signature, each a random access into the
/// table.
pub(crate) const FORMED: usize = 3 * crate::budget::PROBE;

// round-memory-time.4 cited-checked: martani-2012 §3.9, attributes it to Lachartre 2008 [1] -- the original implementation reserves a big memory chunk at the start of the program and performs all the computations inside it, which eliminates the dynamic allocations and deallocations; monagan-2007 §2.2, independently -- the merge buffers are reused in the next call rather than freed each time
// round-memory-time.6 cited-checked: monagan-2007 §2.2 -- to further amortize the cost of memory allocation, the merge buffers p and p' are reused in the next call to an algorithm rather than freed each time
// round-memory-time.8 design-checked -- the buffers are an object the run owns and passes to its builds and reductions, not pools of the thread (log 0051-1)
// round-memory-time.12 cited-checked: monagan-2007 §2.2 -- the merge buffers p and p' grow dynamically and are reused in the next call to an algorithm rather than freed each time
/// The buffers the matrices of one run take in turn: the run's last
/// matrix, whose column vector the next matrix's rows fill and whose
/// reducer rows the next build may take, the dense row of the reductions,
/// the two work vectors a reduction builds a row in, the band of the
/// reductions that take bands with its rows' work vectors, the lanes of
/// the reductions whose blocks fan out, and the board of those whose blocks
/// the call's threads reduce at once. Each holds what the matrix before
/// left, or nothing.
pub(crate) struct Buffers<F: Field> {
    // rebuilt-reducer-time.8 design-checked -- the buffers keep the last matrix whole, its rows, spans, and monomials beside its column vector, for the next build, dropped when that build ends, not the column vector alone (round-memory-time.10, which gives way)
    /// The run's last matrix, whole, for the next build (`take_last`);
    /// None where the run has no matrix yet, or a build took it.
    last: Option<Matrix>,
    /// The most words a matrix of the run has held.
    high: usize,
    /// The dense row of the last reduction.
    dense: Vec<F::Acc>,
    /// A row's columns and coefficients while it is built.
    row_cols: Vec<MonoId>,
    row_coefs: Vec<F::Coef>,
    // row-traffic-time.10 cited-checked: monagan-2007 §2.2 -- to further amortize the cost of memory allocation the merge buffers are reused in the next call rather than freed each time
    /// The band's dense rows of the last reduction that took a band.
    band: Vec<[F::Acc; BAND]>,
    // row-traffic-time.11 design-checked -- a band row's result is built in a pair of work vectors of its own, BAND pairs from the buffers, and copied at its length, not a band row's vectors made empty and grown by push (log 0060-2)
    /// The band rows' columns and coefficients while they are built, a
    /// pair per band row.
    band_cols: [Vec<MonoId>; BAND],
    band_coefs: [Vec<F::Coef>; BAND],
    // unshared-reduce-threads.13 cited-checked: monagan-2007 §2.2 -- to further amortize the cost of memory allocation the merge buffers are reused in the next call rather than freed each time
    /// The lanes of the last reduction whose blocks fanned out.
    fanout: Lanes<F>,
    /// The board of the last reduction whose blocks the call's threads
    /// reduced at once.
    board: Board<F>,
    /// The scan of the reducers made from the buffers (`Reducer::new`).
    #[cfg(test)]
    pub(crate) scan: Scan,
    /// Whether the back-substitution and the inter-reduction of the
    /// reducers made from the buffers may take bands
    /// (`Reducer::bands_in_echelon`).
    #[cfg(test)]
    pub(crate) bands: bool,
}

impl<F: Field> Buffers<F> {
    /// Buffers that hold nothing.
    pub(crate) fn new() -> Buffers<F> {
        Buffers {
            last: None,
            high: 0,
            dense: Vec::new(),
            row_cols: Vec::new(),
            row_coefs: Vec::new(),
            band: Vec::new(),
            band_cols: Default::default(),
            band_coefs: Default::default(),
            fanout: Lanes::new(),
            board: Board::new(),
            #[cfg(test)]
            scan: Scan::Chosen,
            #[cfg(test)]
            bands: true,
        }
    }

    /// The column vector for the next matrix: empty, its capacity the one
    /// of the vector kept last, or none. The rest of the last matrix drops.
    pub(crate) fn take_cols(&mut self) -> Columns {
        let mut cols = self
            .last
            .take()
            .map_or_else(Columns::new, Matrix::into_cols);
        cols.clear();
        cols
    }

    /// The column vector for the next matrix with the last matrix's rows at
    /// its front, and what the build holds of that matrix (`Kept`); the
    /// vector cleared and nothing where no matrix is kept, where the kept
    /// matrix has no reducer row, or, in the test profile, under
    /// `KEPT_OFF`. Spent as `Matrix::into_kept` spends; a stop where the
    /// budget's check stops the call.
    pub(crate) fn take_last(
        &mut self,
        budget: &mut Budget,
    ) -> Result<(Columns, Option<Kept>), Stop> {
        #[cfg(test)]
        if KEPT_OFF.get() {
            return Ok((self.take_cols(), None));
        }
        let bound = self.high + kept_slack();
        match self.last.take() {
            Some(matrix) => matrix.into_kept(bound, budget),
            None => Ok((Columns::new(), None)),
        }
    }

    /// Every monomial id the kept matrix holds to `f` (`Matrix::ids_mut`),
    /// nothing where none is kept, spent at `site` as `Matrix::ids_mut`
    /// spends. The other buffers are scratch of a build or a reduction and
    /// hold no monomial between two.
    pub(crate) fn ids_mut(
        &mut self,
        f: impl FnMut(&mut MonoId),
        budget: &mut Budget,
        site: Site,
    ) -> Result<(), Stop> {
        match &mut self.last {
            Some(m) => m.ids_mut(f, budget, site),
            None => Ok(()),
        }
    }

    /// Keeps `matrix`, the run's last, for the next matrix, in place of the
    /// one held.
    pub(crate) fn keep(&mut self, matrix: Matrix) {
        self.high = self.high.max(matrix.words());
        self.last = Some(matrix);
    }

    // linear-tail-time.7 design-checked -- the kept matrix is dropped where the plain run inter-reduces G_min between two rounds, not kept, as the inter-reduction's build writes the table's column slots, through which the next build finds a kept row (rebuilt-reducer-time.3), and a changed member's kept rows no longer match it; kept, the first probe and the plan's first code panicked at the columns' check (log 0166-1, 0166-2)
    /// Drops the kept matrix, whose column slots a build between two rounds
    /// overwrites (`f4::tails`): the next build takes no row of a matrix
    /// before.
    pub(crate) fn forget(&mut self) {
        self.last = None;
    }

    /// Buffers that hold the column vector `cols` alone, cleared, as a run's
    /// hold after a matrix with no reducer row. The next build sets its
    /// width (`Matrix::new`).
    #[cfg(test)]
    pub(crate) fn of_cols(mut cols: Columns) -> Buffers<F> {
        cols.clear();
        let mut bufs = Buffers::new();
        bufs.last = Some(Matrix::new(Vec::new(), cols, None));
        bufs
    }

    /// Gives back every buffer: each holds nothing and no capacity.
    pub(crate) fn release(&mut self) {
        *self = Buffers::new();
    }

    /// The capacities of the column vector, in words, the dense row, and
    /// the two work vectors, in that order.
    #[cfg(test)]
    pub(crate) fn capacities(&self) -> [usize; 4] {
        [
            self.last.as_ref().map_or(0, Matrix::capacity),
            self.dense.capacity(),
            self.row_cols.capacity(),
            self.row_coefs.capacity(),
        ]
    }

    /// Fills the dense row with `len` copies of `value`: a dense row no
    /// reduction leaves, which the next must not trust to be zero
    /// (round-memory-time.5).
    #[cfg(test)]
    pub(crate) fn soil(&mut self, len: usize, value: F::Acc) {
        self.dense.clear();
        self.dense.resize(len, value);
    }

    /// The capacities of the band, in elements, and of the band rows' work
    /// vectors, the columns' summed and the coefficients' summed.
    #[cfg(test)]
    pub(crate) fn band_capacities(&self) -> [usize; 3] {
        [
            self.band.capacity(),
            self.band_cols.iter().map(Vec::capacity).sum(),
            self.band_coefs.iter().map(Vec::capacity).sum(),
        ]
    }

    /// Fills the band with `len` elements of `value` in every band row: a
    /// band no reduction leaves, which the next must not trust to be zero
    /// (row-traffic-time.10).
    #[cfg(test)]
    pub(crate) fn soil_band(&mut self, len: usize, value: F::Acc) {
        self.band.clear();
        self.band.resize(len, [value; BAND]);
    }
}

/// Enters the leading monomials of `m`'s given rows into the round
/// `round`, which a build that searches its divisors in `G_min` takes as
/// done from the start: no divisor search takes them. Each lead is formed
/// in the table and spends `PRODUCT` units, `RUN` rows at a time; the limit
/// a product reaches, or a stop where the budget's check stops the call.
pub(crate) fn enter_leads<F: Field, M: Format, D: Module>(
    table: &mut Table<M>,
    basis: &Basis<F, D>,
    round: u32,
    m: &mut Matrix,
    budget: &mut Budget,
) -> Result<(), Halt> {
    for start in (0..m.given).step_by(RUN) {
        let end = (start + RUN).min(m.given);
        for r in start..end {
            let row = m.rows[r];
            let lead = table.mul(row.multiplier, basis.lead(row.element), budget)?;
            table.enter(lead, round, &mut m.monomials, &mut m.previous)?;
        }
        budget.spend((end - start) * PRODUCT, Site::Products)?;
    }
    Ok(())
}

// trace-replay.1 cited-checked: berthomieu-2021 §4.3, via berthomieu-2022a §3.4 (3) -- the matrices are generated from the trace's polynomials, with no need of handling critical pairs or symbolic preprocessing
/// Builds the matrix of the table's next round (`Table::open`) from the
/// rows `rows` alone: their
/// monomials as columns, and no symbolic preprocessing. Each row ticks the
/// budget and spends its products, and the columns spend their sort and
/// mapping (`multiply`, `columns`). Overflow where a product passes the
/// format, a stop where the budget's check stops the call. The rows'
/// columns fill the column vector of `bufs`, cleared first
/// (`Buffers::take_cols`).
// rebuilt-reducer-time.11 design-checked -- the replays' builds and the inter-reduction's take no row of the matrix before, not the replays' rows kept too
// symbolic-threads.19 design-checked -- the replays' builds stay on one thread, as the replays run T at a time over ℚ already and a job's budget holds no crew, not the replays' products spread over the crew (not measured)
pub(crate) fn build_rows<F: Field, M: Format, O: Order<M>, D: Module>(
    table: &mut Table<M>,
    basis: &Basis<F, D>,
    order: &O,
    rows: Vec<RowSource>,
    bufs: &mut Buffers<F>,
    budget: &mut Budget,
) -> Result<Matrix, Halt> {
    let round = table.open()?;
    let mut m = Matrix::new(rows, bufs.take_cols(), None);
    // No divisor search takes the monomials new to the round.
    for r in 0..m.given {
        budget.tick(Site::Products)?;
        let row = m.rows[r];
        multiply(table, basis, row, round, &mut m, budget)?;
    }
    columns(table, order, &mut m, budget)?;
    Ok(m)
}

/// Numbers the columns: the round's monomials in decreasing order. The
/// rows' local columns become their columns, each below the matrix's
/// width, or the call panics. Where the build held the matrix before
/// (`before_columns`), in a keyed order its columns among the round's
/// monomials come in its order and the others sorted, merged
/// (`merge_columns`), and the taken rows' entries, that matrix's columns,
/// map through the merge's table; in an order without keys every monomial
/// is sorted and a taken row's entry maps through the matrix before's
/// monomial at it. The sort spends what `sort_decreasing` spends, the
/// merge what `merge_columns` spends, the permutation `2 · budget::PROBE` units a
/// monomial, its slot read and written and its local column's written,
/// and the mapping a unit an entry, each after every `RUN`; a stop where
/// the budget's check stops the call. On a budget of more than one thread
/// the keyed sort spreads over the call's crew where it holds `SORT_MIN`
/// keys, and the mapping where the column vector holds `MAP_MIN` entries
/// (`sort::keyed_decreasing`, `map_entries`), at the same units;
/// `Halt::Threads` where the system refuses the crew a helper.
/// Size where the rows are more than a u32 id numbers: every row of the
/// matrix is in, and a row's index is narrowed from here on. The call
/// report's step ends its stage `Symbolic` as the numbering starts and
/// `Encode` as it ends.
// columns-eight-threads.1 cited-checked: gokavarapu-2026 §13.3 -- symbolic preprocessing as a bulk pipeline whose passes the parallel machine runs: the dictionary's keys sorted, and the rows' keys mapped to the dictionary's indices by a join partitioned for load balance
// columns-eight-threads.12 design-checked -- the merge with the old columns, the compaction of the new monomials, the permutation, and the ids' write-back stay on the call's thread, not each over the crew, as probe W3 put them at a small share of the call beside the sort and the map (log 0196-1)
pub(crate) fn columns<M: Format, O: Order<M>>(
    table: &mut Table<M>,
    order: &O,
    m: &mut Matrix,
    budget: &mut Budget,
) -> Result<(), Halt> {
    narrow::id(m.rows.len())?;
    budget.mark(Stage::Symbolic);
    let before = mem::take(&mut m.before_columns);
    let previous = mem::take(&mut m.previous);
    debug_assert_eq!(
        previous.len(),
        m.monomials.len(),
        "a column slot before per round monomial"
    );
    // The taken rows' entries, at the vector's front (sort-share-time.1).
    let taken_end = m.front.last().map_or(0, |r| m.spans[r.index()].1);
    debug_assert!(
        taken_end <= m.cols.len() && (!before.is_empty() || taken_end == 0),
        "taken rows to {taken_end} of {len} entries, the matrix before's {width} columns held",
        len = m.cols.len(),
        width = before.len()
    );
    // columns-eight-threads.15 design-checked -- the numbering takes the budget's crew, spawned at its first use, only where a step may spread, not the crew taken at every numbering of a budget of more than one thread, so that a call of small rounds spawns no crew for its numberings (not measured)
    // The keyed sort holds the round's monomials, or the new ones of them
    // where the merge runs, so a round of fewer takes no spread sort.
    let may_spread = (O::KEYED && tasks::reaches(m.monomials.len(), SORT_MIN))
        || tasks::reaches(m.cols.len(), MAP_MIN);
    let crew = if budget.threads().get() > 1 && may_spread {
        Some(budget.crew()?)
    } else {
        None
    };
    let over = crew.as_deref();
    // sort-share-time.7 design-checked -- the merge runs in keyed orders, and in an order without keys the columns are sorted as without the matrix before, not a merge by the order's comparison in every order, which would take up the unkeyed sort's runs and the budget's checks in them (matrix-stop-latency.6)
    let old_to_new = if O::KEYED && !before.is_empty() {
        Some(merge_columns(
            table,
            order,
            &mut m.monomials,
            &previous,
            &before,
            over,
            budget,
        )?)
    } else {
        sort_decreasing(table, order, &mut m.monomials, over, budget, Site::Columns)?;
        None
    };
    // column-index-peak.3 design-checked -- the build gives each monomial new to the round its local column, the count of the round's monomials before it in the order met, and writes that for every product, which the numbering maps to the sorted columns through a permutation, not the monomial id written and mapped through the table's column slot (monagan-2015 §2.1), the columns narrowed after the numbering (session 0113-1), nor the rows encoded after symbolic preprocessing by a second multiplication (pearce-2026 §2.1) (not measured)
    // column-index-peak.17 design-checked -- the permutation from local to sorted columns is written into the vector of the column slots before, which the merge has read, not into a vector of its own, 4 bytes a column more at the numbering (not measured)
    // Per local column, read from the monomial's slot, its column.
    // call-stop-latency.15 design-checked -- the pair rows, the columns' permutation and merge, the kept matrix's moves, the decode loops, the entering sort, the sugars, the monic inputs, and push_min spend per element, term, or entry visited, as they go, not unspent between the round's spends (not measured)
    let mut perm = previous;
    for (k, chunk) in m.monomials.chunks(RUN).enumerate() {
        for (j, &u) in chunk.iter().enumerate() {
            let c = MonoId::at(k * RUN + j);
            perm[table.column(u).index()] = c;
            table.set_column(u, c);
        }
        budget.spend(chunk.len() * 2 * crate::budget::PROBE, Site::Columns)?;
    }
    let table: &Table<M> = table;
    let remap = Remap {
        taken_end,
        old_to_new: old_to_new.as_deref(),
        before: &before,
        perm: &perm,
        table,
    };
    let most = by_width!(mut m.cols.entries_mut(), |cols| {
        map_entries(cols, &remap, over, budget)
    })?;
    // reduction-time.4 design-checked -- every column is asserted below the matrix's width once per matrix, where it is built, not trusted by construction alone; the row operations write the dense row unchecked (not measured)
    // It holds: an id joined `m.monomials` where it was new to the round, and
    // the table opens each matrix's round (`Table::open`). A built row's
    // entry is a local column, which `perm` maps below the width. A taken
    // row's entry is a column of the matrix before that the
    // round's monomials hold, which the merge numbered; one the merge did
    // not maps to `MonoId::NONE`, past every width. A narrow build widens
    // before a row that could take the round's monomials past what its
    // entries hold (`fit`).
    assert!(
        m.cols.is_empty() || (most < m.monomials.len() && m.cols.holds(most)),
        "column {most} past the matrix's {len} columns or its {bytes}-byte entries",
        len = m.monomials.len(),
        bytes = m.cols.entry_bytes()
    );
    budget.mark(Stage::Encode);
    Ok(())
}

/// What the numbering maps a matrix's entries through to the round's
/// columns (`columns`): the taken rows' entries, the column vector's first
/// `taken_end`, columns of the matrix before, through `old_to_new` where the
/// merge numbered them and else through the column of the matrix before's
/// monomial at each, `before` (sort-share-time.1); the built rows' entries,
/// local columns, through `perm`.
struct Remap<'a, M: Format> {
    taken_end: usize,
    old_to_new: Option<&'a [MonoId]>,
    before: &'a [MonoId],
    perm: &'a [MonoId],
    table: &'a Table<M>,
}

// columns-eight-threads.16 design-checked -- the map's functions, Remap::rows and map_columns, take a Spend in place of the budget, so that a helper's piece of a spread map runs the code of one thread on its Units, not copies of them for the helpers' pieces (not measured)
impl<M: Format> Remap<'_, M> {
    /// Maps `cols`, the column vector's entries from entry `first` on, at
    /// its width, spending on `spend`: those before `taken_end` as the taken
    /// rows', the rest as the built rows'. The largest column written, as
    /// `map_columns` gives it; a stop where the spend stops the call.
    fn rows<I: Column, S: Spend>(
        &self,
        cols: &mut [I],
        first: usize,
        spend: &mut S,
    ) -> Result<usize, Stop> {
        let &Remap {
            taken_end,
            old_to_new,
            before,
            perm,
            table,
        } = self;
        let (taken, built) = cols.split_at_mut(taken_end.saturating_sub(first).min(cols.len()));
        let most = match old_to_new {
            Some(old_to_new) => map_columns(
                taken,
                |c| {
                    debug_assert!(
                        c < old_to_new.len(),
                        "column {c} past the matrix before's {width}",
                        width = old_to_new.len()
                    );
                    // SAFETY: a taken row's entry is a column of the matrix
                    // before, below its width, which that matrix's `columns`
                    // asserted, and `old_to_new` holds an entry per column of
                    // it.
                    let new = unsafe { *old_to_new.get_unchecked(c) };
                    debug_assert!(
                        new != MonoId::NONE,
                        "column {c} of the matrix before, an entry of a taken row, is no column of the round"
                    );
                    new.index()
                },
                spend,
            )?,
            None => map_columns(taken, |c| table.column(before[c]).index(), spend)?,
        };
        // column-index-peak.18 design-checked -- a built row's local column is read from the permutation unchecked, not with a bounds check per entry, which slowed the numbering markedly, nor read by `get` with a column past it mapped to `MonoId::NONE`, no faster (log 0115-3)
        Ok(most.max(map_columns(
            built,
            |c| {
                debug_assert!(
                    c < perm.len(),
                    "local column {c} past the round's {len} monomials",
                    len = perm.len()
                );
                // SAFETY: a built row's entry is the column slot of a monomial
                // that bears the round's stamp, which only its entry into this
                // build gave it, as the table opened the round for this build
                // (`Table::open`): its local column, below the round's
                // monomials, the length of `perm`.
                unsafe { perm.get_unchecked(c) }.index()
            },
            spend,
        )?))
    }
}

// columns-eight-threads.11 tuned-checked -- a map of the entries given the crew spreads where the column vector holds MAP_MIN, 2^16, entries, not 2^18 or 2^20 nor every map on more than one thread, as a task's hand-off costs microseconds that a small map does not earn back: on eight threads 2^16 led both larger bounds over GF(65521) and ran within their noise over GF(2) and ℚ (log 0196-1, 0196-4)
/// Entries of the column vector from which the numbering's map given the
/// call's crew spreads over it (`map_entries`).
pub(crate) const MAP_MIN: usize = 1 << 16;

// columns-eight-threads.10 design-checked -- the map runs over the crew in pieces of MAP_PIECE, 2^13, entries of the column vector, a piece across taken_end mapping its two parts, the largest column kept by a fetch_max, not pieces at row bounds nor the vector cut at taken_end into two tasks, as the map reads each entry alone and a piece of 2^13 entries takes a few microseconds (not measured)
/// Entries a piece of a spread map holds (`map_entries`).
const MAP_PIECE: usize = 1 << 13;

/// Maps the entries of `cols`, a matrix's column vector at its width,
/// through `remap` to the round's columns, a unit an entry: on the calling
/// thread, or over `over`, the call's crew, where it is given and the
/// entries reach `MAP_MIN`, in pieces of `MAP_PIECE` (`Entries`), each
/// helper's units spent after the task (`tasks::run`). The largest column
/// written, 0 where `cols` is empty; a stop where the budget's check stops
/// the call.
fn map_entries<I: Column, M: Format>(
    cols: &mut [I],
    remap: &Remap<'_, M>,
    over: Option<&Crew>,
    budget: &mut Budget,
) -> Result<usize, Stop> {
    let Some(crew) = over.filter(|_| tasks::reaches(cols.len(), MAP_MIN)) else {
        return remap.rows(cols, 0, budget);
    };
    let size = tasks::piece(MAP_PIECE);
    blocks::room_of::<Mutex<&mut [I]>>(cols.len().div_ceil(size))?;
    let entries = Entries {
        remap,
        size,
        pieces: cols.chunks_mut(size).map(Mutex::new).collect(),
        most: AtomicUsize::new(0),
    };
    tasks::run(&entries, crew, Site::Columns, budget)?;
    Ok(entries.most.into_inner())
}

/// The map's task over the crew: piece k maps the column vector's entries
/// from k·`size` on through `remap`, and keeps the largest column it wrote
/// in `most`.
struct Entries<'a, I, M: Format> {
    remap: &'a Remap<'a, M>,
    size: usize,
    pieces: Vec<Mutex<&'a mut [I]>>,
    most: AtomicUsize,
}

impl<I: Column, M: Format> Work for Entries<'_, I, M> {
    fn count(&self) -> usize {
        self.pieces.len()
    }

    fn run<S: Spend>(&self, k: usize, spend: &mut S) -> Result<(), Stop> {
        let mut piece = lock(&self.pieces[k]);
        let most = self.remap.rows(&mut piece, k * self.size, spend)?;
        self.most.fetch_max(most, atomic::Ordering::Relaxed);
        Ok(())
    }
}

// column-index-peak.21 design-checked -- the numbering's map keeps the largest column it gives before the column is narrowed to the entry's width, not the largest entry written, which a narrow entry would cut below the width's check (not measured)
/// Maps every entry of `cols` through `column`, which takes and gives a
/// column as an index, and spends a unit an entry on `spend` after every
/// `RUN` entries: the largest column `column` gave, 0 where `cols` is
/// empty. A stop where the spend stops the call. Not inlined, so that the
/// pass compiles the same whatever its caller holds: inlined into
/// `columns`, one build of it took a fifth more instructions an entry than
/// another of the same source (log 0105-3, _Step 6_).
#[inline(never)]
fn map_columns<I: Column, S: Spend>(
    cols: &mut [I],
    column: impl Fn(usize) -> usize,
    spend: &mut S,
) -> Result<usize, Stop> {
    let mut most = 0;
    for chunk in cols.chunks_mut(RUN) {
        for c in chunk.iter_mut() {
            let new = column(c.column());
            most = most.max(new);
            *c = I::of(new);
        }
        spend.spend(chunk.len(), Site::Columns)?;
    }
    Ok(most)
}

// sort-share-time.2 practice-checked: merge of sorted sequences -- the round's columns that were the matrix before's are taken in its order, which is decreasing, and merged by key with the new ones sorted, not every column of the round sorted (matrix-sort-time.2): a merge is linear where the sort is n log n, and the old columns are most of a round's on the instances of many same-degree rounds
// sort-share-time.3 practice-checked: bitmap sort -- the old columns present are found through the table's column slot of each round monomial, checked against the matrix before's monomial at it, marked in a bit set over the matrix before's columns, and read from the bit set in order, not a stamp per column of the matrix before nor the old columns' indices collected and sorted: the slot check is `take_kept`'s and costs one gather a round monomial, and the bit set's scan is sequential, a word per 64 columns
// sort-share-time.4 design-checked -- the old columns' keys for the merge are built again from their monomials, in their order, not kept from the matrix before's sort, 16 bytes a column beside the matrix before, nor the merge by the order's comparison, which reads whole monomials at every step
/// Numbers the round's monomials `monomials` in decreasing order where the
/// build held the matrix before, whose columns' monomials are `before`,
/// decreasing: the monomials that were its columns, found through the
/// column slot each held before the round, `previous` at its local column,
/// checked against `before` at it, come in its order, the others are
/// sorted as `sort_decreasing` sorts them, over `over` where it is given,
/// and the two lists merge by key, the order's comparison deciding where
/// two keys agree. Per column of the
/// matrix before, the round's column it became, or `MonoId::NONE` where it
/// is no column of the round. The sort spends what `sort_decreasing`
/// spends over the new monomials; the lookup of the old columns present
/// `budget::PROBE` units a round monomial, and the merge `KEY` units an old column
/// and a unit a new monomial it places, each after every `RUN`, at
/// `Site::Columns`; a stop where the budget's check stops the call. In a
/// keyed order alone. Not inlined, so that its loops compile the same
/// whatever `columns` holds (columns-eight-threads.22).
// columns-eight-threads.22 design-checked -- merge_columns is kept out of line, not inlined into columns, so that its loops compile the same whatever columns holds: inlined, the build that gave columns the crew compiled the compaction loop with register moves around each round monomial's compare that the build before did not hold (log 0196-3)
#[inline(never)]
pub(crate) fn merge_columns<M: Format, O: Order<M>>(
    table: &Table<M>,
    order: &O,
    monomials: &mut Vec<MonoId>,
    previous: &[MonoId],
    before: &[MonoId],
    over: Option<&Crew>,
    budget: &mut Budget,
) -> Result<Vec<MonoId>, Stop> {
    debug_assert!(O::KEYED, "a merge by keys");
    debug_assert!(!before.is_empty(), "a matrix before with columns");
    // sort-share-time.11 design-checked -- the bit set and the table over the matrix before's columns are allocated per build and dropped with the numbering, not kept in the run's buffers: they hold a bit and 4 bytes a column of the matrix before, and the instances whose rounds share few columns, where the allocation has nothing to pay for, ran within +0.002 in ln of their instructions against the base (log 0105-3, _Step 6_)
    blocks::room_of::<u64>(before.len().div_ceil(MARK_BITS))?;
    let mut present = vec![0u64; before.len().div_ceil(MARK_BITS)];
    let mut old_to_new = filled(before.len(), MonoId::NONE, budget, Site::Columns)?;
    // The monomials that were no column of the matrix before, compacted to
    // the vector's front; the rest are marked. Each round monomial is in
    // the vector once (the stamps), so the marks are the old columns
    // present.
    let total = monomials.len();
    let mut new = 0;
    for (k, chunk) in previous.chunks(RUN).enumerate() {
        for (j, &c) in chunk.iter().enumerate() {
            let u = monomials[k * RUN + j];
            if c.index() < before.len() && before[c.index()] == u {
                mark(&mut present, &[c]);
            } else {
                monomials[new] = u;
                new += 1;
            }
        }
        budget.spend(chunk.len() * crate::budget::PROBE, Site::Columns)?;
    }
    let keyed = keyed_decreasing(table, order, &monomials[..new], over, budget, Site::Columns)?;
    monomials.clear();
    // The marks read in increasing column order are the old columns in
    // decreasing order of their monomials. Before each old column come the
    // new monomials above it, and after the last the rest. The old columns
    // merged since the last spend of theirs.
    let (mut word, mut at) = (0, 0);
    let mut olds = 0;
    while let Some(column) = next_marked(&mut present, &mut word) {
        let old = before[column];
        let key = table.key(order, old);
        // sort-share-time.10 practice-checked: galloping (exponential) search -- the new elements above an old column are found by a galloping search from the merge's position and copied in bulk, not compared and pushed one by one: a round whose columns are mostly new then pays the sort's write-back per new element and a compare or two per old column, and a round whose columns are mostly old a compare per old column (log 0105-3, _Step 6_)
        let goes_before = |&element: &u128| {
            // Distinct monomials never compare equal, and an old column is
            // no new monomial.
            let cmp = key
                .cmp(&((element >> PAYLOAD_BITS) << PAYLOAD_BITS))
                .then_with(|| table.cmp(order, old, MonoId::from_raw(payload(element))));
            debug_assert!(
                matches!(cmp, Ordering::Greater | Ordering::Less),
                "an old column {old} among the new"
            );
            match cmp {
                Ordering::Less => true,
                Ordering::Greater | Ordering::Equal => false,
            }
        };
        // Where the columns are mostly old, no new element lies above most
        // old columns, and the first probe alone decides.
        if keyed.get(at).is_some_and(goes_before) {
            let above = 1 + prefix_len(&keyed[at + 1..], goes_before);
            place_keyed(monomials, &keyed[at..at + above], budget)?;
            at += above;
        }
        old_to_new[column] = MonoId::at(monomials.len());
        monomials.push(old);
        olds += 1;
        if olds == RUN {
            budget.spend(olds * KEY, Site::Columns)?;
            olds = 0;
        }
    }
    budget.spend(olds * KEY, Site::Columns)?;
    place_keyed(monomials, &keyed[at..], budget)?;
    debug_assert_eq!(monomials.len(), total, "every round monomial numbered once");
    Ok(old_to_new)
}

/// Appends the ids of the keyed elements `keyed` to `monomials`, a unit an
/// element spent at `Site::Columns` after each `RUN`; a stop where the
/// budget's check stops the call.
fn place_keyed(
    monomials: &mut Vec<MonoId>,
    keyed: &[u128],
    budget: &mut Budget,
) -> Result<(), Stop> {
    for chunk in keyed.chunks(RUN) {
        monomials.extend(
            chunk
                .iter()
                .map(|&element| MonoId::from_raw(payload(element))),
        );
        budget.spend(chunk.len(), Site::Columns)?;
    }
    Ok(())
}

/// The length of the prefix of `v` on which `holds` holds, where it holds
/// on a prefix and fails past it: the front is probed at doubling steps
/// until one fails or the slice ends, and the last step is bisected.
fn prefix_len<T>(v: &[T], holds: impl Fn(&T) -> bool) -> usize {
    // `v[..done]` holds, and `v[done + step - 1]` is the next probe.
    let (mut done, mut step) = (0, 1);
    while done + step <= v.len() && holds(&v[done + step - 1]) {
        done += step;
        step *= 2;
    }
    let end = (done + step).min(v.len());
    done + v[done..end].partition_point(|e| holds(e))
}

/// Appends the monomials of t·g to the matrix's columns, as local columns
/// until the columns are numbered, and those new to the round to the
/// round's monomials (`Table::row_products`), `RUN` terms of g at a time,
/// each chunk spending `PRODUCT` units a product after it. Overflow where a
/// product passes the format, a stop where the budget's check stops the
/// call. Where the vector is narrow and the row could take the round's
/// monomials past what its entries hold, the vector widens first (`fit`).
/// Where the row would take the vector past what it may hold with the rows
/// of the matrix before, those are dropped first (`Matrix::room`).
pub(crate) fn multiply<F: Field, M: Format, D: Module>(
    table: &mut Table<M>,
    basis: &Basis<F, D>,
    row: RowSource,
    round: u32,
    m: &mut Matrix,
    budget: &mut Budget,
) -> Result<(), Halt> {
    let monomials = &basis.element(row.element).monomials;
    fit(&mut m.cols, m.monomials.len(), monomials.len(), budget)?;
    // matrix-slack.1 practice-checked: address-space reservation -- a matrix's columns that would pass RESERVE_PAST words take a reservation of RESERVATION words, whose pages the rows write as they are appended, not columns growing by doubling throughout
    // matrix-slack.4 design-checked -- the reservation is the capacity of the columns' Vec, reserved exactly and mapped by the allocator, not a buffer of the crate's own over mmap, mremap, and munmap (not measured)
    // matrix-slack.7 design-checked -- the reservation is made before the row whose products would pass RESERVE_PAST, not before a matrix's first row where the run's matrix before it passed RESERVE_PAST (log 0041-1)
    m.room(monomials.len(), budget)?;
    make_room(&mut m.cols, monomials.len())?;
    let start_col = m.cols.len();
    // product-lookup-time.2 design-checked -- the lookup runs with no check of its ids, the construction of the row's multiplier and of the element's monomials as its guarantee, not one assert on both ids per lookup (log 0031-1)
    // product-lookup-time.3 design-checked -- nor are a row's ids checked once as a batch, by their maximum, before its lookups (log 0031-1)
    // call-stop-latency.2 practice-checked: cooperative cancellation -- every loop of a call whose work grows with the input spends its work on the budget inside the loop, per iteration or per chunk of at most RUN iterations where an iteration's work is a few nanoseconds, not a spend once before or after the whole loop, a tick per iteration whose work grows, nor no spend (log 0138-1)
    // A row of an element of millions of terms spent once after its
    // products was one stretch without a check: its products are formed
    // and spent `RUN` terms at a time.
    for chunk in monomials.chunks(RUN) {
        // SAFETY: the run's table returned the multiplier, by `intern` (the
        // inter-reduction's unit monomial, a replayed row's multiplier from
        // its exponents) or by `div` (a pair's, a reducer's, a reductant's),
        // and the element's monomials, by interning the input's terms or as
        // the monomials of the matrix that made the element. A run holds one
        // table and one basis.
        unsafe {
            table.row_products(
                row.multiplier,
                chunk,
                round,
                &mut m.cols,
                &mut m.monomials,
                &mut m.previous,
                budget,
            )
        }?;
        // matrix-stop-latency.5 design-checked -- symbolic preprocessing spends 16 units a product, every row it multiplies, the given rows included, not ticks per reducer row alone nor 8 units a product (log 0055-2, 0056-1)
        // gf2-build-rest-time.2 design-checked -- a row by the unit monomial spends PRODUCT units a term as every row does, not fewer for its terms' entry with no lookup, so that the run's work, which its handovers and bounded runs read, and with it every call's path stay as they are (log 0161-1, 0161-2)
        budget.spend(chunk.len() * PRODUCT, Site::Products)?;
    }
    blocks::room_for(&m.spans, 1)?;
    m.spans.push((start_col, m.cols.len()));
    Ok(())
}

impl<F: Field> Reduced<F> {
    // round-memory-time.3 design-checked -- the polynomial made from a row takes the row's column vector, each column replaced by its monomial in place, not a new vector of the monomials collected from the columns (log 0051-1)
    // call-stop-latency.15 design-checked -- the pair rows, the columns' permutation and merge, the kept matrix's moves, the decode loops, the entering sort, the sugars, the monic inputs, and push_min spend per element, term, or entry visited, as they go, not unspent between the round's spends (not measured)
    /// The polynomial of the row, its columns mapped back to monomials in
    /// the row's column vector, which the polynomial takes, a unit an entry
    /// spent at `Site::Decode` after each `RUN`; a stop where the budget's
    /// check stops the call.
    pub(crate) fn poly<D: Module>(
        self,
        matrix: &Matrix,
        budget: &mut Budget,
    ) -> Result<Poly<F, D>, Stop> {
        let mut monomials = self.cols;
        for chunk in monomials.chunks_mut(RUN) {
            for c in chunk.iter_mut() {
                *c = matrix.monomials[c.index()];
            }
            budget.spend(chunk.len(), Site::Decode)?;
        }
        Ok(Poly {
            monomials,
            coefs: self.coefs,
            position: D::Position::default(),
        })
    }

    /// As `poly`, the row's vectors taken and left empty.
    pub(crate) fn take_poly<D: Module>(
        &mut self,
        matrix: &Matrix,
        budget: &mut Budget,
    ) -> Result<Poly<F, D>, Stop> {
        Reduced {
            cols: mem::take(&mut self.cols),
            coefs: mem::take(&mut self.coefs),
            ..*self
        }
        .poly(matrix, budget)
    }
}

/// What the reduction of a round's matrix made of the rows it ran on.
pub(crate) struct Reduction<F: Field> {
    /// The new pivots, monic, in the order made, each kept by the cofactor
    /// tracking in that order, and kept again where it was back-substituted.
    /// A row made from a combination names its block's first row.
    pub(crate) made: Vec<Reduced<F>>,
    /// The rows that reduced to zero, in the order reduced, and those a test
    /// ruled zero: in a signature round in signature order, in a learn's
    /// plain round in the order of the rows to reduce, and in a plain round
    /// that combined rows the rows reduced on their own, the probe's and,
    /// where the round took the rows' mode, those after its first block.
    /// Empty where every row to reduce went into a combination.
    pub(crate) zero: Vec<RowId>,
    // trace-replay.11 design-checked -- the reduction hands on the pivot of every column at its end, not a learner that works the pivots out again from the matrix (not measured)
    /// The pivot of every column when the reduction ended.
    pub(crate) pivot: Vec<Pivot>,
    // trace-replay.17 design-checked -- the signature reduction hands on the order in which it took the rows, not the learner sorting the rows by signature again (not measured)
    /// The rows in the order the reduction took them, empty where it set
    /// every pivot row before it reduced a row.
    pub(crate) taken: Vec<RowId>,
    // gfp-unsolved.9 design-checked -- Stats counts the reductions run, rows or combinations, not the rows of the blocks combined (log 0014-1)
    /// The reductions run: rows, or combinations of rows.
    pub(crate) reductions: u64,
    /// Those of them that reduced to zero.
    pub(crate) zeros: u64,
    /// The mode the rows to reduce after the first block took where the
    /// reduction combined rows (`reduce`); None where it reduced each row on
    /// its own throughout, in a signature round among them.
    pub(crate) mode: Option<RoundMode>,
    /// Whether the reduction's matrix took bands (`takes_bands`): a plain
    /// round's combinations, or a signature round's reductants that it
    /// reduced in no packed rows.
    pub(crate) bands: bool,
    /// The K columns' words where the reduction reduced its rows in packed
    /// rows (`packed::Rows`), None where it did not.
    pub(crate) packed: Option<u32>,
    /// The sketches' draws where the reduction took the sketches
    /// (`Zeros::Sketches`), None where it did not.
    pub(crate) sketches: Option<u32>,
    /// The sweeps the reduction shared over the call's threads
    /// (`Share::sweeps`), 0 where it shared none.
    pub(crate) shared: u64,
    /// The jobs the call's helpers ran in the batches of the reduction's
    /// blocks or runs (`fanout::run`), and the parts they ran in its flow
    /// and batches in packed rows (`packed::Rows::jobs`), 0 where none ran.
    pub(crate) fanned: u64,
    /// The jobs the call's helpers ran in the batches of the reduction's
    /// back-substitution (`Reducer::back_batches`), and the parts they ran
    /// in its split in packed rows (`packed::Rows::back_substitute_split`),
    /// 0 where none ran.
    pub(crate) backsub_fanned: u64,
}

/// A batch of a round's rows to reduce in packed rows (`Reducer::cut`): the
/// positions of the rows to reduce or of the signature round's order it was
/// cut from, from `from` on, and per position the index of its row among the
/// rows handed to the crew, None where the sketch at the cut ruled the row
/// zero or the signature round passes the row.
struct Cut {
    from: usize,
    slots: Vec<Option<usize>>,
    handed: Vec<RowId>,
}

impl Cut {
    /// A cut of no row.
    fn new() -> Cut {
        Cut {
            from: 0,
            slots: Vec::new(),
            handed: Vec::new(),
        }
    }
}

/// What a round in packed rows that batches cuts its batches from
/// (`Reducer::cut`).
#[derive(Clone, Copy)]
enum CutFrom<'c> {
    /// A plain round's rows to reduce, and the round's sketch as it stands.
    Plain(&'c [RowId], Option<&'c Sketch>),
    /// A signature round's order.
    Order(SigOrder<'c>),
}

impl CutFrom<'_> {
    /// The row at position k.
    fn row(self, k: usize) -> RowId {
        match self {
            CutFrom::Plain(rows, _) => rows[k],
            CutFrom::Order(order) => order.rows[k],
        }
    }
}

/// A batch of a signature round's run in sparse rows (`Reducer::sig_cut`):
/// each job's rows, the positions of the order from its first row to past
/// its last, the next job to take, and the rows the reduction had made
/// before the batch.
struct SigCut {
    jobs: Vec<(usize, usize)>,
    next: usize,
    made: usize,
}

impl SigCut {
    /// A cut of no job.
    fn new() -> SigCut {
        SigCut {
            jobs: Vec::new(),
            next: 0,
            made: 0,
        }
    }
}

/// A signature round's order as its reduction takes it (`reduce_sig`): the
/// rows by signature, every row's signature, the matrix's given rows, which
/// are the reductants, and whether the round takes bands.
#[derive(Clone, Copy)]
struct SigOrder<'o> {
    rows: &'o [RowId],
    sigs: &'o [Sig],
    given: usize,
    bands: bool,
}

impl SigOrder<'_> {
    /// The position past the unit of the order that starts at position k:
    /// past a band of reductants where the round takes bands (`band_end`),
    /// k + 1 for any other row.
    fn unit_end(self, k: usize) -> usize {
        debug_assert!(
            k < self.rows.len(),
            "position {k} past the order's {len} rows",
            len = self.rows.len()
        );
        // row-traffic-time.1 cited-checked: martani-2012 §3.5.1, via boyer-2016 §2 and §4.2 -- the multiline row reduction reduces two rows at the same time, each entry of the reducer read once for both
        if self.bands && self.rows[k].index() < self.given {
            band_end(self.rows, self.given, k)
        } else {
            k + 1
        }
    }
}

/// What a signature round does with a row of its order at its turn
/// (`Reducer::turn`).
#[derive(Clone, Copy, Debug)]
enum Turn {
    /// A reducer row whose leading column has no pivot sets it, and a run
    /// ends before it.
    Sets,
    /// A reducer row of the signature of the row before it is passed.
    Passes,
    /// A reductant, or a reducer row whose leading column has a pivot, is
    /// reduced.
    Reduces,
}

/// What a reduction's rows have made beside the pivots, for `Reduction`:
/// the rows that reduced to zero or a test ruled zero, the reductions run,
/// and those of them that reduced to zero.
struct Tally {
    zero: Vec<RowId>,
    reductions: u64,
    zeros: u64,
}

/// What `Reducer::test_groups` did: how many rows from the start of the
/// rows it tested its groups ruled zero, whether a test has failed, and the
/// combinations it reduced and those of them that reduced to zero.
struct Tested {
    ruled: usize,
    failed: bool,
    reductions: u64,
    zeros: u64,
}

// gfp-unsolved.7 design-checked -- a combination's coefficients are uniform in [1, p), from a Xoshiro256PlusPlus seeded by the call's generator after its other draws, not a generator of its own seeded by a constant or coefficients in [0, p) (not measured)
/// The random combinations of a reduction (gfp-unsolved.2): the
/// coefficients' generator.
#[derive(Clone)]
pub(crate) struct Combine {
    rng: Xoshiro256PlusPlus,
}

impl Combine {
    pub(crate) fn new(seed: u64) -> Combine {
        Combine {
            rng: Xoshiro256PlusPlus::seed_from_u64(seed),
        }
    }

    // gfp-unsolved.18 practice-checked: Lemire's multiply-shift range reduction -- a coefficient in [1, p) is the high word of a 64-bit draw times p − 1, plus 1, not the draw reduced mod p − 1 nor a draw rejected and drawn again
    /// A coefficient of [1, p), for 2 ≤ p < 2^64: each value has a
    /// probability within 2^−64 of 1/(p − 1).
    pub(crate) fn coef(&mut self, p: u64) -> u64 {
        debug_assert!(p >= 2, "p ≥ 2");
        1 + ((u128::from(self.rng.next_u64()) * u128::from(p - 1)) >> 64) as u64
    }

    // gf2-forced-zeros-time.10 design-checked -- a sketch's words come from the run's Combine, the draw of its combinations, seeded by the run's seed, not a generator of the sketch's own seeded by a constant (log 0134-2)
    /// A word of a sketch, two draws.
    fn word(&mut self) -> u128 {
        (u128::from(self.rng.next_u64()) << 64) | u128::from(self.rng.next_u64())
    }

    // blocks-at-once-threads.8 practice-checked: the generator's jump-ahead into non-overlapping streams -- lane i's generator is the call's jumped i + 1 times
    /// The generator `k` jumps ahead of this one, a jump as far as 2^128
    /// draws (`Xoshiro256PlusPlus::jump`): generators jumped apart draw
    /// sequences that do not overlap within 2^128 draws.
    pub(crate) fn jumped(&self, k: usize) -> Combine {
        let mut out = self.clone();
        for _ in 0..k {
            out.rng.jump();
        }
        out
    }
}

// gfp-unsolved.3 tuned-checked -- a block of BLOCK rows is 64 consecutive rows of those to reduce, by leading column, not 16, 32, 128, or 256 rows, nor the rows in another order; a round whose blocks fan out and whose matrix takes bands cuts them at FAN_BLOCK (fanned-blocks-eight-threads.1) (log 0014-1)
/// The rows of a matrix's first block of combinations (gfp-unsolved.2),
/// and of every block after one that made a pivot, save in a round whose
/// blocks fan out and whose matrix takes bands (`Reducer::block_rows`).
pub(crate) const BLOCK: usize = 64;

// fanned-blocks-eight-threads.1 tuned-checked -- a round whose blocks fan out and whose matrix takes bands cuts its first block, and each block after one that made a pivot, at 256 rows, not BLOCK's 64, 128, 512, or 1024 rows, nor ⌈√n⌉ or 3⌈∛n⌉ of its n rows to reduce (log 0204-1)
// fanned-blocks-eight-threads.2 design-checked -- a round whose blocks fan out and whose matrix takes no bands keeps blocks of BLOCK rows, its single combinations on the one-thread call's draws and path, not FAN_BLOCK in every round that fans out (not measured)
/// The rows of the first block of combinations of a round whose blocks fan
/// out over the call's crew and whose matrix takes bands, and of every
/// block after one that made a pivot (`Reducer::block_rows`).
pub(crate) const FAN_BLOCK: usize = 256;

// blocks-at-once-threads.7 tuned-checked -- a block at once holds 64 base rows, not 128 or FAN_BLOCK's 256 of the batches of one block, as the work of a combination grows with its block in a wide matrix and blocks at once need no large block to feed the threads (log 0224-4)
/// The rows of a thread's first block of a round whose blocks the call's
/// threads reduce at once, and of each block after one that made a pivot or
/// stopped (`Reducer::at_once`).
pub(crate) const AT_ONCE_ROWS: usize = 64;

// blocks-at-once-threads.14 tuned-checked -- a round takes blocks at once where its rows to reduce number AT_ONCE_BLOCKS × T × AT_ONCE_ROWS or more, T the call's threads, AT_ONCE_BLOCKS 2, not 4 or 8, which ran slower, nor 1, which ran as fast in the mean, as the larger bound keeps the batches of one block in the rounds of about a block a thread, where blocks at once leave threads idle at the cursor's end; every other round whose blocks fan out keeps the batches of one block (log 0224-4)
/// The least blocks of `AT_ONCE_ROWS` rows a thread of the call that a
/// round's rows to reduce make where it takes blocks at once
/// (`takes_at_once`).
pub(crate) const AT_ONCE_BLOCKS: usize = 2;

// gf2-bound-losses.3 design-checked -- the projection holds once the reduction has begun PROJECTED_ROWS of its rows to reduce, a block's, not from the first row, one row's work projected over the round (log 0131-2)
/// The rows to reduce a round's reduction has begun before its row work
/// is projected over the round (`Reducer::within_bound`): a block's.
pub(crate) const PROJECTED_ROWS: usize = BLOCK;

/// The rows of a probing round's second block that the probe reduces on
/// their own (short-row-reduce-time.2), and with `BLOCK` the fewest rows
/// to reduce of a round that takes a mode after its first block (`reduce`).
pub(crate) const PROBE: usize = 8;

// short-row-reduce-time.4 design-checked -- a run probes at its first round that reduces BLOCK + PROBE rows or more, and again at every round whose rows to reduce number twice the last probed round's or more, or half or fewer, or after REPROBE rounds without a probe, not a probe at every round nor one probe per run
/// The rounds without a probe after which a round of `BLOCK + PROBE` rows
/// to reduce or more probes again (`Modes::probes`).
pub(crate) const REPROBE: u32 = 4;

/// A plain run's choice between the two modes (`RoundMode`), one per run that
/// combines rows (`f4::run`): the last decision, which a round of
/// `BLOCK + PROBE` rows to reduce or more whose matrix takes no bands and
/// whose blocks do not fan out reduces the rows after its first block in
/// (`reduce`), and what a probe
/// reads beside the round's own figures: the rows to reduce the run's
/// rounds have reduced and the pivots they made, the rows to reduce of the
/// last probed round, and the rounds since it.
pub(crate) struct Modes {
    /// The last decision; None before the first.
    pub(crate) decision: Option<RoundMode>,
    /// The rows to reduce of the last probed round; 0 before any.
    probed_rows: usize,
    /// The rounds since the last probe, none of which probed.
    since: u32,
    /// The rows to reduce the run's rounds have reduced, in either mode.
    rows: u64,
    /// The pivots those rows made.
    pivots: u64,
}

/// What the probe of a round read (`Modes::decide`): of the round's first
/// block, its reductions, the entries they subtracted, and the pivots it
/// made; and the entries the `PROBE` rows reduced on their own subtracted.
struct Probe {
    reductions: u64,
    subtracted: u64,
    pivots: usize,
    alone: u64,
}

impl Modes {
    pub(crate) fn new() -> Modes {
        Modes {
            decision: None,
            probed_rows: 0,
            since: 0,
            rows: 0,
            pivots: 0,
        }
    }

    /// Whether a round of `rest` rows to reduce whose matrix takes no bands
    /// and whose blocks do not fan out (`reduce`)
    /// probes: it holds `BLOCK + PROBE` rows or more, and no round has
    /// probed, or its rows number twice the last probed round's or more, or
    /// half or fewer, or `REPROBE` rounds have passed without a probe.
    fn probes(&self, rest: usize) -> bool {
        rest >= BLOCK + PROBE
            && (self.decision.is_none()
                || rest >= 2 * self.probed_rows
                || 2 * rest <= self.probed_rows
                || self.since >= REPROBE)
    }

    /// The decision of a round of `rest` rows to reduce from its probe,
    /// which becomes the run's last: the rows' mode where
    /// `BLOCK`·c₁ < (`BLOCK`·ρ̂ + `ZEROS`)·c₆₄, c₁ the entries the probe
    /// rows subtracted a row, c₆₄ those the first block subtracted a
    /// reduction, and ρ̂ the run's pivots plus one over its rows to reduce,
    /// the first block among them; the blocks' mode otherwise. The round
    /// counts as probed.
    #[allow(
        clippy::cast_precision_loss,
        reason = "the decision weighs counts against each other, and f64 holds every count where a product of four may pass u128"
    )]
    fn decide(&mut self, rest: usize, probe: &Probe) -> RoundMode {
        debug_assert!(
            rest >= BLOCK + PROBE,
            "a probed round holds BLOCK + PROBE rows or more"
        );
        debug_assert!(probe.reductions >= 1, "the first block ran a combination");
        // short-row-reduce-time.3 design-checked -- the rows' mode is taken where BLOCK·c₁ < (BLOCK·ρ̂ + ZEROS)·c₆₄, ρ̂ the run's pivots made from rows to reduce plus 1 over its rows to reduce so far, the probed block among them, not ρ̂ from the probed block alone, ρ̂ = 1, nor the decision by time
        // Per block of BLOCK rows the rows' mode costs about BLOCK rows of
        // c₁, the blocks' mode about BLOCK·ρ̂ + ZEROS combinations of c₆₄.
        let rows = (self.rows + BLOCK as u64) as f64;
        let pivots = (self.pivots + probe.pivots as u64 + 1) as f64;
        let c1 = probe.alone as f64 / PROBE as f64;
        let c64 = probe.subtracted as f64 / probe.reductions as f64;
        let decision = if BLOCK as f64 * c1 < (BLOCK as f64 * pivots / rows + ZEROS as f64) * c64 {
            RoundMode::Rows
        } else {
            RoundMode::Blocks
        };
        self.decision = Some(decision);
        self.probed_rows = rest;
        self.since = 0;
        decision
    }

    // short-row-reduce-time.9 design-checked -- ρ̂'s rows and pivots count every row to reduce the run's rounds have reduced, in either mode and in rounds with bands, and the pivots those rows made, not the rows reduced in the blocks' mode alone
    /// A round of `rows` rows to reduce that made `pivots` pivots has
    /// ended, one more round since the last probe where it did not probe.
    fn ended(&mut self, rows: usize, pivots: usize, probed: bool) {
        self.rows += rows as u64;
        self.pivots += pivots as u64;
        if !probed {
            self.since = self.since.saturating_add(1);
        }
    }
}

/// Whether a plain round of a call on `threads` threads whose blocks may
/// fan out takes them at once by its `rows` rows to reduce
/// (`Reducer::at_once_round`): `AT_ONCE_BLOCKS` blocks of `AT_ONCE_ROWS`
/// rows a thread or more. In the test profile always where
/// `AT_ONCE_FORCED` holds on this thread, and else never where
/// `fanout::FANOUT_FORCED` does, which fans a round's blocks out in the
/// batches of one block.
fn takes_at_once(rows: usize, threads: usize) -> bool {
    #[cfg(test)]
    if AT_ONCE_FORCED.get() {
        return true;
    }
    #[cfg(test)]
    if fanout::FANOUT_FORCED.get() {
        return false;
    }
    rows >= threads.saturating_mul(AT_ONCE_BLOCKS * AT_ONCE_ROWS)
}

/// The test profile's mode where `MODE_FORCED` holds one, which stands in
/// for the probe and the run's decision; None outside the test profile.
fn forced_mode() -> Option<RoundMode> {
    #[cfg(test)]
    if let Some(forced) = MODE_FORCED.get() {
        return Some(forced);
    }
    None
}

// plain-zero-time.6 tuned-checked -- a grown block that has made more than 16 pivots stops before its next band or combination, its rows taken again from its first, in a block of BLOCK rows, not a grown block reduced to its end, nor a stop past 4, 8, or 32 pivots; in a round whose blocks fan out and whose matrix takes bands the block taken again holds FAN_BLOCK rows (fanned-blocks-eight-threads.1) (log 0077-1)
/// The pivots past which a block of more than its round's base rows,
/// `BLOCK` or `FAN_BLOCK` (`Reducer::block_rows`), stops before its next
/// band or combination (`reduce`).
pub(crate) const GROWN_PIVOTS: usize = 16;

// gfp-unsolved.4 cited-checked: monagan-2017 §2, via berthomieu-2021 §4.2 -- zero comes by chance with probability about 1/p, so a set of rows is discarded once zero is obtained k times in a row, with a probability of error of 1/p^k
/// Combinations that reduce to zero before a block is done.
pub(crate) const ZEROS: usize = 2;

// signature-zero-time.3 tuned-checked -- a test starts once two rows of a run reduced on their own have reduced to zero one after another, not after each row that reduces to zero (log 0049-1)
/// Rows of a signature round's run reduced to zero one after another before
/// a test of the run's rest (`reduce_sig`), and of a learn's plain round
/// before a test of the rows after them (`reduce`).
pub(crate) const STREAK: usize = 2;

// signature-zero-time.5 design-checked -- after a failed test in the run, a test takes a block of 8 rows, then twice the last block's rows after each block that passes, not the whole rest at every test (log 0049-1)
/// The rows of a signature round's first block after a failed test in its
/// run (`reduce_sig`), and of a learn's plain round's (`reduce`).
pub(crate) const FIRST: usize = 8;

/// The rows per combination of a test below which a group takes no test
/// (signature-zero-time.9).
pub(crate) const GROUP_ROWS: usize = 2;

/// The bound on a test's false zeros: s combinations reduced to zero
/// rule a group zero where (p − 1)^s reaches it (signature-zero-time.8).
pub(crate) const ZERO_BOUND: u128 = 1 << 31;

// signature-zero-time.8 cited-checked: demin-2026b §2.5, Proposition 3 -- the number s of reductions to zero that ends a block is computed from the bound on the probability of an incorrect result and the field's size; monagan-2017 §2 -- if zero is obtained k times in a row the rows are discarded with a probability of error of 1/p^k
/// The combinations of a test, in a signature round or a learn's plain
/// round, s, the least integer with
/// (p − 1)^s ≥ 2^31; None for p = 2 and p = 3, which take no test.
pub(crate) fn zero_combinations(p: u64) -> Option<usize> {
    if p <= 3 {
        return None;
    }
    let q = u128::from(p - 1);
    let (mut s, mut power) = (1, q);
    // power < 2^31 and q < 2^64 keep the product below 2^95.
    while power < ZERO_BOUND {
        s += 1;
        power *= q;
    }
    Some(s)
}

// gf2-forced-zeros-time.4 cited-checked: demin-2026b §2.2, Corollary 1's proof -- if the first i − 1 rows span a space of q^(i−1) elements, the i-th row, picked uniformly from k^N, is outside this span with probability 1 − 1/q^(N−i+1)
/// The residues a sketch's echelon holds before the sketch is drawn again
/// (`Reducer::reduce_rows_alone`): 97, `sketch::BITS` less the 31 bits of
/// `ZERO_BOUND`. A row that does not reduce to zero has a residue of 0 with
/// probability at most 2^(e − 128) for e residues in the echelon, 2^−31 at
/// most.
pub(crate) const SKETCH_ECHELON: usize = (sketch::BITS - ZERO_BOUND.ilog2()) as usize;

const _: () = assert!(
    ZERO_BOUND.is_power_of_two() && ZERO_BOUND.ilog2() < sketch::BITS,
    "ZERO_BOUND is a power of two below 2^BITS"
);

// gf2-forced-zeros-time.7 tuned-checked -- a plain round over GF(2) takes the sketches only where its matrix's rows hold 16 entries or more in the mean, not in every round (log 0134-1, 0134-2)
/// The fewest entries a matrix's rows hold in the mean for its plain round
/// over GF(2) to take the sketches: 16. Taken in every round, the sketches
/// made the rounds of short rows, each cheap to reduce, take longer. With
/// this rule those rounds reduce as fast as without the sketches (log
/// 0134-1, _Step 1_).
pub(crate) const SKETCH_ROW_ENTRIES: usize = 16;

/// Whether the plain round of `matrix` over a field that packs, whose run
/// may rule rows zero, takes the sketches: its rows hold `SKETCH_ROW_ENTRIES`
/// entries or more in the mean. In the test profile `SKETCH_FORCED`
/// decides where it holds a choice.
fn sketches(matrix: &Matrix) -> bool {
    let takes = matrix
        .rows
        .len()
        .checked_mul(SKETCH_ROW_ENTRIES)
        .is_some_and(|least| matrix.entries() >= least);
    #[cfg(test)]
    let takes = SKETCH_FORCED.get().unwrap_or(takes);
    takes
}

/// The echelon's cap: `SKETCH_ECHELON`, in the test profile
/// `ECHELON_FORCED` where it holds one.
fn echelon_cap() -> usize {
    #[cfg(test)]
    if let Some(cap) = ECHELON_FORCED.get() {
        return cap;
    }
    SKETCH_ECHELON
}

/// What a plain round's rows, each reduced on its own, take to rule rows
/// zero (`Reducer::reduce_rows_alone`).
pub(crate) enum Zeros<'c> {
    /// No test: every row is reduced.
    None,
    /// The tests of random combinations: their draw, and s
    /// (`zero_combinations`).
    Tests(&'c mut Combine, usize),
    /// The sketches over GF(2), their words from the run's draw.
    Sketches(&'c mut Combine),
}

// row-traffic-time.7 tuned-checked -- a signature round takes bands only where its matrix's rows hold 64 entries or more in the mean, not in every matrix, nor from 32 or 128 entries a row (log 0044-1)
/// The fewest entries a matrix's rows hold in the mean for its signature
/// round to reduce its reductants in bands, and its plain run its
/// combinations: 64.
pub(crate) const BAND_ENTRIES: usize = 64;

/// Whether `rows` rows of `entries` entries in all hold `BAND_ENTRIES`
/// entries or more in the mean.
pub(crate) fn long_rows(entries: usize, rows: usize) -> bool {
    entries >= BAND_ENTRIES * rows
}

// gfp-unsolved.5 design-checked -- the rows are combined only where p² ≥ 2^31, and a smaller p reduces each row on its own, not combinations for every p with more zeros for a smaller p (not measured)
// call-report.11 design-checked -- the run line names the reduction's mode and what decided it, from functions the engine decides by too, not the mode stated per round nor the engine writing a line of its own (not measured)
/// Whether the plain run's reduction combines rows at p, where its hooks
/// allow it (`f4::combines`): p² ≥ 2^31, p ≥ 46341, which computes no
/// square past 2^64.
pub(crate) fn combines_rows(p: u64) -> bool {
    p >= COMBINES_FROM
}

/// The least p with p² ≥ `ZERO_BOUND` (gfp-unsolved.5): 46340² lies below
/// 2^31, 46341² above.
const COMBINES_FROM: u64 = 46341;

const _: () = assert!(
    (COMBINES_FROM as u128 - 1) * (COMBINES_FROM as u128 - 1) < ZERO_BOUND
        && COMBINES_FROM as u128 * COMBINES_FROM as u128 >= ZERO_BOUND,
    "COMBINES_FROM is the least p with p² ≥ ZERO_BOUND"
);

// signature-zero-time.10 design-checked -- the tests run where neither the trace nor the learner listens and the field has one lane, not in a learn run as well (log 0049-1)
// call-report.11 design-checked -- the run line names the reduction's mode and what decided it, from functions the engine decides by too, not the mode stated per round nor the engine writing a line of its own (not measured)
/// Whether a signature round rules rows zero by tests over `F` at p, where
/// its hooks allow it (`f4::rules_zero`): the field has one lane, and p
/// takes a test (`zero_combinations`).
pub(crate) fn tests_rows<F: Field>(p: u64) -> bool {
    F::LANES == 1 && zero_combinations(p).is_some()
}

// row-traffic-time.7 tuned-checked -- a signature round takes bands only where its matrix's rows hold 64 entries or more in the mean, not in every matrix, nor from 32 or 128 entries a row (log 0044-1)
/// Whether a signature round reduces the reductants of `matrix` in bands,
/// and a plain run that combines rows its combinations (`reduce`): a
/// reduction may take bands (`may_band`), and the matrix's rows are long
/// (`long_rows`).
pub(crate) fn takes_bands<F: Field, M: Format, C: Cofactors<F, M>>(matrix: &Matrix) -> bool {
    may_band::<F, M, C>() && long_rows(matrix.entries(), matrix.rows.len())
}

/// Whether a reduction over `F` that `C` tracks may take bands: the field
/// has them, and `C` tracks no cofactors.
fn may_band<F: Field, M: Format, C: Cofactors<F, M>>() -> bool {
    // row-traffic-time.9 design-checked -- a round that tracks cofactors reduces each reductant alone, not bands with their cofactors tracked by a start, a subtraction, and a keep per band row (not measured)
    F::BANDS && !C::TRACKS
}

/// The field a reduction under `budget` computes in, `reduce` and
/// `reduce_sig`: `field`, its row operations asking for the lines of the
/// rows they subtract (`Field::asking`) where the budget may use more than
/// one thread. On one thread, in a job's budget, and inside `Budget::alone`
/// it is `field` as the run made it.
fn streamed<F: Field>(field: &F, budget: &Budget) -> F {
    field.asking(budget.threads().get() > 1)
}

// unshared-rounds-eight-threads.8 design-checked -- a signature round in sparse rows batches its runs where its estimated work, the mass at each given row's leading column summed, reaches SIG_WORK, 2^22, not 2^20, nor 2^24 or 2^26, nor every round that may batch, nor the rounds of FANOUT_ENTRIES matrix entries or more, nor those of 64 reductants or more (log 0195-1, 0195-4)
/// The estimated work (`sig_work`) a signature round in sparse rows must
/// reach for its runs to batch (`sig_reaches`): 2^22.
pub(crate) const SIG_WORK: u64 = 1 << 22;

// unshared-rounds-eight-threads.17 tuned-checked -- in a signature round that batches its runs and shares its sweeps, a cut of fewer than SIG_JOBS = 3 jobs runs no batch, its units reduced on the spot with their sweeps shared, not every cut of two jobs or more batched there, nor cuts of fewer than 4 or 6 jobs on the spot, nor no batch in a round that shares (log 0195-4)
/// The fewest jobs of a cut that runs a batch in a signature round whose
/// sweeps are shared (`Reducer::sig_least`): 3. A short run's cut of few
/// jobs reduces only that many rows at once, where the share runs each of
/// their sweeps on every thread.
pub(crate) const SIG_JOBS: usize = 3;

// unshared-rounds-eight-threads.12 design-checked -- in the test profile FANOUT_FORCED batches every signature round in sparse rows that may batch, whatever its work, and BATCH_FORCED every one in packed rows, in batches of the rows it names, as they fan out the plain run's blocks and batch its rounds in packed rows, not switches of their own, nor the bounds lowered (not measured)
/// Whether a signature round in sparse rows that may batch its runs, of
/// estimated work `work` (`sig_work`), does (`Reducer::sig_batch_round`):
/// `work` reaches `SIG_WORK`, and always where the test profile's
/// `fanout::FANOUT_FORCED` holds on this thread. A round in packed rows
/// batches as `packed::batches` says.
fn sig_reaches(work: u64) -> bool {
    #[cfg(test)]
    if fanout::FANOUT_FORCED.get() {
        return true;
    }
    work >= SIG_WORK
}

/// The estimated work of a signature round's reductions in sparse rows: per
/// given row of `matrix`, the lengths of the reducer rows that lead at its
/// leading column or right of it (`mass`, `share::mass`), summed. It lies
/// below the given rows times the matrix's entries. The given rows spend
/// `budget::PROBE` units each, `RUN` at a time, at `Site::Setup`; a stop where the
/// budget's check stops the call.
fn sig_work(matrix: &Matrix, mass: &[u64], budget: &mut Budget) -> Result<u64, Stop> {
    debug_assert_eq!(mass.len(), matrix.columns() + 1, "a mass a column and one");
    let mut work = 0u64;
    for start in (0..matrix.given).step_by(RUN) {
        let end = (start + RUN).min(matrix.given);
        for r in (start..end).map(RowId::at) {
            work = work.saturating_add(mass[matrix.lead(r).index()]);
        }
        budget.spend((end - start) * crate::budget::PROBE, Site::Setup)?;
    }
    Ok(work)
}

// backsub-eight-threads.5 design-checked -- a round's back-substitution spreads where its rows that need it number BACK_ROWS = 64 or more, not every banded back-substitution on more than one thread, nor 32 or 128 rows (log 0206-3)
/// The fewest rows that need back-substitution, and the fewest made rows,
/// for a round's back-substitution to run in batches over the call's crew
/// (`back_spreads`, `Reducer::back_round`), and the fewest given rows that
/// need reduction for the last inter-reduction to (`inter_reduce`).
pub(crate) const BACK_ROWS: usize = 64;

/// Whether a round's back-substitution of `rows` rows, its made rows or
/// the rows of them that need it, or the last inter-reduction of `rows`
/// given rows that need reduction, runs in batches over the call's crew
/// where it may: `BACK_ROWS` rows or more, and always where the test
/// profile's `BACK_FORCED` holds on this thread.
fn back_spreads(rows: usize) -> bool {
    #[cfg(test)]
    if BACK_FORCED.get() {
        return true;
    }
    rows >= BACK_ROWS
}

// row-traffic-time.1 cited-checked: martani-2012 §3.5.1, via boyer-2016 §2 and §4.2 -- the multiline row reduction reduces two rows at the same time, each entry of the reducer read once for both
/// The end of the band that starts at `rows[k]`, a reductant, below
/// `given`: past the run of reductants from k, at most BAND rows. k + 1
/// where the run holds one row.
pub(crate) fn band_end(rows: &[RowId], given: usize, k: usize) -> usize {
    debug_assert!(
        k < rows.len() && rows[k].index() < given,
        "rows[k] is a reductant below given"
    );
    let mut j = k + 1;
    while j < rows.len() && j - k < BAND && rows[j].index() < given {
        j += 1;
    }
    j
}

/// The key of a row of leading column `lead` and id `id` for `sort::keys`:
/// the column above the id, so that the keys go by leading column, and by
/// id within one.
fn lead_key(lead: MonoId, id: u32) -> u128 {
    (u128::from(lead.raw()) << PAYLOAD_BITS) | u128::from(id)
}

/// The rows the payloads of `keys` name, in the keys' order, a unit a row
/// spent at `site` after each `RUN`. A stop where the budget's check stops
/// the call.
fn keyed_rows(keys: &[u128], budget: &mut Budget, site: Site) -> Result<Vec<RowId>, Stop> {
    let mut rows = Vec::with_capacity(keys.len());
    for chunk in keys.chunks(RUN) {
        rows.extend(chunk.iter().map(|&k| RowId::from_raw(payload(k))));
        budget.spend(chunk.len(), site)?;
    }
    Ok(rows)
}

// call-stop-latency.56 design-checked -- a row a reduction's loop passes without reducing it is counted in a local count, which spends RUN rows at a time, not a spend per row, a read and a write of the budget at each row of a loop that does little else; a build that spent per row ran no slower once rebuilt (log 0138-4)
/// Counts a row a reduction's loop passes without reducing it in
/// `passed`, and once `RUN` are counted spends them, `budget::PROBE` units
/// each, at `Site::Setup`. A stop where the budget's check stops the call.
fn pass(passed: &mut usize, budget: &mut Budget) -> Result<(), Stop> {
    debug_assert!(*passed < RUN, "{passed} rows counted, past RUN");
    *passed += 1;
    if *passed < RUN {
        return Ok(());
    }
    *passed = 0;
    budget.spend(RUN * crate::budget::PROBE, Site::Setup)
}

// row-scan-time.10 design-checked -- the scan is a parameter of the test profile carried by the buffers, Dense or Marked for the test code and the counts' choice otherwise, not the test code timing the call or counting the rows each scan took (not measured)
/// How the reducers of a test's buffers scan their dense row: as the
/// counts choose, row by row (`Reducer::count`), or always one way.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scan {
    /// The scan the counts choose, as in every call.
    Chosen,
    /// Every column from the row's start.
    Dense,
    /// The marked columns alone.
    Marked,
}

#[cfg(test)]
impl Scan {
    /// Whether a row takes the marked scan where the counts choose
    /// `chosen`.
    fn marks(self, chosen: bool) -> bool {
        match self {
            Scan::Chosen => chosen,
            Scan::Dense => false,
            Scan::Marked => true,
        }
    }
}

// row-scan-time.2 tuned-checked -- a row takes the marked scan where the columns the dense scans of the rows before it would pass exceed twice the entries those rows wrote, once four rows are counted, not the marked scan for the rest of the matrix once the counts first say so, a ratio of 8 or 1, nor the scan chosen once per matrix from its shape (log 0072-1)
/// A row takes the marked scan where the columns the rows' dense scans
/// would pass exceed `MARKED_RATIO` times the entries the rows wrote: 2.
pub(crate) const MARKED_RATIO: u64 = 2;

/// The rows a reducer counts before a row takes the marked scan: 4.
pub(crate) const MARKED_ROWS: u64 = 4;

// row-scan-time.3 transferred-checked: operating systems, aging (use counters halved periodically) -- carried into the counts that choose the scan: both counts are halved every 64 rows, so that they weigh the recent rows, not counts over every row of the matrix (log 0072-1)
/// Both counts are halved after every `MARKED_DECAY` rows: 64.
pub(crate) const MARKED_DECAY: u64 = 64;

// table-read-time.6 design-checked -- a matrix's row reads its span and slices its columns, and the reduction reads a row's source, with no bounds check outside the test profile, not a bounds check per read (log 0045-1)
/// Row r of `matrix`'s coefficients, its element's in `basis`. The read of
/// row r's source has no bounds check outside the test profile, whose debug
/// assertions check it.
#[inline(always)]
fn row_coefs<'m, F: Field, D: Module>(
    matrix: &'m Matrix,
    basis: &'m Basis<F, D>,
    r: RowId,
) -> &'m [F::Coef] {
    let rows = &matrix.rows;
    debug_assert!(
        r.index() < rows.len(),
        "row {r} past the matrix's {len}",
        len = rows.len()
    );
    // SAFETY: a row index lies below the rows.
    &basis
        .element(unsafe { rows.get_unchecked(r.index()) }.element)
        .coefs
}

/// A reducer's pivots as its sweeps read them: the pivot of each column,
/// and each pivot row's columns and coefficients, a matrix row's or a made
/// row's (`share::Pivots`).
struct Pivoted<'r, F: Field, D: Module> {
    matrix: &'r Matrix,
    basis: &'r Basis<F, D>,
    pivot: &'r [Pivot],
    made: &'r [Reduced<F>],
}

impl<F: Field, D: Module> Pivots<F> for Pivoted<'_, F, D> {
    /// The pivot of column c, with no bounds check outside the test
    /// profile, whose debug assertions check it.
    #[inline(always)]
    fn at(&self, c: usize) -> Pivot {
        debug_assert!(
            c < self.pivot.len(),
            "column {c} past the matrix's {len}",
            len = self.pivot.len()
        );
        // SAFETY: the pivot array holds an entry per column of the matrix
        // (`Reducer::new`), and c is one.
        unsafe { *self.pivot.get_unchecked(c) }
    }

    /// The pivot row's columns and coefficients, read with no bounds check
    /// outside the test profile, whose debug assertions check them.
    #[inline(always)]
    fn row(&self, p: Pivot) -> (Row<'_>, &[F::Coef]) {
        match p {
            Pivot::None => (Row::Wide(&[]), &[]),
            Pivot::Row(q) => (self.matrix.row(q), row_coefs(self.matrix, self.basis, q)),
            Pivot::New(k) => {
                debug_assert!(
                    k.index() < self.made.len(),
                    "made row {k} past the {len} made",
                    len = self.made.len()
                );
                // SAFETY: `keep` names a made row a pivot as it pushes the
                // row, and no made row goes.
                let row = unsafe { self.made.get_unchecked(k.index()) };
                (Row::Wide(&row.cols), &row.coefs)
            }
        }
    }
}

/// What a reducer's cofactor tracking `cof` hears of a subtraction of v
/// times pivot row `p`, a matrix row or one of the made rows `made`
/// (`cancel_at`): a stop where the budget's check stops the call.
#[inline(always)]
fn heard<F: Field, M: Format, C: Cofactors<F, M>>(
    (cof, made): (&mut C, &[Reduced<F>]),
    p: Pivot,
    v: F::Coef,
    budget: &mut Budget,
) -> Result<(), Stop> {
    match p {
        Pivot::None => Ok(()),
        Pivot::Row(q) => {
            cof.sub_row(q, v);
            Ok(())
        }
        Pivot::New(k) => {
            debug_assert!(
                k.index() < made.len(),
                "made row {k} past the {len} made",
                len = made.len()
            );
            // SAFETY: `Reducer::keep` names a made row a pivot as it pushes
            // the row, and no made row goes.
            let kept = unsafe { made.get_unchecked(k.index()) }.kept;
            cof.sub_kept(kept, v, budget)
        }
    }
}

/// Whether the row work lies past its bound (`Budget::outworked`), or, where
/// the round reduces in sparse rows, `sparse`, and has begun `reached` of
/// its `to_reduce` rows to reduce, `PROJECTED_ROWS` or more, its row work
/// from `start` on projected over them and over its sugar passes the bound
/// (`Budget::projected_past`): the test of `Reducer::within_bound`.
#[inline]
fn past_bound(
    budget: &Budget,
    sparse: bool,
    (start, reached, to_reduce): (u64, usize, usize),
) -> bool {
    let projected =
        sparse && reached >= PROJECTED_ROWS && budget.projected_past(start, reached, to_reduce);
    budget.outworked() || projected
}

// reduce-threads.30 design-checked -- the shared sweeps of a row and a band are called out of line with the boxed share and the reducer's slices alone, and the sweeps on one thread test only whether the reducer shares before their loops, not the shared sweeps called inline in `cancel` and `sweep_band` with the share in the reducer, after which their scans on one thread loaded the reducer's fields again at each column (log 0185-4)
/// The dense row `dense` reduced by `pivots` in every column from `from`
/// on, shared over the call's threads, where `share` shares a row's sweep
/// from `from` (`Share::shares`, `Share::sweep_row`), its entries at the
/// columns without a pivot joining `out`: whether it was shared, and a stop
/// where the budget's check stops the call.
#[inline(never)]
fn share_row<F: Field, D: Module>(
    share: &mut Share<F>,
    field: &F,
    pivots: &Pivoted<'_, F, D>,
    dense: &mut [F::Acc],
    from: MonoId,
    out: &mut Reduced<F>,
    budget: &mut Budget,
) -> Result<bool, Stop> {
    if !share.shares(from, 1) {
        return Ok(false);
    }
    share.sweep_row(field, pivots, dense, from, budget, |_, cols, coefs| {
        out.cols.extend_from_slice(cols);
        out.coefs.extend_from_slice(coefs);
    })
}

/// Band rows 0 to n − 1 of `band` reduced by `pivots` in every column from
/// `from` on, shared over the call's threads, where `share` shares a sweep
/// of n rows from `from` (`Share::shares`, `Share::sweep_band`), each row's
/// entries at the columns without a pivot joining its result in `out`,
/// spent at `site`: whether it was shared, and a stop where the budget's
/// check stops the call.
#[inline(never)]
fn share_band<F: Field, D: Module>(
    share: &mut Share<F>,
    field: &F,
    pivots: &Pivoted<'_, F, D>,
    (band, n, from): (&mut [[F::Acc; BAND]], usize, MonoId),
    out: &mut [Reduced<F>],
    budget: (&mut Budget, Site),
) -> Result<bool, Stop> {
    if !share.shares(from, n) {
        return Ok(false);
    }
    share.sweep_band(field, pivots, (band, n), from, budget, |k, cols, coefs| {
        out[k].cols.extend_from_slice(cols);
        out[k].coefs.extend_from_slice(coefs);
    })
}

/// The reduction of a matrix's rows by its pivots. The dense row, the
/// work vectors, the band, the band rows' work vectors, and the lanes come
/// from the buffers the caller passes, the run's or the inter-reduction's
/// own, and go back to them where the reduction returns its result.
pub(crate) struct Reducer<'a, F: Field, D: Module> {
    field: &'a F,
    basis: &'a Basis<F, D>,
    matrix: &'a Matrix,
    // round-memory-time.9 design-checked -- the pivot array stays one per matrix, handed on with the reduction, not kept from round to round as the dense row is (log 0051-1)
    pub(crate) pivot: Vec<Pivot>,
    /// The rows the reduction made, by their index in `Pivot::New`.
    pub(crate) made: Vec<Reduced<F>>,
    /// How many rows the cofactor tracking has kept, by `keep` and the
    /// back-substitution; `inter_reduce` numbers its rows itself.
    kept: usize,
    /// The dense row, an entry per column of the matrix, zero between two
    /// rows.
    dense: Vec<F::Acc>,
    /// The work vectors a row is built in: `begin` hands them to the row
    /// and `end` takes them back, holding the row's entries, stale until
    /// the next `begin` clears them.
    row_cols: Vec<MonoId>,
    row_coefs: Vec<F::Coef>,
    // row-traffic-time.2 practice-checked: array of structures -- a band's dense rows are one array whose element holds the band's entries of one column side by side, not a dense row per band row; the nearest, martani-2012 §3.5's multiline, keeps the entries of all its rows at a column next to each other in the reducer rows, and reduces the dense rows `temp1` and `temp2` apart (log 0034-1, 0044-1)
    /// The band's dense rows, interleaved by column: empty from `new`
    /// until the reduction's first band (`widen_band`), then an element per
    /// column of the matrix, BAND rows each, zero between two bands.
    pub(crate) band: Vec<[F::Acc; BAND]>,
    /// The work vectors band row k is built in: `begin_band` hands them
    /// to band row k's result and `end_band` takes them back, holding the
    /// row's entries, stale until the next band clears them.
    band_cols: [Vec<MonoId>; BAND],
    band_coefs: [Vec<F::Coef>; BAND],
    // row-scan-time.8 design-checked -- the marks are the reducer's own, allocated at its first marked row, not marks taken from the run's buffers and kept from round to round, which a stopped reduction leaves set (not measured)
    /// A mark per column, set where a write of the marked scan may have
    /// left an entry: empty until the reducer's first marked row, then a
    /// word per `MARK_BITS` columns of the matrix, every mark clear between
    /// two rows.
    marks: Vec<u64>,
    /// Whether the next row takes the marked scan.
    marked: bool,
    /// The columns the counted rows' dense scans would pass, from each
    /// row's start to the matrix's width, and the entries their loads wrote
    /// and the budget counted as subtracted and added, a band's with the
    /// next row counted, both halved every `MARKED_DECAY` rows (`count`).
    passed: u64,
    written: u64,
    /// The rows counted.
    rows: u64,
    /// The budget's entries subtracted and added at the last count.
    counted: u64,
    // gf2-reduction-time.16 design-checked -- the packed rows live in the round's reducer, made at its first reduced row and dropped at its end, not kept in the run's buffers from round to round as the dense row is (log 0125-3)
    /// The round's packed rows: made at the reducer's first reduced row
    /// where it packs (`pack`), None before and where it does not.
    packed: Option<Rows>,
    /// The K columns' words where the reducer reduces in packed rows from
    /// its first reduced row on (`pack`), None where it does not.
    packs: Option<u32>,
    /// The budget's row work when the round's rows to reduce began, the
    /// round's rows to reduce, and the rows of them begun: the projection
    /// of the row work over the round (`within_bound`). 0 each but where
    /// `reduce` set them.
    start: u64,
    to_reduce: usize,
    reached: usize,
    /// The shared sweeps over the call's threads where the reducer shares
    /// them (`sharing`), None where it does not.
    pub(crate) share: Option<Box<Share<F>>>,
    /// The call's crew where a plain round's blocks (`fan_round`) or a
    /// signature round's runs in sparse rows (`sig_batch_round`) reduce in
    /// batches over it, None where they do not.
    fans: Option<Arc<Crew>>,
    /// Whether the round's blocks, which fan out over `fans`, the call's
    /// threads reduce at once (`at_once_round`).
    at_once: bool,
    // unshared-reduce-threads.13 cited-checked: monagan-2007 §2.2 -- to further amortize the cost of memory allocation the merge buffers are reused in the next call rather than freed each time
    /// The lanes of the batches of the blocks or the runs, from the buffers.
    fanout: Lanes<F>,
    /// The board of the blocks the call's threads reduce at once, from the
    /// buffers.
    board: Board<F>,
    /// The jobs the call's helpers ran in the batches of the blocks or the
    /// runs.
    fanned: u64,
    /// The batch the call's thread cut last from a signature round's run in
    /// sparse rows (`sig_cut`), None before the round's first and after a
    /// test of a run's rest started.
    sig_cut: Option<SigCut>,
    /// The call's crew where a plain round's rows to reduce in packed rows
    /// (`batch_round`) or a signature round's runs in packed rows
    /// (`sig_batch_round`) reduce in batches over it, None where they do not.
    batches: Option<Arc<Crew>>,
    /// The batch the call's thread cut last from the round's rows to reduce
    /// or the signature round's order in packed rows (`cut`), None before the
    /// round's first.
    cut: Option<Cut>,
    /// The call's crew where the round's back-substitution runs in batches
    /// over it or splits over it in packed rows (`back_round`), None where
    /// it does not.
    backs: Option<Arc<Crew>>,
    /// The jobs the call's helpers ran in the batches of the round's
    /// back-substitution (`back_batches`), and the parts they ran in its
    /// split in packed rows (`back_substitute_packed`).
    back_fanned: u64,
    /// The scan the buffers asked for.
    #[cfg(test)]
    scan: Scan,
    /// Whether the buffers allow the back-substitution and the
    /// inter-reduction bands.
    #[cfg(test)]
    bands: bool,
}

impl<'a, F: Field, D: Module> Reducer<'a, F, D> {
    /// Takes the dense row, the work vectors, the band, the band rows' work
    /// vectors, the lanes, and the board out of `bufs`: the dense row
    /// cleared and resized to the matrix's width, every entry zero, the
    /// others cleared, their capacity kept, no lane zeroed for the
    /// reduction yet (`Lanes::begin`), and the board as the reduction before
    /// left it (`Board::reset`). The counts start at none, the budget's
    /// entries subtracted and added as `budget` holds them: the reducer's
    /// rows run under it. The first row takes the dense scan, in the test
    /// profile the marked scan where `bufs` asks for it. A stop where
    /// `blocks::room` refuses the dense row or the pivot array.
    pub(crate) fn new(
        field: &'a F,
        basis: &'a Basis<F, D>,
        matrix: &'a Matrix,
        bufs: &mut Buffers<F>,
        budget: &Budget,
    ) -> Result<Reducer<'a, F, D>, Stop> {
        // round-memory-time.5 design-checked -- a reduction takes the dense row zeroed whole, every entry up to the matrix's width written zero, not the dense row the reduction before left trusted to be zero and only the entries past its length written (log 0051-1)
        let mut dense = std::mem::take(&mut bufs.dense);
        dense.clear();
        blocks::room_for(&dense, matrix.columns())?;
        blocks::room_of::<Pivot>(matrix.columns())?;
        dense.resize(matrix.columns(), F::Acc::default());
        let mut row_cols = std::mem::take(&mut bufs.row_cols);
        let mut row_coefs = std::mem::take(&mut bufs.row_coefs);
        row_cols.clear();
        row_coefs.clear();
        let mut band = std::mem::take(&mut bufs.band);
        band.clear();
        let mut band_cols = std::mem::take(&mut bufs.band_cols);
        let mut band_coefs = std::mem::take(&mut bufs.band_coefs);
        band_cols.iter_mut().for_each(Vec::clear);
        band_coefs.iter_mut().for_each(Vec::clear);
        let mut fanout = std::mem::replace(&mut bufs.fanout, Lanes::new());
        fanout.begin();
        let board = std::mem::replace(&mut bufs.board, Board::new());
        let (subtracted, added) = budget.counts();
        let red = Reducer {
            field,
            basis,
            matrix,
            pivot: vec![Pivot::None; matrix.columns()],
            made: Vec::new(),
            kept: 0,
            dense,
            row_cols,
            row_coefs,
            band,
            band_cols,
            band_coefs,
            marks: Vec::new(),
            marked: false,
            passed: 0,
            written: 0,
            rows: 0,
            counted: subtracted + added,
            packed: None,
            packs: None,
            start: 0,
            to_reduce: 0,
            reached: 0,
            share: None,
            fans: None,
            at_once: false,
            fanout,
            board,
            fanned: 0,
            sig_cut: None,
            batches: None,
            cut: None,
            backs: None,
            back_fanned: 0,
            #[cfg(test)]
            scan: bufs.scan,
            #[cfg(test)]
            bands: bufs.bands,
        };
        #[cfg(test)]
        let red = {
            let mut red = red;
            red.take_marked(red.scan.marks(false));
            red
        };
        Ok(red)
    }

    /// Sets whether the next row takes the marked scan, and where it does
    /// makes the marks (`make_marks`).
    fn take_marked(&mut self, marked: bool) {
        if marked {
            self.make_marks();
        }
        self.marked = marked;
    }

    // row-scan-time.8 design-checked -- the marks are the reducer's own, allocated at its first marked row, not marks taken from the run's buffers and kept from round to round, which a stopped reduction leaves set (not measured)
    /// Makes the marks where they are empty: a word per `MARK_BITS` columns
    /// of the matrix, every mark clear.
    fn make_marks(&mut self) {
        if self.marks.is_empty() {
            self.marks = vec![0; self.dense.len().div_ceil(MARK_BITS)];
        }
    }

    /// Makes the reducer share its long sweeps over the threads of `share`,
    /// a share of its matrix, from its first made row on (reduce-threads.1):
    /// a row's sweep in the dense scan where no cofactors are tracked, and a
    /// band's where no band row has its lead yet, each where `share` shares
    /// it (`Share::shares`).
    pub(crate) fn sharing(&mut self, share: Share<F>) {
        debug_assert!(
            self.made.is_empty(),
            "a reducer shares from before its first made row"
        );
        self.share = Some(Box::new(share));
    }

    /// Makes the reducer of a round share its long sweeps over the call's
    /// threads (`sharing`) where the call may use more than one, `C` tracks
    /// no cofactors, the round reduces in no packed rows, its matrix's rows
    /// hold `entries` entries a range in the mean (`share::long`), the bound
    /// its caller asks for, `share::SHARE_ENTRIES` or
    /// `share::BLOCK_SHARE_ENTRIES`, and a sweep of its matrix may be
    /// shared (`share::worth`), its matrix's mass
    /// (`share::mass`) and its share (`Share::new`) spent as they say. The
    /// mass is `mass` where the round made it already (`sig_batch_round`).
    /// A round that takes blocks at once (`at_once_round`) shares nothing.
    /// The call's crew is spawned at the call's first round that shares
    /// (`Budget::crew`), `Halt::Threads` where the system refuses a helper.
    /// A stop where the budget's check stops the call.
    fn share_round<M: Format, C: Cofactors<F, M>>(
        &mut self,
        mass: Option<Vec<u64>>,
        entries: u64,
        budget: &mut Budget,
    ) -> Result<(), Halt> {
        let threads = budget.threads().get();
        // unshared-rounds-eight-threads.9 design-checked -- a signature round whose runs reduce in batches shares its sweeps by the share's own rule, as every other round does, a cut of few jobs reducing its units on the spot with their sweeps shared (sig_least), not the jobs' sweeps shared, nor no share in a round that batches, nor no batch in a round that shares (log 0195-1, 0195-4)
        if threads == 1
            || C::TRACKS
            || self.packs.is_some()
            || self.at_once
            || !share::long(self.matrix, threads, entries)
        {
            return Ok(());
        }
        let mass = match mass {
            Some(mass) => mass,
            None => share::mass(self.matrix, budget)?,
        };
        if !share::worth(&mass) {
            return Ok(());
        }
        let crew = budget.crew()?;
        let share = Share::new(crew, self.matrix, mass, budget)?;
        self.sharing(share);
        Ok(())
    }

    /// Makes the reducer's blocks fan out over the call's crew
    /// (`reduce_blocks`) where the call may use more than one thread, `C`
    /// tracks no cofactors, the round reduces in no packed rows, the reducer
    /// shares no sweep (`share_round`), which a round whose matrix takes
    /// bands asks for by `share::BLOCK_SHARE_ENTRIES` (`reduce`), and the
    /// matrix holds
    /// `fanout::FANOUT_ENTRIES` entries or more (`fanout::reaches`). The
    /// call's crew is spawned at the call's first round that shares or fans
    /// out (`Budget::crew`), `Halt::Threads` where the system refuses a
    /// helper.
    fn fan_round<M: Format, C: Cofactors<F, M>>(
        &mut self,
        budget: &mut Budget,
    ) -> Result<(), Halt> {
        if budget.threads().get() == 1
            || C::TRACKS
            || self.packs.is_some()
            || self.share.is_some()
            || !fanout::reaches(self.matrix.entries())
        {
            debug_assert!(!self.at_once, "a round that takes blocks at once fans out");
            return Ok(());
        }
        self.fans = Some(budget.crew()?);
        Ok(())
    }

    // blocks-at-once-threads.19 design-checked -- a round reduces its blocks at once over a field of one lane alone, at which every nonzero leading entry has an inverse, so that no thread of the blocks meets a misfit, not over every field with a misfit raised by the thread that meets it and returned once every thread has left; a plain run combines rows over a field of one lane alone, its learn runs over two lanes listening (not measured)
    /// Makes the round reduce its rows to reduce in blocks at once over the
    /// call's threads (`at_once`), in place of a share of its sweeps
    /// (`share_round`) and of the batches of one block (`fan_block`), where
    /// the call may use more than one thread, `C` tracks no cofactors, the
    /// round reduces in no packed rows, the field has one lane, the matrix
    /// holds `fanout::FANOUT_ENTRIES` entries or more (`fanout::reaches`),
    /// and its `rows` rows to reduce take blocks at once (`takes_at_once`).
    /// The round's run combines rows. Its blocks then fan out over the
    /// call's crew (`fan_round`).
    fn at_once_round<M: Format, C: Cofactors<F, M>>(&mut self, rows: usize, budget: &Budget) {
        let threads = budget.threads().get();
        self.at_once = threads > 1
            && !C::TRACKS
            && self.packs.is_none()
            && F::LANES == 1
            && fanout::reaches(self.matrix.entries())
            && takes_at_once(rows, threads);
    }

    /// The rows of a plain round's first block of combinations and of every
    /// block after one that made a pivot (`reduce_blocks`): `FAN_BLOCK` where
    /// the blocks fan out (`fan_round`) and `bands` holds, `BLOCK` else. A
    /// block of more rows has grown.
    fn block_rows(&self, bands: bool) -> usize {
        if bands && self.fans.is_some() {
            FAN_BLOCK
        } else {
            BLOCK
        }
    }

    /// Makes the reducer of a signature round reduce its runs in batches
    /// over the call's crew where the call may use more than one thread and
    /// `C` tracks no cofactors: in packed rows by the batches of `cut` where
    /// its reductants batch (`packed::batches`), in sparse rows by the jobs
    /// of `sig_take` where its estimated work does (`sig_work`,
    /// `sig_reaches`). A round in sparse rows whose given rows times entries
    /// fall short of it takes no mass. The call's crew is spawned at the
    /// call's first round that shares, fans out, or batches (`Budget::crew`),
    /// `Halt::Threads` where the system refuses a helper. Returns the
    /// matrix's mass (`share::mass`) where the round made it, for
    /// `share_round`, and a stop where the budget's check stops the call.
    fn sig_batch_round<M: Format, C: Cofactors<F, M>>(
        &mut self,
        budget: &mut Budget,
    ) -> Result<Option<Vec<u64>>, Halt> {
        let threads = budget.threads().get();
        if threads == 1 || C::TRACKS {
            return Ok(None);
        }
        if self.packs.is_some() {
            if packed::batches(threads, self.matrix.given) {
                self.batches = Some(budget.crew()?);
            }
            return Ok(None);
        }
        let bound = (self.matrix.given as u64).saturating_mul(self.matrix.entries() as u64);
        if !sig_reaches(bound) {
            return Ok(None);
        }
        let mass = share::mass(self.matrix, budget)?;
        if sig_reaches(sig_work(self.matrix, &mass, budget)?) {
            self.fans = Some(budget.crew()?);
        }
        Ok(Some(mass))
    }

    // gf2-packed-reduce-threads.15 design-checked -- a round batches where its rows to reduce number BATCH_ROWS = 128 or more, not every round in packed rows on more than one thread, nor from 256 rows (log 0193-3)
    /// Makes the reducer of a plain round in packed rows reduce its rows to
    /// reduce in batches over the call's crew (`cut`) where the round's
    /// `rows` rows to reduce batch on the call's threads (`packed::batches`).
    /// The call's crew is spawned at the call's first round that shares,
    /// fans out, or batches (`Budget::crew`), `Halt::Threads` where the
    /// system refuses a helper.
    fn batch_round(&mut self, rows: usize, budget: &mut Budget) -> Result<(), Halt> {
        if self.packs.is_none() || !packed::batches(budget.threads().get(), rows) {
            return Ok(());
        }
        self.batches = Some(budget.crew()?);
        Ok(())
    }

    // backsub-eight-threads.6 design-checked -- matrix::reduce takes the call's crew for the back-substitution before it, where the call may use more than one thread, the back-substitution takes bands, the round reduced in no packed rows, and it made BACK_ROWS rows or more, not the crew taken inside back_substitute, which returns Stop and not Halt::Threads, nor taken at every round on more than one thread (not measured)
    // gf2-packed-backsub-threads.10 design-checked -- matrix::reduce takes the call's crew for the back-substitution of a round in packed rows before it, by back_round, where the call may use more than one thread and the round made SPLIT_ROWS rows or more, not the crew taken inside back_substitute_packed, which returns Stop and not Halt::Threads (not measured)
    /// Makes the round's back-substitution run over the call's crew. A
    /// round that reduced in packed rows splits it (`back_substitute_packed`,
    /// `packed::Rows::back_substitute_split`) where the call may use more
    /// than one thread and the round made `packed::split::SPLIT_ROWS` rows
    /// or more (`packed::split::spreads`). Any other round runs it in
    /// batches (`back_substitute`, `back_batches`) where the call may use
    /// more than one thread, the back-substitution takes bands
    /// (`bands_in_echelon`), which it takes in no round that tracks
    /// cofactors, and the round made `BACK_ROWS` rows or more
    /// (`back_spreads`). The call's crew is spawned at its first use
    /// (`Budget::crew`), `Halt::Threads` where the system refuses a helper.
    fn back_round<M: Format, C: Cofactors<F, M>>(
        &mut self,
        budget: &mut Budget,
    ) -> Result<(), Halt> {
        let threads = budget.threads().get();
        let spreads = if self.packed.is_some() {
            packed::split::spreads(threads, self.made.len())
        } else {
            threads > 1 && self.bands_in_echelon::<M, C>() && back_spreads(self.made.len())
        };
        if spreads {
            self.backs = Some(budget.crew()?);
        }
        Ok(())
    }

    // gf2-packed-reduce-threads.16 design-checked -- the round line's fanned counts the helpers' parts of the packed batches and flow beside the jobs of the blocks' batches, not a field of their own (not measured)
    // unshared-rounds-eight-threads.11 design-checked -- the round line's fanned of a signature round counts the jobs its helpers ran and the parts of its packed batches and flow, one sum the plain round takes too, not a field of its own, nor the sum written twice (not measured)
    /// The jobs the call's helpers ran in the reduction's batches of blocks
    /// or runs (`fanout::run`), and the parts they ran in its flow and
    /// batches in packed rows (`packed::Rows::jobs`).
    fn fanned(&self) -> u64 {
        self.fanned + self.packed.as_ref().map_or(0, Rows::jobs)
    }

    /// The fewest jobs of a cut of a signature round's run in sparse rows
    /// that runs a batch (`sig_cut`, `sig_take`): `SIG_JOBS` where the round
    /// shares its sweeps (`share_round`), else 2. A cut of fewer jobs has its
    /// units reduced on the spot, each sweep shared where the round shares.
    fn sig_least(&self) -> usize {
        if self.share.is_some() { SIG_JOBS } else { 2 }
    }

    /// What the signature round of `order` does with the row at position k
    /// at its turn, by the pivots as set now (`Turn`).
    fn turn(&self, order: SigOrder<'_>, k: usize) -> Turn {
        debug_assert!(
            k < order.rows.len(),
            "position {k} past the order's {len} rows",
            len = order.rows.len()
        );
        let r = order.rows[k];
        if r.index() < order.given {
            return Turn::Reduces;
        }
        if self.pivot[self.matrix.lead(r).index()].is_none() {
            return Turn::Sets;
        }
        // gfp-unsolved.13 cited-checked: eder-2017 §6.2, Lemma (singular criterion) -- for any signature T exactly one element needs to be handled
        if k > 0 && order.sigs[order.rows[k - 1].index()] == order.sigs[r.index()] {
            return Turn::Passes;
        }
        Turn::Reduces
    }

    // unshared-rounds-eight-threads.2 design-checked -- a batch holds the run's next units from the row the order reaches, passing the rows the round passes, and ends before the first reducer row whose column has no pivot as set at the cut, which may set its pivot at its turn, not a batch across such a row with its pivot set between two jobs, nor the run's end found after the batch (not measured)
    // unshared-rounds-eight-threads.14 design-checked -- the cut's walk over the order spends nothing, each row it walks spent at its turn as one thread spends it, not PROBE units a position at the cut as the scan of a run's rest spends them (not measured)
    /// The rows of the signature round's run of `order` from position `at`
    /// on, as the pivots stand now (`turn`), the walk of a cut (`sig_cut`,
    /// `cut`): None for each row the round passes, and the positions of each
    /// unit it reduces, from its first row to past its last
    /// (`SigOrder::unit_end`), ending before the first row that sets its
    /// pivot or at the order's end. The walk spends nothing.
    fn run_units<'s>(
        &'s self,
        order: SigOrder<'s>,
        at: usize,
    ) -> impl Iterator<Item = Option<(usize, usize)>> + 's {
        let mut k = at;
        std::iter::from_fn(move || {
            if k >= order.rows.len() {
                return None;
            }
            match self.turn(order, k) {
                Turn::Sets => None,
                Turn::Passes => {
                    k += 1;
                    Some(None)
                }
                Turn::Reduces => {
                    let end = order.unit_end(k);
                    let unit = (k, end);
                    k = end;
                    Some(Some(unit))
                }
            }
        })
    }

    /// The sweeps the reducer shared, its share dropped: 0 where it did not
    /// share. A made row's offsets at the cuts are its keep's, so no sweep
    /// shares after the back-substitution, which rewrites the made rows.
    fn unshare(&mut self) -> u64 {
        self.share.take().map_or(0, |share| share.sweeps)
    }

    /// Whether every entry of the dense row is zero.
    #[cfg(test)]
    pub(crate) fn dense_is_zero(&self) -> bool {
        self.dense.iter().all(|e| *e == F::Acc::default())
    }

    // row-scan-time.2 tuned-checked -- a row takes the marked scan where the columns the dense scans of the rows before it would pass exceed twice the entries those rows wrote, once four rows are counted, not the marked scan for the rest of the matrix once the counts first say so, a ratio of 8 or 1, nor the scan chosen once per matrix from its shape (log 0072-1)
    // row-scan-time.3 transferred-checked: operating systems, aging (use counters halved periodically) -- carried into the counts that choose the scan: both counts are halved every 64 rows, so that they weigh the recent rows, not counts over every row of the matrix (log 0072-1)
    // row-scan-time.4 design-checked -- the entries written are the budget's counts of entries subtracted and added, read once a row, beside the load's length, not a count kept in the reducer at each row operation of the scan (log 0072-1)
    /// Counts the row just reduced from `from`, in either scan: the columns
    /// its dense scan would pass, and the entries the budget counted as
    /// subtracted and added since the last count, the row's own and those of
    /// the bands added or swept since, beside the load's length `reduce`
    /// counted. Every `MARKED_DECAY` rows both
    /// counts are halved. Then chooses the next row's scan: marked where
    /// `MARKED_ROWS` rows or more are counted and the columns passed exceed
    /// `MARKED_RATIO` times the entries written. In the test profile the
    /// buffers' scan may fix the choice (`Scan::marks`).
    fn count(&mut self, from: MonoId, budget: &Budget) {
        debug_assert!(
            from.index() <= self.dense.len(),
            "a start of {from} past the matrix's {len} columns",
            len = self.dense.len()
        );
        self.passed += (self.dense.len() - from.index()) as u64;
        let (subtracted, added) = budget.counts();
        let now = subtracted + added;
        debug_assert!(
            now >= self.counted,
            "the budget's {now} entries below the {counted} counted: the reducer runs under \
             the budget it was made with",
            counted = self.counted
        );
        self.written += now - self.counted;
        self.counted = now;
        self.rows += 1;
        if self.rows.is_multiple_of(MARKED_DECAY) {
            self.passed /= 2;
            self.written /= 2;
        }
        let chosen =
            self.rows >= MARKED_ROWS && self.passed > MARKED_RATIO.saturating_mul(self.written);
        #[cfg(test)]
        let chosen = self.scan.marks(chosen);
        self.take_marked(chosen);
    }

    /// Gives the dense row, the work vectors, the band, the band rows' work
    /// vectors, the lanes, and the board back to `bufs`.
    pub(crate) fn give_back(&mut self, bufs: &mut Buffers<F>) {
        bufs.dense = std::mem::take(&mut self.dense);
        bufs.row_cols = std::mem::take(&mut self.row_cols);
        bufs.row_coefs = std::mem::take(&mut self.row_coefs);
        bufs.band = std::mem::take(&mut self.band);
        bufs.band_cols = std::mem::take(&mut self.band_cols);
        bufs.band_coefs = std::mem::take(&mut self.band_coefs);
        bufs.fanout = std::mem::replace(&mut self.fanout, Lanes::new());
        bufs.board = std::mem::replace(&mut self.board, Board::new());
    }

    // gf2-signature-losses.5 design-checked -- the bound on the row work is read once per row, or per combination or band of combinations, before it is reduced, in the plain round's row loops, not at the budget's full checks, which return the caller's Stop, nor at a round's end (not measured)
    // gf2-bound-losses.2 design-checked -- the projection holds where the round reduces in sparse rows, not in a round in packed rows, whose first block reduces the early pivots to their reduced rows, which projected over mqbool-21's round 4 halted it (log 0131-1, 0131-2)
    /// `Halt::Outworked`, the buffers given back to `bufs`, where the row
    /// work lies past its bound (`Budget::outworked`), or where the round
    /// reduces in sparse rows, has begun `PROJECTED_ROWS` of its rows to
    /// reduce or more, and its row work projected over them and over its
    /// sugar passes the bound (`Budget::projected_past`, gf2-bound-losses.1,
    /// gf2-build-time.3).
    #[inline]
    fn within_bound(&mut self, budget: &Budget, bufs: &mut Buffers<F>) -> Result<(), Halt> {
        let sparse = self.packs.is_none();
        if past_bound(budget, sparse, (self.start, self.reached, self.to_reduce)) {
            self.give_back(bufs);
            return Err(Halt::Outworked);
        }
        Ok(())
    }

    /// Whether the back-substitution and the inter-reduction take bands
    /// where `C` tracks the cofactors: where a reduction may (`may_band`),
    /// and in the test profile where the buffers allow it.
    #[allow(
        clippy::unused_self,
        reason = "the test profile reads the buffers' switch from the reducer"
    )]
    fn bands_in_echelon<M: Format, C: Cofactors<F, M>>(&self) -> bool {
        #[cfg(test)]
        if !self.bands {
            return false;
        }
        may_band::<F, M, C>()
    }

    // round-memory-time.1 cited-checked: monagan-2007 §2.2 -- the merge buffers grow dynamically, and to further amortize the cost of memory allocation they are reused in the next call rather than freed each time
    /// A row made from row `r` of the matrix, its vectors the work vectors,
    /// empty.
    fn begin(&mut self, r: RowId) -> Reduced<F> {
        let mut cols = std::mem::take(&mut self.row_cols);
        let mut coefs = std::mem::take(&mut self.row_coefs);
        cols.clear();
        coefs.clear();
        Reduced {
            row: r,
            cols,
            coefs,
            kept: KeepId::NONE,
        }
    }

    // round-memory-time.2 design-checked -- a nonzero row is copied into vectors of its length when its reduction ends, and a row that reduced to zero allocates nothing, not the row handed the work vectors themselves with new ones taken for the next row, nor the work vectors shrunk in place (log 0051-1)
    /// The row `out` with its entries copied into vectors of its length, and
    /// the work vectors back in the reducer. A row of no entry allocates
    /// nothing. A stop where `blocks::room` refuses the copies.
    fn end(&mut self, mut out: Reduced<F>) -> Result<Reduced<F>, Stop> {
        blocks::room(size_of_val(out.cols.as_slice()))?;
        blocks::room(size_of_val(out.coefs.as_slice()))?;
        let cols = out.cols.as_slice().to_vec();
        let coefs = out.coefs.as_slice().to_vec();
        self.row_cols = std::mem::replace(&mut out.cols, cols);
        self.row_coefs = std::mem::replace(&mut out.coefs, coefs);
        Ok(out)
    }

    /// Row r's coefficients (`row_coefs`).
    fn coefs(&self, r: RowId) -> &'a [F::Coef] {
        row_coefs(self.matrix, self.basis, r)
    }

    // f4-gfp.7 cited-checked: monagan-2015 §2.2 -- a row is cancelled wherever a pivot is known, a nonzero result made monic and inserted as a pivot; it does not pay to perform only top reductions
    /// Reduces row r by the pivots in every column from `from` on: the
    /// entries left, in increasing column order, not made monic. The columns
    /// before `from` must hold no entry of the row but its leading one,
    /// which is kept as it is. The cofactor tracking hears of every
    /// subtraction, and the budget of every row operation (`cancel`). The
    /// row is built in the work vectors and copied at its length (`end`).
    /// Where the reducer packs (`pack`), the row is reduced in the round's
    /// packed rows instead (`reduce_packed`). A stop where the budget's
    /// check stops the call.
    pub(crate) fn reduce<M: Format, C: Cofactors<F, M>>(
        &mut self,
        r: RowId,
        from: MonoId,
        cof: &mut C,
        budget: &mut Budget,
    ) -> Result<Reduced<F>, Stop> {
        if self.packs.is_some() {
            debug_assert!(!C::TRACKS, "no cofactors of a packed reduction");
            return self.reduce_packed(r, from, budget);
        }
        let f = self.field;
        let cols = self.matrix.row(r);
        let coefs = self.coefs(r);
        // SAFETY: a matrix's columns lie below its width, the dense row's
        // length (`columns`), and row r has a coefficient per column.
        by_width!(cols, |c| unsafe { f.load(&mut self.dense, c, coefs) });
        // row-scan-time.4 design-checked -- the entries written are the budget's counts of entries subtracted and added, read once a row, beside the load's length, not a count kept in the reducer at each row operation of the scan (log 0072-1)
        self.written += cols.len() as u64;
        let lead = cols.lead();
        if self.marked {
            // The lead before `from` is taken outside the scan.
            let marked = if lead < from { cols.tail() } else { cols };
            by_width!(marked, |c| mark(&mut self.marks, c));
        }
        cof.start(r);
        let mut out = self.begin(r);
        if lead < from {
            out.cols.push(lead);
            out.coefs.push(f.take(&mut self.dense[lead.index()]));
        }
        self.cancel(from, &mut out, cof, budget)?;
        self.end(out)
    }

    /// Makes the reducer reduce in packed rows from its first reduced row
    /// on (`reduce_packed`), its K columns taking `words` words
    /// (`packed::packs`). The field packs, and no row has been reduced.
    fn pack(&mut self, words: u32) {
        debug_assert!(F::PACKS && F::LANES == 1, "a field that packs, of one lane");
        debug_assert!(
            self.packed.is_none() && self.made.is_empty() && self.rows == 0,
            "no row reduced before the reducer packs"
        );
        self.packs = Some(words);
    }

    // gf2-reduction-time.5 cited-checked: faugere-2010 §3.3, attributes it to Lachartre 2008 [11] -- the pivot rows are reduced by themselves, B ← A⁻¹B, A only read and kept sparse, B written; makarim-2017 §4 -- instead of adding a reducible term to the output to later cancel it again, a tail-reduced basis multiple of the term's leading monomial is obtained and its full-reduced tail subtracted
    /// Reduces row r by the pivots in every column from `from` on, as
    /// `reduce` does, in the round's packed rows (`packed::Rows::reduce`),
    /// which the reducer's first such row makes from the pivots set then:
    /// the entries left, in increasing column order, each coefficient 1.
    /// The columns before `from` must hold no entry of the row but its
    /// leading one, which is kept as it is. The row is built in the work
    /// vectors and copied at its length (`end`). No cofactors are tracked.
    /// A stop where the budget's check stops the call.
    fn reduce_packed(
        &mut self,
        r: RowId,
        from: MonoId,
        budget: &mut Budget,
    ) -> Result<Reduced<F>, Stop> {
        let (f, matrix) = (self.field, self.matrix);
        let cols = matrix.row(r);
        let lead = cols.lead();
        let mut out = self.begin(r);
        let rest = if lead < from {
            out.cols.push(lead);
            out.coefs.push(self.coefs(r)[0]);
            cols.tail()
        } else {
            cols
        };
        self.packed_rows()?
            .reduce(rest, |q| matrix.row(q), &mut out.cols, budget)?;
        out.coefs.resize(out.cols.len(), f.coef(1));
        self.end(out)
    }

    /// The round's packed rows, made from the pivots set now where the
    /// reducer has none yet: at its first reduced row, or at its first
    /// batch (`cut`). The reducer packs. A stop where `blocks::room` refuses
    /// the rows' tables.
    fn packed_rows(&mut self) -> Result<&mut Rows, Stop> {
        let pivot = &self.pivot;
        let packed = match &mut self.packed {
            Some(packed) => packed,
            slot @ None => slot.insert(Rows::new(pivot.iter().map(|p| match *p {
                Pivot::Row(q) => Some(q),
                Pivot::None | Pivot::New(_) => None,
            }))?),
        };
        debug_assert_eq!(
            self.packs.map(|words| words as usize),
            Some(packed.words()),
            "the K columns' words where the reducer packs"
        );
        Ok(packed)
    }

    /// Row r of the last batch, the batch's i-th row handed to the crew
    /// (`cut`), finished in the round's packed rows
    /// (`packed::Rows::finish`): the entries left of its reduction by every
    /// pivot set before it, in increasing column order, each coefficient 1,
    /// the row `reduce_packed` makes of it from its leading column. The row
    /// is built in the work vectors and copied at its length (`end`). A stop
    /// where the budget's check stops the call.
    fn finish_packed(
        &mut self,
        r: RowId,
        i: usize,
        budget: &mut Budget,
    ) -> Result<Reduced<F>, Stop> {
        let f = self.field;
        let mut out = self.begin(r);
        self.packed_rows()?.finish(i, &mut out.cols, budget)?;
        out.coefs.resize(out.cols.len(), f.coef(1));
        self.end(out)
    }

    /// Sets row r as the pivot of column c, its leading column, which has
    /// none. Where the round has its packed rows, after its first reduced
    /// row, the row's packed row is stored first (`packed::Rows::set_later`).
    /// A stop where the budget's check stops the call.
    fn set_row(&mut self, c: usize, r: RowId, budget: &mut Budget) -> Result<(), Stop> {
        debug_assert!(
            self.pivot.get(c).is_some_and(|p| p.is_none()) && self.matrix.lead(r).index() == c,
            "row {r} leads column {c}, which has no pivot"
        );
        if let Some(packed) = self.packed.as_mut() {
            let matrix = self.matrix;
            packed.set_later(matrix.row(r), |q| matrix.row(q), budget)?;
        }
        self.pivot[c] = Pivot::Row(r);
        Ok(())
    }

    /// Given row r of the inter-reduction (`inter_reduce`) reduced on its
    /// own from the column after its lead (`reduce`), and kept by the
    /// cofactor tracking as its kept row `kept`. A stop where the budget's
    /// check stops the call.
    fn reduce_given<M: Format, C: Cofactors<F, M>>(
        &mut self,
        r: RowId,
        kept: usize,
        cof: &mut C,
        budget: &mut Budget,
    ) -> Result<Reduced<F>, Stop> {
        let after_lead = MonoId::at(self.matrix.lead(r).index() + 1);
        let mut row = self.reduce(r, after_lead, cof, budget)?;
        cof.keep(budget)?;
        row.kept = KeepId::at(kept);
        Ok(row)
    }

    /// The entry at column c of the dense row, set to zero and cancelled by
    /// the pivot of c, and where `MARKED` holds the pivot row's tail marked
    /// (`cancel_at`): the entry's value where it is nonzero and c has no
    /// pivot, None else. The cofactor tracking hears of the subtraction, and
    /// the budget is spent the subtracted row's length, counted as
    /// subtracted. A stop where the budget's check stops the call.
    #[inline(always)]
    fn cancel_entry<const MARKED: bool, M: Format, C: Cofactors<F, M>>(
        &mut self,
        c: usize,
        cof: &mut C,
        budget: &mut Budget,
    ) -> Result<Option<F::Coef>, Stop> {
        let pivots = Pivoted {
            matrix: self.matrix,
            basis: self.basis,
            pivot: &self.pivot,
            made: &self.made,
        };
        let made = &self.made;
        cancel_at::<MARKED, F, _, Budget>(
            self.field,
            &pivots,
            (&mut self.dense, &mut self.marks),
            c,
            &mut |p, v, budget| heard::<F, M, C>((&mut *cof, made), p, v, budget),
            budget,
        )
    }

    /// Reduces the dense row by the pivots in every column from `from` on:
    /// an entry at a column with a pivot is cancelled, and one at a column
    /// without joins `out` (`sweep_row_from`). The cofactor tracking hears of
    /// every subtraction, and each subtraction spends the subtracted row's
    /// length. The row takes the scan the counts chose before it: every
    /// column from `from` on, or the marked columns alone, which hold every
    /// entry the row's writes may have left. Where the reducer shares
    /// (`sharing`) and `C` tracks no cofactors, the dense scan is shared
    /// over the call's threads where the share shares it
    /// (`Share::sweep_row`). The scan is spent at `Site::Scan` (`scanned`),
    /// and then the row is counted (`count`). A stop where the budget's
    /// check stops the call, the dense row and the marks then not zero.
    fn cancel<M: Format, C: Cofactors<F, M>>(
        &mut self,
        from: MonoId,
        out: &mut Reduced<F>,
        cof: &mut C,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        debug_assert_eq!(self.pivot.len(), self.dense.len(), "a pivot a column");
        let pivots = Pivoted {
            matrix: self.matrix,
            basis: self.basis,
            pivot: &self.pivot,
            made: &self.made,
        };
        let made = &self.made;
        let mut hear =
            |p, v, budget: &mut Budget| heard::<F, M, C>((&mut *cof, made), p, v, budget);
        let row = (&mut self.dense[..], &mut self.marks[..]);
        if self.marked {
            sweep_row_from::<true, F, _, _>(
                self.field, &pivots, row, from, out, &mut hear, budget,
            )?;
        } else {
            let shared = match self.share.as_deref_mut() {
                Some(share) if !C::TRACKS => {
                    share_row(share, self.field, &pivots, row.0, from, out, budget)?
                }
                Some(_) | None => false,
            };
            if shared {
                // call-stop-latency.16 design-checked -- a scan of a row spends what it reads, the columns it passes, the words of the marks, or the entries of a made row's tail, a unit each, once per row, not the scan unspent and bounded by the rows' ticks (matrix-stop-latency.4) (not measured)
                budget.spend(scanned(false, (row.0.len(), row.1.len()), from), Site::Scan)?;
            } else {
                sweep_row_from::<false, F, _, _>(
                    self.field, &pivots, row, from, out, &mut hear, budget,
                )?;
            }
        }
        // The scan the row took: `count` chooses the next row's.
        self.count(from, budget);
        Ok(())
    }

    /// The units of the scan of a row from `from`, in the scan the counts
    /// chose for it (`scanned`).
    fn scanned(&self, from: MonoId) -> usize {
        scanned(self.marked, (self.dense.len(), self.marks.len()), from)
    }

    /// The dense row gains k times row r, its columns marked where the row
    /// takes the marked scan, and the budget is spent the row's length,
    /// counted as added (`load_row`). A stop where the budget's check stops
    /// the call.
    pub(crate) fn add(&mut self, r: RowId, k: F::Coef, budget: &mut Budget) -> Result<(), Stop> {
        let row = (self.matrix.row(r), self.coefs(r));
        let marks = self.marked.then_some(&mut self.marks[..]);
        load_row(self.field, (&mut self.dense, marks), row, k, budget)
    }

    /// Reduces the dense row as loaded, a combination of rows, by the pivots
    /// in every column from `from` on, as `reduce` does. The columns before
    /// `from` must hold no entry. The entries left, in increasing column
    /// order, not made monic, as made from row `r`, built as `reduce` builds
    /// it, and spent as `reduce` spends. `C` tracks no cofactors.
    pub(crate) fn reduce_loaded<M: Format, C: Cofactors<F, M>>(
        &mut self,
        r: RowId,
        from: MonoId,
        cof: &mut C,
        budget: &mut Budget,
    ) -> Result<Reduced<F>, Stop> {
        let mut out = self.begin(r);
        self.cancel(from, &mut out, cof, budget)?;
        self.end(out)
    }

    // signature-zero-time.7 design-checked -- a combination stops at its first nonzero entry in a column without a pivot, which shows it nonzero, not reduced to its end (log 0049-1)
    /// Whether the dense row as loaded, a combination of rows, reduces to
    /// zero by the pivots in every column from `from` on, as `cancel`
    /// reduces it, in the scan `cancel` would take, but making no row: false
    /// at the first nonzero entry in a column without a pivot, after the
    /// dense row is set to zero from that column on. The columns before
    /// `from` must hold no entry. The dense row and the marks are zero after
    /// either, the combination is counted (`count`), and its scan spent as
    /// in `cancel`, the dense row's fill from the exit's column counted as
    /// the columns it passes. Each row operation spends its row's length
    /// right after it, as in `cancel`. No cofactor tracking hears of it. A
    /// stop where the budget's check stops the call, the dense row and the
    /// marks then not zero.
    fn reduces_to_zero<M: Format>(
        &mut self,
        from: MonoId,
        budget: &mut Budget,
    ) -> Result<bool, Stop> {
        debug_assert_eq!(self.pivot.len(), self.dense.len(), "a pivot a column");
        let zero = 'scan: {
            if self.marked {
                // row-scan-time.1 practice-checked: sparse accumulator -- the marked scan visits the columns whose mark a load, an addition, or a row operation of the row set, in increasing column order, each mark cleared as read, not every column from the row's start, the row's reach in the graph of the pivot rows found before the numerical work, a heap of the columns written, nor the scan ended at the last column a row operation reached (log 0072-1)
                let mut w = first_word(&self.marks, self.dense.len(), from);
                while let Some(c) = next_marked(&mut self.marks, &mut w) {
                    let left =
                        self.cancel_entry::<true, M, NoCofactors>(c, &mut NoCofactors, budget)?;
                    if left.is_some() {
                        // row-scan-time.9 design-checked -- the marked exit at a column without a pivot zeroes the entries at the marks from that column on and clears the marks, not the dense row filled with zeros to its end and every word cleared (not measured)
                        while let Some(c) = next_marked(&mut self.marks, &mut w) {
                            debug_assert!(
                                c < self.dense.len(),
                                "column {c} past the matrix's {len}",
                                len = self.dense.len()
                            );
                            // SAFETY: a mark's column lies below the dense
                            // row's length (`mark`).
                            unsafe { *self.dense.get_unchecked_mut(c) = F::Acc::default() };
                        }
                        break 'scan false;
                    }
                }
            } else {
                for c in from.index()..self.dense.len() {
                    let left =
                        self.cancel_entry::<false, M, NoCofactors>(c, &mut NoCofactors, budget)?;
                    if left.is_some() {
                        self.dense[c..].fill(F::Acc::default());
                        break 'scan false;
                    }
                }
            }
            true
        };
        // The scan the row took: `count` chooses the next row's.
        let scanned = self.scanned(from);
        self.count(from, budget);
        // call-stop-latency.16 design-checked -- a scan of a row spends what it reads, the columns it passes, the words of the marks, or the entries of a made row's tail, a unit each, once per row, not the scan unspent and bounded by the rows' ticks (matrix-stop-latency.4) (not measured)
        budget.spend(scanned, Site::Scan)?;
        Ok(zero)
    }

    /// The tests of `rest`, rows that would each be reduced on its own by
    /// the pivots set before the first of them, `row` naming each
    /// (`reduce_sig`, `reduce`). The first group is the whole of `rest`,
    /// or a block of `FIRST` rows where a test has `failed` before. A group
    /// passes where s random combinations of its rows, drawn by `combine`,
    /// each reduce to zero (`reduces_to_zero`) from the leftmost
    /// leading column among its rows, and the next group then holds twice
    /// its rows, at most `BLOCK`. The tests end at a group that fails or at
    /// one of fewer than 2s rows. Each combination is a tick of the budget
    /// and each row added to it spends its length. The rows the passing
    /// groups rule zero join `zero`. A group's least leading column spends
    /// `budget::PROBE` units a row, and its rows joining `zero` a unit each,
    /// `RUN` at a time, at `Site::Row`. A stop where the budget's check
    /// stops the call.
    fn test_groups<M: Format, T: Copy>(
        &mut self,
        rest: &[T],
        row: impl Fn(T) -> RowId,
        failed: bool,
        (combine, s): (&mut Combine, usize),
        zero: &mut Vec<RowId>,
        budget: &mut Budget,
    ) -> Result<Tested, Stop> {
        let p = self.field.characteristic();
        let mut tested = Tested {
            ruled: 0,
            failed,
            reductions: 0,
            zeros: 0,
        };
        // signature-zero-time.4 design-checked -- a run's first test takes the whole rest of the run, not a block (log 0049-1)
        // signature-zero-time.6 tuned-checked -- a block holds at most BLOCK rows, the plain run's block, not doubling without a cap (log 0049-1)
        let mut block = if failed { FIRST } else { usize::MAX };
        loop {
            let group_len = block.min(rest.len() - tested.ruled);
            // signature-zero-time.9 design-checked -- a group of fewer than 2s rows takes no test, not a test of any group of two rows or more (not measured)
            if group_len < GROUP_ROWS * s {
                break;
            }
            let group = &rest[tested.ruled..tested.ruled + group_len];
            // call-stop-latency.52 design-checked -- a test group's least leading column is sought RUN rows at a time, PROBE units a row, and the rows it rules zero join them a unit each, RUN at a time, not unspent before the group's first combination (not measured)
            let mut from = MonoId::NONE;
            for chunk in group.chunks(RUN) {
                for &k in chunk {
                    from = from.min(self.matrix.lead(row(k)));
                }
                budget.spend(chunk.len() * crate::budget::PROBE, Site::Row)?;
            }
            if from == MonoId::NONE {
                break;
            }
            // signature-zero-time.1 cited-checked: monagan-2017 §2, attributes it to A. Steel's private communication and found it independently -- random linear combinations of a set's rows are reduced, and if zero is obtained k times in a row the set is discarded with a probability of error of 1/p^k
            // signature-zero-time.14 design-checked -- the s combinations of a test are reduced one after another in the dense row, not loaded into a band and reduced in one sweep (not measured)
            let mut passed = true;
            for _ in 0..s {
                budget.tick(Site::Row)?;
                for &k in group {
                    self.add(row(k), self.field.coef(combine.coef(p)), budget)?;
                }
                // signature-zero-time.12 design-checked -- each combination counts as a reduction, and one that reduces to zero as a zero, not the rows the test rules zero (not measured)
                tested.reductions += 1;
                if !self.reduces_to_zero::<M>(from, budget)? {
                    passed = false;
                    break;
                }
                tested.zeros += 1;
            }
            if !passed {
                tested.failed = true;
                break;
            }
            for chunk in group.chunks(RUN) {
                zero.extend(chunk.iter().map(|&k| row(k)));
                budget.spend(chunk.len(), Site::Row)?;
            }
            tested.ruled += group_len;
            block = (2 * group_len).min(BLOCK);
        }
        Ok(tested)
    }

    /// Reduces `rows`, rows to reduce by decreasing leading column, in
    /// random combinations of blocks of consecutive rows, the first of
    /// `size` rows, as `reduce` states: each combination a tick of the
    /// budget, in bands where `bands`, a block done after `ZEROS` zeros or
    /// as many pivots as it has rows, a block after one that made no pivot
    /// twice its rows, a block after one that made a pivot and a stopped
    /// block taken again `block_rows(bands)` rows, and a block of more rows,
    /// a grown block, stopped past `GROWN_PIVOTS` pivots. Where the round
    /// fans out (`fan_round`), each block's combinations are reduced in
    /// batches over the call's crew instead (`fan_block`). The size of the
    /// block after the last, for a caller
    /// that goes on in blocks. `Halt::Misfit(0)` where a row to keep has no
    /// inverse at its leading entry, `Halt::Outworked` where the row work,
    /// done or projected over the round, lies past its bound before a band or
    /// a combination (`within_bound`), the buffers given back at either, and
    /// a stop where the budget's check stops the call. Where the round takes
    /// blocks at once (`at_once_round`) and a claim of the call's crew holds
    /// a helper, the rows are reduced in blocks at once over the claim
    /// instead (`at_once`), and the size is `block_rows(bands)`; where the
    /// claim holds none, the blocks fan out (crew-tasks-at-once.7).
    #[allow(
        clippy::too_many_arguments,
        reason = "the rows, the first block's size, whether bands are taken, the combinations, the cofactors, the budget, the buffers, and the tally, none of which belongs with another"
    )]
    fn reduce_blocks<M: Format, C: Cofactors<F, M>>(
        &mut self,
        rows: &[RowId],
        size: usize,
        bands: bool,
        combine: &mut Combine,
        cof: &mut C,
        budget: &mut Budget,
        bufs: &mut Buffers<F>,
        tally: &mut Tally,
    ) -> Result<usize, Halt> {
        if let Some(crew) = self.fans.clone().filter(|_| self.at_once) {
            let claim = crew.claim(crew.helpers());
            if claim.helpers() > 0 {
                self.at_once(claim, rows, bands, combine, cof, budget, bufs, tally)?;
                return Ok(self.block_rows(bands));
            }
        }
        let f = self.field;
        let p = f.characteristic();
        // cyclic-gap.2 design-checked -- the blocks are cut from the start of that order, the first the BLOCK rows that lead farthest right, not cut by increasing leading column and taken last to first (log 0066-1)
        // plain-zero-time.8 design-checked -- blocks grow in every matrix that combines rows, not only where the matrix takes bands (log 0077-1)
        let (mut start, mut size) = (0, size);
        let base = self.block_rows(bands);
        // The rows of `rows` some block has begun: a stopped block begun
        // again from its first row counts none of them twice.
        let mut begun = 0;
        while start < rows.len() {
            let first = start;
            let block = &rows[start..rows.len().min(start + size)];
            start += block.len();
            // gf2-bound-losses.4 design-checked -- the rows begun are the rows to reduce the reduction has taken up, each block's rows that no block before took, each row reduced on its own as it begins, and the rows a zero test rules zero, not the reductions done, which count a block's combinations (log 0131-2)
            if start > begun {
                self.reached += start - begun;
                begun = start;
            }
            let (pivots, stopped) = if let Some(crew) = self.fans.clone() {
                // unshared-reduce-threads.1 design-checked -- on more than one thread a plain round's block reduces its combinations in batches over the crew, up to T jobs swept by the pivots set before the batch and each finished in order by the pivots the batch made (martani-2012 §2.2, boyer-2016 §5.1), not the rows inserted by compare and swap and reduced again where it fails, each thread a block of its own, nor the share's column ranges for short rows (log 0189-1, 0189-3)
                self.fan_block(&crew, block, bands, combine, cof, budget, bufs, tally)?
            } else {
                let grown = block.len() > base;
                // Every row of the block leads at or right of its last.
                let from = self.matrix.lead(block[block.len() - 1]);
                let mut counts =
                    fanout::Tally::new(block.len(), grown, (0, 0), (ZEROS, GROWN_PIVOTS));
                let mut stopped = false;
                // plain-reduction-time.1 cited-checked: martani-2012 §3.5.1.1 -- the axpy reduces two rows at the same time, the dense arrays temp1 and temp2, in one pass over a multiline row, each of its positions and values fetched once from memory and used twice
                // plain-reduction-time.4 design-checked -- a block takes bands of min(BAND, n − pivots) combinations while none has reduced to zero and two pivots or more are left to make, then one at a time, not bands to the block's end, bands of BAND always, nor one band and then one at a time (not measured)
                // plain-zero-time.9 design-checked -- after a band whose combinations all made pivots the block takes another band, not one combination alone that tests whether the block is spent (log 0077-1)
                while bands && counts.bands() {
                    if counts.stops() {
                        stopped = true;
                        break;
                    }
                    let lanes = counts.band_lanes();
                    // A bound that stops the call at a band combination's
                    // tick stops it as at that combination's own: the
                    // round keeps nothing.
                    for _ in 0..lanes {
                        budget.tick(Site::Row)?;
                    }
                    self.within_bound(budget, bufs)?;
                    for &r in block {
                        // plain-reduction-time.3 design-checked -- a block row's coefficients are drawn together, one for each band row in band-row order, not combination by combination (not measured)
                        let k: [F::Coef; BAND] = std::array::from_fn(|j| {
                            if j < lanes {
                                f.coef(combine.coef(p))
                            } else {
                                F::Coef::default()
                            }
                        });
                        self.add_band(r, &k, budget)?;
                    }
                    // Kept in band order, the band rows set the pivots the
                    // same combinations reduced one after another set: the
                    // sweep reduced each by the band rows before it.
                    for row in self.reduce_band_loaded(lanes, block[0], from, budget)? {
                        tally.reductions += 1;
                        let zero = row.cols.is_empty();
                        counts.count(zero);
                        if zero {
                            tally.zeros += 1;
                        } else if !self.keep(row, cof, budget)? {
                            self.give_back(bufs);
                            return Err(Halt::Misfit(0));
                        }
                    }
                }
                // gfp-unsolved.19 design-checked -- a block is also done once its combinations have made as many pivots as it has rows, which span it, and not after as many combinations as it has rows, where a combination of a full block that reduces to zero by chance leaves it a pivot short (log 0014-2)
                // plain-zero-time.3 design-checked -- each block ends after ZEROS of its combinations reduce to zero, not at its first zero with two combinations of every row to reduce at the round's end (log 0077-1)
                while !stopped && !counts.ended() {
                    if counts.stops() {
                        stopped = true;
                        break;
                    }
                    budget.tick(Site::Row)?;
                    self.within_bound(budget, bufs)?;
                    for &r in block {
                        let k = f.coef(combine.coef(p));
                        self.add(r, k, budget)?;
                    }
                    let row = self.reduce_loaded(block[0], from, cof, budget)?;
                    tally.reductions += 1;
                    let zero = row.cols.is_empty();
                    counts.count(zero);
                    if zero {
                        tally.zeros += 1;
                    } else if !self.keep(row, cof, budget)? {
                        self.give_back(bufs);
                        return Err(Halt::Misfit(0));
                    }
                }
                (counts.pivots(), stopped)
            };
            if stopped {
                start = first;
            }
            size = fanout::next_rows(block.len(), (pivots, stopped), base);
        }
        Ok(size)
    }

    // blocks-at-once-threads.1 cited-checked: pearce-2026 §2.2 -- each thread acquires a block of rows to reduce by atomically incrementing a counter and reduces random linear combinations of its rows, a non-zero remainder added to the pivots array by compare and swap
    /// Reduces `rows`, rows to reduce by decreasing leading column, in
    /// blocks at once over `claim`, of one helper or more of the call's crew
    /// (`fans`): the call's thread and every helper of the claim, T threads,
    /// take their blocks from the rows, a stopped block's rows before the
    /// cursor's (`fanout::Supply`), and reduces each block's random
    /// combinations as `reduce_blocks` reduces a block, in
    /// bands where `bands`, by the pivots set before the blocks and those
    /// the threads publish on the board meanwhile (`board::Joined`,
    /// `fanout::at_once`), a block of `AT_ONCE_ROWS` rows after a block that
    /// made a pivot or stopped. Thread i draws its coefficients from
    /// `combine` jumped i + 1 times, and `combine` is jumped once past the
    /// last thread's after the blocks, T + 1 times. The lanes are readied for single
    /// combinations, and for bands where `bands`, and the board for the
    /// matrix's width and the rows, its fill spent at `Site::Setup`. After
    /// the blocks the board's rows become made rows in the order of their
    /// slots, each kept as `keep` keeps a monic row (`keep_monic`), and the
    /// rows begun, the combinations, the zeros, and the blocks the helpers
    /// took (`fanned`) are counted. `Halt::Size` where the rows pass what the
    /// board's words number, `Halt::Outworked` where the row work lies past
    /// its bound before a band or a combination of the call's thread
    /// (`past_bound`), the buffers given back, and a stop where the budget's
    /// check stops the call.
    #[allow(
        clippy::too_many_arguments,
        reason = "the claim, the rows, whether bands are taken, the combinations, the cofactors, the budget, the buffers, and the tally, none of which belongs with another"
    )]
    fn at_once<M: Format, C: Cofactors<F, M>>(
        &mut self,
        claim: Claim<'_>,
        rows: &[RowId],
        bands: bool,
        combine: &mut Combine,
        cof: &mut C,
        budget: &mut Budget,
        bufs: &mut Buffers<F>,
        tally: &mut Tally,
    ) -> Result<(), Halt> {
        debug_assert!(!C::TRACKS, "no cofactors of a combination");
        if rows.is_empty() {
            return Ok(());
        }
        let (f, matrix, basis) = (self.field, self.matrix, self.basis);
        let p = f.characteristic();
        let threads = claim.helpers() + 1;
        let width = matrix.columns();
        self.fanout.ready(threads, Job::Single, width, budget)?;
        if bands {
            self.fanout.ready(threads, Job::Band, width, budget)?;
        }
        self.board.reset(width, rows.len())?;
        // call-stop-latency.53 design-checked -- the reducer's arrays spend once filled, the dense row and the pivot array the matrix's columns and the band BAND units a column, as a row's scan spends its columns once, not unspent (not measured)
        budget.spend(width + rows.len(), Site::Setup)?;
        let mut gens: Vec<Combine> =
            std::iter::successors(Some(combine.jumped(1)), |g| Some(g.jumped(1)))
                .take(threads)
                .collect();
        let (made, begun) = (self.made.len(), self.reached);
        let (start, to_reduce, sparse) = (self.start, self.to_reduce, self.packs.is_none());
        let base = Pivoted {
            matrix,
            basis,
            pivot: &self.pivot,
            made: &self.made,
        };
        let pivots = Joined::new(base, made, &self.board);
        let source = |r: RowId| (matrix.row(r), row_coefs(matrix, basis, r));
        let draw = |g: &mut Combine| f.coef(g.coef(p));
        let round = fanout::AtOnce {
            rows,
            base: AT_ONCE_ROWS,
            bands,
            ends: (ZEROS, GROWN_PIVOTS),
            board: &self.board,
            draw: &draw,
        };
        // blocks-at-once-threads.11 design-checked -- the bound on the row work reads the helpers' work at the round's end, when their units are spent, and the call's thread checks it before each of its bands and combinations with the rows begun read from the cursor, not an atomic sum of the helpers' units read before each check, as the bound decides a handover between runs and a late read changes the run's path, not its result (not measured)
        let outworked =
            |b: &Budget, taken: usize| past_bound(b, sparse, (start, begun + taken, to_reduce));
        let ran = fanout::at_once(
            claim,
            &mut self.fanout,
            &round,
            (self.marked, f, &pivots, &source),
            &mut gens,
            budget,
            &outworked,
        );
        let took = match ran {
            Ok(took) => took,
            Err(Halt::Outworked) => {
                self.give_back(bufs);
                return Err(Halt::Outworked);
            }
            Err(
                halt @ (Halt::Overflow
                | Halt::Size
                | Halt::Stop(_)
                | Halt::Misfit(_)
                | Halt::Handover
                | Halt::Threads),
            ) => return Err(halt),
        };
        self.reached = begun + rows.len();
        tally.reductions += took.reductions;
        tally.zeros += took.zeros;
        // blocks-at-once-threads.12 design-checked -- the round line's fanned counts the blocks the helpers took, and its reductions and zeros every thread's, not a field of its own for the blocks at once, as the field counts the helpers' work in every fanned round (not measured)
        self.fanned += took.blocks;
        for (c, row) in self.board.drain() {
            debug_assert!(
                self.pivot[c].is_none(),
                "column {c} of a board row has a pivot"
            );
            self.keep_monic(row, cof, budget)?;
        }
        *combine = combine.jumped(threads + 1);
        Ok(())
    }

    /// Reduces the random combinations of `block`, rows to reduce by
    /// decreasing leading column, in batches over `crew`, the call's
    /// (`fans`), as `reduce_blocks` reduces a block, until `ZEROS` of them
    /// have reduced to zero or they have made as many pivots as the block has
    /// rows, or a block of more than `block_rows(bands)` rows has made more
    /// than `GROWN_PIVOTS` pivots before its next job, by the block's counts
    /// (`fanout::Tally`). A batch holds min(T, ⌈w / l⌉) jobs, T the call's
    /// thread and the helpers a claim of the crew's holds, the claim taken
    /// before the batch is cut and of at most ⌈w / l⌉ − 1 helpers
    /// (crew-tasks-at-once.7), l a job's combinations, `BAND` where `bands`
    /// holds and 1 where it does not (`Job`), and w the most
    /// combinations the block may still take. The call's thread draws every
    /// job's coefficients, job by job, before the crew runs them
    /// (`fanout::run`), each swept from the block's last row's leading column
    /// by the pivots set before the batch, and then takes the jobs'
    /// combinations in order, each finished by the pivots the batch made
    /// before it and then a zero or a pivot kept, until the block is done or
    /// stops: a band job's together in its lane's band before its first is
    /// taken (`finish_band`), a single combination on its own (`finish`).
    /// The draw after the batch is the draw after the last
    /// job taken. Job 0's ticks and the bound before it come before the
    /// batch, and every other job's before its take, a tick a combination;
    /// a helper's units are spent at its job's take (`budget::Spent::spend`),
    /// and a single combination taken is counted (`count`). The pivots the
    /// block made, and whether it stopped. `Halt::Misfit(0)` where a row to
    /// keep has no inverse at its leading entry, `Halt::Outworked` where the
    /// row work lies past its bound before a job (`within_bound`), the
    /// buffers given back at either, and a stop where the budget's check
    /// stops the call.
    #[allow(
        clippy::too_many_arguments,
        reason = "the crew, the block, whether bands are taken, the combinations, the cofactors, the budget, the buffers, and the tally, none of which belongs with another"
    )]
    fn fan_block<M: Format, C: Cofactors<F, M>>(
        &mut self,
        crew: &Crew,
        block: &[RowId],
        bands: bool,
        combine: &mut Combine,
        cof: &mut C,
        budget: &mut Budget,
        bufs: &mut Buffers<F>,
        tally: &mut Tally,
    ) -> Result<(usize, bool), Halt> {
        let (f, matrix, basis) = (self.field, self.matrix, self.basis);
        let p = f.characteristic();
        // fanned-blocks-eight-threads.3 design-checked -- a block of a round whose blocks fan out and whose matrix takes bands counts as grown past FAN_BLOCK rows and stops past GROWN_PIVOTS pivots, not past BLOCK rows as on one thread, at which every block of FAN_BLOCK rows would stop past 16 pivots and begin again from its first row (log 0204-1)
        let grown = block.len() > self.block_rows(bands);
        // Every row of the block leads at or right of its last.
        let from = matrix.lead(block[block.len() - 1]);
        let job = if bands { Job::Band } else { Job::Single };
        let lanes = job.lanes();
        let threads = budget.threads().get();
        let source = |r: RowId| (matrix.row(r), row_coefs(matrix, basis, r));
        // The draw's states: before the batch, and after each job.
        let mut states: Vec<Combine> = Vec::with_capacity(threads + 1);
        let mut counts = fanout::Tally::new(block.len(), grown, (0, 0), (ZEROS, GROWN_PIVOTS));
        while !counts.ended() {
            if counts.stops() {
                return Ok((counts.pivots(), true));
            }
            // shared-round-setup.6 design-checked -- a block of a round that fans out below BLOCK_SHARE_ENTRIES takes its batches as every fanned block does, not its first band swept with its sweep shared before its batches, which would take a block that makes a pivot of each row a batch more, where the rounds whose blocks make few pivots lost less than the rounds that fanned out gained (log 0203-1)
            // unshared-reduce-threads.6 design-checked -- a batch holds min(T, ⌈w / l⌉) jobs, w the most combinations the block may still take, its rows less its pivots plus ZEROS less its zeros, less one, not T jobs always, nor a count predicted from the combinations the block before took (log 0189-3)
            let w = block.len() - counts.pivots() + ZEROS - counts.zeros() - 1;
            // unshared-reduce-threads.18 design-checked -- job 0's ticks and the bound on the row work come before the batch, and every other job's before its take, not job 0's at its take, after the batch has run its work, which would check the bound a job late (not measured)
            for _ in 0..lanes {
                budget.tick(Site::Row)?;
            }
            self.within_bound(budget, bufs)?;
            let claim = crew.claim(w.div_ceil(lanes).saturating_sub(1));
            let jobs = claim.helpers() + 1;
            self.fanout.ready(jobs, job, matrix.columns(), budget)?;
            // unshared-reduce-threads.8 design-checked -- the call's thread draws every job's coefficients before the crew runs, job by job in the one-thread order of each, keeps the draw's state after each job, and sets it after the batch to the state after the last job taken, not the draws of the jobs not taken left drawn, nor a draw of its own for each block or job (not measured)
            states.clear();
            states.push(combine.clone());
            for i in 0..jobs {
                let lane = self.fanout.lane_mut(i);
                lane.coefs.clear();
                // plain-reduction-time.3 design-checked -- a block row's coefficients are drawn together, one for each band row in band-row order, not combination by combination (not measured)
                lane.coefs.extend(block.iter().map(|_| {
                    std::array::from_fn(|j| {
                        if j < lanes {
                            f.coef(combine.coef(p))
                        } else {
                            F::Coef::default()
                        }
                    })
                }));
                states.push(combine.clone());
            }
            let made = self.made.len();
            let pivoted = Pivoted {
                matrix,
                basis,
                pivot: &self.pivot,
                made: &self.made,
            };
            // unshared-reduce-threads.12 design-checked -- a single combination's job takes the scan the reducer's counts chose for its next row, the marked scan in its lane's marks where they chose it, and the call's thread counts each single combination it takes once its units are spent, not the dense scan in every job, nor no count of the combinations fanned out (not measured)
            let load = Load::Block {
                rows: block,
                job,
                from,
            };
            fanout::run(
                Some(claim),
                &mut self.fanout,
                jobs,
                (load, self.marked),
                f,
                &pivoted,
                &source,
                budget,
            )?;
            self.fanned += (jobs - 1) as u64;
            // unshared-reduce-threads.2 design-checked -- a combination of a batch is finished on the call's thread by the pivots the batch made before it, in the order the reduction one at a time takes them, not the jobs waiting each for the jobs before it on their own threads, a pipeline as martani-2012 §2.2's waiting queue, nor the batch's made rows inter-reduced after it (not measured)
            // The combinations in the order the reduction one at a time takes
            // them: job by job, and a band's in band order.
            let mut taken = 0;
            let mut stopped = false;
            'take: for i in 0..jobs {
                if !counts.takes(i) {
                    stopped = true;
                    break;
                }
                if i > 0 {
                    for _ in 0..lanes {
                        budget.tick(Site::Row)?;
                    }
                    self.within_bound(budget, bufs)?;
                    // unshared-reduce-threads.9 design-checked -- job 0 spends on the call's budget as it runs, and a helper counts its job's units, which the call's thread spends at the job's first combination taken, a job not taken never spent, not every job's units spent after the batch, nor every job spent whether taken or not (not measured)
                    self.fanout.lane(i).units().spend(job.site(), budget)?;
                }
                taken = i + 1;
                match job {
                    // fanned-blocks-eight-threads.7 design-checked -- the band finish finishes all of a job's results before its first is taken, those past the block's end among them, not each result at its take, as the band rows are swept together and a block ends inside a job at most once, at its last (not measured)
                    Job::Band => self.finish_band(i, made, budget)?,
                    Job::Single => {}
                }
                for k in 0..self.fanout.lane(i).results().len() {
                    let row = self.fanout.lane(i).results()[k].clone();
                    let row = match job {
                        Job::Band => row,
                        // fanned-blocks-eight-threads.6 design-checked -- a band job whose results hold no entry at a column of a row made since the batch is taken as the job made it, and a single combination keeps the finish one result at a time, as it fills one band row of four, not every band job's results swept again in their band (not measured)
                        // unshared-reduce-threads.12 design-checked -- a single combination's job takes the scan the reducer's counts chose for its next row, the marked scan in its lane's marks where they chose it, and the call's thread counts each single combination it takes once its units are spent, not the dense scan in every job, nor no count of the combinations fanned out (not measured)
                        Job::Single => {
                            let row = self.finish(row, made, budget)?;
                            self.count(from, budget);
                            row
                        }
                    };
                    tally.reductions += 1;
                    let zero = row.cols.is_empty();
                    let ended = counts.count(zero);
                    if zero {
                        tally.zeros += 1;
                    } else if !self.keep(row, cof, budget)? {
                        self.give_back(bufs);
                        return Err(Halt::Misfit(0));
                    }
                    if ended {
                        break 'take;
                    }
                }
            }
            // unshared-reduce-threads.8 design-checked -- the call's thread draws every job's coefficients before the crew runs, job by job in the one-thread order of each, keeps the draw's state after each job, and sets it after the batch to the state after the last job taken, not the draws of the jobs not taken left drawn, nor a draw of its own for each block or job (not measured)
            mem::swap(combine, &mut states[taken]);
            if stopped {
                return Ok((counts.pivots(), true));
            }
        }
        Ok((counts.pivots(), false))
    }

    // unshared-reduce-threads.2 design-checked -- a combination of a batch is finished on the call's thread by the pivots the batch made before it, in the order the reduction one at a time takes them, not the jobs waiting each for the jobs before it on their own threads, a pipeline as martani-2012 §2.2's waiting queue, nor the batch's made rows inter-reduced after it (not measured)
    // unshared-reduce-threads.3 design-checked -- the finish takes a combination as it is where none of its columns holds a pivot the batch made, and otherwise loads it into the dense row with its columns marked and cancels its marked columns in increasing order, not the combination loaded and swept by the dense scan from its first column to the width, nor every combination loaded and marked; it finishes the single combinations and the signature rounds' rows, a band job's results being finished together by fanned-blocks-eight-threads.4 (not measured)
    /// The result `row` of a batch's job, a single combination of a block
    /// (`fan_block`) or a row of a signature round's run (`sig_take`), swept
    /// by the pivots set before the
    /// batch, `made` the made rows then, finished by the pivots the batch
    /// has made since: as it is where the batch has made none; as it is, its
    /// columns' read spent at `Site::Scan`, where none of its columns holds
    /// one; else
    /// loaded into the dense row with its columns marked and reduced by the
    /// marked scan from its first column (`sweep_row_from`), which cancels
    /// its entries at those pivots' columns in increasing order, each
    /// subtraction spent as subtracted, and the scan spent at `Site::Scan`,
    /// the result copied at its length (`end`). A swept result holds
    /// no entry at a column with a pivot set before the batch, and neither
    /// does a pivot the batch made, so the finished row is the reduction of
    /// the combination or row by every pivot before it, which is unique. No
    /// cofactor tracking hears of it. A stop where the budget's check stops
    /// the call, the dense row and the marks then not zero.
    fn finish(
        &mut self,
        row: Reduced<F>,
        made: usize,
        budget: &mut Budget,
    ) -> Result<Reduced<F>, Stop> {
        if row.cols.is_empty() || self.made.len() == made {
            return Ok(row);
        }
        let pivot = &self.pivot;
        let new = row.cols.iter().any(|c| pivot[c.index()].made_since(made));
        budget.spend(row.cols.len(), Site::Scan)?;
        if !new {
            return Ok(row);
        }
        let f = self.field;
        // SAFETY: a made row's columns lie below the matrix's width, the
        // dense row's length, a coefficient each.
        unsafe { f.load(&mut self.dense, &row.cols[..], &row.coefs) };
        self.make_marks();
        mark(&mut self.marks, &row.cols[..]);
        let mut out = self.begin(row.row);
        let pivots = Pivoted {
            matrix: self.matrix,
            basis: self.basis,
            pivot: &self.pivot,
            made: &self.made,
        };
        sweep_row_from::<true, F, _, Budget>(
            f,
            &pivots,
            (&mut self.dense, &mut self.marks),
            row.cols[0],
            &mut out,
            &mut |_, _, _| Ok(()),
            budget,
        )?;
        self.end(out)
    }

    /// Finishes the results of the band job in lane `lane` of a block's
    /// batch (`fan_block`), swept by the pivots set before the batch, `made`
    /// the made rows then, by the pivots the batch has made since, together
    /// in the lane's band (`fanout::Lane::finish`), the marks made where
    /// they are empty (`make_marks`): nothing where the batch has made none.
    /// Each result is then the reduction of its combination by every pivot
    /// set now and by the results before it. A stop where the budget's check
    /// stops the call, the lane's band and the marks then not zero.
    fn finish_band(&mut self, lane: usize, made: usize, budget: &mut Budget) -> Result<(), Stop> {
        if self.made.len() == made {
            return Ok(());
        }
        self.make_marks();
        let pivots = Pivoted {
            matrix: self.matrix,
            basis: self.basis,
            pivot: &self.pivot,
            made: &self.made,
        };
        let lane = self.fanout.lane_mut(lane);
        lane.finish(self.field, &pivots, made, &mut self.marks, budget)
    }

    /// The results of the unit of `order` from position `at` to `end`, a
    /// band of reductants or a row the signature round reduces, where the
    /// round's runs reduce in batches over `crew` (`sig_batch_round`). Where
    /// the last batch holds no job left to take, the call's thread first
    /// cuts the next batch from `at` (`sig_cut`). The unit is the batch's
    /// next job: its results as the job made them, by the pivots set before
    /// the batch, with the rows the reduction had made then, the caller
    /// finishing each in order before it keeps it (`finish`). A helper's
    /// units are spent at the take, and a single row taken is counted
    /// (`count`). Where the cut holds fewer jobs than a batch takes
    /// (`sig_least`), the unit is reduced on the spot as one thread reduces
    /// it (`reduce_band`, `reduce`), its sweeps shared where the round shares,
    /// with None. A stop where the budget's check stops the call.
    fn sig_take<M: Format, C: Cofactors<F, M>>(
        &mut self,
        crew: &Crew,
        order: SigOrder<'_>,
        (at, end): (usize, usize),
        cof: &mut C,
        budget: &mut Budget,
    ) -> Result<(Vec<Reduced<F>>, Option<usize>), Stop> {
        debug_assert!(
            at < end && end <= order.rows.len(),
            "a unit from {at} to {end} of the order's {len} rows",
            len = order.rows.len()
        );
        let held = self.sig_cut.take_if(|cut| cut.next < cut.jobs.len());
        let mut cut = if let Some(cut) = held {
            cut
        } else {
            let last = self.sig_cut.take();
            self.sig_cut(crew, order, at, last, budget)?
        };
        let job = cut.next;
        debug_assert_eq!(
            cut.jobs.get(job),
            Some(&(at, end)),
            "the round's next unit is the cut's next job"
        );
        cut.next += 1;
        let (jobs, made) = (cut.jobs.len(), cut.made);
        self.sig_cut = Some(cut);
        if jobs < self.sig_least() {
            // unshared-rounds-eight-threads.13 design-checked -- a cut of one job batches nothing, its band or row reduced on the spot as one thread reduces it, not a crew run of one job, the reduction of one thread with a hand-off more (not measured)
            let unit = if end - at >= 2 {
                self.reduce_band(&order.rows[at..end], budget)?
            } else {
                let r = order.rows[at];
                vec![self.reduce(r, self.matrix.lead(r), cof, budget)?]
            };
            return Ok((unit, None));
        }
        let kind = Job::of_rows(end - at);
        if job > 0 {
            // unshared-rounds-eight-threads.6 design-checked -- job 0's ticks come before the batch and every other job's before its take, a tick a row, job 0 spends on the call's budget as it runs, and a helper counts its units, spent at the take of its job's first row, a job not taken never spent, not every job's units spent after the batch, nor each helper on a budget of its own (not measured)
            self.fanout.lane(job).units().spend(kind.site(), budget)?;
        }
        match kind {
            // unshared-reduce-threads.12 design-checked -- a single combination's job takes the scan the reducer's counts chose for its next row, the marked scan in its lane's marks where they chose it, and the call's thread counts each single combination it takes once its units are spent, not the dense scan in every job, nor no count of the combinations fanned out (not measured)
            Job::Single => {
                let r = order.rows[at];
                self.written += self.matrix.row(r).len() as u64;
                self.count(self.matrix.lead(r), budget);
            }
            Job::Band => {}
        }
        Ok((self.fanout.lane(job).results().to_vec(), Some(made)))
    }

    // unshared-rounds-eight-threads.3 design-checked -- a job is a unit of the round's order, a band of up to BAND consecutive reductants where the round takes bands and a single row where it does not, and a batch at most T jobs, not one reductant a job in every round, T rows a batch, nor several rows a job taken from a cursor the jobs share (log 0195-1)
    // unshared-rounds-eight-threads.15 design-checked -- a batch mixes bands and single rows, each lane readied for the kinds of the jobs it may run, the bands up to the last band's lane and the dense rows up to the last single row's, not a batch cut where its jobs' kind changes, nor every lane of the batch readied for both kinds (not measured)
    /// Cuts the next batch of a signature round's run in sparse rows from
    /// position `at` of `order` into the vectors of `last`, the last batch
    /// where there is one: the run's units from the one at `at`, each a job,
    /// at most T, the call's thread and the helpers a claim of `crew`'s
    /// holds, of at most the units after the first of the call's threads
    /// (`run_units`, crew-tasks-at-once.7), and the rows the reduction has
    /// made. Where the batch holds as many jobs as a batch takes or more
    /// (`sig_least`), the call's thread and the claim reduce them
    /// by the pivots set now (`fanout::run`,
    /// `Load::Own`), job i in lane i, job 0 on the call's thread, the lanes
    /// readied for bands up to the last band's and for single rows up to the
    /// last single row's (`Lanes::ready`). The cut, none of its jobs taken. A
    /// stop where the budget's check stops the call.
    fn sig_cut(
        &mut self,
        crew: &Crew,
        order: SigOrder<'_>,
        at: usize,
        last: Option<SigCut>,
        budget: &mut Budget,
    ) -> Result<SigCut, Stop> {
        debug_assert!(
            at < order.rows.len(),
            "a cut from {at} past the order's {len} rows",
            len = order.rows.len()
        );
        let threads = budget.threads().get();
        let mut cut = last.unwrap_or_else(SigCut::new);
        cut.jobs.clear();
        cut.next = 0;
        cut.made = self.made.len();
        cut.jobs
            .extend(self.run_units(order, at).flatten().take(threads));
        debug_assert!(
            cut.jobs.first().is_some_and(|&(start, _)| start == at),
            "a cut from a row the round reduces"
        );
        let claim = crew.claim(cut.jobs.len().saturating_sub(1));
        cut.jobs.truncate(claim.helpers() + 1);
        let jobs = cut.jobs.len();
        if jobs < self.sig_least() {
            return Ok(cut);
        }
        let (f, matrix, basis) = (self.field, self.matrix, self.basis);
        let (mut bands, mut singles) = (0, 0);
        for (i, &(start, end)) in cut.jobs.iter().enumerate() {
            match Job::of_rows(end - start) {
                Job::Band => bands = i + 1,
                Job::Single => singles = i + 1,
            }
        }
        self.fanout
            .ready(bands, Job::Band, matrix.columns(), budget)?;
        self.fanout
            .ready(singles, Job::Single, matrix.columns(), budget)?;
        for (i, &(start, end)) in cut.jobs.iter().enumerate() {
            self.fanout.lane_mut(i).own(&order.rows[start..end]);
        }
        let pivoted = Pivoted {
            matrix,
            basis,
            pivot: &self.pivot,
            made: &self.made,
        };
        let source = |r: RowId| (matrix.row(r), row_coefs(matrix, basis, r));
        // unshared-reduce-threads.12 design-checked -- a single combination's job takes the scan the reducer's counts chose for its next row, the marked scan in its lane's marks where they chose it, and the call's thread counts each single combination it takes once its units are spent, not the dense scan in every job, nor no count of the combinations fanned out (not measured)
        fanout::run(
            Some(claim),
            &mut self.fanout,
            jobs,
            (Load::Own, self.marked),
            f,
            &pivoted,
            &source,
            budget,
        )?;
        self.fanned += (jobs - 1) as u64;
        Ok(cut)
    }

    /// Reduces `rows`, rows to reduce by decreasing leading column, each on
    /// its own from its leading column, a tick of the budget each, and rules
    /// rows zero as `zeros` says. With `Zeros::Tests`, the combinations' draw
    /// and s, after `STREAK` rows reduced to zero one after another the rows
    /// after them are tested in groups (`test_groups`), as `reduce` states.
    /// With `Zeros::Sketches`, after `STREAK` rows reduced to zero one after
    /// another a sketch is drawn where rows remain (`draw_sketch`), and each
    /// row after it is tested by its residue (`Sketch::residue`): a row of
    /// residue 0 is ruled zero, a tick and its entries spent, and every other
    /// row is reduced and makes a pivot, its residue kept in the echelon. Once
    /// the echelon holds its cap the sketch is drawn again. Where the round
    /// batches (`batch_round`), each row takes its batch's result or is
    /// reduced on the spot (`reduce_batched`), the same row either way. The
    /// rows a test or a sketch rules zero join the tally's zero rows. The
    /// draws, where
    /// `zeros` is `Zeros::Sketches`. `Halt::Misfit(0)` where a row to keep
    /// has no inverse at its leading entry, `Halt::Outworked` where the row
    /// work, done or projected over the round, lies past its bound before a
    /// row reduced (`within_bound`), the buffers given back at either, and a
    /// stop where the budget's check stops the call.
    fn reduce_rows_alone<M: Format, C: Cofactors<F, M>>(
        &mut self,
        rows: &[RowId],
        zeros: Zeros<'_>,
        cof: &mut C,
        budget: &mut Budget,
        bufs: &mut Buffers<F>,
        tally: &mut Tally,
    ) -> Result<Option<u32>, Halt> {
        // The tests' draw and s, and the sketches' draw.
        let (mut tests, mut sketches) = match zeros {
            Zeros::None => (None, None),
            Zeros::Tests(combine, s) => (Some((combine, s)), None),
            Zeros::Sketches(combine) => (None, Some(combine)),
        };
        // The rows reduced to zero one after another, and whether a
        // test has failed.
        let (mut streak, mut failed) = (0, false);
        // gf2-forced-zeros-time.6 design-checked -- a sketch is drawn once STREAK rows have reduced to zero one after another and again once its echelon is full, not where the rows left times the zero rows' recent or mean row work exceed the draw's entries (log 0134-1, 0134-2)
        let mut sketch: Option<Sketch> = None;
        let batches = self.batches.clone();
        let mut next = 0;
        while next < rows.len() {
            let r = rows[next];
            next += 1;
            budget.tick(Site::Row)?;
            // gf2-forced-zeros-time.1 invented-checked -- a row is ruled zero where its residue by the round's sketch is 0, the exclusive or of its columns' words, each bit a vector every pivot annihilates, not each row reduced on its own, nor random combinations of the rows, which over GF(2) pass a nonzero group with probability 1/2 each (signature-zero-time.8), nor a vector of the matrix's pivot rows alone, blind to the rows the reduction makes (log 0134-1, 0134-2)
            let residue = match sketch.as_ref() {
                Some(sk) => {
                    let cols = self.matrix.row(r);
                    budget.spend(cols.len(), Site::Row)?;
                    let x = sk.residue(cols);
                    if x == 0 {
                        // gf2-forced-zeros-time.9 design-checked -- a row a sketch rules zero joins the zero rows and counts as no reduction and no zero, which the round's reductions run, not a reduction to zero each (not measured)
                        tally.zero.push(r);
                        continue;
                    }
                    Some(x)
                }
                None => None,
            };
            // gf2-forced-zeros-time.8 design-checked -- the rows a sketch rules zero count as no row begun, so that the projection of the row work over the round reads the rows reduced, not the rows ruled counted as begun at no row work, nor charged the mean zero row's work (log 0134-1, 0134-2)
            self.reached += 1;
            self.within_bound(budget, bufs)?;
            let row = if let Some(crew) = &batches {
                self.reduce_batched(
                    crew,
                    CutFrom::Plain(rows, sketch.as_ref()),
                    next - 1,
                    cof,
                    budget,
                )?
            } else {
                let lead = self.matrix.lead(r);
                self.reduce(r, lead, cof, budget)?
            };
            tally.reductions += 1;
            if !row.cols.is_empty() {
                streak = 0;
                if !self.keep(row, cof, budget)? {
                    self.give_back(bufs);
                    return Err(Halt::Misfit(0));
                }
                // gf2-forced-zeros-time.3 design-checked -- the rows made after the draw join the test by their residues, kept in an echelon by their top bit, so that a row of residue other than 0 makes a pivot for certain, not the sketch left stale and drawn again after rows that passed and reduced to zero, nor drawn again after every made row (log 0134-1, 0134-2)
                if let (Some(x), Some(sk), Some(combine)) =
                    (residue, sketch.as_mut(), sketches.as_deref_mut())
                    && sk.keep(x, echelon_cap())
                {
                    self.draw_sketch(sk, combine, budget)?;
                }
                continue;
            }
            debug_assert!(
                residue.is_none(),
                "a row of residue other than 0 lies outside the span of the pivots"
            );
            tally.zero.push(r);
            tally.zeros += 1;
            streak += 1;
            if let Some(combine) = sketches.as_deref_mut() {
                if sketch.is_none() && streak >= STREAK && next < rows.len() {
                    let mut sk = Sketch::new();
                    self.draw_sketch(&mut sk, combine, budget)?;
                    sketch = Some(sk);
                }
                continue;
            }
            let Some((combine, s)) = tests.as_mut() else {
                continue;
            };
            // zero-rows-time.4 tuned-checked -- a test starts after STREAK rows reduced to zero one after another, 2, not after each row that reduces to zero (log 0078-1)
            if streak < STREAK {
                continue;
            }
            streak = 0;
            // learn-zero-time.2 design-checked -- the plain run's test takes the signature run's groups, the rows to the matrix's end first and after a failed test blocks of FIRST rows doubling up to BLOCK, not blocks of BLOCK rows from the first test (log 0063-1)
            // zero-rows-time.3 design-checked -- a failed test hands its rows to the reductions each on its own, not its first half tested again while the half holds 2s rows or more (log 0078-1)
            let tested = self.test_groups::<M, RowId>(
                &rows[next..],
                |r| r,
                failed,
                (combine, *s),
                &mut tally.zero,
                budget,
            )?;
            failed = tested.failed;
            tally.reductions += tested.reductions;
            tally.zeros += tested.zeros;
            // zero-rows-time.2 design-checked -- after a failed test the rows go on each on its own until the next streak, not a test of the next block right after the next row that makes a pivot (log 0078-1)
            next += tested.ruled;
            self.reached += tested.ruled;
        }
        Ok(sketches.map(|_| sketch.as_ref().map_or(0, Sketch::draws)))
    }

    /// Reduces the row at position `at` of `from`, a plain round's rows to
    /// reduce or a signature round's order, of a round in packed rows that
    /// batches over `crew` (`batch_round`, `sig_batch_round`), from its
    /// leading column: where the last batch does not hold the position, the
    /// call's thread first cuts the next batch from it (`cut`). The row then
    /// takes its batch result where the batch handed it to the crew
    /// (`finish_packed`), and is reduced on the spot where it did not
    /// (`reduce`). A stop where the budget's check stops the call.
    fn reduce_batched<M: Format, C: Cofactors<F, M>>(
        &mut self,
        crew: &Crew,
        from: CutFrom<'_>,
        at: usize,
        cof: &mut C,
        budget: &mut Budget,
    ) -> Result<Reduced<F>, Stop> {
        let r = from.row(at);
        if let Some(i) = self.handed(crew, from, at, budget)? {
            self.finish_packed(r, i, budget)
        } else {
            let lead = self.matrix.lead(r);
            self.reduce(r, lead, cof, budget)
        }
    }

    /// The index among the last batch's rows handed to the crew of the row
    /// at position `at` of `from`, None where the batch holds the position
    /// and did not hand its row: the round's sketch at the cut ruled the row
    /// zero, or the signature round passes it. Where the last batch does not
    /// hold the position, the call's thread first cuts the next batch from
    /// it (`cut`). A stop where the budget's check stops the call.
    fn handed(
        &mut self,
        crew: &Crew,
        from: CutFrom<'_>,
        at: usize,
        budget: &mut Budget,
    ) -> Result<Option<usize>, Stop> {
        if let Some(cut) = &self.cut
            && let Some(&slot) = at.checked_sub(cut.from).and_then(|k| cut.slots.get(k))
        {
            return Ok(slot);
        }
        self.cut(crew, from, at, budget)?;
        // A cut hands the row it is cut from first.
        Ok(Some(0))
    }

    // gf2-packed-reduce-threads.8 design-checked -- the sketch rules a row at its turn on the call's thread, as one thread rules it, and at the cut the rows the sketch as it stands rules zero are not handed to the crew, such a row whose residue at its turn is not 0 then reduced on the call's thread, not the residues at the cut deciding the rows (not measured)
    // gf2-packed-reduce-threads.18 design-checked -- a batch is the next PACKED_BATCH = 64 rows of the order, not batches of 32 or 128 rows (log 0193-3)
    /// Cuts the next batch of a round in packed rows from position `at` of
    /// `from`, and has `crew` reduce its rows by the pivots set now
    /// (`packed::Rows::batch`). Of a plain round's rows to reduce the batch
    /// takes the next `packed::batch_rows()` positions: the row at `at`, and
    /// each row after it that the round's sketch as it stands does not rule
    /// zero, each such test spending the row's entries at `Site::Row` as a
    /// test at the row's turn spends them. Of a signature round's order it
    /// takes the run's rows from `at` that the round reduces, up to
    /// `packed::batch_rows()`, passing the rows the round passes and ending
    /// before the first row that sets its pivot (`run_units`). At the
    /// round's first cut the round's packed rows are made and every early
    /// pivot's reduced row is computed, by the flow over the crew
    /// (`packed::Rows::reach_flow`). A stop where the budget's check stops
    /// the call.
    fn cut(
        &mut self,
        crew: &Crew,
        from: CutFrom<'_>,
        at: usize,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        let matrix = self.matrix;
        let first = self.cut.is_none();
        let mut cut = self.cut.take().unwrap_or_else(Cut::new);
        cut.from = at;
        cut.slots.clear();
        cut.handed.clear();
        match from {
            CutFrom::Plain(rows, sketch) => {
                let end = rows.len().min(at + packed::batch_rows());
                for (k, &r) in rows[at..end].iter().enumerate() {
                    // gf2-packed-reduce-threads.22 design-checked -- at a cut each row after the first that the round's sketch tests spends its entries at Site::Row, as a row's test at its turn spends them, and the row the batch is cut from, which passed its test, is not tested again, not the cut's tests unspent (not measured)
                    let ruled = match sketch {
                        // The row the batch is cut from passed its test.
                        Some(sk) if k > 0 => {
                            let cols = matrix.row(r);
                            budget.spend(cols.len(), Site::Row)?;
                            sk.residue(cols) == 0
                        }
                        Some(_) | None => false,
                    };
                    if ruled {
                        cut.slots.push(None);
                    } else {
                        cut.slots.push(Some(cut.handed.len()));
                        cut.handed.push(r);
                    }
                }
            }
            // unshared-rounds-eight-threads.16 design-checked -- in packed rows a cut of one row is handed to the batch as every cut is, reduced in lane 0 on the call's thread and finished at its turn, not reduced on the spot as a sparse cut of one job is (not measured)
            CutFrom::Order(order) => {
                debug_assert!(!order.bands, "a round in packed rows takes no bands");
                for unit in self.run_units(order, at) {
                    let Some((k, _)) = unit else {
                        cut.slots.push(None);
                        continue;
                    };
                    cut.slots.push(Some(cut.handed.len()));
                    cut.handed.push(order.rows[k]);
                    if cut.handed.len() >= packed::batch_rows() {
                        break;
                    }
                }
            }
        }
        debug_assert_eq!(
            cut.slots.first(),
            Some(&Some(0)),
            "a cut hands the row it is cut from first"
        );
        let source = |q: RowId| matrix.row(q);
        let packed = self.packed_rows()?;
        if first {
            packed.reach_flow(Some(crew), &source, budget)?;
        }
        packed.batch(crew, &cut.handed, &source, budget)?;
        self.cut = Some(cut);
        Ok(())
    }

    // gf2-forced-zeros-time.2 practice-checked: back substitution -- a sketch's words are drawn by one pass from the matrix's last column to its first, a random word at a column without a pivot and the exclusive or of the words of the pivot row's tail at a column with one, not from the packed rows' reduced rows over the K columns, which a round in sparse rows lacks (log 0134-1, 0134-2)
    /// Draws `sketch` over the pivots as set now (`Sketch::draw`): a
    /// matrix row's tail or a made row's at each column that has a pivot, the
    /// words from `combine`. A stop where the budget's check stops the call.
    fn draw_sketch(
        &self,
        sketch: &mut Sketch,
        combine: &mut Combine,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        let (matrix, made, pivot) = (self.matrix, &self.made, &self.pivot);
        sketch.draw(
            matrix.columns(),
            |c| match pivot[c] {
                Pivot::None => None,
                Pivot::Row(q) => Some(matrix.row(q).tail()),
                Pivot::New(m) => Some(Row::Wide(&made[m.index()].cols[1..])),
            },
            || combine.word(),
            budget,
        )
    }

    // call-stop-latency.66 design-checked -- the hooks input, start_kept, sub_kept, and keep take the call's budget and return its stop, which NoCofactors' Ok(()) compiles to nothing, not each hook returning the units it walked for its caller to spend (log 0138-7)
    /// Keeps a nonzero reduced row: made monic, the pivot of its leading
    /// column, and kept by the cofactor tracking, which spends on `budget`,
    /// and where the round has its packed rows, its packed row stored
    /// (`packed::Rows::keep`). False, and nothing kept, where its leading
    /// entry has no inverse: over several lanes, 0 at one lane. A stop where
    /// the budget's check stops the call.
    pub(crate) fn keep<M: Format, C: Cofactors<F, M>>(
        &mut self,
        mut row: Reduced<F>,
        cof: &mut C,
        budget: &mut Budget,
    ) -> Result<bool, Stop> {
        let f = self.field;
        // q-learn-time.4 cited-checked: dekleine-2001 §3 -- on each division with a nonzero remainder the list of leading coefficients is checked, and a c_i = 0 means the leading term of r is lost under p_i, with very high probability a bad prime; graebe-1993 §4, independently -- a leading coefficient detected as nonzero that is zero mod p_i shows p_i unlucky
        // q-learn-time.5 design-checked -- a disagreement of the lanes halts the run with Halt::Misfit(0), and the call returns Error::Misfit { step: 0 }, not the lane at 0 switched out and the run continued at the other prime, nor a halt of a variant of its own (not measured)
        let Some(s) = monic(f, &mut row.coefs) else {
            return Ok(false);
        };
        cof.scale(s);
        self.keep_monic(row, cof, budget)?;
        Ok(true)
    }

    /// Keeps a nonzero reduced row that is monic, its cofactors scaled with
    /// it: the pivot of its leading column, and kept as `keep` keeps it. A
    /// stop where the budget's check stops the call.
    fn keep_monic<M: Format, C: Cofactors<F, M>>(
        &mut self,
        mut row: Reduced<F>,
        cof: &mut C,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        cof.keep(budget)?;
        row.kept = KeepId::at(self.kept);
        self.kept += 1;
        self.pivot[row.cols[0].index()] = Pivot::New(MadeId::at(self.made.len()));
        if let Some(packed) = self.packed.as_mut() {
            packed.keep(&row.cols);
        }
        // reduce-threads.5 design-checked -- each pivot row's offsets at the cuts are found once, the matrix's rows' when the round's reducer starts to share, over the crew by chunks of rows, and a made row's at its keep, not a binary search of the row's columns at each application (not measured)
        if let Some(share) = self.share.as_mut() {
            share.keep(&row.cols);
        }
        self.made.push(row);
        Ok(())
    }

    /// Band row k's result, made from row `r` of the matrix: its vectors
    /// band row k's work vectors, empty.
    fn begin_band(&mut self, k: usize, r: RowId) -> Reduced<F> {
        let mut cols = std::mem::take(&mut self.band_cols[k]);
        let mut coefs = std::mem::take(&mut self.band_coefs[k]);
        cols.clear();
        coefs.clear();
        Reduced {
            row: r,
            cols,
            coefs,
            kept: KeepId::NONE,
        }
    }

    // row-traffic-time.11 design-checked -- a band row's result is built in a pair of work vectors of its own, BAND pairs from the buffers, and copied at its length, not a band row's vectors made empty and grown by push (log 0060-2)
    /// Band row k's result `out` with its entries copied into vectors of
    /// its length, and the work vectors back in the reducer as band row
    /// k's. A row of no entry allocates nothing.
    fn end_band(&mut self, k: usize, mut out: Reduced<F>) -> Reduced<F> {
        let cols = out.cols.as_slice().to_vec();
        let coefs = out.coefs.as_slice().to_vec();
        self.band_cols[k] = std::mem::replace(&mut out.cols, cols);
        self.band_coefs[k] = std::mem::replace(&mut out.coefs, coefs);
        out
    }

    /// The band, where it is empty, an element per column of the matrix,
    /// every entry zero, its fill spent `BAND` units a column at
    /// `Site::Setup`. A stop where the budget's check stops the call.
    fn widen_band(&mut self, budget: &mut Budget) -> Result<(), Stop> {
        // row-traffic-time.10 cited-checked: monagan-2007 §2.2 -- to further amortize the cost of memory allocation the merge buffers are reused in the next call rather than freed each time
        // The band from the buffers, cleared by `new`, is zeroed whole at
        // the reduction's first band, up to the matrix's width: no band the
        // buffers held is trusted to be zero.
        if self.band.is_empty() {
            let columns = self.matrix.columns();
            blocks::room_for(&self.band, columns)?;
            self.band.resize(columns, [F::Acc::default(); BAND]);
            // call-stop-latency.53 design-checked -- the reducer's arrays spend once filled, the dense row and the pivot array the matrix's columns and the band BAND units a column, as a row's scan spends its columns once, not unspent (not measured)
            budget.spend(BAND * columns, Site::Setup)?;
        }
        Ok(())
    }

    /// Reduces the rows `rows`, 2 to BAND of them, in one sweep, each as
    /// `reduce` reduces it from its leading column, in turn: by the pivots
    /// set before the band and by the rows of the band before it, made
    /// monic. Each row's leading column holds a pivot. `F::BANDS` holds,
    /// and no cofactors are tracked. The rows are loaded into the band and
    /// swept (`sweep_band`): each row's result in the rows' order. A stop
    /// where the budget's check stops the call, the band then not zero.
    pub(crate) fn reduce_band(
        &mut self,
        rows: &[RowId],
        budget: &mut Budget,
    ) -> Result<Vec<Reduced<F>>, Stop> {
        let n = rows.len();
        debug_assert!((2..=BAND).contains(&n), "a band of {n} rows");
        debug_assert!(F::BANDS, "a field with bands");
        let (f, matrix) = (self.field, self.matrix);
        self.widen_band(budget)?;
        let mut out: Vec<Reduced<F>> = Vec::with_capacity(n);
        let mut from = MonoId::NONE;
        for (k, &r) in rows.iter().enumerate() {
            let (cols, coefs) = (matrix.row(r), self.coefs(r));
            debug_assert!(
                !matches!(self.pivot[cols.lead().index()], Pivot::None),
                "a band row's leading column has a pivot"
            );
            from = from.min(cols.lead());
            // SAFETY: as in `reduce`, and k < n ≤ BAND.
            by_width!(cols, |c| unsafe {
                f.load_band(&mut self.band, k, c, coefs);
            });
            out.push(self.begin_band(k, r));
        }
        let out = self.sweep_band::<false>(n, from, out, budget, Site::Row)?;
        Ok(self.end_bands(out))
    }

    /// Band row j gains `k[j]` times row r, for every j < BAND, in one pass
    /// over the row (`load_band`). The band is first widened where it is
    /// empty (`widen_band`). `F::BANDS` holds. The pass spends `BAND` times
    /// the row's length, counted as added, and a stop where the budget's
    /// check stops the call.
    pub(crate) fn add_band(
        &mut self,
        r: RowId,
        k: &[F::Coef; BAND],
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        self.widen_band(budget)?;
        let row = (self.matrix.row(r), self.coefs(r));
        load_band(self.field, &mut self.band, row, k, budget)
    }

    /// Reduces band rows 0 to n − 1 as loaded, 2 ≤ n ≤ BAND, combinations
    /// of rows made from row `r` of the matrix, by the pivots in every
    /// column from `from` on (`sweep_band`). The columns before `from` must
    /// hold no entry of the band. Each row's result in band order, as made
    /// from row `r`. A stop where the budget's check stops the call, the
    /// band then not zero.
    pub(crate) fn reduce_band_loaded(
        &mut self,
        n: usize,
        r: RowId,
        from: MonoId,
        budget: &mut Budget,
    ) -> Result<Vec<Reduced<F>>, Stop> {
        debug_assert!((2..=BAND).contains(&n), "a band of {n} rows");
        let out: Vec<Reduced<F>> = (0..n).map(|k| self.begin_band(k, r)).collect();
        let out = self.sweep_band::<false>(n, from, out, budget, Site::Row)?;
        Ok(self.end_bands(out))
    }

    /// The band rows' results `out`, in band order, each copied at its
    /// length (`end_band`).
    fn end_bands(&mut self, out: Vec<Reduced<F>>) -> Vec<Reduced<F>> {
        out.into_iter()
            .enumerate()
            .map(|(k, row)| self.end_band(k, row))
            .collect()
    }

    /// Reduces the rows `rows`, 2 to BAND of them, each by its pivot a made
    /// row or a given row of the matrix, in one sweep, each by the pivots in
    /// every column after its leading one: each row's leading entry begins
    /// its result, and its tail is loaded into the band, before the sweep
    /// (`load_led`, `sweep_band` with `LED`). Each row's leading column
    /// holds a pivot, and the sweep starts after the least of them.
    /// `F::BANDS` holds, and no cofactors are tracked. Each row's result in
    /// the rows' order, not copied: built in the band rows' work vectors,
    /// which `end_band` copies out. The sweep is spent at `site`. A stop
    /// where the budget's check stops the call, the band then not zero.
    fn sweep_led(
        &mut self,
        rows: &[Pivot],
        budget: &mut Budget,
        site: Site,
    ) -> Result<Vec<Reduced<F>>, Stop> {
        let n = rows.len();
        debug_assert!((2..=BAND).contains(&n), "a band of {n} rows");
        debug_assert!(
            rows.iter().all(|p| !p.is_none()),
            "a band's rows each a pivot"
        );
        let f = self.field;
        self.widen_band(budget)?;
        let mut out: Vec<Reduced<F>> = (0..n).map(|k| self.begin_band(k, RowId::NONE)).collect();
        let pivots = Pivoted {
            matrix: self.matrix,
            basis: self.basis,
            pivot: &self.pivot,
            made: &self.made,
        };
        let mut from = MonoId::NONE;
        for ((k, &p), row) in rows.iter().enumerate().zip(&mut out) {
            row.row = match p {
                Pivot::New(j) => self.made[j.index()].row,
                Pivot::Row(r) => r,
                Pivot::None => RowId::NONE,
            };
            let read = pivots.row(p);
            debug_assert!(
                pivots.at(read.0.lead().index()) == p,
                "row {p:?} the pivot of its leading column"
            );
            from = from.min(load_led(f, (&mut self.band, k), read, row));
        }
        self.sweep_band::<true>(n, from, out, budget, site)
    }

    /// Reduces band rows 0 to n − 1 in one sweep over the columns from
    /// `from` on, each in turn as `cancel` reduces the dense row: by the
    /// pivots set before the band and by the band rows before it, made
    /// monic (`sweep_band_from`, with `LED` as it states). The band rows
    /// from n on hold zeros. `F::BANDS` holds, and no cofactors are tracked.
    /// Each pivot row subtracted spends its length once per band row it is
    /// subtracted from, right after it, counted as subtracted, and the sweep
    /// `BAND` units a column it passed once it ends, each at `site`. `out`
    /// holds the n rows' results as `begin_band` made them, and where `LED`
    /// holds with their leading entries. Each row's result in band order,
    /// not monic, empty where the row reduced to zero, in the band rows' work
    /// vectors, not copied. The band is zero after, where every entry lay
    /// from `from` on. Where `LED` does not hold and the reducer shares the
    /// sweep (`sharing`), the sweep is shared over the call's threads
    /// (`Share::sweep_band`). A stop where the budget's check stops the
    /// call, the band then not zero.
    fn sweep_band<const LED: bool>(
        &mut self,
        n: usize,
        from: MonoId,
        mut out: Vec<Reduced<F>>,
        budget: &mut Budget,
        site: Site,
    ) -> Result<Vec<Reduced<F>>, Stop> {
        debug_assert!(F::BANDS, "a field with bands");
        debug_assert_eq!(out.len(), n, "a result a band row");
        debug_assert!(
            from.index() <= self.band.len(),
            "a sweep from {from} past the band's {len} columns",
            len = self.band.len()
        );
        let field = self.field;
        let pivots = Pivoted {
            matrix: self.matrix,
            basis: self.basis,
            pivot: &self.pivot,
            made: &self.made,
        };
        let shared = match self.share.as_deref_mut() {
            Some(share) if !LED => {
                let sweep = (&mut self.band[..], n, from);
                share_band(share, field, &pivots, sweep, &mut out, (&mut *budget, site))?
            }
            Some(_) | None => false,
        };
        if shared {
            budget.spend(band_swept(self.band.len(), from), site)?;
        } else {
            sweep_band_from::<LED, false, F, _, _>(
                field,
                &pivots,
                (&mut self.band[..], &mut [], n, from),
                &mut out,
                (budget, site),
            )?;
        }
        Ok(out)
    }

    // order-family.18 design-checked -- where the order is not graded, a round's new rows are inter-reduced to the reduced row echelon form by a back-substitution after the forward pass, not left in the echelon form of grevlex, each new row reduced by the pivots found before it alone (log 0011-1)
    /// Inter-reduces the made rows to the reduced row echelon form: by
    /// decreasing leading column, each row's entries that are the leading
    /// column of another made row are cancelled with that row, already
    /// back-substituted. A row with such an entry is kept again by the
    /// cofactor tracking and replaces itself in `made`, copied at its
    /// length. Each row ticks the budget, and each subtraction spends the
    /// subtracted row's length, counted as subtracted.
    /// No row changes its leading column, and none is made monic again:
    /// each subtracted row is monic, and the leading entry is untouched.
    ///
    /// Where the reduction takes bands (`bands_in_echelon`), every row ticks
    /// the budget first, and the rows with such an entry are taken `BAND`
    /// at a time in that order, the last group the rows left. A group of
    /// two rows or more is reduced in one band sweep (`sweep_led`), where a
    /// band row's entry at another band row's leading column is cancelled
    /// with that row before its back-substitution; a group of one row is
    /// reduced on its own. The reduced row echelon form is unique, so each
    /// row comes out as the reduction of one row at a time makes it. Each
    /// group ticks the budget at `Site::BackBands`, and a band's sweep is
    /// spent there. Where the round's back-substitution runs over the call's
    /// crew (`back_round`) and the rows with such an entry number `BACK_ROWS`
    /// or more (`back_spreads`), the groups of two rows or more run in
    /// batches over the crew instead, a band job each, each batch's rows swept
    /// by the made rows as they stand (`back_batches`).
    ///
    /// The made rows are sorted by `made_by_lead`, and each row's test for
    /// the leading column of another made row spends the entries it reads
    /// (`needs`).
    fn back_substitute<M: Format, C: Cofactors<F, M>>(
        &mut self,
        cof: &mut C,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        let by_lead = self.made_by_lead(budget)?;
        // back-substitution-time.1 cited-checked: martani-2012 §3.5.1.1 -- in the Trsm step a multiline of two rows, the dense arrays temp1 and temp2, is reduced by one pivot vector, reducing 2 rows at the same time, its index and value fetched once and used twice; boyer-2016 §4.2, independently -- the multiline optimizes the AXPY and TRSM computations of the reduction's second step
        if !self.bands_in_echelon::<M, C>() {
            for k in by_lead {
                budget.tick(Site::Row)?;
                if self.needs(k, budget)? {
                    self.back_substitute_row(k, cof, budget)?;
                }
            }
            return Ok(());
        }
        let mut need: Vec<MadeId> = Vec::new();
        for k in by_lead {
            budget.tick(Site::Row)?;
            if self.needs(k, budget)? {
                need.push(k);
            }
        }
        if let Some(crew) = self.backs.clone().filter(|_| back_spreads(need.len())) {
            return self.back_batches(&crew, &need, cof, budget);
        }
        // back-substitution-time.2 design-checked -- a band takes BAND consecutive made rows of those that need back-substitution, by decreasing leading column, not bands of rows chosen so that none holds another band row's leading column
        // Which rows meet another's lead shows only as the sweep runs, as a
        // subtraction fills them; consecutive rows share their pivots.
        for group in need.chunks(BAND) {
            // call-stop-latency.17 design-checked -- the back-substitution's band path ticks each band and each row it takes alone, and the inter-reduction's reductions each row and band, not their ticks spent in a first loop over the rows (back-substitution-time.1) (not measured)
            budget.tick(Site::BackBands)?;
            let [k] = group else {
                self.back_substitute_band(group, cof, budget)?;
                continue;
            };
            self.back_substitute_row(*k, cof, budget)?;
        }
        Ok(())
    }

    /// The made rows by decreasing leading column, sorted by `sort::keys`
    /// at `Site::Setup`, a key `budget::PROBE` units, `RUN` at a time; a
    /// stop where the budget's check stops the call.
    fn made_by_lead(&self, budget: &mut Budget) -> Result<Vec<MadeId>, Stop> {
        // call-stop-latency.18 design-checked -- the rows to reduce, the made rows the back-substitution takes, and the inter-reduction's rows are sorted by sort::keys on their leading columns above their ids, and the signature round's scan of a run spends PROBE units a position, RUN positions at a time, not sort_unstable before one spend (matrix-stop-latency.8) nor the scan unspent (not measured)
        let mut by_lead = Vec::with_capacity(self.made.len());
        for start in (0..self.made.len()).step_by(RUN) {
            let end = (start + RUN).min(self.made.len());
            by_lead
                .extend((start..end).map(|k| lead_key(self.made[k].cols[0], MadeId::at(k).raw())));
            budget.spend((end - start) * crate::budget::PROBE, Site::Setup)?;
        }
        sort::keys(&mut by_lead, true, budget, Site::Setup, no_piece)?;
        Ok(by_lead
            .iter()
            .map(|&key| MadeId::from_raw(payload(key)))
            .collect())
    }

    /// The back-substitution of a round that reduces in packed rows: the
    /// made rows' reduced row echelon form, computed in the packed rows the
    /// round keeps of them (`packed::Rows::back_substitute`), the rows by
    /// decreasing leading column (`made_by_lead`); split over the call's
    /// crew where the round takes it (`back_round`,
    /// `packed::Rows::back_substitute_split`), the parts the helpers ran
    /// counted in `back_fanned`. A made row whose result differs takes it
    /// in place of its row, each coefficient 1, and is kept again, by
    /// decreasing leading column, as `back_substitute_row` keeps it; every
    /// other made row stays as it is. No cofactors are tracked. A stop
    /// where the budget's check stops the call.
    fn back_substitute_packed(&mut self, budget: &mut Budget) -> Result<(), Stop> {
        let by_lead = self.made_by_lead(budget)?;
        let leads: Vec<MonoId> = by_lead
            .iter()
            .map(|&k| self.made[k.index()].cols[0])
            .collect();
        let one = self.field.coef(1);
        let (made, kept) = (&mut self.made, &mut self.kept);
        #[allow(
            clippy::expect_used,
            reason = "`reduce` back-substitutes in packed rows only where the round's packed rows stand"
        )]
        let packed = self.packed.as_ref().expect("the round's packed rows");
        // Made row by_lead[i] takes its result's columns, its leading column first.
        let mut change = |i: usize, cols: Vec<MonoId>| {
            let k = by_lead[i].index();
            made[k] = Reduced {
                row: made[k].row,
                coefs: vec![one; cols.len()],
                cols,
                kept: KeepId::at(*kept),
            };
            *kept += 1;
        };
        if let Some(crew) = &self.backs {
            let split = packed.back_substitute_split(&leads, crew, budget)?;
            self.back_fanned += split.helped;
            for (i, cols) in split.rows {
                change(i, cols);
            }
            return Ok(());
        }
        packed.back_substitute(
            &leads,
            |i, tail| {
                let mut cols = Vec::with_capacity(tail.len() + 1);
                cols.push(leads[i]);
                cols.extend_from_slice(tail);
                change(i, cols);
            },
            budget,
        )
    }

    // order-family.20 design-checked -- a made row whose tail holds no leading column of another made row is left as it is, not begun and kept again by the cofactor tracking (not measured)
    /// Whether made row k's tail holds the leading column of another made
    /// row, which its back-substitution cancels. The entries the test reads
    /// are spent a unit each at `Site::Scan`, and a stop where the budget's
    /// check stops the call.
    fn needs(&self, k: MadeId, budget: &mut Budget) -> Result<bool, Stop> {
        debug_assert!(
            k.index() < self.made.len(),
            "made row {k} past the {len} made",
            len = self.made.len()
        );
        let tail = &self.made[k.index()].cols[1..];
        let at = tail.iter().position(|c| self.pivot[c.index()].is_new());
        // call-stop-latency.16 design-checked -- a scan of a row spends what it reads, the columns it passes, the words of the marks, or the entries of a made row's tail, a unit each, once per row, not the scan unspent and bounded by the rows' ticks (matrix-stop-latency.4) (not measured)
        budget.spend(at.map_or(tail.len(), |i| i + 1), Site::Scan)?;
        Ok(at.is_some())
    }

    /// The back-substitution of made row k on its own (`back_substitute`):
    /// its entries at the leading columns of other made rows cancelled with
    /// those rows, in one dense scan from the column after its lead, the
    /// result built in the work vectors, kept again by the cofactor
    /// tracking, and in place of row k. Each subtraction spends the
    /// subtracted row's length, counted as subtracted, and the scan the
    /// columns it passes, at `Site::Scan`; a stop where the budget's check
    /// stops the call.
    fn back_substitute_row<M: Format, C: Cofactors<F, M>>(
        &mut self,
        k: MadeId,
        cof: &mut C,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        let field = self.field;
        let zero = F::Coef::default();
        let row = &self.made[k.index()];
        // SAFETY: as in `cancel`, for a made row.
        unsafe { field.load(&mut self.dense, &row.cols, &row.coefs) };
        cof.start_kept(row.kept, budget)?;
        let (source, lead) = (row.row, row.cols[0]);
        let mut out = self.begin(source);
        out.cols.push(lead);
        out.coefs.push(field.take(&mut self.dense[lead.index()]));
        // A subtracted row changes only columns right of its leading one,
        // and holds no leading column of a made row and no reducer's.
        // row-scan-time.7 design-checked -- the back-substitution and the band sweeps keep their dense scans, not the marked scan (log 0072-1)
        for c in lead.index() + 1..self.dense.len() {
            let v = field.take(&mut self.dense[c]);
            if v == zero {
                continue;
            }
            match self.pivot[c] {
                Pivot::New(j) => {
                    let made_row = &self.made[j.index()];
                    // SAFETY: as in `cancel`, for a made row.
                    unsafe {
                        field.sub_mul(
                            &mut self.dense,
                            &made_row.cols[1..],
                            &made_row.coefs[1..],
                            v,
                        );
                    };
                    cof.sub_kept(made_row.kept, v, budget)?;
                    // matrix-stop-latency.3 design-checked -- each row operation spends its row's length right after it, not a spend per reduced row of what it subtracted nor a count kept here and spent once it passes 2^12 (log 0056-1)
                    budget.spend_subtracted(made_row.cols.len(), Site::Row)?;
                }
                Pivot::None => out.push(MonoId::at(c), v)?,
                #[allow(
                    clippy::unreachable,
                    reason = "`reduce` sets every reducer's pivot before its first made row, and `replay` does where it back-substitutes, as its debug_assert checks"
                )]
                Pivot::Row(q) => unreachable!(
                    "made row {k} holds column {c}, the pivot of reducer row {q}, which the forward pass cancels"
                ),
            }
        }
        // call-stop-latency.16 design-checked -- a scan of a row spends what it reads, the columns it passes, the words of the marks, or the entries of a made row's tail, a unit each, once per row, not the scan unspent and bounded by the rows' ticks (matrix-stop-latency.4) (not measured)
        budget.spend(self.dense.len() - lead.index() - 1, Site::Scan)?;
        cof.keep(budget)?;
        out.kept = KeepId::at(self.kept);
        self.kept += 1;
        self.made[k.index()] = self.end(out)?;
        Ok(())
    }

    /// The back-substitution of the made rows `group`, 2 to BAND of them,
    /// in one band sweep (`sweep_led`): each row's entries at the leading
    /// columns of other made rows cancelled with those rows as `made` holds
    /// them. Each result is kept again by the cofactor tracking, which
    /// tracks none, and in place of its made row, in the group's order. The
    /// sweep is spent at `Site::BackBands`. A stop where the budget's check
    /// stops the call, the band then not zero.
    fn back_substitute_band<M: Format, C: Cofactors<F, M>>(
        &mut self,
        group: &[MadeId],
        cof: &mut C,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        debug_assert!(!C::TRACKS, "no cofactors of a band");
        let rows: Vec<Pivot> = group.iter().map(|&k| Pivot::New(k)).collect();
        // back-substitution-time.3 design-checked -- a band row's leading column met in another band row is cancelled by that band row as `made` holds it, before its back-substitution, not by relations between the band rows (faugere-2010 §4.4) nor by the band rows back-substituted among themselves after the sweep
        // The sweep cancels every pivot's column after it as well, and the
        // reduced row echelon form is unique (faugere-1999 §2.2): each row
        // comes out as the back-substitution of one row at a time makes it.
        let out = self.sweep_led(&rows, budget, Site::BackBands)?;
        // back-substitution-time.9 design-checked -- a band's results replace their made rows one at a time, each copied out right before the made row it replaces is dropped, not all of a band's results copied out before any replaces its row
        // Where the copies came first, a later round's forward reductions
        // took longer at equal instructions (log 0091-1, _Step 3_).
        for (b, (&k, row)) in group.iter().zip(out).enumerate() {
            cof.keep(budget)?;
            let mut row = self.end_band(b, row);
            row.kept = KeepId::at(self.kept);
            self.kept += 1;
            self.made[k.index()] = row;
        }
        Ok(())
    }

    // backsub-eight-threads.1 cited-checked: martani-2012 §3.8.1 -- the Trsm step, the reduction of the rows by the pivot rows above them, has no dependency between the columns of B and is parallelized over column blocks, faster on more threads
    /// The back-substitution of the made rows `need`, those that need it by
    /// decreasing leading column, in batches over `crew` (`back_round`).
    /// The rows are taken `BAND` at a time in that order, as one thread takes
    /// them (`back_substitute`), and the groups of two rows or more go T at a
    /// time into batches (`led_batch`), T the call's thread and the helpers
    /// of a claim of the crew's taken before the batch is cut, of at most the
    /// groups left after the first (crew-tasks-at-once.7): each group a
    /// job of `Load::Led` in a lane of its own, job 0 on the call's thread
    /// and job i on the claim's helper i, swept by the pivots as `made` holds them, the
    /// rows of the batches before back-substituted and those of its own
    /// batch as they were made. After each batch the call's thread moves the
    /// jobs' results into `made` in the order of `need`, each kept again by
    /// the cofactor tracking, which tracks none, and taking the source row of
    /// the row it replaces. A last group of one row is back-substituted on
    /// its own after the batches (`back_substitute_row`). The reduced row
    /// echelon form is unique, so each row comes out as one thread makes it.
    /// Each group ticks the budget at `Site::BackBands` before its batch, job
    /// 0's sweep is spent there as it runs, and each helper's units after the
    /// batch (`fanout::Lane::units`). A stop where the budget's check stops
    /// the call, the lanes' bands then not zero; a stop in a batch returns
    /// once every helper has left its job.
    fn back_batches<M: Format, C: Cofactors<F, M>>(
        &mut self,
        crew: &Crew,
        need: &[MadeId],
        cof: &mut C,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        debug_assert!(!C::TRACKS, "no cofactors of a band");
        // backsub-eight-threads.3 design-checked -- the batches cut the rows, each job whole rows over every column, not each thread back-substituting every row over a range of the columns, the Trsm over column blocks (faugere-2010 §4.5, martani-2012 §1.5 and §3.8.1) (not measured)
        // backsub-eight-threads.4 design-checked -- a job is one band, a group of need.chunks(BAND), and a batch takes the next T groups of two rows or more, a last group of one row back-substituted on the call's thread after the batches, not jobs of two bands or more in fewer batches of more rows (log 0206-1)
        let (banded, last) = if need.len() % BAND == 1 {
            need.split_at(need.len() - 1)
        } else {
            (need, &[][..])
        };
        let mut left = banded;
        while !left.is_empty() {
            let claim = crew.claim(left.len().div_ceil(BAND) - 1);
            let (batch, after) = left.split_at(left.len().min((claim.helpers() + 1) * BAND));
            left = after;
            // backsub-eight-threads.2 design-checked -- a batch's rows are swept by the made rows as they stand, the rows of the batch as they were made, so that an entry a subtraction leaves at another made row's leading column is cancelled later in the same sweep and no row is finished after the batch, not the rows swept by the rows already back-substituted alone and each finished by the rows of its batch once they are (martani-2012 §2.2, boyer-2016 §5.1) (log 0206-1)
            let jobs = self.led_batch(claim, batch, Pivot::New, Site::BackBands, budget)?;
            self.back_fanned += (jobs - 1) as u64;
            for (i, group) in batch.chunks(BAND).enumerate() {
                if i > 0 {
                    self.fanout.lane(i).units().spend(Site::BackBands, budget)?;
                }
                // backsub-eight-threads.7 design-checked -- each job copies its results at their length on its own thread, and the call's thread moves them into made after the batch, not the call's thread copying each result out of its lane after the batch, as fan_block takes a job's results and end_band a band's on one thread (not measured)
                for (b, &k) in group.iter().enumerate() {
                    cof.keep(budget)?;
                    let mut row = self.fanout.lane_mut(i).take_copy(b);
                    row.row = self.made[k.index()].row;
                    row.kept = KeepId::at(self.kept);
                    self.kept += 1;
                    self.made[k.index()] = row;
                }
            }
        }
        for &k in last {
            budget.tick(Site::BackBands)?;
            self.back_substitute_row(k, cof, budget)?;
        }
        Ok(())
    }

    /// Runs `rows`, each the pivot of its leading column by `pivot`, a made
    /// row or a given row of the matrix, in one batch of band jobs over
    /// `claim`: each group of `rows.chunks(BAND)`, a group for the call's
    /// thread and one for each helper of the claim, each of 2 to `BAND` rows,
    /// a job of `Load::Led` at `site` in a lane of its own (`fanout::run`),
    /// job 0 on the call's thread and job i on the claim's helper i, swept by
    /// the pivots as the reducer holds them.
    /// The budget is ticked at `site` once a job before the batch, and job 0
    /// spends on it as it runs; each helper's units stand in its lane
    /// (`fanout::Lane::units`), and each job's results in its lane's copies
    /// (`fanout::Lane::take_copy`). The jobs. A stop where the budget's
    /// check stops the call, the lanes' bands then not zero; a stop in the
    /// batch returns once every helper has left its job.
    fn led_batch<T: Copy>(
        &mut self,
        claim: Claim<'_>,
        rows: &[T],
        pivot: impl Fn(T) -> Pivot,
        site: Site,
        budget: &mut Budget,
    ) -> Result<usize, Stop> {
        let jobs = rows.len().div_ceil(BAND);
        debug_assert_eq!(
            jobs,
            claim.helpers() + 1,
            "the jobs of a claim's helpers and the call's thread"
        );
        let (f, matrix, basis) = (self.field, self.matrix, self.basis);
        // backsub-eight-threads.8 design-checked -- the call's thread ticks Site::BackBands once a job before the batch, job 0 spends on the call's budget as it runs, and each helper's units are spent at Site::BackBands after the batch, every job's results taken, a stop of job 0 raising the batch's abort flag, not the ticks and spends after the batch, which would check the budget a batch late, nor helpers on budgets of their own (not measured)
        // final-inter-threads.8 design-checked -- the call's thread ticks the budget at Site::Inter once a group before its batch, job 0 spends on the call's budget as it runs, and each helper's units are spent at Site::Inter after the batch, not the ticks and spends after the batch, nor helpers on budgets of their own (not measured)
        for _ in 0..jobs {
            budget.tick(site)?;
        }
        self.fanout
            .ready(jobs, Job::Band, matrix.columns(), budget)?;
        for (i, group) in rows.chunks(BAND).enumerate() {
            self.fanout
                .lane_mut(i)
                .led(group.iter().map(|&row| pivot(row)));
        }
        let source = |r: RowId| (matrix.row(r), row_coefs(matrix, basis, r));
        let pivoted = Pivoted {
            matrix,
            basis,
            pivot: &self.pivot,
            made: &self.made,
        };
        fanout::run(
            Some(claim),
            &mut self.fanout,
            jobs,
            (Load::Led(site), false),
            f,
            &pivoted,
            &source,
            budget,
        )?;
        Ok(jobs)
    }

    // final-inter-threads.1 cited-checked: martani-2012 §2.2 -- the rows from i to i + p can be reduced in parallel by the pivots up to i − 1, since these pivots are only read; boyer-2016 §5.1 -- several rows past the k known pivots are reduced in parallel by them, which are readonly
    /// The given rows `batch` of the inter-reduction (`inter_reduce`), its
    /// next rows that need reduction by increasing leading column, in one
    /// batch over `claim` (`led_batch`): each group of `batch.chunks(BAND)`,
    /// a group for the call's thread and one for each helper of the claim, two
    /// or more, each of 2 to `BAND` rows, a band job at `Site::Inter` swept
    /// by the matrix's rows as they stand, job 0 on the call's thread and job
    /// i on the claim's helper i. After the batch, group by
    /// group in order, each helper's units are spent at `Site::Inter`, and
    /// each band row's result, its source row the given row, is kept by the
    /// cofactor tracking, which tracks none, pushed onto `out` as the kept
    /// row of its place there, and counted as one thread counts a band row
    /// (`count`, from the column after its lead). No given row's reduction
    /// reads another's result, so each row comes out as one thread makes it.
    /// The jobs the call's helpers ran. A stop where the budget's check
    /// stops the call, the lanes' bands then not zero; a stop in the batch
    /// returns once every helper has left its job.
    fn inter_batch<M: Format, C: Cofactors<F, M>>(
        &mut self,
        claim: Claim<'_>,
        batch: &[RowId],
        out: &mut Vec<Reduced<F>>,
        cof: &mut C,
        budget: &mut Budget,
    ) -> Result<u64, Stop> {
        debug_assert!(!C::TRACKS, "no cofactors of a band");
        let jobs = self.led_batch(claim, batch, Pivot::Row, Site::Inter, budget)?;
        debug_assert!(jobs >= 2, "a batch of {jobs} jobs");
        for (i, group) in batch.chunks(BAND).enumerate() {
            if i > 0 {
                self.fanout.lane(i).units().spend(Site::Inter, budget)?;
            }
            for (b, &r) in group.iter().enumerate() {
                cof.keep(budget)?;
                let row = self.fanout.lane_mut(i).take_copy(b);
                debug_assert_eq!(row.row, r, "band row {b}'s result of its given row");
                out.push(Reduced {
                    kept: KeepId::at(out.len()),
                    ..row
                });
                // back-substitution-time.10 design-checked -- each band row is counted after the sweep, in band order, by the columns from the one after its lead and the entries the budget counted since the last count, not its load's length as well, as `reduce` counts a row's load
                self.count(MonoId::at(self.matrix.lead(r).index() + 1), budget);
            }
        }
        Ok((jobs - 1) as u64)
    }
}

// f4-gfp.6 cited-checked: boyer-2016 §4.3 -- when only the reduction of D is needed, the TRSM step can be omitted, and it is enough to reduce the elements below the pivots
/// Reduces the matrix of a round. Each reducer row is the pivot of its
/// leading column, and of the given rows that share a leading column the
/// one with the fewest terms is. The other given rows are reduced by
/// decreasing leading column, those of one leading column by decreasing
/// row index, by the pivots and the new pivots found
/// before them, each row a tick of the budget. Pivot rows are not reduced.
/// Where `combine` is Some, `C` tracks no cofactors, and p² ≥ 2^31,
/// p ≥ 46341, those rows are reduced in random
/// combinations instead (`Reducer::reduce_blocks`), in blocks of
/// consecutive rows of that
/// order, the first the rows that lead farthest right, each
/// combination a tick of the budget, until `ZEROS` of a block's
/// combinations have reduced to zero or they have made as many pivots as
/// the block has rows. A block holds `BLOCK` rows, `FAN_BLOCK` where the
/// round's blocks fan out and `takes_bands` holds (`Reducer::block_rows`),
/// or twice the rows of the block before it where that block made no
/// pivot, or the rows left where they are fewer. A block of more rows than
/// `Reducer::block_rows` gives that has made
/// more than `GROWN_PIVOTS` pivots stops before its next band or
/// combination: its pivots stay, and the blocks after it take its rows
/// again from its first. On more than
/// one thread, where the round takes blocks at once
/// (`Reducer::at_once_round`), it shares no sweep, and every row to reduce
/// is reduced in blocks at once over the call's threads instead
/// (`Reducer::at_once`). Where
/// `takes_bands` holds, a block of n rows forms its combinations
/// min(`BAND`, n − pivots) at a time in the band and reduces them in one
/// sweep (`Reducer::add_band`, `Reducer::reduce_band_loaded`), while none
/// has reduced to zero and n − pivots ≥ 2, pivots the rows the block has
/// made; then one at a time. Where the matrix takes no bands and holds
/// `BLOCK` + `PROBE` rows to reduce or more, the rows after the first
/// block take the round's mode (`RoundMode`): the blocks' combinations on,
/// or each row on its own with the tests below, their combinations drawn
/// by `combine` (`Reducer::reduce_rows_alone`). Where the round's blocks
/// fan out (`Reducer::fan_round`) the mode is the blocks', with no probe,
/// and the decision of `modes` stands. Else the mode is the last
/// decision of `modes`, or where the round probes (`Modes::probes`) the
/// probe's: the `PROBE` rows of the second block that lead farthest left
/// are reduced each on its own, counted as the rows' mode counts them, and
/// `Modes::decide` weighs the entries they subtracted a row against the
/// first block's a reduction. The rest of the round is then reduced in the
/// decided mode, those rows left out. Without `modes` the mode is the
/// blocks'. In the test profile `MODE_FORCED`
/// stands in for the probe and the decision where it holds a mode.
/// `Reduction::mode` names the mode. Where the rows are reduced each on
/// its own, the field packs (`Field::PACKS`), `C` tracks no cofactors, and
/// the round's rows, entries, columns, and pivots fit (`packed::packs`),
/// the rows are reduced in packed rows (`Reducer::reduce_packed`), each by the
/// reduced rows of the pivots set before them and the packed rows of the
/// rows made since; on more than one thread, where the rows to reduce
/// number `packed::BATCH_ROWS` or more, in batches over the call's crew
/// (`Reducer::batch_round`, `Reducer::cut`). Where `full` is true the
/// new rows are then inter-reduced (`Reducer::back_substitute`), on more
/// than one thread in batches over the call's crew where the round made
/// `BACK_ROWS` rows or more and the rows take bands (`Reducer::back_round`,
/// `Reducer::back_batches`), in the round's packed rows where it reduced in
/// them (`Reducer::back_substitute_packed`), on more than one thread split
/// over the call's crew by ranges of the K columns' words where the round
/// made `packed::split::SPLIT_ROWS` rows or more, and the
/// call report's step ends its stage `Reduce` before and `Backsub` after.
/// The setup spends the matrix's columns once the reducer is made, its
/// loops over the rows `budget::PROBE` units a row, and the sort of the
/// rows to reduce as `sort::keys` spends, each at `Site::Setup`. Each row
/// added to a combination spends its length, to a band `BAND` times its
/// length, each row operation its row's (`Reducer::cancel`), in a band
/// once per band row it is subtracted from, each scan of a row the columns
/// it passes (`Reducer::scanned`), and each packed row added its entries
/// (`packed::Rows`).
/// `Halt::Misfit(0)` where a row to keep has no inverse at its leading
/// entry, over several lanes 0 at one lane (`Reducer::keep`),
/// `Halt::Outworked` where the budget's row work lies past its bound
/// before a row to reduce or a combination (`Budget::outworked`), or,
/// where the round reduces in sparse rows, projected over its rows to
/// reduce passes the bound (`Reducer::within_bound`), and a stop where the
/// budget's check stops the call. The back-substitution
/// reads no bound. The dense row and the work vectors come from `bufs`,
/// and go back to it where the reduction returns its result, a misfit, or
/// `Halt::Outworked`.
///
/// Where the rows are reduced each on its own, `tests` or else `combine` is
/// Some, and p > 3, the rows are tested as `reduce_sig`
/// tests a run's: once `STREAK` rows have reduced to zero one after
/// another, a test rules a group of the rows after them zero by
/// s = `zero_combinations(p)` random combinations of the group's rows that
/// each reduce to zero (`Reducer::reduces_to_zero`), each combination a
/// reduction and a tick of the budget, and each row added to it spending
/// its length. The group is the rows to the matrix's end, or after a
/// failed test a block of `FIRST` rows, doubling after each block that
/// passes up to `BLOCK`. A group of fewer than 2s rows takes no test. A
/// failed test leaves its rows to be reduced on their own. The rows a test
/// rules zero join `Reduction::zero` and make no pivot. Over several lanes
/// p is the first lane's prime.
#[allow(
    clippy::too_many_arguments,
    reason = "the field, basis, matrix, and cofactors, the budget, whether the reduction is full, the combinations, the buffers, the tests, and the modes, none of which belongs with another"
)]
pub(crate) fn reduce<F: Field, M: Format, D: Module, C: Cofactors<F, M>>(
    field: &F,
    basis: &Basis<F, D>,
    matrix: &Matrix,
    cof: &mut C,
    budget: &mut Budget,
    full: bool,
    combine: Option<&mut Combine>,
    bufs: &mut Buffers<F>,
    tests: Option<&mut Combine>,
    mut modes: Option<&mut Modes>,
) -> Result<Reduction<F>, Halt> {
    let field = &streamed(field, budget);
    let mut red = Reducer::new(field, basis, matrix, bufs, budget)?;
    // call-stop-latency.53 design-checked -- the reducer's arrays spend once filled, the dense row and the pivot array the matrix's columns and the band BAND units a column, as a row's scan spends its columns once, not unspent (not measured)
    budget.spend(matrix.columns(), Site::Setup)?;
    // call-stop-latency.54 design-checked -- a reduction's loops over its rows spend as they go, RUN rows at a time: PROBE units a row whose pivot they set or read, a unit a row of the order searched for its first reductant, and PROBE units a row the order passes without reducing it, not the matrix's rows and columns spent once after the setup (matrix-stop-latency.8) (not measured)
    for start in (matrix.given..matrix.rows.len()).step_by(RUN) {
        let end = (start + RUN).min(matrix.rows.len());
        for r in (start..end).map(RowId::at) {
            let c = matrix.lead(r).index();
            debug_assert!(matches!(red.pivot[c], Pivot::None), "one reducer a column");
            red.pivot[c] = Pivot::Row(r);
        }
        budget.spend((end - start) * crate::budget::PROBE, Site::Setup)?;
    }
    // f4-gfp.5 design-checked -- where several rows can be a column's pivot, the one with the fewest terms is, ties going to the element made first and to the first pair row, not the first divisor in the order of G and the first pair row (not measured)
    let mut keys: Vec<u128> = Vec::new();
    for start in (0..matrix.given).step_by(RUN) {
        let end = (start + RUN).min(matrix.given);
        for r in (start..end).map(RowId::at) {
            let lead = matrix.lead(r);
            let c = lead.index();
            match red.pivot[c] {
                Pivot::Row(q) if matrix.row(q).len() > matrix.row(r).len() => {
                    keys.push(lead_key(lead, q.raw()));
                    red.pivot[c] = Pivot::Row(r);
                }
                Pivot::Row(_) => keys.push(lead_key(lead, r.raw())),
                Pivot::None | Pivot::New(_) => red.pivot[c] = Pivot::Row(r),
            }
        }
        budget.spend((end - start) * crate::budget::PROBE, Site::Setup)?;
    }
    // cyclic-gap.1 design-checked -- the rows to reduce go by decreasing leading column, those of one leading column by decreasing row index, not by increasing leading column nor the sparsest first (log 0066-1)
    // call-stop-latency.18 design-checked -- the rows to reduce, the made rows the back-substitution takes, and the inter-reduction's rows are sorted by sort::keys on their leading columns above their ids, and the signature round's scan of a run spends PROBE units a position, RUN positions at a time, not sort_unstable before one spend (matrix-stop-latency.8) nor the scan unspent (not measured)
    sort::keys(&mut keys, true, budget, Site::Setup, no_piece)?;
    let mut rest = keyed_rows(&keys, budget, Site::Setup)?;
    drop(keys);
    // gf2-reduction-time.12 design-checked -- the packed reduction runs where the field packs and no cofactors are tracked, and a round that tracks cofactors reduces as it is, not the cofactors tracked through the packed rows (not measured)
    // Every row that is no row to reduce has set its column's pivot.
    if F::PACKS
        && !C::TRACKS
        && let Some(words) = packed::packs(
            matrix.columns(),
            matrix.rows.len(),
            matrix.entries(),
            matrix.rows.len() - rest.len(),
        )
    {
        red.pack(words);
    }
    let p = field.characteristic();
    // gfp-unsolved.8 design-checked -- a run that tracks cofactors reduces each row on its own, not combinations with their cofactors tracked through a hook that begins an empty combination and adds its rows (log 0014-1)
    let combines = combine.is_some() && combines_rows(p) && !C::TRACKS;
    let takes = takes_bands::<F, M, C>(matrix);
    // shared-round-setup.1 design-checked -- a plain round whose run combines rows and whose matrix takes bands chooses between its sweeps shared by column ranges and its blocks fanned out by the mean entries a range of its rows, sharing from BLOCK_SHARE_ENTRIES on and fanning out below, not shared wherever the share's own bound allows, nor never shared (log 0203-1)
    // shared-round-setup.3 design-checked -- a plain round of a run that combines no rows, a plain round whose matrix takes no bands, and the signature run's rounds keep the share's own bound, SHARE_ENTRIES, not BLOCK_SHARE_ENTRIES in every round, as the signature rounds that shared ran slower without the share, a run that combines no rows has no blocks to fan out, and a round without bands may take the rows' mode, which fans nothing out (log 0203-1)
    // shared-round-setup.5 design-checked -- a round below BLOCK_SHARE_ENTRIES whose matrix holds fewer than FANOUT_ENTRIES entries neither shares nor fans out and reduces on the call's thread alone, not shared by the share's own bound, as a short reduction's share costs more in its setup than its shared sweeps save (log 0203-1)
    let entries = if combines && takes {
        BLOCK_SHARE_ENTRIES
    } else {
        SHARE_ENTRIES
    };
    // blocks-at-once-threads.13 design-checked -- a plain round whose run combines rows and whose rows to reduce take blocks at once takes them in place of a share of its sweeps, not blocks at once in the rounds whose blocks would fan out alone with the share kept where its bound holds, as the rounds that would share ran faster at once (log 0224-4)
    if combines {
        red.at_once_round::<M, C>(rest.len(), budget);
    }
    // reduce-threads.8 design-checked -- the rounds' reductions share their sweeps, where the call tracks no cofactors and the round does not pack, and the replays, the inter-reduction, the back-substitution, the zero tests, the marked scan, and a job's budget share nothing, not every sweep of the call shared (log 0185-4)
    red.share_round::<M, C>(None, entries, budget)?;
    // the plain run's rounds in packed rows batch on the path of reduce_rows_alone, which every round that packs here takes; the signature run's rounds batch by unshared-rounds-eight-threads.10
    red.batch_round(rest.len(), budget)?;
    let mut tally = Tally {
        zero: Vec::new(),
        reductions: 0,
        zeros: 0,
    };
    // The rows to reduce, and whether the round probed (`Modes::decide`).
    let to_reduce = rest.len();
    red.start = budget.row_work();
    red.to_reduce = to_reduce;
    let mut probed = false;
    let mut bands = false;
    let mut sketched = None;
    let mode = match combine {
        Some(combine) if combines => {
            debug_assert!(!C::TRACKS, "no cofactors of a combination");
            // unshared-reduce-threads.4 design-checked -- the plain run's fan-out takes its blocks of combinations alone, in a round that shares no sweep, on more than one thread, not the rows' mode in batches of rows between the zero tests, nor every round, those that share among them; the signature run's runs of reductants fan out by unshared-rounds-eight-threads.1, which supersedes the part of this decision that left them out; a plain round whose matrix takes bands fans out below BLOCK_SHARE_ENTRIES entries a range by shared-round-setup.1, which supersedes the part of this decision that left every round that shares out; the rows' mode, which fans nothing out, is not taken where the blocks fan out, by short-rows-eight-threads.1 (log 0189-1)
            red.fan_round::<M, C>(budget)?;
            // gfp-unsolved.2 cited-checked: monagan-2017 §2, via berthomieu-2021 §4.2 and demin-2024 §4.2, attributes it to A. Steel's private communication and found it independently -- the rows are partitioned into sets, random linear combinations of a set's rows are reduced, and zero comes by chance with probability about 1/p; berthomieu-2021 §4.2 -- blocks of ℓ rows, a random linear combination reduced until the first reduction to zero or ℓ of them
            // plain-reduction-time.5 design-checked -- a plain run's matrix takes bands for its combinations where its rows hold BAND_ENTRIES entries or more in the mean, as a signature round's, not in every matrix (log 0062-1)
            bands = takes;
            // short-row-reduce-time.1 design-checked -- a plain round whose matrix takes no bands, in a run that combines rows, reduces the rows after its first block either as random combinations of blocks or each on its own with the zero tests, chosen per round, not the blocks' combinations in every such round (berthomieu-2021 §4.2, monagan-2017 §2) nor each row on its own in every such round; a round whose blocks fan out takes the blocks' mode by short-rows-eight-threads.1, which supersedes the part of this decision that chose per round there
            if bands || red.at_once || rest.len() < BLOCK + PROBE {
                let size = red.block_rows(bands);
                red.reduce_blocks(&rest, size, bands, combine, cof, budget, bufs, &mut tally)?;
                Some(RoundMode::Blocks)
            } else {
                // The reductions, subtracted entries, and pivots before the
                // first block.
                let before = (tally.reductions, budget.counts().0, red.made.len());
                let size = red.reduce_blocks(
                    &rest[..BLOCK],
                    BLOCK,
                    false,
                    combine,
                    cof,
                    budget,
                    bufs,
                    &mut tally,
                )?;
                let mode = if let Some(forced) = forced_mode() {
                    forced
                } else if red.fans.is_some() {
                    // short-rows-eight-threads.1 design-checked -- a round whose blocks fan out over the call's crew reduces its rows after the first block in the blocks' mode, as the rows on their own run on the call's thread alone while the crew waits, not the mode the probe chooses by one thread's costs, nor the probe's rule with the combinations' cost scaled by the fan-out's speed (log 0222-1)
                    // short-rows-eight-threads.2 design-checked -- such a round runs no probe, leaves the run's decision as the last probe left it, and counts in the run's rows and pivots as a round without a probe, not a probe in every such round for the rounds that do not fan out, nor the round left out of the run's counts (log 0222-1)
                    RoundMode::Blocks
                } else if let Some(modes) = modes.as_deref_mut().filter(|m| m.probes(to_reduce)) {
                    // short-row-reduce-time.2 design-checked -- the round's first block is reduced as combinations and gives c₆₄, the entries subtracted over its reductions, and its pivots, then PROBE rows of the next block, those leading farthest left, are reduced on their own and give c₁, not the probe's rows from the block's right end, a whole block on its own, nor no probe with the previous round's figures alone
                    let (first_reductions, first_subtracted, first_pivots) = (
                        tally.reductions - before.0,
                        budget.counts().0 - before.1,
                        red.made.len() - before.2,
                    );
                    let end = rest.len().min(2 * BLOCK);
                    let probe_rows: Vec<RowId> = rest.drain(end - PROBE..end).collect();
                    let subtracted = budget.counts().0;
                    // short-row-reduce-time.8 design-checked -- the probe's rows on their own are counted and reported as the rows' mode counts them, each a reduction, a zero where it reduces to zero, and no test among them, not left out of the counts
                    red.reduce_rows_alone(&probe_rows, Zeros::None, cof, budget, bufs, &mut tally)?;
                    probed = true;
                    modes.decide(
                        to_reduce,
                        &Probe {
                            reductions: first_reductions,
                            subtracted: first_subtracted,
                            pivots: first_pivots,
                            alone: budget.counts().0 - subtracted,
                        },
                    )
                } else {
                    modes
                        .as_deref()
                        .and_then(|m| m.decision)
                        .unwrap_or(RoundMode::Blocks)
                };
                match mode {
                    RoundMode::Blocks => {
                        red.reduce_blocks(
                            &rest[BLOCK..],
                            size,
                            false,
                            combine,
                            cof,
                            budget,
                            bufs,
                            &mut tally,
                        )?;
                    }
                    RoundMode::Rows => {
                        // short-row-reduce-time.5 design-checked -- in the rows' mode of a call run the tests' combinations are drawn from the run's Combine, the draw of its blocks' combinations, not a Combine of its own nor no tests
                        let zeros = zero_combinations(p)
                            .map_or(Zeros::None, |s| Zeros::Tests(&mut *combine, s));
                        red.reduce_rows_alone(
                            &rest[BLOCK..],
                            zeros,
                            cof,
                            budget,
                            bufs,
                            &mut tally,
                        )?;
                    }
                }
                Some(mode)
            }
        }
        // gf2-forced-zeros-time.11 design-checked -- the sketches run in a plain round whose run may rule rows zero, no trace or learner listening, over a field that packs, GF(2), not over GF(p) with sketches in GF(p), where the combinations and the tests run, nor in the signature run, whose zero rows are its syzygies (log 0134-2)
        Some(combine) if F::PACKS && sketches(matrix) => {
            sketched = red.reduce_rows_alone(
                &rest,
                Zeros::Sketches(combine),
                cof,
                budget,
                bufs,
                &mut tally,
            )?;
            None
        }
        // A learn run's tests, or the combinations' draw of a run that
        // combines no rows here: it tracks, p lies below `COMBINES_FROM`,
        // or the field packs and the round takes no sketches.
        unused @ (Some(_) | None) => {
            // learn-zero-time.1 invented-checked -- a learn run's plain run, where no cofactors are tracked, rules its rows zero by signature-zero-time.1's test of random combinations, the rows a test rules zero recorded as rows that reduced to zero, not each row reduced on its own (log 0063-1)
            // learn-zero-time.6 design-checked -- over two lanes a test takes the s of the first lane's prime, the field's characteristic, not the s of the product of the lanes' primes (not measured)
            // derivation.11 design-checked -- a run that tracks rules rows zero by the tests and the sketches as a run that tracks nothing, since a row ruled zero makes no element and no step, and only the random combinations of rows stay off where it tracks (gfp-unsolved.8), not every probabilistic reduction off with the tracking (not measured)
            let zeros = match tests.or(unused).zip(zero_combinations(p)) {
                Some((combine, s)) => Zeros::Tests(combine, s),
                None => Zeros::None,
            };
            red.reduce_rows_alone(&rest, zeros, cof, budget, bufs, &mut tally)?;
            None
        }
    };
    if let Some(modes) = modes {
        modes.ended(to_reduce, red.made.len(), probed);
    }
    let shared = red.unshare();
    if full {
        budget.mark(Stage::Reduce);
        // gf2-packed-backsub-time.2 design-checked -- a round that reduces in packed rows back-substitutes in the packed rows it keeps of its made rows, and a round in sparse rows in bands, not every round over GF(2) in packed rows of its own over its made rows' columns, which cost more than the round's own on hfe and mqbool and gained sr's wide rounds little (log 0135-1, 0152-1, 0152-2)
        red.back_round::<M, C>(budget)?;
        if red.packed.is_some() {
            red.back_substitute_packed(budget)?;
        } else {
            red.back_substitute(cof, budget)?;
        }
        budget.mark(Stage::Backsub);
    }
    red.give_back(bufs);
    let packed = red.packs.filter(|_| red.packed.is_some());
    let fanned = red.fanned();
    Ok(Reduction {
        made: red.made,
        zero: tally.zero,
        pivot: red.pivot,
        taken: Vec::new(),
        reductions: tally.reductions,
        zeros: tally.zeros,
        mode,
        bands,
        packed,
        sketches: sketched,
        shared,
        fanned,
        backsub_fanned: red.back_fanned,
    })
}

// signature-pruning.12 cited-checked: lairez-2022 §5.7 -- the reductants of a batch of signatures are reduced in increasing order of signature, each modulo AG^{<σ} ∪ N, the batch's new elements N used but not their multiples, which join G only after the batch
/// Reduces the matrix of a signature round, whose rows have the signatures
/// `sigs`, in increasing order of signature. A reducer row becomes the
/// pivot of its leading column where that column has none. Where it has
/// one, the reducer row is dropped where the row before it has its
/// signature, and is reduced as a reductant otherwise. A given row, a
/// reductant, is reduced by the pivots set before it. Where the field
/// packs (`Field::PACKS`), `C` tracks no cofactors, and the round's rows,
/// entries, columns, and reducer rows before its first reductant fit
/// (`packed::packs`), every row is reduced in packed rows
/// (`Reducer::reduce_packed`), and a reducer row that sets its pivot after
/// the first reductant takes its packed row then (`Reducer::set_row`). On
/// more than one thread, where such a round's runs batch
/// (`Reducer::sig_batch_round`), the rows it reduces are reduced in batches
/// over the call's crew instead: at the round's first batch every early
/// pivot's reduced row by the flow, then from the row the order reaches the
/// run's next `packed::batch_rows()` rows it reduces, the batch ending
/// before the first reducer row that sets its pivot (`Reducer::cut`), each
/// reduced by the pivots set before the batch and finished at its turn by
/// the pivots made since (`Reducer::finish_packed`), the row one thread
/// makes. Where the round takes no packed
/// rows and `takes_bands` holds, a run of consecutive reductants is reduced
/// in bands of up to
/// `BAND` rows (`band_end`, `Reducer::reduce_band`), each row as it is
/// reduced alone. On more than one thread, where `C` tracks no cofactors,
/// the round takes no packed rows, and its runs batch
/// (`Reducer::sig_batch_round`), a run's bands and rows reduced alone are
/// reduced in batches over the call's crew instead: from the band or row
/// the order reaches, the run's next ones up
/// to the call's threads, a job each, the batch ending before the first
/// reducer row that sets its pivot (`Reducer::sig_cut`), each job reduced
/// by the pivots set before the batch, and each result finished in order
/// on the call's thread by the pivots the batch has made before it and
/// then kept (`Reducer::sig_take`, `Reducer::finish`), the row one thread
/// makes. Where the round also shares its sweeps (`Reducer::share_round`),
/// a cut of fewer than `SIG_JOBS` jobs runs no batch, and its units are
/// reduced on the spot, each sweep shared. Each reduction is a tick of the
/// budget. The sort by
/// signature spends as `by_signature` does, and at `Site::Setup` the
/// matrix's columns once the reducer is made, the search for the first
/// reductant a unit a row, and each row the order passes without reducing
/// it `budget::PROBE` units. Each row operation spends its row's length
/// (`Reducer::cancel`), in a band once per band row it is subtracted from
/// (`Reducer::reduce_band`), each scan of a row the columns it passes,
/// and each packed row added its entries (`packed::Rows`). The new pivots
/// each make a
/// new element with their
/// row's signature, and the rows that reduced to zero are syzygies.
/// `Halt::Misfit(0)` where a row to keep has no inverse at its leading
/// entry, as in `reduce`, `Halt::Outworked` where the field packs
/// (`Field::PACKS`) and the row work lies past its bound before a unit
/// (`Budget::outworked`), and a stop where the budget's check stops the
/// call. The dense row, the band, and the work vectors come from
/// `bufs`, and go back to it where the reduction returns its result, a
/// misfit, or the bound's halt.
///
/// A run is a stretch of the order that no reducer row setting a pivot
/// interrupts. Where `combine` is Some, the field has one lane, and p > 3,
/// a run's rows are tested: once `STREAK` rows of
/// the run have reduced to zero one after another, alone or in a band, a
/// test rules a group of the rows after them zero by
/// s = `zero_combinations(p)` random combinations of the group's rows that
/// each reduce to zero (`Reducer::reduces_to_zero`), each combination a
/// reduction and a tick of the budget, and each row added to it spending
/// its length. After a band the group starts past the band's last row. The
/// group is the run's rest, or after a failed test in the run a block of
/// `FIRST` rows, doubling after each block that passes up to `BLOCK`. A
/// group of fewer than 2s rows takes no test. A failed test leaves its
/// rows to be reduced as the run's other rows are. The scan of the run
/// for its rest spends `budget::PROBE` units a position, `RUN` positions
/// at a time, at `Site::SigScan`. A test drops the jobs of the last batch
/// not taken yet.
#[allow(
    clippy::too_many_arguments,
    reason = "the field, table, order, basis, matrix, and signatures, the cofactors, the budget, the buffers, and the combinations, none of which belongs with another"
)]
pub(crate) fn reduce_sig<F: Field, M: Format, O: Order<M>, D: Module, C: Cofactors<F, M>>(
    field: &F,
    table: &Table<M>,
    order: &O,
    basis: &Basis<F, D>,
    matrix: &Matrix,
    sigs: &[Sig],
    cof: &mut C,
    budget: &mut Budget,
    bufs: &mut Buffers<F>,
    combine: Option<&mut Combine>,
) -> Result<Reduction<F>, Halt> {
    // signature-pruning.13 design-checked -- a reductant comes before every reducer of its own signature (not measured)
    // The reductants are the given rows, the first: at equal signatures the
    // row decides, and a reductant comes first.
    debug_assert_eq!(sigs.len(), matrix.rows.len());
    let field = &streamed(field, budget);
    let rows = by_signature(table, order, sigs, budget, Site::SigSort)?;
    let mut red = Reducer::new(field, basis, matrix, bufs, budget)?;
    // call-stop-latency.53 design-checked -- the reducer's arrays spend once filled, the dense row and the pivot array the matrix's columns and the band BAND units a column, as a row's scan spends its columns once, not unspent (not measured)
    budget.spend(matrix.columns(), Site::Setup)?;
    // The reducer rows before the first reductant set their pivots before
    // any row is reduced: no column has a pivot yet, and each leads a
    // column of its own.
    // call-stop-latency.54 design-checked -- a reduction's loops over its rows spend as they go, RUN rows at a time: PROBE units a row whose pivot they set or read, a unit a row of the order searched for its first reductant, and PROBE units a row the order passes without reducing it, not the matrix's rows and columns spent once after the setup (matrix-stop-latency.8) (not measured)
    let mut early = rows.len();
    for (k, chunk) in rows.chunks(RUN).enumerate() {
        budget.spend(chunk.len(), Site::Setup)?;
        if let Some(at) = chunk.iter().position(|r| r.index() < matrix.given) {
            early = k * RUN + at;
            break;
        }
    }
    // gf2-reduction-time.12 design-checked -- the packed reduction runs where the field packs and no cofactors are tracked, and a round that tracks cofactors reduces as it is, not the cofactors tracked through the packed rows (not measured)
    let packs = if F::PACKS && !C::TRACKS {
        packed::packs(matrix.columns(), matrix.rows.len(), matrix.entries(), early)
    } else {
        None
    };
    if let Some(words) = packs {
        red.pack(words);
    }
    let mass = red.sig_batch_round::<M, C>(budget)?;
    // reduce-threads.8 design-checked -- the rounds' reductions share their sweeps, where the call tracks no cofactors and the round does not pack, and the replays, the inter-reduction, the back-substitution, the zero tests, the marked scan, and a job's budget share nothing, not every sweep of the call shared (log 0185-4)
    // shared-round-setup.3 design-checked -- a plain round of a run that combines no rows, a plain round whose matrix takes no bands, and the signature run's rounds keep the share's own bound, SHARE_ENTRIES, not BLOCK_SHARE_ENTRIES in every round, as the signature rounds that shared ran slower without the share, a run that combines no rows has no blocks to fan out, and a round without bands may take the rows' mode, which fans nothing out (log 0203-1)
    red.share_round::<M, C>(mass, SHARE_ENTRIES, budget)?;
    let mut zero = Vec::new();
    let (mut reductions, mut zeros) = (0, 0);
    // gf2-reduction-time.15 design-checked -- a signature round that reduces in packed rows takes no band, not bands of packed rows (log 0125-3)
    // A band reads a sparse pivot row once for four rows, where a packed
    // addition is a pass over words that four rows' accumulators would read
    // four times.
    let bands = packs.is_none() && takes_bands::<F, M, C>(matrix);
    let p = field.characteristic();
    // signature-zero-time.10 design-checked -- the tests run where neither the trace nor the learner listens and the field has one lane, not in a learn run as well (log 0049-1)
    // derivation.11 design-checked -- a run that tracks rules rows zero by the tests and the sketches as a run that tracks nothing, since a row ruled zero makes no element and no step, and only the random combinations of rows stay off where it tracks (gfp-unsolved.8), not every probabilistic reduction off with the tracking (not measured)
    let mut test = combine
        .filter(|_| tests_rows::<F>(p))
        .zip(zero_combinations(p));
    // The run's rows reduced to zero one after another, alone or in a
    // band, and whether a test of the run has failed.
    let (mut streak, mut failed) = (0, false);
    // The positions of the run's rest in the order.
    let mut rest: Vec<usize> = Vec::new();
    // The rows passed without a reduction and not yet spent (`pass`).
    let mut passed = 0;
    let order = SigOrder {
        rows: &rows,
        sigs,
        given: matrix.given,
        bands,
    };
    let (fans, batches) = (red.fans.clone(), red.batches.clone());
    let mut next = 0;
    while next < rows.len() {
        // gf2-bounded-run-losses.2 design-checked -- the signature run under a bound tests it before each unit of a round's reduction, a row or a band, and halts with Halt::Outworked, not at the round's end, where a trial would run a signature round of a call the plain run ends sooner whole (log 0237-1)
        // gf2-bounded-run-losses.3 design-checked -- the test runs where the field packs, `Field::PACKS`, the one field whose calls take turns, so that the constant compiles it out of the other fields' rounds, not the test in every field's signature rounds (not measured)
        if F::PACKS && budget.outworked() {
            red.give_back(bufs);
            return Err(Halt::Outworked);
        }
        let start = next;
        let row_id = rows[start];
        let end = order.unit_end(start);
        next = end;
        let lead = matrix.lead(row_id);
        match red.turn(order, start) {
            // call-stop-latency.54 design-checked -- a reduction's loops over its rows spend as they go, RUN rows at a time: PROBE units a row whose pivot they set or read, a unit a row of the order searched for its first reductant, and PROBE units a row the order passes without reducing it, not the matrix's rows and columns spent once after the setup (matrix-stop-latency.8) (not measured)
            Turn::Sets => {
                red.set_row(lead.index(), row_id, budget)?;
                pass(&mut passed, budget)?;
                // A run starts after the row.
                (streak, failed) = (0, false);
                continue;
            }
            Turn::Passes => {
                pass(&mut passed, budget)?;
                continue;
            }
            Turn::Reduces if row_id.index() >= matrix.given => {
                // gfp-unsolved.12 cited-checked: eder-2017 §13, Algorithm F4-RB -- the row echelon form of M_d computed without row swapping, and every row whose leading term changed joins the basis, or the syzygies where it is zero
                // Symbolic preprocessing adds one reducer a column, and a
                // reductant sets no `Row` pivot: the pivot is a row made before.
                debug_assert!(
                    matches!(red.pivot[lead.index()], Pivot::New(_)),
                    "a reducer row is the only one of its column"
                );
            }
            Turn::Reduces => {
                // The reducer of least signature for the reductant's leading
                // monomial lies below it: the round took the reductant for that.
                debug_assert!(
                    !matches!(red.pivot[lead.index()], Pivot::None),
                    "a reductant's leading column has a pivot"
                );
            }
        }
        if end - start >= 2 || fans.is_some() {
            // A bound that stops the call at a band row's tick stops
            // it as at that row's own: the round keeps nothing.
            for _ in start..end {
                budget.tick(Site::Row)?;
            }
            // unshared-rounds-eight-threads.1 design-checked -- on more than one thread a signature round's runs reduce their reductants in batches over the crew, each job by the pivots set before the batch, and the call's thread finishes each result in order by the pivots the batch made (martani-2012 §2.2, boyer-2016 §5.1), not each reductant in turn on the call's thread with its sweeps shared, nor results made pivots by compare and swap, which enter past the signature order (log 0195-1, 0195-4)
            let (unit, made) = match fans.as_deref() {
                Some(crew) => red.sig_take::<M, C>(crew, order, (start, end), cof, budget)?,
                None => (red.reduce_band(&rows[start..end], budget)?, None),
            };
            for row in unit {
                // fanned-blocks-eight-threads.9 design-checked -- the signature rounds' batches keep their results finished one at a time, as the item's measurement read the plain rounds' blocks alone and the signature rounds' rows are their own reductants in signature order, not the band finish for their band jobs too (not measured)
                // unshared-rounds-eight-threads.5 design-checked -- a batch's result is finished as the block's combinations are, taken as it is where none of its columns holds a pivot the batch made, else loaded, marked, and cancelled at those columns in increasing order, its band's earlier rows kept before it, not every result loaded and swept again by the dense scan from its first column (not measured)
                let row = match made {
                    Some(made) => red.finish(row, made, budget)?,
                    None => row,
                };
                reductions += 1;
                if row.cols.is_empty() {
                    zero.push(row.row);
                    zeros += 1;
                    streak += 1;
                    continue;
                }
                streak = 0;
                if !red.keep(row, cof, budget)? {
                    red.give_back(bufs);
                    return Err(Halt::Misfit(0));
                }
            }
        } else {
            budget.tick(Site::Row)?;
            // signature-pruning.14 cited-checked: eder-2017 §14.3 (2) -- full s-reductions mostly behave better than only top s-reductions
            let row = match batches.as_deref() {
                // unshared-rounds-eight-threads.10 design-checked -- a signature round in packed rows batches where its given rows number BATCH_ROWS or more, as the plain run's do (gf2-packed-reduce-threads.1), not the signature run's rounds in packed rows on one thread, nor a bound of its own beside BATCH_ROWS (log 0195-1, 0195-4)
                Some(crew) => {
                    red.reduce_batched(crew, CutFrom::Order(order), start, cof, budget)?
                }
                None => red.reduce(row_id, lead, cof, budget)?,
            };
            reductions += 1;
            if !row.cols.is_empty() {
                streak = 0;
                if !red.keep(row, cof, budget)? {
                    red.give_back(bufs);
                    return Err(Halt::Misfit(0));
                }
                continue;
            }
            zero.push(row_id);
            zeros += 1;
            streak += 1;
        }
        // signature-zero-time.13 design-checked -- a band's rows count in the run's streak, and where it stands at STREAK or more after the band's last row a test of the rest after the band starts, not the streak counting the rows reduced alone, a band's rows leaving it at 0 (log 0061-1)
        let Some((combine, s)) = test.as_mut() else {
            continue;
        };
        if streak < STREAK {
            continue;
        }
        streak = 0;
        let s = *s;
        // unshared-rounds-eight-threads.7 design-checked -- the tests of a run's rest count their streak at each take, in order, and where a test starts after a unit, the batch's later jobs are not taken, their work lost, and the test runs as on one thread, not the batch's later results taken past the streak with the test started after the batch, nor no test in a round that batches (not measured)
        red.sig_cut = None;
        // signature-zero-time.2 design-checked -- a test combines rows of one run, which have the same pivots before them, not rows across a reducer row that sets a pivot (not measured)
        // The rest: the rows from `next` up to the first reducer row that
        // sets a pivot, or the round's end, the rows dropped there left out.
        rest.clear();
        let mut run_end = rows.len();
        // call-stop-latency.18 design-checked -- the rows to reduce, the made rows the back-substitution takes, and the inter-reduction's rows are sorted by sort::keys on their leading columns above their ids, and the signature round's scan of a run spends PROBE units a position, RUN positions at a time, not sort_unstable before one spend (matrix-stop-latency.8) nor the scan unspent (not measured)
        let mut from = next;
        while from < run_end {
            let end = (from + RUN).min(run_end);
            for position in from..end {
                match red.turn(order, position) {
                    Turn::Sets => {
                        run_end = position;
                        break;
                    }
                    Turn::Passes => {}
                    Turn::Reduces => rest.push(position),
                }
            }
            budget.spend((end - from) * crate::budget::PROBE, Site::SigScan)?;
            from = end;
        }
        let tested = red.test_groups::<M, usize>(
            &rest,
            |position| rows[position],
            failed,
            (combine, s),
            &mut zero,
            budget,
        )?;
        failed = tested.failed;
        reductions += tested.reductions;
        zeros += tested.zeros;
        let tested = tested.ruled;
        next = rest.get(tested).copied().unwrap_or(run_end);
    }
    budget.spend(passed * crate::budget::PROBE, Site::Setup)?;
    let shared = red.unshare();
    red.give_back(bufs);
    let packed = red.packs.filter(|_| red.packed.is_some());
    let fanned = red.fanned();
    Ok(Reduction {
        made: red.made,
        zero,
        pivot: red.pivot,
        taken: rows,
        reductions,
        zeros,
        mode: None,
        bands,
        packed,
        sketches: None,
        shared,
        fanned,
        backsub_fanned: red.back_fanned,
    })
}

// trace-replay.16 cited-checked: demin-2024 §4.4 -- the apply stage mirrors the F4 computation without the redundant rows, and caches the order of rows and columns in the matrices; parisse-2013 §4, step 8, independently -- care must be taken to keep row ordering when learning is active
/// Reduces a replayed matrix, its rows in order: a row not in `reductees`
/// becomes the pivot of its leading column, and a row in it is reduced by
/// the pivots set before it, a tick of the budget each. `reductees` is
/// increasing, and `leads` begins with the monomial each must reduce to. Where
/// `full` is true the rows made are then inter-reduced, and the report's
/// stages marked, as `reduce` does.
/// The setup spends the matrix's columns once the reducer is made, and
/// each pivot row `budget::PROBE` units, at `Site::Setup`; each row
/// operation spends its row's length (`Reducer::cancel`). A stop where the
/// budget's check stops the call.
/// The rows made, or None where one reduced to zero or to another leading
/// monomial, where a counted row's leading entry is not a unit, or where a
/// pivot row's leading column has a pivot. The dense row and the work
/// vectors come from `bufs`, and go back to it where the reduction returns
/// its result, None among them.
#[allow(
    clippy::too_many_arguments,
    reason = "the field, basis, and matrix, the rows and leads the record names, the cofactors, the budget, whether the reduction is full, and the buffers, none of which belongs with another"
)]
pub(crate) fn replay<F: Field, M: Format, D: Module, C: Cofactors<F, M>>(
    field: &F,
    basis: &Basis<F, D>,
    matrix: &Matrix,
    reductees: &[RowId],
    leads: &[MonoId],
    cof: &mut C,
    budget: &mut Budget,
    full: bool,
    bufs: &mut Buffers<F>,
) -> Result<Option<Vec<Reduced<F>>>, Stop> {
    debug_assert!(reductees.is_sorted(), "the counted rows in row order");
    let mut red = Reducer::new(field, basis, matrix, bufs, budget)?;
    // call-stop-latency.53 design-checked -- the reducer's arrays spend once filled, the dense row and the pivot array the matrix's columns and the band BAND units a column, as a row's scan spends its columns once, not unspent (not measured)
    budget.spend(matrix.columns(), Site::Setup)?;
    let mut next = reductees.iter().zip(leads).peekable();
    // The pivot rows set and not yet spent (`pass`).
    let mut passed = 0;
    for r in (0..matrix.rows.len()).map(RowId::at) {
        let c = matrix.lead(r);
        let Some((_, &lead)) = next.next_if(|&(&q, _)| q == r) else {
            // call-stop-latency.54 design-checked -- a reduction's loops over its rows spend as they go, RUN rows at a time: PROBE units a row whose pivot they set or read, a unit a row of the order searched for its first reductant, and PROBE units a row the order passes without reducing it, not the matrix's rows and columns spent once after the setup (matrix-stop-latency.8) (not measured)
            pass(&mut passed, budget)?;
            if !red.pivot[c.index()].is_none() {
                red.give_back(bufs);
                return Ok(None);
            }
            // `back_substitute` meets no reducer's column in a made row.
            debug_assert!(
                !full || red.made.is_empty(),
                "pivot row {r} after {len} made rows of an inter-reduced record",
                len = red.made.len()
            );
            red.pivot[c.index()] = Pivot::Row(r);
            continue;
        };
        budget.tick(Site::Row)?;
        let row = red.reduce(r, c, cof, budget)?;
        // trace-replay.6 design-checked -- a replay checks each counted row's result against the recorded leading monomial and stops at the first that differs, not the leading monomials of the output compared with the learn run's after the replay (not measured)
        if row.cols.first().map(|&c| matrix.monomials[c.index()]) != Some(lead) {
            red.give_back(bufs);
            return Ok(None);
        }
        // q-later-runs-time.4 design-checked -- a pair fits only where every counted row's leading entry is a unit at both primes, and where it does not each prime replays alone, not the pair a misfit at both primes nor the lane that fits taken from the pair's run (not measured)
        if !field.is_unit(row.coefs[0]) {
            red.give_back(bufs);
            return Ok(None);
        }
        let kept = red.keep(row, cof, budget)?;
        debug_assert!(kept, "a unit leads the row");
    }
    budget.spend(passed * crate::budget::PROBE, Site::Setup)?;
    if full {
        budget.mark(Stage::Reduce);
        red.back_substitute(cof, budget)?;
        budget.mark(Stage::Backsub);
    }
    red.give_back(bufs);
    Ok(Some(red.made))
}

/// What `inter_reduce` made: every given row's result, and the band jobs
/// the call's helpers ran in its batches.
pub(crate) struct Inter<F: Field> {
    /// Every given row's result, in the order taken.
    pub(crate) made: Vec<Reduced<F>>,
    /// The band jobs the call's helpers ran (`Reducer::inter_batch`), 0
    /// where the reduction ran no batch.
    pub(crate) fanned: u64,
}

/// The groups and the rows of the inter-reduction's next batch, of the
/// `left` rows that need reduction left, two or more, on `threads` threads
/// (`inter_reduce`): groups of `BAND` rows, at most `threads` of them, the
/// last the rows left where fewer than `BAND` but two or more are left, and
/// a last row left for the loop's next turn.
fn batch_rows(left: usize, threads: usize) -> (usize, usize) {
    debug_assert!(left >= 2, "a batch of {left} rows");
    debug_assert!(threads >= 1, "a batch on {threads} threads");
    let (mut groups, mut rows) = (0, 0);
    while groups < threads && left - rows >= 2 {
        rows += BAND.min(left - rows);
        groups += 1;
    }
    (groups, rows)
}

// f4-gfp.21 design-checked -- the reduced basis comes from one more matrix, each element's tail reduced as in a round, not from division by the others one element at a time (not measured)
/// Reduces the tails of the given rows of a matrix built from `G_min`, each
/// row the pivot of its leading column. Each given row, in order, ticks the
/// budget, and one whose tail holds no column with a pivot is taken as it
/// stands. The others are reduced from the column after their leads
/// (`Reducer::reduce`), in order. Where the reduction takes bands
/// (`Reducer::bands_in_echelon`), they are taken by increasing leading
/// column instead, `BAND` at a time in one band sweep
/// (`Reducer::sweep_led`) where the reducer's counts choose the dense scan
/// for the next row and two rows or more are left, else the next row on
/// its own; each band row is counted after the sweep, in band order, as a
/// row of the dense scan from the column after its lead (`Reducer::count`).
/// Where `spread` holds, the call may use more than one thread, and the
/// rows that need reduction number `BACK_ROWS` or more (`back_spreads`),
/// the reduction takes the call's crew (`Budget::crew`) once the given rows
/// are tested, and the bands go in batches over it instead
/// (`Reducer::inter_batch`): where the counts choose the dense scan, the
/// next groups of `BAND` rows, at most the call's threads of them, the last
/// the rows left where fewer than `BAND` but two or more are left, run as
/// band jobs over a claim of the crew's helpers taken before the batch is
/// cut, a group for the call's thread and one for each helper the claim
/// holds (crew-tasks-at-once.7), and where the claim holds none, or one
/// group is left, one group is swept on the call's thread as on one thread
/// (`batch_rows`). Each given row's
/// result is unique, so each comes out as one thread makes it.
/// The result holds every given row once, monic as
/// it was, in the order taken, each kept by the cofactor tracking in that
/// order, and the band jobs the call's helpers ran. The setup spends the
/// matrix's columns once the reducer is made
/// and the pivots `budget::PROBE` units a row, and the sort of the rows by
/// increasing leading column as `sort::keys` spends, at `Site::Setup`.
/// Each given row's test and copy spend its length at `Site::Inter`, where
/// each reduction, band or row, ticks the budget, and each row operation
/// spends its row's length (`Reducer::cancel`), in a band once per band
/// row it is subtracted from, and each scan of a row the columns it passes,
/// a helper's units after its batch; a stop where the budget's check stops
/// the call, and `Halt::Threads` where the system refuses a helper. The
/// dense row, the band, the lanes, and the work vectors come from `bufs`,
/// and go back to it where the reduction returns its result.
pub(crate) fn inter_reduce<F: Field, M: Format, D: Module, C: Cofactors<F, M>>(
    field: &F,
    basis: &Basis<F, D>,
    matrix: &Matrix,
    cof: &mut C,
    budget: &mut Budget,
    bufs: &mut Buffers<F>,
    spread: bool,
) -> Result<Inter<F>, Halt> {
    let mut red = Reducer::new(field, basis, matrix, bufs, budget)?;
    // call-stop-latency.53 design-checked -- the reducer's arrays spend once filled, the dense row and the pivot array the matrix's columns and the band BAND units a column, as a row's scan spends its columns once, not unspent (not measured)
    budget.spend(matrix.columns(), Site::Setup)?;
    // call-stop-latency.54 design-checked -- a reduction's loops over its rows spend as they go, RUN rows at a time: PROBE units a row whose pivot they set or read, a unit a row of the order searched for its first reductant, and PROBE units a row the order passes without reducing it, not the matrix's rows and columns spent once after the setup (matrix-stop-latency.8) (not measured)
    for start in (0..matrix.rows.len()).step_by(RUN) {
        let end = (start + RUN).min(matrix.rows.len());
        for r in (start..end).map(RowId::at) {
            let c = matrix.lead(r).index();
            debug_assert!(matches!(red.pivot[c], Pivot::None), "one pivot a column");
            red.pivot[c] = Pivot::Row(r);
        }
        budget.spend((end - start) * crate::budget::PROBE, Site::Setup)?;
    }
    let mut out = Vec::with_capacity(matrix.given);
    // The keys of the rows that need reduction (`lead_key`), in row order.
    let mut work: Vec<u128> = Vec::new();
    for r in (0..matrix.given).map(RowId::at) {
        budget.tick(Site::Inter)?;
        // back-substitution-time.8 design-checked -- a given row whose tail holds no column with a pivot is taken as it stands, in every field and with cofactors too, not loaded and scanned
        // Such a row is reduced already, and its load and scan would cost
        // the matrix's width.
        let row = matrix.row(r);
        let reduced = by_width!(row.tail(), |tail| tail
            .iter()
            .all(|c| red.pivot[c.column()].is_none()));
        // call-stop-latency.55 design-checked -- the inter-reduction's test of a given row's tail for a pivot and the copy of a row taken as it stands spend a unit an entry beside the row's tick, the test the row's length, not the tick alone (not measured)
        let copied = if reduced { row.len() } else { 0 };
        budget.spend(row.len() + copied, Site::Inter)?;
        if reduced {
            cof.start(r);
            cof.keep(budget)?;
            blocks::room_of::<MonoId>(row.len())?;
            blocks::room(size_of_val(red.coefs(r)))?;
            blocks::room_for(&out, 1)?;
            out.push(Reduced {
                row: r,
                cols: row.to_wide(),
                coefs: red.coefs(r).to_vec(),
                kept: KeepId::at(out.len()),
            });
        } else {
            work.push(lead_key(row.lead(), r.raw()));
        }
    }
    // back-substitution-time.5 cited-checked: martani-2012 §3.5.1.1 -- in the Trsm step a multiline of two rows is reduced by one pivot vector, its index and value fetched once and used twice; boyer-2016 §4.2, independently -- the multiline optimizes the AXPY and TRSM computations of the reduction's second step
    if !red.bands_in_echelon::<M, C>() {
        for &key in &work {
            // call-stop-latency.17 design-checked -- the back-substitution's band path ticks each band and each row it takes alone, and the inter-reduction's reductions each row and band, not their ticks spent in a first loop over the rows (back-substitution-time.1) (not measured)
            budget.tick(Site::Inter)?;
            let row = red.reduce_given(RowId::from_raw(payload(key)), out.len(), cof, budget)?;
            out.push(row);
        }
        red.give_back(bufs);
        return Ok(Inter {
            made: out,
            fanned: 0,
        });
    }
    // final-inter-threads.4 design-checked -- the last inter-reduction runs batches where its given rows that need reduction number BACK_ROWS, 64, or more (back_spreads), the back-substitution's bound, not a bound of its own chosen among 64, 256, and 1,024 (not measured)
    // final-inter-threads.6 design-checked -- inter_reduce takes the call's crew itself where its caller passes spread, and returns Halt; the last inter-reduction passes it, the inter-reductions between the rounds do not, not every inter-reduction spread, those between the rounds too, nor the crew taken by the callers (not measured)
    let crew = if spread && budget.threads().get() > 1 && back_spreads(work.len()) {
        Some(budget.crew()?)
    } else {
        None
    };
    // back-substitution-time.7 design-checked -- the given rows that need reduction go by increasing leading column, not in the order made
    // Four rows of near leads sweep few columns before the band's later
    // leads.
    // call-stop-latency.18 design-checked -- the rows to reduce, the made rows the back-substitution takes, and the inter-reduction's rows are sorted by sort::keys on their leading columns above their ids, and the signature round's scan of a run spends PROBE units a position, RUN positions at a time, not sort_unstable before one spend (matrix-stop-latency.8) nor the scan unspent (not measured)
    sort::keys(&mut work, false, budget, Site::Setup, no_piece)?;
    let work = keyed_rows(&work, budget, Site::Setup)?;
    let mut fanned = 0;
    let mut next = 0;
    while next < work.len() {
        let n = BAND.min(work.len() - next);
        // back-substitution-time.6 design-checked -- a band where the reducer's counts choose the dense scan for the next row, and the next row alone with the scan they choose where they choose the marked scan, each band row counted as a row of the dense scan, not a band for every four rows, nor bands only in a matrix of BAND_ENTRIES entries a row and a mean row of a 32nd of its width or more
        // A band's sweep reads every column from its least lead on, where
        // the marked scan of a sparse row in a wide matrix reads its marked
        // columns alone; martani-2012 §3.5.2 found the multiline no faster
        // on a matrix of 5 % density.
        // final-inter-threads.5 design-checked -- the rows the counts send to the marked scan, and a row left alone, are reduced on the call's thread between the batches, not single rows in the marked scan as jobs of the batches (not measured)
        if red.marked || n == 1 {
            // call-stop-latency.17 design-checked -- the back-substitution's band path ticks each band and each row it takes alone, and the inter-reduction's reductions each row and band, not their ticks spent in a first loop over the rows (back-substitution-time.1) (not measured)
            budget.tick(Site::Inter)?;
            let row = red.reduce_given(work[next], out.len(), cof, budget)?;
            out.push(row);
            next += 1;
            continue;
        }
        // final-inter-threads.2 design-checked -- a batch is the next T groups of BAND rows of the loop one thread runs, taken where the counts choose the dense scan, their results moved into the output in the order one thread takes them and each band row counted after the batch in band order, not a cursor from which each thread takes its next band, the results put in order after the threads end (pearce-2026 §2.2, as blocks-at-once-threads.5) (not measured)
        let left = work.len() - next;
        let claim = crew.as_deref().and_then(|crew| {
            let (most, _) = batch_rows(left, crew.helpers() + 1);
            let claim = crew.claim(most - 1);
            (claim.helpers() > 0).then_some(claim)
        });
        let (_, rows) = batch_rows(left, claim.as_ref().map_or(1, |claim| claim.helpers() + 1));
        let batch = &work[next..next + rows];
        next += rows;
        if let Some(claim) = claim {
            fanned += red.inter_batch(claim, batch, &mut out, cof, budget)?;
            continue;
        }
        // call-stop-latency.17 design-checked -- the back-substitution's band path ticks each band and each row it takes alone, and the inter-reduction's reductions each row and band, not their ticks spent in a first loop over the rows (back-substitution-time.1) (not measured)
        budget.tick(Site::Inter)?;
        let led: Vec<Pivot> = batch.iter().map(|&r| Pivot::Row(r)).collect();
        let swept = red.sweep_led(&led, budget, Site::Inter)?;
        for (row, &r) in red.end_bands(swept).into_iter().zip(batch) {
            cof.keep(budget)?;
            out.push(Reduced {
                kept: KeepId::at(out.len()),
                ..row
            });
            // back-substitution-time.10 design-checked -- each band row is counted after the sweep, in band order, by the columns from the one after its lead and the entries the budget counted since the last count, not its load's length as well, as `reduce` counts a row's load
            red.count(MonoId::at(matrix.lead(r).index() + 1), budget);
        }
    }
    red.give_back(bufs);
    Ok(Inter { made: out, fanned })
}
