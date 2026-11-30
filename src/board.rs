//! The board of a plain round whose blocks the call's threads reduce at
//! once: the pivots the blocks make, each published by the thread whose
//! claim of its leading column won, and read by every thread's sweeps
//! beside the pivots the round set before the blocks (`Joined`).

use std::mem;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use crate::blocks;
use crate::columns::Row;
use crate::crew::Count;
use crate::field::Field;
use crate::halt::Halt;
use crate::id::{MadeId, Pivot};
use crate::narrow::{self, Narrow};
use crate::share::Pivots;
use crate::sweep::Reduced;

/// A column's word where no block has claimed the column.
const FREE: u32 = 0;

/// A column's word where a thread has claimed the column and not yet
/// published its row there.
const CLAIMED: u32 = u32::MAX;

// blocks-at-once-threads.3 design-checked -- the board holds a word per column, FREE, CLAIMED, or k + 1 for its published row k, and its rows in write-once slots taken from a counter by a claim's winner, the row written before the word names it, and a claimed column reads as no pivot, not the reducer's pivot array of atomics, which every reduction's sweeps would read, nor a pointer to a row per column (not measured)
/// The pivots a round's blocks at once publish: a word per column of the
/// round's matrix, `FREE`, `CLAIMED`, or k + 1 where the column's pivot is
/// the row of slot k; and the slots, each set once, by the thread whose
/// claim won the leading column of its row, before that column's word names
/// it. A thread reads a column's row once its word names a slot, and a
/// claimed column reads as no pivot.
pub(crate) struct Board<F: Field> {
    cols: Vec<AtomicU32>,
    // blocks-at-once-threads.18 design-checked -- a slot holds a sweep::Reduced, the made rows' type, which names the matrix row a made row came from, a combination's its block's first row, not a type of the board's own of a row's columns and coefficients, so that the drain's rows become made rows as they stand (not measured)
    /// The published rows, monic, each its leading entry first, by slot.
    rows: Vec<OnceLock<Reduced<F>>>,
    /// The next slot a publish takes.
    next: Count,
}

impl<F: Field> Board<F> {
    /// A board of no column and no slot.
    pub(crate) fn new() -> Board<F> {
        Board {
            cols: Vec::new(),
            rows: Vec::new(),
            next: Count(AtomicUsize::new(0)),
        }
    }

    /// Readies the board for a round of `width` columns whose blocks reduce
    /// `rows` rows: every column free and `rows` slots, each empty. The rows
    /// a stopped round left on the board go first (`take`). The columns and
    /// the slots past the last round's are written, the rest kept as the
    /// drain left them. `Size` where `rows` is more than the words number
    /// beside their two marks (`narrow::id`), and a stop where
    /// `blocks::room` refuses the growth of the columns or the slots.
    pub(crate) fn reset(&mut self, width: usize, rows: usize) -> Result<(), Halt> {
        narrow::id(rows)?;
        self.take(|_, _| ());
        debug_assert!(
            self.cols.iter_mut().all(|w| *w.get_mut() == FREE),
            "a column claimed and never published"
        );
        blocks::room_for(&self.cols, width.saturating_sub(self.cols.len()))?;
        blocks::room_for(&self.rows, rows.saturating_sub(self.rows.len()))?;
        self.cols.resize_with(width, || AtomicU32::new(FREE));
        self.rows.resize_with(rows, OnceLock::new);
        Ok(())
    }

    // blocks-at-once-threads.16 design-checked -- the claim's compare and swap takes Relaxed on success and on failure, the row reaching the other threads by publish's Release store of its column's word and their Acquire loads, not AcqRel and Acquire, as the claim publishes nothing and a thread whose claim fails reads the row only after settled's Acquire load (not measured)
    /// Claims column c for a row that leads there: true where c was free,
    /// false where another claim took it first. The claim publishes nothing,
    /// so it takes no ordering: the row reaches the other threads by
    /// `publish`'s store.
    #[inline]
    pub(crate) fn claim(&self, c: usize) -> bool {
        debug_assert!(
            c < self.cols.len(),
            "column {c} past the board's {len}",
            len = self.cols.len()
        );
        self.cols[c]
            .compare_exchange(FREE, CLAIMED, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    }

    /// Publishes `row`, monic and leading at column c, which the caller's
    /// claim took: the row in the next slot, then c's word naming that slot,
    /// stored with Release, so that a thread that reads the word with
    /// Acquire reads the row. The slot.
    #[allow(
        clippy::expect_used,
        reason = "the rows published lead at distinct columns and lie in the span of the rows to reduce modulo the pivots before, so they number at most the rows to reduce, a slot each, and the counter hands each slot out once"
    )]
    pub(crate) fn publish(&self, c: usize, row: Reduced<F>) -> usize {
        debug_assert!(
            c < self.cols.len(),
            "column {c} past the board's {len}",
            len = self.cols.len()
        );
        debug_assert!(
            row.cols.first().map(|l| l.index()) == Some(c),
            "a row published at column {c} leads there"
        );
        debug_assert!(
            self.cols[c].load(Ordering::Relaxed) == CLAIMED,
            "column {c} published unclaimed"
        );
        let k = self.next.0.fetch_add(1, Ordering::Relaxed);
        self.rows
            .get(k)
            .expect("the blocks publish no more rows than the round reduces")
            .set(row)
            .map_err(drop)
            .expect("each slot is handed out once");
        self.cols[c].store((k + 1).narrow(), Ordering::Release);
        k
    }

    /// The slot of column c's row, None where c is free or claimed and its
    /// row not yet published.
    #[inline]
    pub(crate) fn slot(&self, c: usize) -> Option<usize> {
        debug_assert!(
            c < self.cols.len(),
            "column {c} past the board's {len}",
            len = self.cols.len()
        );
        match self.cols[c].load(Ordering::Acquire) {
            FREE | CLAIMED => None,
            w => Some(w as usize - 1),
        }
    }

    /// The row of slot k, which a column's word named.
    #[allow(
        clippy::expect_used,
        reason = "a column's word names a slot only once publish has set it"
    )]
    #[inline]
    pub(crate) fn published(&self, k: usize) -> &Reduced<F> {
        debug_assert!(
            k < self.rows.len(),
            "slot {k} past the board's {len}",
            len = self.rows.len()
        );
        self.rows[k]
            .get()
            .expect("a slot a column names holds its row")
    }

    /// Column c's slot and row, None where c has no row published: for the
    /// test code, as the blocks read a column's slot and a slot's row apart
    /// (`Joined`).
    #[cfg(test)]
    pub(crate) fn row(&self, c: usize) -> Option<(usize, &Reduced<F>)> {
        self.slot(c).map(|k| (k, self.published(k)))
    }

    /// Whether column c's row is published: for a thread whose claim of c
    /// failed and that waits for the winner's row.
    #[inline]
    pub(crate) fn settled(&self, c: usize) -> bool {
        self.slot(c).is_some()
    }

    /// The published rows in slot order, each with its leading column,
    /// taken off the board, every column free again; once every thread has
    /// left the blocks.
    pub(crate) fn drain(&mut self) -> Vec<(usize, Reduced<F>)> {
        let mut out = Vec::with_capacity(*self.next.0.get_mut());
        self.take(|c, row| out.push((c, row)));
        out
    }

    /// Takes every published row off the board in slot order, frees its
    /// column, and hands it to `each` with that column.
    #[allow(
        clippy::expect_used,
        reason = "once every thread has left, every slot the counter handed out holds its row, as a publish sets its slot with no stop between, and the row leads at the column it was published at"
    )]
    fn take(&mut self, mut each: impl FnMut(usize, Reduced<F>)) {
        let next = mem::take(self.next.0.get_mut());
        for slot in self.rows.iter_mut().take(next) {
            let row = slot.take().expect("a slot handed out holds its row");
            let c = row.cols.first().expect("a published row leads").index();
            *self.cols[c].get_mut() = FREE;
            each(c, row);
        }
    }
}

// blocks-at-once-threads.4 design-checked -- the blocks' sweeps read the pivots through a joined view, the pivots set before the blocks first and the board where they hold none, board slot k read as Pivot::New(made + k), and after the blocks the board's rows move into the made rows in slot order, so each keeps the id it was read by, not a fourth variant of Pivot for the board's rows, every match on Pivot widened (not measured)
// blocks-at-once-threads.17 design-checked -- the joined view is generic over its base, any share::Pivots held by value with the count of its made rows, not a view over the reducer's Pivoted alone, as it reads its base by the trait alone and test code checks it over pivots of no matrix (not measured)
/// The pivots a round's blocks at once read: `base`'s, the pivots set
/// before the blocks with `made` rows made, and where `base` holds none at
/// a column, the board's row there, slot k read as the made row
/// `made` + k.
pub(crate) struct Joined<'j, F: Field, P> {
    base: P,
    made: usize,
    board: &'j Board<F>,
}

impl<'j, F: Field, P: Pivots<F>> Joined<'j, F, P> {
    /// The view of `base`, whose pivots name `made` made rows, joined with
    /// `board`.
    pub(crate) fn new(base: P, made: usize, board: &'j Board<F>) -> Joined<'j, F, P> {
        Joined { base, made, board }
    }
}

impl<F: Field, P: Pivots<F>> Pivots<F> for Joined<'_, F, P> {
    #[inline(always)]
    fn at(&self, c: usize) -> Pivot {
        let p = self.base.at(c);
        match p {
            Pivot::None => self
                .board
                .slot(c)
                .map_or(Pivot::None, |k| Pivot::New(MadeId::at(self.made + k))),
            Pivot::Row(_) | Pivot::New(_) => p,
        }
    }

    #[inline(always)]
    fn row(&self, p: Pivot) -> (Row<'_>, &[F::Coef]) {
        match p {
            Pivot::New(j) if j.index() >= self.made => {
                let row = self.board.published(j.index() - self.made);
                (Row::Wide(&row.cols), &row.coefs)
            }
            Pivot::None | Pivot::Row(_) | Pivot::New(_) => self.base.row(p),
        }
    }
}
