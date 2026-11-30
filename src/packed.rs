//! The packed rows of a round over GF(2) (gf2-reduction-time.5 to .16). The
//! pivots a round has set when it reduces its first row are its early
//! pivots, and their leading columns its A columns; every other column is a
//! K column. Each early pivot is reduced by the others once, to its reduced
//! row over the K columns alone, and each pivot set later takes its packed
//! row when it is set. A row is then reduced by adding the reduced row of
//! each early pivot it meets once, and the packed row of each later pivot
//! its scan of the K columns meets. On more than one thread a plain round
//! computes the reduced rows at once, by the flow over the call's crew,
//! each job waiting for the reduced rows its pivots' tails need
//! (`Rows::reach_flow`; gf2-packed-reach-threads.1 to .18), and reduces its
//! rows in batches over the crew (`Rows::batch`), each job in an
//! accumulator of its own over the round's tables, the call's thread
//! finishing each row in order (`Rows::finish`; gf2-packed-reduce-threads.1
//! to .8). A signature round does the same, no batch across a reducer row
//! it sets as a pivot after its first reductant
//! (unshared-rounds-eight-threads.10). The made rows are back-substituted
//! in the packed rows they take when they are made, by tables of the sums
//! of a few rows each (gf2-packed-backsub-time.1 to .9).
//! On more than one thread a round of `split::SPLIT_ROWS` made rows or more
//! back-substitutes them over the call's crew by ranges of the K columns'
//! words (`split`).
//! Every coefficient is 1: the caller's field packs (`Field::PACKS`). The
//! module reads its rows through the caller, and knows no matrix.

#[cfg(test)]
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use crate::Stop;
use crate::blocks;
use crate::budget::{Budget, Site, Spend, Spent, Units};
use crate::columns::{Row, by_width};
use crate::crew::{Claim, Count, Crew, Flag, Raise, Wait, lock};
use crate::id::{Column, MonoId, RowId};
use crate::narrow::Narrow;
use crate::sort::Places;

// gf2-packed-backsub-threads.14 design-checked -- the split stands in packed::split, a child module of packed, which reads the round's tables through their private fields, not the split in packed.rs, nor a module beside packed with the tables' fields made pub(crate) (not measured)
pub(crate) mod split;

/// The K columns a word of a packed row holds: K column 64w + b is bit b
/// of word w.
const WORD: usize = u64::BITS as usize;

// gf2-reduction-time.13 tuned-checked -- a round reduces in packed rows where its K columns take at most 256 words, not 64, 128, or 512 words (log 0125-1, 0125-4)
/// The most words a round's K columns take where the round reduces in
/// packed rows: 256. In session 0125-4 a bound of 64 or 128 words left out
/// rounds of bivium, hfe, and mqbool that took less time packed, and one
/// of 512 words packed no round of the tuning set that 256 left out. In the
/// call reports of session 0125-1 the widest rounds of sr subtracted fewer
/// entries than a packed reduction would XOR words.
pub(crate) const PACKED_WORDS: usize = 256;

// gf2-reduction-time.21 tuned-checked -- a round reduces in packed rows only where its matrix holds 100,000 entries or more, not at every size, nor from 1,000,000 entries (log 0125-3)
/// The fewest entries a round's matrix holds where the round reduces in
/// packed rows: 100,000. In session 0125-3 the smaller rounds over GF(2)
/// took as long packed as sparse, and where they packed, the entries their
/// reductions subtracted moved the pair-work handover of sr-12 and sr-15
/// (pair-work-ratio.1), whose rounds there lie that small. The rounds of
/// 100,000 to 1,000,000 entries took less time packed.
pub(crate) const PACKED_ENTRIES: usize = 100_000;

// gf2-reduction-time.22 tuned-checked -- a round reduces in packed rows only where its rows hold 16 entries or more in the mean, not at any mean, nor from 32 entries (log 0125-3)
/// The fewest entries a round's rows hold in the mean where the round
/// reduces in packed rows: 16. In session 0125-3 the rounds of shorter
/// rows over GF(2), all of sat, took longer packed and held their packed
/// rows' memory, and bivium's rounds of degree 3, of fewer than 32 entries
/// a row, gained the most.
pub(crate) const PACKED_ROW_ENTRIES: usize = 16;

// gf2-reduction-time.14 design-checked -- a round reduces in packed rows only where its early pivots times its K columns' words stay at most 2^25 words, 256 MiB, not with no bound on the early pivots' reduced rows (log 0125-3)
/// The most words the reduced rows of a round's early pivots may take at
/// the K columns' whole width where the round reduces in packed rows:
/// 2^25, 256 MiB.
pub(crate) const PACKED_TABLE: usize = 1 << 25;

// gf2-packed-backsub-time.4 tuned-checked -- a table of the back-substitution holds the sums of 8 made rows, not of 4, 6, or 10 (log 0135-1, 0152-1, 0152-2)
/// The made rows a table of the back-substitution sums
/// (`Rows::back_substitute`): 8, a table of 2^8 sums. In session 0135-1
/// tables of 4, 6, 8, and 10 rows took hfe and mqbool within the spread of
/// a call of each other, 6 and 8 the least.
pub(crate) const TABLE_ROWS: usize = 8;

// gf2-packed-reach-threads.7 tuned-checked -- the flow's cursor hands out REACH_CHUNK = 1 early pivot at a time, and a listing of one pivot runs on the call's thread alone, not chunks of 2, 4, 8, 16, or 64 pivots (log 0208-3)
/// The early pivots a job of the flow takes from its cursor at a time, and
/// the most a listing holds that runs on the call's thread alone
/// (`Rows::reach_flow`): 1. In session 0208-3 chunks of 2, 4, 8, 16, and
/// 64 pivots took the calls over GF(2) on eight threads longer than a pivot
/// at a time, each the longer the larger.
pub(crate) const REACH_CHUNK: usize = 1;

// gf2-packed-reduce-threads.18 design-checked -- a batch is the next PACKED_BATCH = 64 rows of the order, not batches of 32 or 128 rows (log 0193-3)
/// The rows of the order a batch is cut from (`Rows::batch`): 64. Probes A
/// and W took batches of 64, and a batch's own pivots meet a row about a
/// quarter as many times as the batch holds rows (log 0193-1, probe F). In
/// session 0193-3 batches of 32 and 128 rows took the calls over GF(2) on
/// eight threads within the noise of 64.
pub(crate) const PACKED_BATCH: usize = 64;

// gf2-packed-reduce-threads.15 design-checked -- a round batches where its rows to reduce number BATCH_ROWS = 128 or more, not every round in packed rows on more than one thread, nor from 256 rows (log 0193-3)
/// The fewest rows to reduce, or reductants of a signature round, of a
/// round in packed rows that reduces them in batches over the call's crew
/// (`batches`): 128. A round of a few rows pays for the reduced rows of
/// every early pivot and gains little. In session 0193-3 every round batching, and the rounds of 256 rows or more alone, took the
/// calls over GF(2) on eight threads within the noise of 128.
pub(crate) const BATCH_ROWS: usize = 128;

#[cfg(test)]
thread_local! {
    // gf2-reduction-time.19 design-checked -- in the test profile a thread-local fixes whether a round reduces in packed rows, so that test code compares the two reductions on one round, not a parameter of the call nor the bounds lowered (not measured)
    /// The test profile's choice on this thread, where Some: whether every
    /// round over a field that packs and tracks no cofactors reduces in
    /// packed rows, in place of the bounds (`packs`).
    pub(crate) static PACK_FORCED: Cell<Option<bool>> = const { Cell::new(None) };

    // gf2-packed-reduce-threads.17 design-checked -- in the test profile a thread-local, Some(r), batches every round in packed rows on the path of reduce_rows_alone on more than one thread in batches of r rows, so that test code cuts the rounds of small systems into many, not a parameter of the call nor the bounds lowered (not measured)
    // gf2-packed-reach-threads.11 design-checked -- in the test profile BATCH_FORCED, Some(r), makes the flow's chunk r early pivots and sends every listing of more than r over the crew, the switch of gf2-packed-reduce-threads.17, not a switch of its own (not measured)
    /// The test profile's batches on this thread, where Some(r), r ≥ 1:
    /// every round in packed rows on the plain path, and every signature
    /// round in packed rows (`matrix::Reducer::sig_batch_round`), batches on more than
    /// one thread, in batches of r rows (`batches`, `batch_rows`), and the
    /// flow takes chunks of r early pivots, each listing of more than r over
    /// the crew (`Rows::reach_flow`).
    pub(crate) static BATCH_FORCED: Cell<Option<usize>> = const { Cell::new(None) };
}

/// The rows of a batch and the early pivots of the flow's chunk that the
/// test profile's `BATCH_FORCED` names on this thread; None
/// where it names none, and outside the test profile.
pub(crate) fn forced() -> Option<usize> {
    #[cfg(test)]
    if let Some(r) = BATCH_FORCED.get() {
        return Some(r);
    }
    None
}

/// Whether a round in packed rows of `rows` rows to reduce, a plain round's
/// or a signature round's reductants (`matrix::Reducer::sig_batch_round`),
/// reduces them in batches over the call's crew on `threads` threads: on
/// more than one thread, where the rows number `BATCH_ROWS` or more, and in
/// the test profile wherever `BATCH_FORCED` names a batch.
pub(crate) fn batches(threads: usize, rows: usize) -> bool {
    threads > 1 && (rows >= BATCH_ROWS || forced().is_some())
}

/// The rows of the order a batch is cut from: `PACKED_BATCH`, or the test
/// profile's `BATCH_FORCED`.
pub(crate) fn batch_rows() -> usize {
    forced().unwrap_or(PACKED_BATCH)
}

/// The words of the K columns where a round of `columns` columns, `rows`
/// rows, `entries` entries, and `early` early pivots reduces in packed
/// rows: where its entries number `PACKED_ENTRIES` or more and
/// `PACKED_ROW_ENTRIES` times its rows or more, its K columns' words at
/// most `PACKED_WORDS`, and the early pivots times those words at most
/// `PACKED_TABLE`; None where it does not. In the test profile
/// `PACK_FORCED` decides where it holds a choice.
pub(crate) fn packs(columns: usize, rows: usize, entries: usize, early: usize) -> Option<u32> {
    debug_assert!(
        early <= columns && early <= rows,
        "{early} early pivots past the {columns} columns or the {rows} rows"
    );
    let words = (columns - early).div_ceil(WORD);
    let fits = entries >= PACKED_ENTRIES
        && rows
            .checked_mul(PACKED_ROW_ENTRIES)
            .is_some_and(|least| entries >= least)
        && words <= PACKED_WORDS
        && early
            .checked_mul(words)
            .is_some_and(|table| table <= PACKED_TABLE);
    #[cfg(test)]
    let fits = PACK_FORCED.get().unwrap_or(fits);
    // A matrix's columns number below 2^32 (`MonoId`).
    fits.then(|| words.narrow())
}

// gf2-reduction-time.6 practice-checked: bit-packed rows over GF(2) -- a packed row holds 64 K columns to a u64 word, column 64w + b at bit b of word w, and an addition XORs its words into the accumulator's
// gf2-reduction-time.10 cited-checked: makarim-2017 §4.1, §5.2 -- operations on tails are more efficient where the tails are stored as truncated coefficient vectors relative to a global list of non-reducible monomials, truncated by removing trailing zeros
/// A packed row: its words `words[at..at + len]` of the vector that holds
/// it, the first of them word `word` of the K columns, and the entries they
/// hold.
#[derive(Clone, Copy, Debug)]
struct Packed {
    at: usize,
    word: u32,
    len: u32,
    entries: u32,
}

impl Packed {
    /// The zero row, of no words, at `at`.
    fn zero(at: usize) -> Packed {
        Packed {
            at,
            word: 0,
            len: 0,
            entries: 0,
        }
    }

    /// The K column of the row's first entry, `words` the vector that holds
    /// its words. The row holds an entry.
    fn lead(self, words: &[u64]) -> usize {
        debug_assert!(self.len > 0, "a packed row of an entry or more");
        self.word as usize * WORD + words[self.at].trailing_zeros() as usize
    }
}

/// What a column of the matrix is to the packed rows: an A column, which
/// the early pivot row it holds leads, or a K column, with its index among
/// the K columns.
#[derive(Clone, Copy, Debug)]
enum Slot {
    A(RowId),
    K(u32),
}

// gf2-packed-reduce-threads.13 cited-checked: monagan-2015 §2.2 -- each thread is given its own buffer to work in, beside the pivots array the threads share
/// The round's tables, which every job of the round reads and only the
/// call's thread writes, between the jobs' tasks.
struct Tables {
    /// Per column of the matrix, what it is to the packed rows.
    slot: Vec<Slot>,
    /// Per K column, its column of the matrix.
    column: Vec<MonoId>,
    /// Per column of the matrix, the reduced row of the early pivot that
    /// leads it, once computed: the pivot row's tail over the K columns
    /// alone, with no entry at an A column. None at a K column, and at an A
    /// column until computed.
    early: Vec<Option<Packed>>,
    /// Per K column, the packed row of the pivot set there after the
    /// round's first reduced row, a later reducer row's or a made row's,
    /// with its leading entry; None where no pivot was set there since.
    later: Vec<Option<Packed>>,
    // gf2-reduction-time.20 design-checked -- the scan finds the bits of the later pivots by a word of a bit per K column ANDed with the accumulator's word, and passes a word's other bits at once, not each set bit's later pivot read from `later` (log 0125-3)
    /// A bit per K column, at its place in the accumulator's words, set
    /// where `later` holds a packed row.
    led: Vec<u64>,
    /// Every packed row's words, appended.
    words: Vec<u64>,
}

impl Tables {
    /// The index among the K columns of column c of the matrix, a K column.
    fn k(&self, c: usize) -> usize {
        match self.slot[c] {
            Slot::K(j) => j as usize,
            #[allow(
                clippy::unreachable,
                reason = "a later pivot leads a column that had no pivot when the round reduced its first row, and a made row's entries lie at the columns its scan left, K columns all"
            )]
            Slot::A(q) => unreachable!(
                "column {c} is an A column, early pivot row {q}'s, which no later pivot or made row holds"
            ),
        }
    }

    /// The first position from `from` on in `tail` of an A column whose
    /// reduced row is missing, with that column's early pivot row; None
    /// where every A column of the tail from there has its reduced row.
    fn missing<I: Column>(&self, tail: &[I], from: usize) -> Option<(usize, RowId)> {
        tail.iter().enumerate().skip(from).find_map(|(i, &c)| {
            let c = c.column();
            match self.slot[c] {
                Slot::A(a) if self.early[c].is_none() => Some((i, a)),
                Slot::A(_) | Slot::K(_) => None,
            }
        })
    }

    /// Sets `row` as the packed row of the later pivot at K column j, and
    /// its bit of `led`.
    fn set_later(&mut self, j: usize, row: Packed) {
        debug_assert!(j < self.later.len(), "K column {j} past the K columns");
        self.later[j] = Some(row);
        self.led[j / WORD] |= 1 << (j % WORD);
    }

    /// The columns of the matrix at the bits of `acc`, increasing, joining
    /// `out`; the bits stay. A stop where `blocks::room` refuses `out`'s
    /// growth, `out` then holding the columns before the word it refused.
    fn read_off(&self, acc: &Acc, out: &mut Vec<MonoId>) -> Result<(), Stop> {
        if acc.lo < acc.hi {
            self.columns(&acc.bits[acc.lo..acc.hi], acc.lo, out)?;
        }
        Ok(())
    }

    /// The columns of the matrix at the bits of `words`, words `lo ..` of
    /// the K columns, increasing, joining `out`; a stop as `read_off`'s.
    #[inline]
    fn columns(&self, words: &[u64], lo: usize, out: &mut Vec<MonoId>) -> Result<(), Stop> {
        for (w, &word) in words.iter().enumerate() {
            let mut bits = word;
            if bits != 0 {
                blocks::room_for(out, bits.count_ones() as usize)?;
            }
            while bits != 0 {
                out.push(self.column[(lo + w) * WORD + bits.trailing_zeros() as usize]);
                bits &= bits - 1;
            }
        }
        Ok(())
    }

    // gf2-packed-reach-threads.2 design-checked -- the call's thread lists the missing early pivots by one pass over the columns' slots, reading no tail, not the levels found from every tail (gf2-packed-reduce-threads.4), as a tail lies right of its lead and the order of decreasing column needs no level (not measured)
    /// The early pivots whose reduced rows are missing, as A column and row,
    /// by decreasing column: one pass over the columns' slots, which reads
    /// no tail. A stop where `blocks::room` refuses the listing, which the
    /// columns bound.
    fn listing(&self) -> Result<Vec<(usize, RowId)>, Stop> {
        blocks::room_of::<(usize, RowId)>(self.slot.len())?;
        let mut listing = Vec::with_capacity(self.slot.len());
        listing.extend(
            (0..self.slot.len())
                .rev()
                .filter_map(|c| match self.slot[c] {
                    Slot::A(q) if self.early[c].is_none() => Some((c, q)),
                    Slot::A(_) | Slot::K(_) => None,
                }),
        );
        Ok(listing)
    }
}

/// An accumulator of a round's K columns: a word per `WORD` K columns, zero
/// between two rows.
pub(crate) struct Acc {
    bits: Vec<u64>,
    /// The words a row has touched, [lo, hi), none where lo ≥ hi.
    lo: usize,
    hi: usize,
    /// The walk's stack: the early pivot rows whose reduced row waits on
    /// others, each with the position in its tail its scan goes on from
    /// (`Rows::walk`).
    stack: Vec<(RowId, usize)>,
}

impl Acc {
    /// A zero accumulator of `words` words.
    fn new(words: usize) -> Acc {
        Acc {
            bits: vec![0; words],
            lo: usize::MAX,
            hi: 0,
            stack: Vec::new(),
        }
    }

    /// Whether the accumulator is zero and the walk's stack empty, as
    /// between two rows.
    fn is_zero(&self) -> bool {
        self.lo >= self.hi && self.stack.is_empty()
    }

    // hard-memory-ceiling.18 design-checked -- a store asks room for the accumulator's touched words, [lo, hi), not for the kept words between its first and last nonzero word, which the store finds as it writes them, so that the room comes before the accumulator or the words change (not measured)
    /// Room for `store` to append the accumulator to `words`: a stop where
    /// `blocks::room` refuses the touched words, which the kept ones lie
    /// within.
    #[inline]
    fn room(&self, words: &Vec<u64>) -> Result<(), Stop> {
        blocks::room_for(words, self.hi.saturating_sub(self.lo))
    }

    /// Clears the accumulator and the walk's stack, after a stop or after a
    /// row's result is read.
    pub(crate) fn clear(&mut self) {
        if self.lo < self.hi {
            self.bits[self.lo..self.hi].fill(0);
        }
        self.lo = usize::MAX;
        self.hi = 0;
        self.stack.clear();
    }

    /// Flips the bit of K column j, whose word joins those touched.
    #[inline]
    fn flip(&mut self, j: usize) {
        let w = j / WORD;
        self.bits[w] ^= 1 << (j % WORD);
        self.lo = self.lo.min(w);
        self.hi = self.hi.max(w + 1);
    }

    // gf2-reduction-time.11 design-checked -- each packed row added spends its entries, counted once when the row is stored, as entries subtracted, not the words it XORs nor nothing (log 0125-3)
    /// The accumulator gains the packed row `p` of `words`: the exclusive
    /// or of its words into the accumulator's from its first word on, which
    /// join those touched. The row spends its entries, counted as
    /// subtracted, which keep the unit and about the size of a sparse row's
    /// that the run's handovers read, and adds its words to the row work
    /// (`Spend::spend_packed`). A stop where the spend stops the call.
    // gf2-packed-forward-time.1 cited-checked: martani-2012 §Inligning; bachmann-1998 §3, "Fourthly", independently -- the inline keyword is only a hint the compiler may decline, an attribute makes the inlining sure, and an operation inlined in place of a function call each gave a considerable efficiency gain
    #[inline(always)]
    fn add(&mut self, words: &[u64], p: Packed, spend: &mut impl Spend) -> Result<(), Stop> {
        if p.len == 0 {
            return Ok(());
        }
        self.put(words, p);
        spend.spend_packed(p.entries as usize, p.len as usize)
    }

    /// The exclusive or of the packed row `p` of `words` into the
    /// accumulator's words from its first word on, which join those
    /// touched, unspent.
    #[inline(always)]
    fn put(&mut self, words: &[u64], p: Packed) {
        let (w, len) = (p.word as usize, p.len as usize);
        if len == 0 {
            return;
        }
        let row = &words[p.at..p.at + len];
        for (a, &x) in self.bits[w..w + len].iter_mut().zip(row) {
            *a ^= x;
        }
        self.lo = self.lo.min(w);
        self.hi = self.hi.max(w + len);
    }

    /// The accumulator gains the row of the columns `cols` by the tables
    /// `t`: the reduced row of the early pivot at each A column, which
    /// `Rows::reach`, `Rows::walk`, `Rows::alone`, or the flow computed
    /// before, and the bit of each K column (`load_by`). Each reduced row
    /// added spends its entries (`add`), and a stop where the spend stops
    /// the call.
    fn load<I: Column>(
        &mut self,
        t: &Tables,
        cols: &[I],
        spend: &mut impl Spend,
    ) -> Result<(), Stop> {
        self.load_by(t, cols, spend, |c| {
            #[allow(
                clippy::expect_used,
                reason = "`reach` computes the reduced row of every A column of a row before its load, `walk` and `alone` of every A column of a tail before its own, and `reach_flow` every reduced row before the round's first batch"
            )]
            let reduced = t.early[c].expect("an A column's reduced row before its load");
            Ok((t.words.as_slice(), reduced))
        })
    }

    // gf2-packed-reach-threads.16 design-checked -- the round's loads and the flow's load a row by one loop, Acc::load_by, over a closure that gives each A column's reduced row, not a twin of Acc::load for the flow, the plan's Acc::load_waiting, a second copy of the loop (log 0208-2)
    // gf2-packed-reach-threads.18 design-checked -- Acc::load_by stands out of line as Acc::load did, not #[inline(always)], whose inlining into Rows::walk and Rows::reduce ran more of a call's instructions on one thread (log 0208-2)
    /// The accumulator gains the row of the columns `cols` by the tables
    /// `t`: at each A column c the reduced row `reduced(c)` gives, the words
    /// that hold it and its packed row in them, and at each K column its
    /// bit. Each reduced row added spends its entries (`add`), and a stop
    /// where `reduced` or the spend stops the call.
    fn load_by<'w, I: Column>(
        &mut self,
        t: &Tables,
        cols: &[I],
        spend: &mut impl Spend,
        mut reduced: impl FnMut(usize) -> Result<(&'w [u64], Packed), Stop>,
    ) -> Result<(), Stop> {
        for &c in cols {
            let c = c.column();
            match t.slot[c] {
                Slot::A(_) => {
                    let (words, row) = reduced(c)?;
                    self.add(words, row, spend)?;
                }
                Slot::K(j) => self.flip(j as usize),
            }
        }
        Ok(())
    }

    /// Visits the accumulator's bits from word `lo` to `hi` in increasing
    /// order, each word read again after an addition: a bit whose K column
    /// has a later pivot in the tables `t` adds that pivot's packed row
    /// (`add`), which clears it and changes only the bits after it. Every
    /// other bit stays, an entry of the result. A stop where the spend
    /// stops the call.
    fn scan(&mut self, t: &Tables, spend: &mut impl Spend) -> Result<(), Stop> {
        let mut w = self.lo;
        while w < self.hi {
            let hits = self.bits[w] & t.led[w];
            if hits == 0 {
                w += 1;
                continue;
            }
            let j = w * WORD + hits.trailing_zeros() as usize;
            #[allow(
                clippy::expect_used,
                reason = "`Tables::set_later` sets a K column's bit of `led` as it sets its packed row"
            )]
            let row = t.later[j].expect("a later pivot's packed row beside its bit");
            self.add(&t.words, row, spend)?;
        }
        Ok(())
    }

    /// The accumulator as a packed row, its words from the first nonzero
    /// one to the last appended to `words`, and the accumulator zero after.
    fn store(&mut self, words: &mut Vec<u64>) -> Packed {
        let at = words.len();
        self.take(|kept| {
            words.extend_from_slice(kept);
            at
        })
        .unwrap_or(Packed::zero(at))
    }

    // gf2-packed-reach-threads.17 design-checked -- the round's stores and the flow's take a row off the accumulator by one body, Acc::take, over a closure that writes the kept words, not a twin of Acc::store over the claimed words for the flow, a second copy of the body (log 0208-2)
    /// The accumulator as a packed row: its words from the first nonzero
    /// one to the last handed to `put`, which writes them and returns where
    /// they begin; None where the accumulator is zero. The accumulator is
    /// zero after.
    #[inline]
    fn take(&mut self, put: impl FnOnce(&[u64]) -> usize) -> Option<Packed> {
        let mut row = None;
        if self.lo < self.hi {
            let span = &mut self.bits[self.lo..self.hi];
            let first = span.iter().take_while(|&&x| x == 0).count();
            let end = span.len() - span.iter().rev().take_while(|&&x| x == 0).count();
            if first < end {
                let kept = &span[first..end];
                // The K columns number below 2^32, as the matrix's.
                row = Some(Packed {
                    at: put(kept),
                    word: (self.lo + first).narrow(),
                    len: kept.len().narrow(),
                    entries: kept.iter().map(|x| x.count_ones()).sum(),
                });
            }
            span.fill(0);
        }
        self.lo = usize::MAX;
        self.hi = 0;
        row
    }
}

/// The lane of a job of a task over the crew (`Rows::run`), job i's lane
/// i: its accumulator, the words of the rows it computed, each with its
/// index in the task and its packed row in those words, the units it
/// counted where a helper ran it, and how the job ended.
struct Lane {
    acc: Acc,
    words: Vec<u64>,
    made: Vec<(usize, Packed)>,
    units: Spent,
    ended: Result<(), Stop>,
}

impl Lane {
    /// A lane of the zero accumulator `acc`, and nothing in it.
    fn new(acc: Acc) -> Lane {
        Lane {
            acc,
            words: Vec::new(),
            made: Vec::new(),
            units: Spent::default(),
            ended: Ok(()),
        }
    }
}

// gf2-packed-reach-threads.5 design-checked -- a column's mark publishes its row's place and fields by a store with Release after the row's words, read by a load with Acquire, the marks a column each, made at the flow and dropped at its end, not `Tables::early` itself made atomic, which every load of the round's batches reads on its hot path (not measured)
// gf2-packed-reach-threads.15 design-checked -- a column's mark is four atomics, the row's first place plus one stored last with Release, and its first word, its words, and its entries in an AtomicU32 each, not two AtomicU64 with the fields packed in them, nor a Packed behind an UnsafeCell beside an AtomicBool, as the fields then take no shifts and no unsafe read (not measured)
/// A column's mark in the flow (`Rows::reach_flow`): the reduced row of
/// the early pivot at the column, once a job has published it.
#[derive(Default)]
struct Mark {
    /// The row's first place among the flow's claimed words, plus one; 0
    /// until the row is published.
    at: AtomicUsize,
    word: AtomicU32,
    len: AtomicU32,
    entries: AtomicU32,
}

impl Mark {
    /// Publishes `row`, whose words stand at their places from `row.at` on:
    /// its fields, then its place by a store with Release.
    fn publish(&self, row: Packed) {
        self.word.store(row.word, Ordering::Relaxed);
        self.len.store(row.len, Ordering::Relaxed);
        self.entries.store(row.entries, Ordering::Relaxed);
        self.at.store(row.at + 1, Ordering::Release);
    }

    /// The published row, its `at` its first place; None until a job
    /// publishes it. Its place is loaded with Acquire, so that its fields
    /// and its words are those written before it was published.
    #[inline]
    fn published(&self) -> Option<Packed> {
        let at = self.at.load(Ordering::Acquire).checked_sub(1)?;
        Some(Packed {
            at,
            word: self.word.load(Ordering::Relaxed),
            len: self.len.load(Ordering::Relaxed),
            entries: self.entries.load(Ordering::Relaxed),
        })
    }
}

/// What the jobs of the flow share besides the round's tables
/// (`Rows::reach_flow`): the listing, the marks, and the claimed words.
struct Flow<'t> {
    /// The early pivots whose reduced rows are missing, as A column and
    /// row, by decreasing column (`Tables::listing`).
    listing: &'t [(usize, RowId)],
    /// Per column of the matrix, its mark.
    marks: &'t [Mark],
    /// The tables' words' room past their length, which the jobs' rows
    /// take.
    room: Places<u64>,
    /// The places of the room claimed so far.
    claimed: &'t AtomicUsize,
}

impl Flow<'_> {
    /// Writes `kept`, a reduced row's words, at places of the room that it
    /// claims, and returns the first.
    #[inline]
    fn claim(&self, kept: &[u64]) -> usize {
        let at = self.claimed.fetch_add(kept.len(), Ordering::Relaxed);
        // SAFETY: the room holds the listing's reduced rows at the K
        // columns' whole width (`Rows::flow`), each pivot of the listing is
        // computed once and claims its words once, and no thread reads the
        // places claimed here before their row is published.
        unsafe { self.room.write_all(at, kept) };
        at
    }

    // gf2-packed-reach-threads.3 cited-checked: martani-2012 §Note on synchronization -- with spin locks the threads simply spin waiting for the lock to be released instead of enduring a context switch
    // gf2-packed-reach-threads.10 design-checked -- a waiting job leaves at the task's abort flag with Stop::Cancel, which job 0 raises at its stop and a job at its panic (gf2-packed-reach-threads.14), not a wait with no exit, where a job waiting for a row a stopped job will not publish would wait forever (not measured)
    /// The reduced row published at column c's mark, the words that hold
    /// it and its packed row in them: once a job has published it, waited
    /// for a `crew::Wait` turn at a time. `Stop::Cancel` where the abort
    /// flag `abort` is raised first.
    fn wait(&self, c: usize, abort: &AtomicBool) -> Result<(&[u64], Packed), Stop> {
        let mark = &self.marks[c];
        let mut wait = Wait::new();
        loop {
            if let Some(row) = mark.published() {
                // SAFETY: the job that claimed the row's places wrote them
                // before it published the row by a store with Release, which
                // `published` loaded with Acquire, and no job writes them
                // again; the tables' words neither grow nor move while the
                // flow's task runs.
                let words = unsafe { self.room.read(row.at, row.len as usize) };
                return Ok((words, Packed { at: 0, ..row }));
            }
            if abort.load(Ordering::Relaxed) {
                return Err(Stop::Cancel);
            }
            wait.turn();
        }
    }
}

/// What the jobs of a task compute, one item at a time.
#[derive(Clone, Copy)]
enum Items<'t> {
    /// A batch's rows to reduce: each row reduced by the pivots set before
    /// the batch (`Rows::reduce_in`, `Rows::batch`).
    Batch(&'t [RowId]),
    // gf2-packed-reach-threads.12 design-checked -- the flow stands in packed.rs as Rows::reach_flow, beside the batches, its task an Items variant run by Rows::run, not a child module of packed as split is, as the flow shares Task, Lane, Acc, the abort flag, and the units with the batches (not measured)
    /// The flow's listing: each pivot's reduced row, its tail loaded by the
    /// tables and the rows the other jobs publish, written at the words it
    /// claims and published at its column's mark (`Rows::reach_flow`).
    Flow(&'t Flow<'t>),
}

impl Items<'_> {
    /// The items.
    fn len(self) -> usize {
        match self {
            Items::Batch(rows) => rows.len(),
            Items::Flow(flow) => flow.listing.len(),
        }
    }
}

/// What every job of a task reads: the round's packed rows, the items, the
/// items of a chunk, the cursor of the next chunk, and the matrix's rows.
struct Task<'t, R> {
    packed: &'t Rows,
    items: Items<'t>,
    chunk: usize,
    next: &'t AtomicUsize,
    rows: &'t R,
}

impl<'m, R: Fn(RowId) -> Row<'m>> Task<'_, R> {
    // gf2-packed-reduce-threads.7 cited-checked: martani-2012 §2.2 -- the threads share the index of the next available row to reduce, and each fetches the next row from it
    /// Runs a job in `lane`: the chunk the cursor hands out next, until it
    /// hands out none, each item computed in the lane's accumulator, every
    /// unit spent on `spend`. A batch's item is stored in the lane's words
    /// with its index in the task, and a flow's at the words it claims,
    /// published at its column's mark. A stop where the spend stops
    /// the job or a flow's wait leaves at the abort flag, the lane's
    /// accumulator then zero.
    fn work(&self, lane: &mut Lane, spend: &mut impl Spend) -> Result<(), Stop> {
        lane.words.clear();
        lane.made.clear();
        let tables = &self.packed.tables;
        let len = self.items.len();
        loop {
            let from = self.next.fetch_add(1, Ordering::Relaxed) * self.chunk;
            if from >= len {
                return Ok(());
            }
            for i in from..len.min(from + self.chunk) {
                let done = match self.items {
                    Items::Batch(rows) => {
                        self.packed
                            .reduce_in(&mut lane.acc, (self.rows)(rows[i]), spend)
                    }
                    Items::Flow(flow) => {
                        let abort = &self.packed.abort.0;
                        by_width!((self.rows)(flow.listing[i].1).tail(), |tail| lane
                            .acc
                            .load_by(tables, tail, spend, |c| match tables.early[c] {
                                Some(reduced) => Ok((tables.words.as_slice(), reduced)),
                                None => flow.wait(c, abort),
                            }))
                    }
                };
                if let Err(why) = done {
                    lane.acc.clear();
                    return Err(why);
                }
                match self.items {
                    Items::Flow(flow) => {
                        let row = lane
                            .acc
                            .take(|kept| flow.claim(kept))
                            .unwrap_or(Packed::zero(0));
                        flow.marks[flow.listing[i].0].publish(row);
                    }
                    Items::Batch(_) => {
                        // hard-memory-ceiling.15: the part asks room on the thread that runs it.
                        let room = lane
                            .acc
                            .room(&lane.words)
                            .and_then(|()| blocks::room_for(&lane.made, 1));
                        if let Err(why) = room {
                            lane.acc.clear();
                            return Err(why);
                        }
                        let row = lane.acc.store(&mut lane.words);
                        lane.made.push((i, row));
                    }
                }
            }
        }
    }
}

/// A round's packed rows (gf2-reduction-time.5).
pub(crate) struct Rows {
    tables: Tables,
    /// The call's thread's accumulator.
    acc: Acc,
    /// The K column and the packed row of the last row `reduce` reduced or
    /// `finish` finished to a nonzero result, whose words end the tables'
    /// words, until `keep`
    /// takes it; None where none waits.
    pending: Option<(usize, Packed)>,
    // gf2-packed-reduce-threads.14 design-checked -- the lanes live in the round's packed rows, made at its first task over the crew and dropped at its end, not lanes kept in the run's buffers from round to round, as a lane's accumulator takes the round's K columns' width (not measured)
    /// Lane i, which job i of a task runs in.
    lanes: Vec<Lane>,
    /// Per item of the last task (`run`), the lane that computed it and its
    /// packed row in that lane's words: the batch's results, which `finish`
    /// takes.
    placed: Vec<Option<(usize, Packed)>>,
    // gf2-packed-reduce-threads.11 design-checked -- job 0 spends on the call's budget as it runs and raises the abort flag at a stop, each helper counts its units, which the call's thread spends after the task, a flow's or a batch's whole, not each helper on a budget of its own, nor a helper's units spent at the first row the call's thread takes of it (not measured)
    /// Whether a task's helpers leave their jobs: raised at a stop of job 0.
    abort: Flag,
    /// The parts the helpers ran: one a helper a task over the crew.
    helped: u64,
}

impl Rows {
    // gf2-reduction-time.7 design-checked -- the A columns are those whose pivot is set when the round reduces its first row, and every other column is a K column, the columns of a signature round's reducer rows set after its first reductant among them, not the columns that any reducer row of the matrix leads (log 0125-1, 0125-3)
    /// The packed rows of a round whose pivots, by column, are `pivots` when
    /// it reduces its first row: Some, the pivot row, at an A column, and
    /// None at a K column. The K columns take their indices in increasing
    /// column order. No reduced row is computed yet, and the accumulator is
    /// zero. A stop where `blocks::room` refuses the tables' room.
    pub(crate) fn new(pivots: impl ExactSizeIterator<Item = Option<RowId>>) -> Result<Rows, Stop> {
        blocks::room_of::<Slot>(pivots.len())?;
        let mut slot = Vec::with_capacity(pivots.len());
        let mut column = Vec::new();
        for (c, pivot) in pivots.enumerate() {
            if let Some(q) = pivot {
                slot.push(Slot::A(q));
                continue;
            }
            // A matrix's columns number below 2^32 (`MonoId`).
            slot.push(Slot::K(column.len().narrow()));
            blocks::room_for(&column, 1)?;
            column.push(MonoId::at(c));
        }
        let words = column.len().div_ceil(WORD);
        blocks::room_of::<Option<Packed>>(slot.len())?;
        blocks::room_of::<Option<Packed>>(column.len())?;
        // The tables' `led` and the accumulator's bits.
        blocks::room_of::<u64>(words)?;
        blocks::room_of::<u64>(words)?;
        Ok(Rows {
            tables: Tables {
                early: vec![None; slot.len()],
                later: vec![None; column.len()],
                led: vec![0; words],
                words: Vec::new(),
                slot,
                column,
            },
            acc: Acc::new(words),
            pending: None,
            lanes: Vec::new(),
            placed: Vec::new(),
            abort: Flag(AtomicBool::new(false)),
            helped: 0,
        })
    }

    /// The words of the K columns.
    pub(crate) fn words(&self) -> usize {
        self.tables.led.len()
    }

    /// Reduces the row of the columns `cols` by the round's pivots as set
    /// now, `rows` reading a row of the matrix: the columns of the entries
    /// left join `out`, increasing. First the reduced row of each early
    /// pivot at an A column of the row that has none is computed (`reach`),
    /// while the accumulator is zero. Then each entry at an A column adds
    /// that column's reduced row, and each at a K column flips its bit
    /// (`Acc::load`). Then the scan visits the accumulator's bits in
    /// increasing order: a bit whose K column has a later pivot adds that
    /// pivot's packed row, which clears it, and every other bit is an entry
    /// of the result (`Acc::scan`). Each packed row added spends its entries
    /// (`Acc::add`). The result's columns are read off its bits, and the
    /// bits are stored as the pending packed row that `keep` takes (`hold`).
    /// The accumulator is zero after it, and after a stop, which the
    /// budget's check returns.
    pub(crate) fn reduce<'m>(
        &mut self,
        cols: Row<'_>,
        rows: impl Fn(RowId) -> Row<'m>,
        out: &mut Vec<MonoId>,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        debug_assert!(
            self.acc.is_zero(),
            "the accumulator is zero between two rows"
        );
        self.drop_pending();
        let done = by_width!(cols, |c| self.reduce_cols(c, &rows, budget));
        if done.is_err() {
            self.acc.clear();
            return done;
        }
        if let Err(why) = self.tables.read_off(&self.acc, out) {
            self.acc.clear();
            return Err(why);
        }
        self.hold()
    }

    /// `reduce`'s reduction over the columns `cols`, the result's bits left
    /// in the accumulator, which a stop leaves as it stands.
    fn reduce_cols<'m, I: Column>(
        &mut self,
        cols: &[I],
        rows: &impl Fn(RowId) -> Row<'m>,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        self.reach(cols, rows, budget)?;
        self.acc.load(&self.tables, cols, budget)?;
        self.acc.scan(&self.tables, budget)
    }

    // gf2-packed-reduce-threads.9 design-checked -- a reduced row's packed row is its result's bits as the scan leaves them, stored after its columns are read off and taken by the keep, on every thread count, not the packed row rebuilt from the row's columns by a flip each (log 0193-2)
    /// Stores the accumulator, a reduced row's result, as the pending
    /// packed row, with the K column of its first entry; none where the
    /// result is zero. The accumulator is zero after, and after a stop where
    /// `blocks::room` refuses the words.
    fn hold(&mut self) -> Result<(), Stop> {
        if let Err(why) = self.acc.room(&self.tables.words) {
            self.acc.clear();
            return Err(why);
        }
        let row = self.acc.store(&mut self.tables.words);
        self.pending = (row.len > 0).then(|| (row.lead(&self.tables.words), row));
        Ok(())
    }

    // gf2-packed-reduce-threads.21 design-checked -- a pending packed row that no keep takes leaves the tables' words at the next reduction, later pivot, or flow, not its words left among the round's words to the round's end (not measured)
    /// Drops the pending packed row that no `keep` took: its words leave
    /// the tables' words, which they end.
    fn drop_pending(&mut self) {
        if let Some((_, row)) = self.pending.take() {
            debug_assert_eq!(
                row.at + row.len as usize,
                self.tables.words.len(),
                "the pending row's words end the words"
            );
            self.tables.words.truncate(row.at);
        }
    }

    // gf2-reduction-time.9 design-checked -- a pivot set after the round's first row, a later reducer row or a made row, takes its packed row when its pivot is set, the reducer row's tail reduced by the pivots set before it and the made row from its result's bits (gf2-packed-reduce-threads.9), not the later reducer row's packed row computed where a row first meets it, nor the later pivots' rows reduced by their tails in the scan (log 0125-3)
    /// Stores the packed row of the reducer row of the columns `cols`, set
    /// as the pivot of its leading column after the round's first reduced
    /// row, `rows` reading a row of the matrix: its tail reduced as `reduce`
    /// reduces a row, the bits that no later pivot clears kept, and its
    /// leading entry. Every pivot it needs has its packed row then. The
    /// leading column is a K column: it had no pivot when the round reduced
    /// its first row. Spends as `reduce` spends, and a stop where the
    /// budget's check stops the call, the accumulator then zero.
    pub(crate) fn set_later<'m>(
        &mut self,
        cols: Row<'_>,
        rows: impl Fn(RowId) -> Row<'m>,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        debug_assert!(
            self.acc.is_zero(),
            "the accumulator is zero between two rows"
        );
        self.drop_pending();
        let done = self.later_row(cols, &rows, budget);
        if done.is_err() {
            self.acc.clear();
        }
        done
    }

    /// `set_later`, the accumulator not cleared after a stop.
    fn later_row<'m>(
        &mut self,
        cols: Row<'_>,
        rows: &impl Fn(RowId) -> Row<'m>,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        let lead = self.tables.k(cols.lead().index());
        by_width!(cols.tail(), |tail| {
            self.reach(tail, rows, budget)?;
            self.acc.load(&self.tables, tail, budget)?;
        });
        self.acc.scan(&self.tables, budget)?;
        self.acc.flip(lead);
        self.acc.room(&self.tables.words)?;
        let row = self.acc.store(&mut self.tables.words);
        self.tables.set_later(lead, row);
        Ok(())
    }

    // gf2-reduction-time.9 design-checked -- a pivot set after the round's first row, a later reducer row or a made row, takes its packed row when its pivot is set, the reducer row's tail reduced by the pivots set before it and the made row from its result's bits (gf2-packed-reduce-threads.9), not the later reducer row's packed row computed where a row first meets it, nor the later pivots' rows reduced by their tails in the scan (log 0125-3)
    // gf2-packed-reduce-threads.9 design-checked -- a reduced row's packed row is its result's bits as the scan leaves them, stored after its columns are read off and taken by the keep, on every thread count, not the packed row rebuilt from the row's columns by a flip each (log 0193-2)
    /// Takes the pending packed row, that of the made row of the columns
    /// `cols` (`reduce`), as the pivot of its leading column. Each column is
    /// a K column: the scan left it, or no pivot led it when the round
    /// reduced its first row.
    pub(crate) fn keep(&mut self, cols: &[MonoId]) {
        debug_assert!(!cols.is_empty(), "a made row holds its leading entry");
        debug_assert!(
            self.acc.is_zero(),
            "the accumulator is zero between two rows"
        );
        #[allow(
            clippy::expect_used,
            reason = "the reducer keeps a row right after its reduction, every row of a round in packed rows from its leading column on, whose nonzero result `reduce` holds pending"
        )]
        let (lead, row) = self
            .pending
            .take()
            .expect("the made row's packed row, pending since its reduction");
        debug_assert!(
            lead == self.tables.k(cols[0].index()) && row.entries as usize == cols.len(),
            "the pending row is the made row's"
        );
        self.tables.set_later(lead, row);
    }

    /// Stores the packed row of a made row of the columns `cols`, K columns
    /// all, from its entries, as the pivot of its leading column: the rows
    /// `keep` would take from their reductions, for test code that builds a
    /// round's made rows by hand.
    #[cfg(test)]
    pub(crate) fn keep_columns(&mut self, cols: &[MonoId]) {
        debug_assert!(!cols.is_empty(), "a made row holds its leading entry");
        debug_assert!(
            self.acc.is_zero(),
            "the accumulator is zero between two rows"
        );
        self.drop_pending();
        for &c in cols {
            let j = self.tables.k(c.index());
            self.acc.flip(j);
        }
        let lead = self.tables.k(cols[0].index());
        let row = self.acc.store(&mut self.tables.words);
        self.tables.set_later(lead, row);
    }

    // gf2-reduction-time.8 cited-checked: makarim-2017 §4, Algorithm 5, and §4.1 -- GETREDUCTOR computes a reductor where a term first needs it, by MULFULLREDUCE of the reducer's tail, and keeps it in M; tail-reducing all of M proactively is much less efficient than doing it lazily, as an element is retrieved
    /// Computes the reduced row of the early pivot at each A column of
    /// `cols` that has none (`walk`), `rows` reading a row of the matrix.
    /// The accumulator is zero before and after.
    fn reach<'m, I: Column>(
        &mut self,
        cols: &[I],
        rows: &impl Fn(RowId) -> Row<'m>,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        for &c in cols {
            let c = c.column();
            match self.tables.slot[c] {
                Slot::A(q) if self.tables.early[c].is_none() => self.walk(q, rows, budget)?,
                Slot::A(_) | Slot::K(_) => {}
            }
        }
        Ok(())
    }

    /// Computes the reduced row of early pivot row q, and first those of
    /// the early pivots at the A columns of its tail that have none, each
    /// once. The stack takes q. The row on top scans its tail from where it
    /// stopped, and at the first A column whose reduced row is missing it
    /// waits on that column's row, which goes on top. A row whose tail
    /// misses none adds its tail into the accumulator (`Acc::load`), stores
    /// the result as its leading column's reduced row (`Acc::store`), and
    /// leaves the stack. A row's tail lies right of its lead, so no row
    /// waits on itself. The accumulator is zero before and after.
    fn walk<'m>(
        &mut self,
        q: RowId,
        rows: &impl Fn(RowId) -> Row<'m>,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        let Rows { tables, acc, .. } = self;
        blocks::room_for(&acc.stack, 1)?;
        acc.stack.push((q, 0));
        while let Some((q, from)) = acc.stack.pop() {
            let row = rows(q);
            if let Some((i, a)) = by_width!(row.tail(), |tail| tables.missing(tail, from)) {
                blocks::room_for(&acc.stack, 2)?;
                acc.stack.push((q, i + 1));
                acc.stack.push((a, 0));
                continue;
            }
            by_width!(row.tail(), |tail| acc.load(tables, tail, budget))?;
            acc.room(&tables.words)?;
            let reduced = acc.store(&mut tables.words);
            tables.early[row.lead().index()] = Some(reduced);
        }
        Ok(())
    }

    /// The reduced rows of the early pivots `pivots`, the flow's listing as
    /// A column and row by decreasing column, on the call's thread alone, in
    /// their order: each pivot's tail loaded into the accumulator
    /// (`Acc::load`) and stored as its reduced row. Every A column of a tail
    /// has its reduced row before: from a walk, or from a pivot of the
    /// listing before it, as a tail lies right of its lead. A stop where the
    /// budget's check stops the call, the accumulator then zero.
    fn alone<'m>(
        &mut self,
        pivots: &[(usize, RowId)],
        rows: &impl Fn(RowId) -> Row<'m>,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        let Rows { tables, acc, .. } = self;
        for &(c, q) in pivots {
            let loaded = by_width!(rows(q).tail(), |tail| acc.load(tables, tail, budget));
            if let Err(why) = loaded.and_then(|()| acc.room(&tables.words)) {
                acc.clear();
                return Err(why);
            }
            let row = acc.store(&mut tables.words);
            tables.early[c] = Some(row);
        }
        Ok(())
    }

    // gf2-packed-reach-threads.1 design-checked -- on more than one thread jobs take the missing early pivots by decreasing column, a chunk at a time, from a shared cursor, a job waiting at an A column until a job publishes its reduced row (martani-2012 §2.2, Algorithm 2.2; boyer-2016 §5.1), not the levels, each level's rows computed between two crew runs (log 0208-3)
    // gf2-packed-reach-threads.8 design-checked -- the flow runs over the crew where its listing holds more than a chunk, else on the call's thread alone in its order (Rows::alone), not every flow over the crew, as a listing of a chunk or fewer is one job's, which pays a crew run for nothing, as a level of a chunk or fewer did (gf2-packed-reduce-threads.19) (not measured)
    // gf2-packed-reach-threads.13 design-checked -- sub-item 1 adds reach_flow beside reach_all, and sub-item 2 makes the round call it and deletes the levels, not reach_all's body replaced in sub-item 1, so that the levels stay the oracle of sub-item 1's test code beside the dense one (not measured)
    /// Computes every early pivot's reduced row that is missing, by the
    /// flow over `crew` where it is Some, `rows` reading a row of the
    /// matrix. The call's thread lists the pivots whose reduced rows are
    /// missing by decreasing column (`Tables::listing`). Where the listing
    /// holds more than a chunk, `REACH_CHUNK` early pivots or the test
    /// profile's `BATCH_FORCED`, and a claim of the crew's helpers, of at
    /// most the chunks after the first, holds one (crew-tasks-at-once.7),
    /// jobs on the call's thread and the claim's helpers take its chunks
    /// from a cursor they share, each computing its chunk's pivots in order, a
    /// pivot waiting at each A column of its tail whose reduced row another
    /// job has yet to publish (`Rows::flow`). A tail lies right of its lead,
    /// so the order of decreasing column hands out every pivot after the
    /// pivots it waits for. Where the listing holds a chunk or fewer, no
    /// crew is given, or the claim holds no helper, the call's thread
    /// computes it alone in its order (`alone`). The listing spends the matrix's columns a unit each at
    /// `Site::Row`; the rest spends as the loads and the jobs spend. A stop
    /// where the budget's check stops the call, the accumulators then zero.
    pub(crate) fn reach_flow<'m>(
        &mut self,
        crew: Option<&Crew>,
        rows: &(impl Fn(RowId) -> Row<'m> + Sync),
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        debug_assert!(
            self.acc.is_zero(),
            "the accumulator is zero between two rows"
        );
        self.drop_pending();
        let listing = self.tables.listing()?;
        // gf2-packed-reach-threads.9 design-checked -- the listing spends the matrix's columns a unit each at Site::Row and no unit for the tails, which it does not read, a wait spends nothing, and job 0 spends on the call's budget and the helpers' units after the task (gf2-packed-reduce-threads.11), not the tails' entries spent as the levels' pass spent them (not measured)
        budget.spend(self.tables.slot.len(), Site::Row)?;
        if listing.is_empty() {
            return Ok(());
        }
        let chunk = forced().unwrap_or(REACH_CHUNK);
        debug_assert!(chunk > 0, "a chunk of an early pivot or more");
        let claim = crew
            .map(|crew| crew.claim(listing.len().div_ceil(chunk) - 1))
            .filter(|claim| claim.helpers() > 0);
        match claim {
            Some(claim) => self.flow(claim, chunk, &listing, rows, budget),
            None => self.alone(&listing, rows, budget),
        }
    }

    // gf2-packed-reach-threads.4 design-checked -- each job writes a reduced row into the tables' words at a range it claims from a shared counter, the words reserved before the task at the listing's length times the K columns' words, not the rows in the lanes' words copied by the call's thread after the task, as the levels' over_crew copied a level's, nor blocks of each job's own copied after the task, as a lane's Vec moves as it grows while other jobs read it (not measured)
    // gf2-packed-reach-threads.6 design-checked -- after the task the call's thread gives the tables' words the length the claims reached and sets each listed column's reduced row from its mark, in the listing's order, and a stop leaves the words' length as it was, not the jobs setting Tables::early themselves during the task, which the loads read without atomics (not measured)
    /// The reduced rows of the listing `listing`, the early pivots whose
    /// reduced rows are missing as A column and row by decreasing column,
    /// by jobs on the call's thread and the helpers of `claim`, of one
    /// helper or more, that take `chunk` pivots at a time
    /// (`run`). The tables' words are reserved for every pivot's reduced row
    /// at the K columns' whole width. Each job loads a pivot's tail into its
    /// accumulator by the tables and, at an A column whose reduced row the
    /// tables lack, by the row another job publishes at that column's mark,
    /// which it waits for (`Flow::wait`); it writes the result at words of
    /// the reservation it claims (`Flow::claim`) and publishes it at the
    /// pivot's column's mark. After the task the tables' words take the
    /// length the claims reached, and each listed column its reduced row
    /// from its mark. A stop where the budget's check stops the call, the
    /// tables' words and reduced rows then as they were.
    fn flow<'m>(
        &mut self,
        claim: Claim<'_>,
        chunk: usize,
        listing: &[(usize, RowId)],
        rows: &(impl Fn(RowId) -> Row<'m> + Sync),
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        let words = &mut self.tables.words;
        let base = words.len();
        #[allow(
            clippy::expect_used,
            reason = "`packs` bounds the early pivots times the K columns' words at `PACKED_TABLE`, and the test profile's `PACK_FORCED` packs the rounds of small systems"
        )]
        let room = listing
            .len()
            .checked_mul(self.tables.led.len())
            .expect("the early pivots' reduced rows at the K columns' whole width fit a usize");
        blocks::room_for(words, room)?;
        blocks::room_of::<Mark>(self.tables.slot.len())?;
        words.reserve(room);
        let places = Places::of(words);
        let marks: Vec<Mark> = (0..self.tables.slot.len())
            .map(|_| Mark::default())
            .collect();
        let claimed = Count(AtomicUsize::new(0));
        let flow = Flow {
            listing,
            marks: &marks,
            room: places,
            claimed: &claimed.0,
        };
        self.run(Some(claim), chunk, Items::Flow(&flow), rows, budget)?;
        let claimed = claimed.0.into_inner();
        debug_assert!(claimed <= room, "{claimed} words claimed of {room}");
        // SAFETY: the reservation holds the claimed words, and every word
        // claimed was written: a job writes a row's words right as it claims
        // them, and `Claim::run` returned after every job.
        unsafe { self.tables.words.set_len(base + claimed) };
        for &(c, _) in listing {
            #[allow(
                clippy::expect_used,
                reason = "the cursor hands out each pivot of the listing to one job, which publishes its row where no job stopped, and a stop returned above"
            )]
            let row = marks[c]
                .published()
                .expect("each pivot of the listing published by a job");
            self.tables.early[c] = Some(Packed {
                at: base + row.at,
                ..row
            });
        }
        Ok(())
    }

    // gf2-packed-reduce-threads.1 cited-checked: martani-2012 §2.2 -- the rows i to i + p are reduced in parallel by the pivots up to i − 1, which are only read, and a row waits for the pivots between to be fully reduced; boyer-2016 §5.1, independently -- a row reduced with every pivot not applied yet up to the last known one waits in W for the rest
    /// Reduces each row of `handed`, rows to reduce of the round, by the
    /// round's pivots as set now, every early pivot's reduced row computed
    /// (`reach_flow`), `rows` reading a row of the matrix: by jobs on the
    /// call's thread and the helpers of a claim of `crew`'s, of at most the
    /// rows after the first (crew-tasks-at-once.7), that take a row at a time
    /// from a cursor they share (`run`), each row reduced in its job's
    /// accumulator (`reduce_in`) and its result's bits kept in the job's
    /// lane, which `finish` takes. Nothing writes the tables while the jobs
    /// run. A batch of one row, or whose claim holds no helper, is reduced
    /// on the call's thread alone, in lane 0. Spends as the jobs spend, and
    /// a stop where the budget's check stops the call.
    pub(crate) fn batch<'m>(
        &mut self,
        crew: &Crew,
        handed: &[RowId],
        rows: &(impl Fn(RowId) -> Row<'m> + Sync),
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        debug_assert!(
            self.acc.is_zero(),
            "the accumulator is zero between two rows"
        );
        // gf2-packed-reduce-threads.23 design-checked -- a batch of one row handed is reduced on the call's thread alone in lane 0 and finished as a batch's rows are, not the row left unhanded and reduced on the spot (not measured)
        let claim = crew.claim(handed.len().saturating_sub(1));
        let claim = (claim.helpers() > 0).then_some(claim);
        self.run(claim, 1, Items::Batch(handed), rows, budget)
    }

    /// Finishes the i-th row of the last batch (`batch`), `out` taking its
    /// result's columns, increasing: its batch result loaded into the
    /// accumulator and scanned by the pivots as set now (`Acc::scan`), which
    /// meets only the pivots made since the batch. A batch result holds no
    /// bit at the leading column of a pivot set before the batch, and
    /// neither does a pivot the batch made, so the finished row is the row's
    /// reduction by every pivot before it, which is unique: the row `reduce`
    /// makes of it now. The result's columns are read off its bits, and the
    /// bits are stored as the pending packed row that `keep` takes (`hold`).
    /// The accumulator is zero after it, and after a stop, which the
    /// budget's check returns.
    pub(crate) fn finish(
        &mut self,
        i: usize,
        out: &mut Vec<MonoId>,
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        debug_assert!(
            self.acc.is_zero(),
            "the accumulator is zero between two rows"
        );
        debug_assert!(
            i < self.placed.len(),
            "row {i} past the batch's {n} rows",
            n = self.placed.len()
        );
        self.drop_pending();
        #[allow(
            clippy::expect_used,
            reason = "`batch` runs to its end or returns the stop, which ends the round, and its cursor hands out each row to one job"
        )]
        let (l, row) = self.placed[i].expect("each row of the batch reduced by a job");
        self.acc.put(&self.lanes[l].words, row);
        // gf2-packed-reduce-threads.24 design-checked -- the finish scans every batch result by the later pivots as set now, not a result taken as it is where none of its bits lies at a pivot the batch made, as the blocks' finish takes a combination (unshared-reduce-threads.3) (not measured)
        if let Err(why) = self.acc.scan(&self.tables, budget) {
            self.acc.clear();
            return Err(why);
        }
        // gf2-packed-reduce-threads.10 design-checked -- the finish reads the row's columns off its bits on the call's thread, not the columns read off by the crew in the next batch, as a sketch's draw reads the made rows' columns and the round's made rows are its result (not measured)
        if let Err(why) = self.read_off(&self.acc, out) {
            self.acc.clear();
            return Err(why);
        }
        self.hold()
    }

    /// Runs the task of `items` by jobs that take `chunk` items at a time
    /// from a cursor they share (`Task::work`): over `claim` where it is
    /// Some, of one helper or more, job 0 on the call's thread in lane 0 and
    /// job i on the claim's helper i in lane i, and without a claim job 0
    /// alone. The lanes are made at the
    /// round's first task that needs them. Then `placed` names, per item of
    /// a batch, the lane that computed it and its packed row there, and
    /// nothing for the flow, whose rows stand at its marks. A
    /// stop where the budget's check stops the call.
    fn run<'m>(
        &mut self,
        claim: Option<Claim<'_>>,
        chunk: usize,
        items: Items<'_>,
        rows: &(impl Fn(RowId) -> Row<'m> + Sync),
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        debug_assert!(
            claim.as_ref().is_none_or(|claim| claim.helpers() > 0),
            "a claim of a helper or more"
        );
        debug_assert!(chunk > 0, "a chunk of an item or more");
        let jobs = claim.as_ref().map_or(1, |claim| claim.helpers() + 1);
        let made = jobs.saturating_sub(self.lanes.len());
        blocks::room_for(&self.lanes, made)?;
        blocks::room_of::<u64>(self.words().saturating_mul(made))?;
        while self.lanes.len() < jobs {
            let lane = Lane::new(self.acc());
            self.lanes.push(lane);
        }
        // The jobs read the packed rows while each writes its lane.
        let mut lanes = std::mem::take(&mut self.lanes);
        let done = self.work_on(claim, &mut lanes[..jobs], chunk, items, rows, budget);
        self.lanes = lanes;
        self.helped += (jobs - 1) as u64;
        done?;
        let Rows { lanes, placed, .. } = self;
        placed.clear();
        match items {
            Items::Flow(_) => {}
            Items::Batch(_) => {
                blocks::room_for(placed, items.len())?;
                placed.resize(items.len(), None);
                for (l, lane) in lanes[..jobs].iter().enumerate() {
                    for &(i, row) in &lane.made {
                        placed[i] = Some((l, row));
                    }
                }
            }
        }
        Ok(())
    }

    /// `run`'s jobs, job i in `lanes[i]`: job 0 spending on `budget` as it
    /// runs, and over `claim`, a helper a lane after the first, each
    /// helper's job counting its units in its lane. A stop of job 0 raises the abort flag, which each helper reads
    /// at each unit it spends and each job at each turn of a flow's wait,
    /// and returns once every helper has left; so does a job's panic
    /// (`crew::Raise`). Then the call's thread spends every helper's units
    /// at `Site::Row`. A stop where the budget's check stops the call.
    fn work_on<'m>(
        &self,
        claim: Option<Claim<'_>>,
        lanes: &mut [Lane],
        chunk: usize,
        items: Items<'_>,
        rows: &(impl Fn(RowId) -> Row<'m> + Sync),
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        let abort = &self.abort.0;
        abort.store(false, Ordering::Relaxed);
        let next = AtomicUsize::new(0);
        let task = Task {
            packed: self,
            items,
            chunk,
            next: &next,
            rows,
        };
        let (first, rest) = lanes.split_at_mut(1);
        let first = &mut first[0];
        let Some(claim) = claim else {
            return task.work(first, budget);
        };
        debug_assert_eq!(
            claim.helpers(),
            rest.len(),
            "a helper a lane after the first"
        );
        let helpers: Vec<Mutex<&mut Lane>> = rest.iter_mut().map(Mutex::new).collect();
        let part = |i: usize| {
            let _raise = Raise(abort);
            let mut lane = lock(&helpers[i - 1]);
            let mut units = Units::new(abort);
            lane.ended = task.work(&mut lane, &mut units);
            lane.units = units.spent();
        };
        let own = claim.run(&part, || {
            let _raise = Raise(abort);
            let done = task.work(first, budget);
            if done.is_err() {
                abort.store(true, Ordering::Relaxed);
            }
            done
        });
        drop(helpers);
        own?;
        for lane in rest.iter() {
            // A helper's job stops at the abort flag, which job 0's stop
            // raises, and where `blocks::room` refuses its growth on the
            // helper's thread.
            lane.ended?;
            lane.units.spend(Site::Row, budget)?;
        }
        Ok(())
    }

    /// A zero accumulator of the round's K columns, for a job's reductions
    /// (`reduce_in`).
    pub(crate) fn acc(&self) -> Acc {
        Acc::new(self.words())
    }

    /// Reduces the row of the columns `cols` in `acc`, zero and of the
    /// round's K columns, by the round's pivots as set now, every A column's
    /// reduced row computed: each entry at an A column adds that column's
    /// reduced row, each at a K column flips its bit (`Acc::load`), and the
    /// scan adds the packed row of each later pivot it meets (`Acc::scan`),
    /// every unit spent on `spend`. The result's bits stay in `acc`, read
    /// off by `read_off`. A stop where the spend stops the call, `acc` then
    /// zero.
    pub(crate) fn reduce_in(
        &self,
        acc: &mut Acc,
        cols: Row<'_>,
        spend: &mut impl Spend,
    ) -> Result<(), Stop> {
        debug_assert!(
            acc.is_zero() && acc.bits.len() == self.words(),
            "a zero accumulator of the round's K columns"
        );
        let done = by_width!(cols, |c| acc.load(&self.tables, c, spend))
            .and_then(|()| acc.scan(&self.tables, spend));
        if done.is_err() {
            acc.clear();
        }
        done
    }

    /// The columns of the matrix at the bits of `acc`, increasing, joining
    /// `out`; the bits stay. A stop where `blocks::room` refuses `out`'s
    /// growth.
    pub(crate) fn read_off(&self, acc: &Acc, out: &mut Vec<MonoId>) -> Result<(), Stop> {
        self.tables.read_off(acc, out)
    }

    /// A column c of the matrix's reduced row at the K columns' whole
    /// width, a word per `WORD` K columns; None at a K column, and at an A
    /// column whose reduced row is missing.
    #[cfg(test)]
    pub(crate) fn reduced(&self, c: usize) -> Option<Vec<u64>> {
        debug_assert!(
            c < self.tables.slot.len(),
            "column {c} past the {n} columns",
            n = self.tables.slot.len()
        );
        let p = self.tables.early[c]?;
        let (w, len) = (p.word as usize, p.len as usize);
        let mut row = vec![0; self.words()];
        row[w..w + len].copy_from_slice(&self.tables.words[p.at..p.at + len]);
        Some(row)
    }

    /// The parts the helpers ran: one a helper a task over the crew.
    pub(crate) fn jobs(&self) -> u64 {
        self.helped
    }

    // gf2-packed-backsub-time.1 practice-checked: bit-packed rows over GF(2) -- the back-substitution of a round in packed rows adds packed rows, 64 K columns to a word, not the made rows' sparse rows in bands of a byte an entry (back-substitution-time.1)
    // gf2-packed-backsub-time.3 cited-checked: bard-2006 §3 and §3.1, via albrecht-2011 §3.2 -- a table of all 2^k linear combinations of k pivot rows clears a row's k columns by one addition, as if Gaussian elimination had been performed, and run on the rows above the pivots as well it gives the reduced row echelon form
    // gf2-packed-backsub-time.5 design-checked -- each block's table is applied to every made row after the block and then dropped, so that one table stands at a time, not the tables of every block kept and each row back-substituted by them in turn (log 0152-1, 0152-2)
    // gf2-packed-backsub-time.8 design-checked -- a row added to a block row and a sum added to a row spend the entries of the rows they sum as subtracted and their words as row work, and a table's build the entries of the row each sum adds, not the words alone nor no spend, so that the count is the one-row back-substitution's and the tables' (log 0152-1, 0152-2)
    // gf2-packed-backsub-time.9 design-checked -- the back-substitution stands in this module beside the packed rows it reads, and the reducer writes the results back through a closure, not a module of its own nor the reducer's code (log 0152-1, 0152-2)
    /// Back-substitutes the made rows that lead the matrix columns `leads`,
    /// in decreasing order, each of which holds its packed row (`keep`):
    /// their reduced row echelon form, each row's bits at the other rows'
    /// leading columns cleared, in a panel of the K columns' whole width
    /// (`Panel::blocks`). The rows are taken `TABLE_ROWS` at a time,
    /// a block. Each block row adds the block rows before it that its bits
    /// at their leading columns name. Then a table holds the 2^k sums of
    /// the block's k rows, and each row after the block adds the sum its
    /// bits at the block's leading columns name. A back-substituted row holds
    /// no entry at another row's leading column, so a row's bits there stay
    /// as they were through the sums of other blocks, and name the rows the
    /// back-substitution of one row at a time adds. Each row whose result
    /// differs from its packed row ticks the budget at `Site::Row`, and
    /// `changed(i, tail)` hears its index in `leads` and the matrix columns
    /// of its result's tail, increasing, by increasing index. Each row added
    /// to a block row and each sum added to a row spends the entries of the
    /// rows it sums, counted as subtracted, and its words as row work
    /// (`Budget::spend_packed`): a table's sum is built from the sum without
    /// its lowest row and that row, and spends that row's entries. The
    /// packed rows stay as they were. A stop where the budget's check stops
    /// the call. The split back-substitutes the same rows over the call's
    /// crew (`back_substitute_split`), on more than one thread where they
    /// number `split::SPLIT_ROWS` or more (`matrix::Reducer::back_round`).
    pub(crate) fn back_substitute(
        &self,
        leads: &[MonoId],
        mut changed: impl FnMut(usize, &[MonoId]),
        budget: &mut Budget,
    ) -> Result<(), Stop> {
        debug_assert!(
            leads.windows(2).all(|w| w[0] > w[1]),
            "the leading columns by decreasing column"
        );
        let led = Leads::new(&self.tables, leads)?;
        let mut rows = Panel::new(&self.tables, &led, (0, self.words()))?;
        // A row's bits at the leading columns of the rows before it are
        // read off the row as the blocks reach it.
        rows.blocks(
            &led.first,
            |rows, r, b| {
                let (row, lo) = rows.row_from(r);
                led.index(r, b, |j| bit_at(row, lo, j))
            },
            budget,
        )?;
        let mut cols = Vec::new();
        for i in (0..leads.len()).filter(|&i| rows.changed(i)) {
            budget.tick(Site::Row)?;
            cols.clear();
            rows.read_off(&self.tables, i, &mut cols)?;
            debug_assert_eq!(cols[0], leads[i], "a row's leading column its first");
            changed(i, &cols[1..]);
        }
        Ok(())
    }
}

/// The made rows of a back-substitution by decreasing leading column
/// (`Rows::back_substitute`, `Rows::back_substitute_split`).
struct Leads {
    /// Per row, the K column it leads.
    js: Vec<usize>,
    /// Per row, the word of its leading column, where its words begin.
    first: Vec<usize>,
}

impl Leads {
    /// The made rows of the tables `t` that lead the matrix columns `leads`;
    /// a stop where `blocks::room` refuses their room.
    fn new(t: &Tables, leads: &[MonoId]) -> Result<Leads, Stop> {
        blocks::room_of::<usize>(leads.len())?;
        blocks::room_of::<usize>(leads.len())?;
        let js: Vec<usize> = leads.iter().map(|c| t.k(c.index())).collect();
        let first = js.iter().map(|&j| j / WORD).collect();
        Ok(Leads { js, first })
    }

    /// The packed row of row i in the tables `t`, from the word of its
    /// leading column on: its words, and its entries.
    fn packed<'t>(&self, t: &'t Tables, i: usize) -> (&'t [u64], usize) {
        debug_assert!(
            i < self.js.len(),
            "row {i} past the {n} rows",
            n = self.js.len()
        );
        #[allow(
            clippy::expect_used,
            reason = "`keep` stores the packed row of every made row, at the K column it leads"
        )]
        let p = t.later[self.js[i]].expect("a made row's packed row");
        debug_assert_eq!(
            p.word as usize, self.first[i],
            "a packed row begins at its leading column's word"
        );
        (&t.words[p.at..p.at + p.len as usize], p.entries as usize)
    }

    /// Row r's index into the table of block b, b·k up to r: bit t set where
    /// `holds` says the row holds the leading column of row b·k + t, a row
    /// before it, k = `TABLE_ROWS`.
    #[inline]
    fn index(&self, r: usize, b: usize, holds: impl Fn(usize) -> bool) -> u8 {
        let from = b * TABLE_ROWS;
        debug_assert!(from <= r, "block {b} after row {r}");
        (from..r.min(from + TABLE_ROWS)).fold(0, |index, u| {
            index | u8::from(holds(self.js[u])) << (u - from)
        })
    }
}

// A block's index into its table is a byte, a bit a block row (`Leads::index`).
const _: () = assert!(TABLE_ROWS <= u8::BITS as usize);

/// Whether `row`, the words of a row from word `lo` of the K columns on,
/// holds K column j, at or after word `lo`; a word past the row's end holds
/// none.
#[inline]
fn bit_at(row: &[u64], lo: usize, j: usize) -> bool {
    debug_assert!(j / WORD >= lo, "K column {j} before word {lo}");
    row.get(j / WORD - lo)
        .is_some_and(|&w| w >> (j % WORD) & 1 == 1)
}

// gf2-packed-backsub-time.6 design-checked -- each row is held in full words from the word of its leading column to the K columns' end, not at the K columns' whole width, which holds about twice the words, nor as its packed row from its first nonzero word to its last, which a sum widens (log 0135-1, 0152-1, 0152-2)
// gf2-packed-backsub-threads.3 cited-checked: faugere-2010 §4.1 -- to benefit from the cache and keep an optimal stream of data, the matrices are reorganized by row and column blocks
/// The words `from .. to` of the made rows of a back-substitution whose
/// words reach them, the rows from `first_row` on, each from the word of
/// its leading column or from `from`, whichever lies later, contiguous by
/// row. The back-substitution on one thread holds every made row in a
/// panel of the K columns' whole width, and each part of the split one of
/// its range of words (`split`).
#[derive(Default)]
struct Panel {
    from: usize,
    to: usize,
    first_row: usize,
    /// Per row from `first_row` on, where its words begin in `words`, and
    /// the end of the last row's words.
    at: Vec<usize>,
    words: Vec<u64>,
    /// Per row from `first_row` on, its entries in the panel, and those of
    /// its result once counted again in its block (`count`): the entries a
    /// sum of it spends.
    partial: Vec<usize>,
    /// Per row from `first_row` on, whether a row or a sum was added to it
    /// in the panel.
    changed: Vec<bool>,
}

impl Panel {
    /// The panel of the words `from .. to` of the made rows `led` of the
    /// tables `t`, each row's words copied from its packed row, the words
    /// past the packed row's end zero. A stop where `blocks::room` refuses
    /// the panel's room.
    fn new(t: &Tables, led: &Leads, (from, to): (usize, usize)) -> Result<Panel, Stop> {
        debug_assert!(
            from <= to && to <= t.led.len(),
            "the words {from} .. {to} of the K columns' {words}",
            words = t.led.len()
        );
        let n = led.first.len();
        let first_row = led.first.partition_point(|&f| f >= to);
        blocks::room_of::<usize>(n - first_row + 1)?;
        let mut at = Vec::with_capacity(n - first_row + 1);
        let mut len = 0;
        for &f in &led.first[first_row..] {
            at.push(len);
            len += to - f.max(from);
        }
        at.push(len);
        blocks::room_of::<u64>(len)?;
        blocks::room_of::<usize>(n - first_row)?;
        blocks::room_of::<bool>(n - first_row)?;
        let mut words = vec![0; len];
        let mut partial = Vec::with_capacity(n - first_row);
        for (place, i) in (first_row..n).enumerate() {
            let (row, entries) = led.packed(t, i);
            let first = led.first[i];
            // The packed row's words that lie in the panel's range.
            let (start, end) = (
                (first.max(from) - first).min(row.len()),
                (to - first).min(row.len()),
            );
            let held = &mut words[at[place]..at[place] + end - start];
            held.copy_from_slice(&row[start..end]);
            partial.push(if start == 0 && end == row.len() {
                entries
            } else {
                held.iter().map(|x| x.count_ones() as usize).sum()
            });
        }
        Ok(Panel {
            from,
            to,
            first_row,
            at,
            words,
            partial,
            changed: vec![false; n - first_row],
        })
    }

    /// Row i's words in the panel, none where they do not reach it.
    fn row(&self, i: usize) -> &[u64] {
        match i.checked_sub(self.first_row) {
            Some(k) => &self.words[self.at[k]..self.at[k + 1]],
            None => &[],
        }
    }

    /// Row i's entries in the panel, as last counted.
    fn entries(&self, i: usize) -> usize {
        i.checked_sub(self.first_row).map_or(0, |k| self.partial[k])
    }

    /// Whether a row or a sum was added to row i in the panel.
    fn changed(&self, i: usize) -> bool {
        i.checked_sub(self.first_row)
            .is_some_and(|k| self.changed[k])
    }

    /// Row i's words in the panel, and the word of the K columns the first
    /// of them is; no words where they do not reach the panel.
    fn row_from(&self, i: usize) -> (&[u64], usize) {
        let row = self.row(i);
        (row, self.to - row.len())
    }

    /// Row t gains row u, an earlier row, whose leading column lies right
    /// of row t's: the words added, None where row u's words do not reach
    /// the panel.
    fn add_row(&mut self, t: usize, u: usize) -> Option<usize> {
        debug_assert!(u < t, "row {u} after row {t}");
        let ku = u.checked_sub(self.first_row)?;
        let kt = t - self.first_row;
        let (from, end) = (self.at[ku], self.at[ku + 1]);
        let len = end - from;
        // Row u's words end at the panel's end as row t's do, and begin at
        // row t's first word or after, so they lie before row t's last len.
        let (held, rest) = self.words.split_at_mut(self.at[kt + 1] - len);
        for (a, &x) in rest[..len].iter_mut().zip(&held[from..end]) {
            *a ^= x;
        }
        self.changed[kt] = true;
        Some(len)
    }

    /// Counts row i's entries in the panel again where a row or a sum was
    /// added to it.
    fn count(&mut self, i: usize) {
        if let Some(k) = i.checked_sub(self.first_row)
            && self.changed[k]
        {
            self.partial[k] = self.row(i).iter().map(|x| x.count_ones() as usize).sum();
        }
    }

    /// Row r gains `sum`, the last words of the panel's range, which row r's
    /// words reach.
    fn add_sum(&mut self, r: usize, sum: &[u64]) {
        let k = r - self.first_row;
        let end = self.at[k + 1];
        debug_assert!(sum.len() <= end - self.at[k], "a sum past row {r}'s words");
        for (a, &x) in self.words[end - sum.len()..end].iter_mut().zip(sum) {
            *a ^= x;
        }
        self.changed[k] = true;
    }

    /// The matrix columns of row i's entries in the panel, increasing,
    /// joining `out`; a stop where `blocks::room` refuses `out`'s growth.
    fn read_off(&self, t: &Tables, i: usize, out: &mut Vec<MonoId>) -> Result<(), Stop> {
        let (row, lo) = self.row_from(i);
        t.columns(row, lo, out)
    }

    /// Back-substitutes the panel's rows of the made rows whose leading
    /// columns lie in the words `first`, by decreasing column, over the
    /// panel's words (`Rows::back_substitute`): block by block of
    /// `TABLE_ROWS` rows, each block row in the panel adds each block row
    /// before it in the panel that its index of the block names, and is
    /// counted again; then, where rows follow the block and its table's sums
    /// reach the panel, a table holds the 2^k sums of the block's rows over
    /// the panel's words from the table's first, and each row after the
    /// block adds the sum its index names. `index(panel, r, b)` is row r's
    /// index of block b (`Leads::index`), the same whatever the sums of
    /// other blocks added to the row. Each addition spends the entries of
    /// the rows it sums in the panel, counted as subtracted, and its words
    /// as row work, and a table's build the entries of the row each sum
    /// adds and its words (`Spend::spend_packed`). A stop where the spend
    /// stops the call.
    fn blocks(
        &mut self,
        first: &[usize],
        index: impl Fn(&Panel, usize, usize) -> u8,
        spend: &mut impl Spend,
    ) -> Result<(), Stop> {
        let n = first.len();
        // A table's sums, `width` words each from the table's first word,
        // and the entries of the rows each sums.
        let mut table: Vec<u64> = Vec::new();
        let mut sums: Vec<usize> = Vec::new();
        for b in (0..n).step_by(TABLE_ROWS) {
            let e = n.min(b + TABLE_ROWS);
            let block = b / TABLE_ROWS;
            for t in b.max(self.first_row)..e {
                let mut bits = index(self, t, block);
                while bits != 0 {
                    let u = b + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if let Some(words) = self.add_row(t, u) {
                        spend.spend_packed(self.entries(u), words)?;
                    }
                }
                self.count(t);
            }
            if e == n {
                break;
            }
            // The block's rows lead by decreasing column, so its last row's
            // leading column lies in the least word.
            let from = first[e - 1].max(self.from);
            if from >= self.to {
                continue;
            }
            let width = self.to - from;
            let k = e - b;
            table.clear();
            table.resize(width << k, 0);
            sums.clear();
            sums.resize(1 << k, 0);
            // gf2-packed-backsub-time.7 design-checked -- a table's sum is built from the sum without its lowest row and that row, one row added a sum, not in the order of a Gray code, where each sum adds or takes away one row of the sum before it (log 0152-1, 0152-2)
            let mut built = 0;
            for g in 1..1usize << k {
                let t = g.trailing_zeros() as usize;
                let prev = g & (g - 1);
                let (done, next) = table.split_at_mut(g * width);
                let next = &mut next[..width];
                next.copy_from_slice(&done[prev * width..(prev + 1) * width]);
                let row = self.row(b + t);
                for (a, &x) in next[width - row.len()..].iter_mut().zip(row) {
                    *a ^= x;
                }
                let entries = self.entries(b + t);
                sums[g] = sums[prev] + entries;
                built += entries;
            }
            spend.spend_packed(built, (sums.len() - 1) * width)?;
            for r in e..n {
                let index = usize::from(index(self, r, block));
                if index != 0 {
                    self.add_sum(r, &table[index * width..(index + 1) * width]);
                    spend.spend_packed(sums[index], width)?;
                }
            }
        }
        Ok(())
    }
}
