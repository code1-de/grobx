//! A reduction's row operations over its pivots (`share::Pivots`): a row's
//! or a band's load, an entry's cancel, a row's scans, a band's sweep, and
//! the finish of a band job's results in their band (`finish_band`), each
//! spending on a `budget::Spend`, which the reducer runs on the call's
//! budget (`matrix::Reducer`) and the jobs of a block's batch on their
//! counts (`fanout`); the marks of the marked scan; and the rows a
//! reduction makes.

use crate::Stop;
use crate::blocks;
use crate::budget::{Site, Spend};
use crate::columns::{Row, by_width};
use crate::field::{BAND, Field};
use crate::id::{Column, KeepId, MonoId, Pivot, RowId};
use crate::share::{self, BandState, Pivots};

// column-index-peak.13 design-checked -- the rows a reduction makes keep 4-byte columns, whatever their matrix's width, a row taken as it stands copied wide, not made rows in their matrix's width: a made row's column vector becomes its polynomial's monomial vector in place (round-memory-time.3) (not measured)
/// A row the reduction made: the row of the matrix it was made from, its
/// columns, increasing, its coefficients, and the index of its last keeping
/// by the cofactor tracking.
pub(crate) struct Reduced<F: Field> {
    pub(crate) row: RowId,
    pub(crate) cols: Vec<MonoId>,
    pub(crate) coefs: Vec<F::Coef>,
    pub(crate) kept: KeepId,
}

impl<F: Field> Reduced<F> {
    /// Appends the entry `v` at column `c`; a stop where `blocks::room`
    /// refuses a vector's growth, nothing then appended.
    #[inline(always)]
    pub(crate) fn push(&mut self, c: MonoId, v: F::Coef) -> Result<(), Stop> {
        blocks::room_for(&self.cols, 1)?;
        blocks::room_for(&self.coefs, 1)?;
        self.cols.push(c);
        self.coefs.push(v);
        Ok(())
    }
}

impl<F: Field> Clone for Reduced<F> {
    /// The row, its vectors copied at their length: a row of no entry
    /// allocates nothing.
    fn clone(&self) -> Reduced<F> {
        Reduced {
            row: self.row,
            cols: self.cols.clone(),
            coefs: self.coefs.clone(),
            kept: self.kept,
        }
    }
}

// row-scan-time.6 design-checked -- the marks are one level of words, read word by word from the word of the row's start, not a second level of a bit per word of marks (log 0072-1)
/// The columns a word of the marks holds.
pub(crate) const MARK_BITS: usize = u64::BITS as usize;

/// Sets the mark of every column of `cols`: bit c mod `MARK_BITS` of word
/// c / `MARK_BITS`. The writes have no bounds check outside the test
/// profile, whose debug assertions check them.
#[inline(always)]
pub(crate) fn mark<I: Column>(marks: &mut [u64], cols: &[I]) {
    for &c in cols {
        let c = c.column();
        debug_assert!(
            c / MARK_BITS < marks.len(),
            "column {c} past the marks' {len} words",
            len = marks.len()
        );
        // SAFETY: a matrix's columns lie below its width, and the marks
        // hold a word per `MARK_BITS` columns of it (`Reducer::take_marked`,
        // `merge_columns`).
        unsafe { *marks.get_unchecked_mut(c / MARK_BITS) |= 1 << (c % MARK_BITS) };
    }
}

// row-scan-time.1 practice-checked: sparse accumulator -- the marked scan visits the columns whose mark a load, an addition, or a row operation of the row set, in increasing column order, each mark cleared as read, not every column from the row's start, the row's reach in the graph of the pivot rows found before the numerical work, a heap of the columns written, nor the scan ended at the last column a row operation reached (log 0072-1)
/// The lowest marked column from word `*w` on, its mark cleared and `*w`
/// its word; None, `*w` the marks' length, where no mark is set from word
/// `*w` on. The word is read again at each call, so that a mark set past
/// the column returned in the same word is found.
#[inline(always)]
pub(crate) fn next_marked(marks: &mut [u64], w: &mut usize) -> Option<usize> {
    while let Some(word) = marks.get_mut(*w) {
        if *word != 0 {
            let bit = word.trailing_zeros() as usize;
            *word &= *word - 1;
            return Some(*w * MARK_BITS + bit);
        }
        *w += 1;
    }
    None
}

/// The units of the scan of a row from `from` over a dense row of `width`
/// columns and its `words` words of marks: where it takes the marked scan,
/// the words of the marks from the one that holds `from`, which the scan
/// reads to the marks' end; else the columns from `from` to the width.
pub(crate) fn scanned(marked: bool, (width, words): (usize, usize), from: MonoId) -> usize {
    debug_assert!(
        from.index() <= width,
        "a start of {from} past the matrix's {width} columns"
    );
    if marked {
        words - from.index() / MARK_BITS
    } else {
        width - from.index()
    }
}

/// The word of `marks`, the marks of a dense row of `width` columns, that
/// the marked scan from `from` starts at. The test profile's debug
/// assertions check that the marks hold a word per `MARK_BITS` columns, and
/// none before `from`.
pub(crate) fn first_word(marks: &[u64], width: usize, from: MonoId) -> usize {
    let w = from.index() / MARK_BITS;
    debug_assert_eq!(marks.len(), width.div_ceil(MARK_BITS), "a mark a column");
    debug_assert!(
        marks
            .get(w)
            .is_none_or(|&word| word & ((1 << (from.index() % MARK_BITS)) - 1) == 0),
        "a mark before the start {from}"
    );
    w
}

// unshared-reduce-threads.11 design-checked -- the band's sweep, the row's scans, the entry's cancel, and the loads are functions over the pivots, the dense row or band and its marks, the cofactor hook, and a spend, which the reducer's methods and the jobs call, not a sweep and loads of the jobs' own beside the reducer's, nor the jobs through the share's stages (log 0189-2)
// table-read-time.7 design-checked -- the scan reads its dense row, its pivot array, and its made rows with no bounds check outside the test profile, not a bounds check per read (log 0045-1)
// table-read-time.8 design-checked -- the scan reads the dense row at its column unchecked, not the dense row padded to a power of two and indexed by the column masked with its length less one (log 0030-1)
/// The entry at column c of the dense row `dense`, set to zero and
/// cancelled by the pivot of c in `pivots`: v times the pivot row's tail
/// subtracted, which clears the column as every pivot is monic, and where
/// `MARKED` holds the tail's columns marked in `marks`. The entry's value
/// where it is nonzero and c has no pivot, None else. `hear(p, v, spend)`
/// hears of the subtraction of v times pivot row p, and `spend` is spent
/// the subtracted row's length, counted as subtracted
/// (`Spend::spend_subtracted`). The dense row holds an entry per column of
/// the matrix whose rows the pivots are, and the marks a word per
/// `MARK_BITS` of its columns where `MARKED` holds. The reads have no
/// bounds check outside the test profile, whose debug assertions check c
/// against the dense row's length. A stop where the spend stops the call.
#[inline(always)]
pub(crate) fn cancel_at<const MARKED: bool, F: Field, P: Pivots<F>, S: Spend>(
    field: &F,
    pivots: &P,
    (dense, marks): (&mut [F::Acc], &mut [u64]),
    c: usize,
    hear: &mut impl FnMut(Pivot, F::Coef, &mut S) -> Result<(), Stop>,
    spend: &mut S,
) -> Result<Option<F::Coef>, Stop> {
    debug_assert!(
        c < dense.len(),
        "column {c} past the matrix's {len}",
        len = dense.len()
    );
    // SAFETY: c lies below the dense row's length: the dense scan's bound,
    // or a mark's column (`mark`).
    let v = field.take(unsafe { dense.get_unchecked_mut(c) });
    if v == F::Coef::default() {
        return Ok(None);
    }
    let p = pivots.at(c);
    if p.is_none() {
        return Ok(Some(v));
    }
    let (pc, pv) = pivots.row(p);
    by_width!(pc.tail(), |tail| {
        // SAFETY: a pivot row's columns lie below the matrix's width, the
        // dense row's length, a coefficient each.
        unsafe { field.sub_mul(dense, tail, &pv[1..], v) };
        // row-scan-time.5 design-checked -- the marked scan subtracts by the field's sub_mul and then marks the subtracted row's columns in a pass of its own, not a row operation of each field that marks as it writes (not measured)
        if MARKED {
            mark(marks, tail);
        }
    });
    hear(p, v, spend)?;
    // matrix-stop-latency.3 design-checked -- each row operation spends its row's length right after it, not a spend per reduced row of what it subtracted nor a count kept here and spent once it passes 2^12 (log 0056-1)
    spend.spend_subtracted(pc.len(), Site::Row)?;
    Ok(None)
}

// unshared-reduce-threads.11 design-checked -- the band's sweep, the row's scans, the entry's cancel, and the loads are functions over the pivots, the dense row or band and its marks, the cofactor hook, and a spend, which the reducer's methods and the jobs call, not a sweep and loads of the jobs' own beside the reducer's, nor the jobs through the share's stages (log 0189-2)
/// Reduces the dense row `dense` by `pivots` in every column from `from`
/// on: an entry at a column with a pivot is cancelled, and one at a column
/// without joins `out` (`cancel_at`). `hear` hears of every subtraction,
/// and each subtraction spends the subtracted row's length. Where `MARKED`
/// holds, the marked columns of `marks` alone, which hold every entry the
/// row's writes may have left; else every column from `from` on. Then the
/// scan is spent at `Site::Scan` (`scanned`). The columns before `from`
/// hold no entry and no mark. A stop where the spend stops the call, the
/// dense row and the marks then not zero.
#[inline(always)]
pub(crate) fn sweep_row_from<const MARKED: bool, F: Field, P: Pivots<F>, S: Spend>(
    field: &F,
    pivots: &P,
    (dense, marks): (&mut [F::Acc], &mut [u64]),
    from: MonoId,
    out: &mut Reduced<F>,
    hear: &mut impl FnMut(Pivot, F::Coef, &mut S) -> Result<(), Stop>,
    spend: &mut S,
) -> Result<(), Stop> {
    if MARKED {
        // row-scan-time.1 practice-checked: sparse accumulator -- the marked scan visits the columns whose mark a load, an addition, or a row operation of the row set, in increasing column order, each mark cleared as read, not every column from the row's start, the row's reach in the graph of the pivot rows found before the numerical work, a heap of the columns written, nor the scan ended at the last column a row operation reached (log 0072-1)
        let mut w = first_word(marks, dense.len(), from);
        while let Some(c) = next_marked(marks, &mut w) {
            if let Some(v) =
                cancel_at::<true, F, P, S>(field, pivots, (dense, marks), c, hear, spend)?
            {
                out.push(MonoId::at(c), v)?;
            }
        }
    } else {
        let mut start = from.index();
        loop {
            // A pivot row subtracted at a column writes the columns right
            // of it alone, so the next entry is sought once the column is
            // done.
            let c = next_entry(dense, start);
            if c >= dense.len() {
                break;
            }
            start = c + 1;
            if let Some(v) =
                cancel_at::<false, F, P, S>(field, pivots, (dense, marks), c, hear, spend)?
            {
                out.push(MonoId::at(c), v)?;
            }
        }
    }
    // call-stop-latency.16 design-checked -- a scan of a row spends what it reads, the columns it passes, the words of the marks, or the entries of a made row's tail, a unit each, once per row, not the scan unspent and bounded by the rows' ticks (matrix-stop-latency.4) (not measured)
    spend.spend(
        scanned(MARKED, (dense.len(), marks.len()), from),
        Site::Scan,
    )
}

// unshared-reduce-threads.17 design-checked -- the dense scan and the band's sweep pass their zero entries in a loop of their own, not each column through the entry's cancel or the band's take, at which the scans that the reducer and the jobs share kept their bound or their column on the stack and ran more instructions a column than the reducer's own scans (log 0189-2)
/// The first column from c on whose entry of `entries`, a dense row or a
/// band, is not zero, or the entries' length where none is.
#[inline(always)]
fn next_entry<A: Copy + Default + PartialEq>(entries: &[A], mut c: usize) -> usize {
    while let Some(&entry) = entries.get(c) {
        if entry != A::default() {
            break;
        }
        c += 1;
    }
    c
}

/// The units of a band's sweep from `from` over a band of `width` columns:
/// `BAND` a column it passes.
pub(crate) fn band_swept(width: usize, from: MonoId) -> usize {
    debug_assert!(
        from.index() <= width,
        "a sweep from {from} past the band's {width} columns"
    );
    // call-stop-latency.51 design-checked -- a band's sweep spends BAND units a column it passes, once it ends, as the band holds BAND entries a column, not a unit a column as a row's scan spends (call-stop-latency.16) (not measured)
    BAND * (width - from.index())
}

// unshared-reduce-threads.11 design-checked -- the band's sweep, the row's scans, the entry's cancel, and the loads are functions over the pivots, the dense row or band and its marks, the cofactor hook, and a spend, which the reducer's methods and the jobs call, not a sweep and loads of the jobs' own beside the reducer's, nor the jobs through the share's stages (log 0189-2)
/// Reduces band rows 0 to n − 1 of `band` in one sweep over the columns
/// from `from` on by `pivots`, each in turn as `sweep_row_from` reduces the
/// dense row: by the pivots and by the band rows before it, made monic.
/// Where `LED` holds, every band row's leading entry is in its result
/// already, and each is reduced by the pivots alone: no column becomes a
/// band row's lead, and every entry at a column without a pivot joins its
/// row's result (`BandState`). The band rows from n on hold zeros. Where
/// `MARKED` holds, the sweep visits the marked columns of `marks` alone,
/// every column at which the band holds an entry marked, each mark cleared
/// as read, and marks the tail's columns of every pivot row it subtracts;
/// else every column from `from` on, and `marks` is not read. Each pivot row
/// subtracted spends its length once per band row it is subtracted from,
/// right after it, counted as subtracted, and the sweep once it ends its
/// columns (`band_swept`), or in the marked scan the words of the marks
/// from the one that holds `from` (`scanned`), each at `site`. Each row's
/// entries join its result in `out`, in band order. The band holds an
/// element per column of the matrix whose rows the pivots are, and where
/// `MARKED` holds the marks a word per `MARK_BITS` of its columns. The band
/// and the marks are zero after, where every entry and mark lay from `from`
/// on. A stop where the spend stops the call, the band and the marks then
/// not zero.
#[inline(always)]
pub(crate) fn sweep_band_from<
    const LED: bool,
    const MARKED: bool,
    F: Field,
    P: Pivots<F>,
    S: Spend,
>(
    field: &F,
    pivots: &P,
    (band, marks, n, from): (&mut [[F::Acc; BAND]], &mut [u64], usize, MonoId),
    out: &mut [Reduced<F>],
    (spend, site): (&mut S, Site),
) -> Result<(), Stop> {
    debug_assert!(F::BANDS, "a field with bands");
    debug_assert_eq!(out.len(), n, "a result a band row");
    let mut state = BandState::new(LED);
    let units = if MARKED {
        // fanned-blocks-eight-threads.5 design-checked -- the finish's band sweep visits the marked columns alone, those of the results it loaded and of each pivot row it subtracts, not the dense scan of every column from the least first column to the width, which the jobs' band sweeps keep (row-scan-time.7) (not measured)
        let mut w = first_word(marks, band.len(), from);
        while let Some(column) = next_marked(marks, &mut w) {
            sweep_band_at::<true, F, P, S>(
                field,
                pivots,
                (band, marks),
                (column, n),
                &mut state,
                out,
                (spend, site),
            )?;
        }
        scanned(true, (band.len(), marks.len()), from)
    } else {
        // row-scan-time.7 design-checked -- the back-substitution and the band sweeps keep their dense scans, not the marked scan (log 0072-1)
        let mut start = from.index();
        loop {
            // A pivot row subtracted at a column writes the columns right of
            // it alone, so the next entry is sought once the column is done.
            let column = next_entry(band, start);
            if column >= band.len() {
                break;
            }
            start = column + 1;
            sweep_band_at::<false, F, P, S>(
                field,
                pivots,
                (band, marks),
                (column, n),
                &mut state,
                out,
                (spend, site),
            )?;
        }
        band_swept(band.len(), from)
    };
    spend.spend(units, site)
}

/// The band's entries at `column` in a sweep of band rows 0 to n − 1 by
/// `pivots` (`sweep_band_from`), which takes the columns in increasing
/// order, taken from `band` and set to zero: at a column without a pivot,
/// each band row's value joins its result in `out` as `state` says
/// (`BandState::unpivoted`); at a column with a pivot, each band row's
/// value times the pivot row's tail subtracted from it, and where `MARKED`
/// holds the tail's columns marked in `marks`, the subtraction spent the
/// pivot row's length once per band row it is subtracted from, counted as
/// subtracted, at `site`. A stop where the spend stops the call.
#[inline(always)]
fn sweep_band_at<const MARKED: bool, F: Field, P: Pivots<F>, S: Spend>(
    field: &F,
    pivots: &P,
    (band, marks): (&mut [[F::Acc; BAND]], &mut [u64]),
    (column, n): (usize, usize),
    state: &mut BandState<F>,
    out: &mut [Reduced<F>],
    (spend, site): (&mut S, Site),
) -> Result<(), Stop> {
    // The accumulator values, zero past n.
    let (a, nonzero) = share::take_band(field, &mut band[column]);
    if nonzero == 0 {
        return Ok(());
    }
    let p = pivots.at(column);
    if p.is_none() {
        state.unpivoted(field, n, &a, |k, v| {
            out[k].cols.push(MonoId::at(column));
            out[k].coefs.push(v);
        });
        return Ok(());
    }
    // Every pivot is monic, so subtracting a[k] times its tail from each
    // accumulator clears the column for every band row.
    let (pc, pv) = pivots.row(p);
    by_width!(pc.tail(), |tail| {
        // SAFETY: a pivot row's columns lie below the matrix's width, the
        // band's length.
        unsafe { share::sub_mul_band_rows(field, band, 0, (tail, &pv[1..]), &a, nonzero) };
        // row-scan-time.5 design-checked -- the marked scan subtracts by the field's sub_mul and then marks the subtracted row's columns in a pass of its own, not a row operation of each field that marks as it writes (not measured)
        if MARKED {
            mark(marks, tail);
        }
    });
    // row-traffic-time.12 design-checked -- each pivot row a band subtracts spends its length once per band row it is subtracted from, right after the subtraction, not once per band nor no spend in the sweep (log 0044-1)
    spend.spend_subtracted(pc.len() * nonzero, site)
}

// fanned-blocks-eight-threads.4 cited-checked: martani-2012 §3.5.1.1 -- in the Trsm step a multiline of two rows, the dense arrays temp1 and temp2, is reduced by one pivot vector, reducing 2 rows at the same time, its index and value fetched once and used twice; boyer-2016 §4.2 -- the multiline optimizes the AXPY and TRSM computations of the reduction's second step
/// Finishes `results`, a band job's in band order, up to `BAND` of them,
/// each swept by `pivots` as they stood before the batch, when the
/// reduction had made `made` rows, by the pivots the batch has made since
/// (`fanout::Lane::finish`): where no result holds an entry at a column
/// whose pivot is a row made since (`Pivot::made_since`), the results stand
/// as they are, and false; else each nonempty result is loaded into its
/// band row of `band`, its columns marked in `marks` and its vectors
/// cleared, and the band swept from the least first column in the marked
/// scan (`sweep_band_from`), each band row reduced by the pivots and by the
/// band rows before it, and true. The test reads the results in band order
/// up to the first that holds such an entry, and the columns it read are
/// spent at `Site::Scan`, the sweep at `Site::Row`. A swept result
/// holds no entry at a column with a pivot set before the batch, and
/// neither does a pivot the batch made, so each result is then the
/// reduction of its job's combination or row by every pivot set now and by
/// the results before it, which is unique: not monic, empty where it
/// reduced to zero. `F::BANDS` holds, `band` holds an element per column of
/// the matrix whose rows the pivots are, zero, and `marks` a word per
/// `MARK_BITS` of its columns, clear. Both are zero after. A stop where the
/// spend stops the call, the band and the marks then not zero.
pub(crate) fn finish_band<F: Field, P: Pivots<F>, S: Spend>(
    field: &F,
    pivots: &P,
    made: usize,
    (band, marks): (&mut [[F::Acc; BAND]], &mut [u64]),
    results: &mut [Reduced<F>],
    spend: &mut S,
) -> Result<bool, Stop> {
    debug_assert!(F::BANDS, "a field with bands");
    debug_assert!(
        results.len() <= BAND,
        "{n} results of a band job",
        n = results.len()
    );
    debug_assert_eq!(
        marks.len(),
        band.len().div_ceil(MARK_BITS),
        "a mark a column"
    );
    // fanned-blocks-eight-threads.6 design-checked -- a band job whose results hold no entry at a column of a row made since the batch is taken as the job made it, each result's columns read once as the finish one result at a time reads them, not every band job's results swept again in their band (not measured)
    // fanned-blocks-eight-threads.10 design-checked -- the test reads the results in band order up to the first that holds an entry at a column of a row made since and spends the columns it read at once, at Site::Scan, not every result's columns read and spent one result at a time as the finish one result at a time reads and spends them (not measured)
    let mut read = 0;
    let mut new = false;
    for r in results.iter() {
        read += r.cols.len();
        if r.cols.iter().any(|c| pivots.at(c.index()).made_since(made)) {
            new = true;
            break;
        }
    }
    spend.spend(read, Site::Scan)?;
    if !new {
        return Ok(false);
    }
    let mut from = MonoId::NONE;
    for (k, r) in results.iter_mut().enumerate() {
        let Some(&lead) = r.cols.first() else {
            continue;
        };
        from = from.min(lead);
        // SAFETY: a result's columns lie below the matrix's width, the
        // band's length, a coefficient each, and k < BAND.
        unsafe { field.load_band(band, k, &r.cols[..], &r.coefs) };
        mark(marks, &r.cols[..]);
        r.cols.clear();
        r.coefs.clear();
    }
    let sweep = (band, marks, results.len(), from);
    sweep_band_from::<false, true, F, P, S>(field, pivots, sweep, results, (spend, Site::Row))?;
    Ok(true)
}

// unshared-reduce-threads.11 design-checked -- the band's sweep, the row's scans, the entry's cancel, and the loads are functions over the pivots, the dense row or band and its marks, the cofactor hook, and a spend, which the reducer's methods and the jobs call, not a sweep and loads of the jobs' own beside the reducer's, nor the jobs through the share's stages (log 0189-2)
/// The dense row `dense` gains k times the row of columns `cols` and
/// coefficients `coefs`, its columns marked in `marks` where they are
/// given, and `spend` is spent the row's length, counted as added
/// (`Spend::spend_added`). The dense row holds an entry per column of the
/// row's matrix, and the marks a word per `MARK_BITS` of them. A stop where
/// the spend stops the call.
#[inline(always)]
pub(crate) fn load_row<F: Field, S: Spend>(
    field: &F,
    (dense, marks): (&mut [F::Acc], Option<&mut [u64]>),
    (cols, coefs): (Row<'_>, &[F::Coef]),
    k: F::Coef,
    spend: &mut S,
) -> Result<(), Stop> {
    let k = field.neg(k);
    by_width!(cols, |c| {
        // SAFETY: a matrix's columns lie below its width, the dense row's
        // length, and the row has a coefficient per column.
        unsafe { field.sub_mul(dense, c, coefs, k) };
        if let Some(marks) = marks {
            mark(marks, c);
        }
    });
    // matrix-stop-latency.3 design-checked -- each row operation spends its row's length right after it, not a spend per reduced row of what it subtracted nor a count kept here and spent once it passes 2^12 (log 0056-1)
    spend.spend_added(cols.len(), Site::Row)
}

// unshared-reduce-threads.11 design-checked -- the band's sweep, the row's scans, the entry's cancel, and the loads are functions over the pivots, the dense row or band and its marks, the cofactor hook, and a spend, which the reducer's methods and the jobs call, not a sweep and loads of the jobs' own beside the reducer's, nor the jobs through the share's stages (log 0189-2)
// plain-reduction-time.2 cited-checked: martani-2012 §3.5.1.1 -- one axpy adds a row to the two dense arrays temp1 and temp2 at once, by the scalars a1 and a2, each of the row's positions and values fetched once from memory and used twice
/// Band row j of `band` gains `k[j]` times the row of columns `cols` and
/// coefficients `coefs`, for every j < BAND, in one pass over the row. A
/// coefficient 0 leaves its band row as it is. `F::BANDS` holds, and the
/// band holds an element per column of the row's matrix. The pass spends
/// `BAND` times the row's length, counted as added, and a stop where the
/// spend stops the call.
#[inline(always)]
pub(crate) fn load_band<F: Field, S: Spend>(
    field: &F,
    band: &mut [[F::Acc; BAND]],
    (cols, coefs): (Row<'_>, &[F::Coef]),
    k: &[F::Coef; BAND],
    spend: &mut S,
) -> Result<(), Stop> {
    debug_assert!(F::BANDS, "a field with bands");
    let neg = k.map(|c| field.neg(c));
    // SAFETY: a matrix's columns lie below its width, the band's length,
    // and the row has a coefficient per column.
    by_width!(cols, |c| unsafe {
        field.sub_mul_band(band, c, coefs, &neg);
    });
    // plain-reduction-time.6 design-checked -- each row added to a band spends its length once per band row, BAND times, right after its pass, not its length once per pass (not measured)
    spend.spend_added(BAND * cols.len(), Site::Row)
}

// unshared-reduce-threads.11 design-checked -- the band's sweep, the row's scans, the entry's cancel, and the loads are functions over the pivots, the dense row or band and its marks, the cofactor hook, and a spend, which the reducer's methods and the jobs call, not a sweep and loads of the jobs' own beside the reducer's, nor the jobs through the share's stages (log 0189-2)
// back-substitution-time.4 design-checked -- each band row's lead goes to its result and its tail into the band before the sweep, which starts after the band's least leading column, not each row loaded whole and its lead taken by the sweep as a column without a pivot
/// Loads the row of columns `cols` and coefficients `coefs`, not empty, as
/// band row k of a sweep with `LED` (`sweep_band_from`): its leading entry
/// pushed onto `out`, and its tail loaded into band row k, whose entries at
/// the tail's columns are zero. The column after its lead, the latest the
/// sweep may start from. `F::BANDS` holds, k < BAND, and the band holds an
/// element per column of the row's matrix. The load spends nothing.
#[inline(always)]
pub(crate) fn load_led<F: Field>(
    field: &F,
    (band, k): (&mut [[F::Acc; BAND]], usize),
    (cols, coefs): (Row<'_>, &[F::Coef]),
    out: &mut Reduced<F>,
) -> MonoId {
    debug_assert!(F::BANDS, "a field with bands");
    debug_assert!(k < BAND, "band row {k} of {BAND}");
    // SAFETY: a matrix's columns lie below its width, the band's length,
    // the row has a coefficient per column, and k < BAND.
    by_width!(cols.tail(), |tail| unsafe {
        field.load_band(band, k, tail, &coefs[1..]);
    });
    let lead = cols.lead();
    out.cols.push(lead);
    out.coefs.push(coefs[0]);
    MonoId::at(lead.index() + 1)
}
