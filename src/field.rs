//! The field contract: coefficients, their arithmetic, and the row format of
//! the reduction matrix with its row operations. GF(p) has four
//! implementations here: `Gf2` for GF(2), `Gf8` for the primes below 2^8,
//! `Gf31` for those below 2^31, and `Gf64` for those from 2^31 to 2^64. `Gf31Pair` and `Gf64Pair`
//! compute over two primes at once, one lane each.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, _MM_HINT_T0, _mm_add_epi32, _mm_add_epi64, _mm_and_si128, _mm_cmpgt_epi32,
    _mm_cvtsi32_si128, _mm_loadu_si128, _mm_mul_epu32, _mm_mullo_epi16, _mm_prefetch,
    _mm_set_epi32, _mm_set_epi64x, _mm_set1_epi32, _mm_set1_epi64x, _mm_shuffle_epi32,
    _mm_srai_epi32, _mm_storeu_si128, _mm_sub_epi32, _mm_sub_epi64,
};
use std::fmt::Debug;

use crate::id::Column;
use crate::narrow::Narrow;

/// A coefficient field. A sparse row is its column indices, increasing, as
/// any `Column`, and its coefficients in the same order. A dense row is a slice of `Acc`, one
/// entry per column, zero where nothing is loaded.
pub trait Field: Copy + Debug + Send + Sync + 'static {
    type Coef: Copy + Eq + Ord + Default + Debug + Send + Sync + 'static;
    type Acc: Copy + Default + PartialEq + Debug + Send + Sync + 'static;

    fn characteristic(&self) -> u64;
    /// v mod p.
    fn coef(&self, v: u64) -> Self::Coef;
    /// The coefficient's value in [0, p).
    fn value(&self, c: Self::Coef) -> u64;
    fn add(&self, a: Self::Coef, b: Self::Coef) -> Self::Coef;
    fn sub(&self, a: Self::Coef, b: Self::Coef) -> Self::Coef;
    fn neg(&self, a: Self::Coef) -> Self::Coef;
    fn mul(&self, a: Self::Coef, b: Self::Coef) -> Self::Coef;
    /// The inverse, or None for 0.
    fn inv(&self, a: Self::Coef) -> Option<Self::Coef>;

    // reduction-time.3 design-checked -- the two row operations are unsafe fns of the trait, whose callers guarantee the columns, not a second, unchecked method beside each checked one (not measured)
    // column-index-peak.11 practice-checked: generic programming (monomorphization) -- every row operation takes its columns as any `Column`, one body compiled per column type, not a second method for 2-byte columns beside each (not measured)
    /// Sets the dense row's entries at `cols` to `coefs`. The entries must be
    /// zero before.
    ///
    /// # Safety
    ///
    /// Every column of `cols` lies below `dense.len()`, and `cols` and
    /// `coefs` have one length.
    unsafe fn load<I: Column>(&self, dense: &mut [Self::Acc], cols: &[I], coefs: &[Self::Coef]);
    // reduce-threads.10 design-checked -- the row operations take the first column of their dense slice, `at`, and index it by column less `at`, the operations of one thread passing `at` 0, not the threads writing one dense row through a shared raw pointer, nor a dense row of the whole width on each thread (not measured)
    // reduce-threads.31 design-checked -- `at` is the row operations' last parameter, so that the slices and the multiplier they read stand where the operations without it had them, not `at` after the dense slice, which put the coefficients past the registers that carry arguments, and `Gf64Pair`'s loop loaded their pointer again at each entry (log 0185-4)
    /// `dense[col − at] −= c · v` for every entry (col, v) of the sparse row
    /// `cols`, `coefs`: `dense` holds the columns from `at` on, a thread's
    /// range of a dense row shared over threads.
    ///
    /// # Safety
    ///
    /// Every column of `cols` lies in `[at, at + dense.len())`, and `cols` and
    /// `coefs` have one length.
    unsafe fn sub_mul_at<I: Column>(
        &self,
        dense: &mut [Self::Acc],
        cols: &[I],
        coefs: &[Self::Coef],
        c: Self::Coef,
        at: usize,
    );
    /// dense −= c · row, for the sparse row `cols`, `coefs`.
    ///
    /// # Safety
    ///
    /// As `load`.
    #[inline(always)]
    unsafe fn sub_mul<I: Column>(
        &self,
        dense: &mut [Self::Acc],
        cols: &[I],
        coefs: &[Self::Coef],
        c: Self::Coef,
    ) {
        // SAFETY: `sub_mul`'s condition is `sub_mul_at`'s at column 0.
        unsafe { self.sub_mul_at(dense, cols, coefs, c, 0) }
    }
    /// The entry's value in [0, p), and the entry set to zero.
    fn take(&self, entry: &mut Self::Acc) -> Self::Coef;

    // sig-batched-rounds-threads.10 design-checked -- the requests run in the reductions of a run that may use more than one thread, which take the field asking (`matrix::streamed`), not on every thread count, as on one thread the thread's own hardware prefetcher asks for the same lines and the requests are instructions beside it (log 0246-1, 0246-2)
    /// The field's value whose row operations ask for the lines of the rows
    /// they subtract ahead of their loads where `on` holds, and leave them to
    /// the hardware where it does not: `Gf31`'s. Every other field's row
    /// operations ask for nothing, and its value comes back as it is.
    #[must_use]
    fn asking(self, _on: bool) -> Self {
        self
    }

    // q-later-runs-time.1 cited-checked: graebe-1993 §4, via demin-2026 §4.2 -- a multimodular coefficient arithmetic over the base ring of the product of Z/p_i Z, the computations at the primes carried out in common; dekleine-2001 §1 and §3, via demin-2026 §4.2 -- Buchberger's algorithm over Z_p1 × … × Z_pb, the polynomial operations done simultaneously on b primes to amortize the monomial cost; demin-2024 §4.4, independently -- the apply stage glues the polynomial coefficients together and computes over N-tuples of primes
    /// How many primes the field computes over at once: a coefficient
    /// holds a residue at each, its lane.
    const LANES: usize = 1;

    /// The coefficient's residue at lane k, k < `LANES`, in [0, `p_k`).
    fn lane(&self, c: Self::Coef, k: usize) -> u64 {
        debug_assert_eq!(k, 0, "a field of one lane");
        self.value(c)
    }

    /// Whether the coefficient is nonzero at every lane.
    fn is_unit(&self, c: Self::Coef) -> bool {
        c != Self::Coef::default()
    }

    /// The integer the decimal digits `digits` write, at every lane.
    fn decimal(&self, digits: &str) -> Self::Coef {
        self.coef(decimal_residue(digits, self.characteristic()))
    }

    /// The integer whose little-endian 64-bit limbs are `limbs`, at every
    /// lane.
    fn limbs(&self, limbs: &[u64]) -> Self::Coef {
        self.coef(limbs_residue(limbs, self.characteristic()))
    }

    // row-traffic-time.8 design-checked -- `Gf31` reduces bands, not `Gf64` and `Gf64Pair` too, whose row operation multiplies 64-bit residues by Shoup's product and which run the replays over ℚ (log 0044-1)
    // row-traffic-time.13 design-checked -- `Gf31Pair`, the field of a pair learn over ℚ, takes no band, not bands of two `i64` lanes an entry, 64 bytes a column (log 0046-2)
    /// Whether the field reduces bands, and has `load_band`,
    /// `sub_mul_band_at`, and `sub_mul_band_row_at`: `Gf31`, `Gf8`, and
    /// `Gf2`, fields of one lane. A field without bands keeps the three
    /// methods' default bodies, which are never called.
    const BANDS: bool = false;

    /// Whether a round over the field may reduce in packed rows, a bit per
    /// column (gf2-reduction-time.5): `Gf2` alone. The packed reduction
    /// takes every entry's coefficient as 1, which holds over GF(2) at one
    /// lane alone (the assertion beside `Gf2`).
    const PACKS: bool = false;

    // gf2-update-time.4 design-checked -- the plain run's entering order is a constant of the field trait, which chooses the field's code at compile time as `BANDS` and `PACKS` do, not the characteristic read at run time, nor `PACKS`, which names the packed reduction (not measured)
    /// Whether the plain run enters the elements of each `enter` by
    /// increasing leading monomial, not by decreasing (`pairs::entering`):
    /// `Gf2` alone.
    const ENTERS_ASCENDING: bool = false;

    /// Whether a run over the field starts in `Dense4`, lanes of 4 bits,
    /// where its input fits: `Gf2` alone. A run over every other field
    /// starts in `Dense8` (`entry::narrowest`).
    const STARTS_NARROW: bool = false;

    // gf2-wide-round-time.3 design-checked -- the repeated split is a constant of the field trait, `Gf2`'s alone, not the split sugar split again over every field, which took the calls over ℚ and GF(65521) more time, nor `PACKS`, which names the packed reduction (log 0154-1, 0154-2)
    /// Whether the plain run notes each piece of a split sugar, so that the
    /// selection splits the sugar again where its last piece made few
    /// elements or one that fell (`PairSet::note_piece`,
    /// gf2-wide-round-time.1, gf2-build-time.1): `Gf2` alone. Over every
    /// other field a sugar splits once (split-piece-time.2).
    const SPLITS_AGAIN: bool = false;

    /// Sets band row k's entries at `cols` to `coefs`. The entries must be
    /// zero before.
    ///
    /// # Safety
    ///
    /// Every column of `cols` lies below `band.len()`, `cols` and `coefs`
    /// have one length, and k < BAND.
    #[allow(
        clippy::unreachable,
        reason = "a band is reduced only where `matrix::takes_bands` holds, which needs `BANDS`, and every caller of a band operation debug-asserts it"
    )]
    unsafe fn load_band<I: Column>(
        &self,
        _: &mut [[Self::Acc; BAND]],
        _: usize,
        _: &[I],
        _: &[Self::Coef],
    ) {
        unreachable!(
            "{field} reduces no band",
            field = std::any::type_name::<Self>()
        )
    }

    /// `band[col − at][k] −= c[k] · v` for every entry (col, v) of the sparse
    /// row `cols`, `coefs` and every band row k: `band` holds the columns
    /// from `at` on (`sub_mul_at`).
    ///
    /// # Safety
    ///
    /// Every column of `cols` lies in `[at, at + band.len())`, and `cols` and
    /// `coefs` have one length.
    #[allow(
        clippy::unreachable,
        reason = "a band is reduced only where `matrix::takes_bands` holds, which needs `BANDS`, and every caller of a band operation debug-asserts it"
    )]
    unsafe fn sub_mul_band_at<I: Column>(
        &self,
        _: &mut [[Self::Acc; BAND]],
        _: &[I],
        _: &[Self::Coef],
        _: &[Self::Coef; BAND],
        _: usize,
    ) {
        unreachable!(
            "{field} reduces no band",
            field = std::any::type_name::<Self>()
        )
    }

    /// `band[col][k] −= c[k] · v` for every entry (col, v) of the sparse row
    /// `cols`, `coefs` and every band row k.
    ///
    /// # Safety
    ///
    /// Every column of `cols` lies below `band.len()`, and `cols` and
    /// `coefs` have one length.
    #[inline(always)]
    unsafe fn sub_mul_band<I: Column>(
        &self,
        band: &mut [[Self::Acc; BAND]],
        cols: &[I],
        coefs: &[Self::Coef],
        c: &[Self::Coef; BAND],
    ) {
        // SAFETY: `sub_mul_band`'s condition is `sub_mul_band_at`'s at
        // column 0.
        unsafe { self.sub_mul_band_at(band, cols, coefs, c, 0) }
    }

    /// `band[col − at][k] −= c · v` for every entry (col, v) of the sparse
    /// row, band row k alone: `band` holds the columns from `at` on
    /// (`sub_mul_at`).
    ///
    /// # Safety
    ///
    /// Every column of `cols` lies in `[at, at + band.len())`, `cols` and
    /// `coefs` have one length, and k < BAND.
    #[allow(
        clippy::unreachable,
        reason = "a band is reduced only where `matrix::takes_bands` holds, which needs `BANDS`, and every caller of a band operation debug-asserts it"
    )]
    unsafe fn sub_mul_band_row_at<I: Column>(
        &self,
        _: &mut [[Self::Acc; BAND]],
        _: usize,
        _: &[I],
        _: &[Self::Coef],
        _: Self::Coef,
        _: usize,
    ) {
        unreachable!(
            "{field} reduces no band",
            field = std::any::type_name::<Self>()
        )
    }

    /// `band[col][k] −= c · v` for every entry (col, v) of the sparse row,
    /// band row k alone.
    ///
    /// # Safety
    ///
    /// As `load_band`.
    #[inline(always)]
    unsafe fn sub_mul_band_row<I: Column>(
        &self,
        band: &mut [[Self::Acc; BAND]],
        k: usize,
        cols: &[I],
        coefs: &[Self::Coef],
        c: Self::Coef,
    ) {
        // SAFETY: `sub_mul_band_row`'s condition is `sub_mul_band_row_at`'s
        // at column 0.
        unsafe { self.sub_mul_band_row_at(band, k, cols, coefs, c, 0) }
    }
}

// row-traffic-time.3 tuned-checked -- a band holds four rows, not two or eight (log 0044-1)
/// The rows of a band, reduced in one sweep over a matrix's columns
/// (`matrix::Reducer::reduce_band`).
pub const BAND: usize = 4;

/// Scales the coefficients `coefs` of a nonzero row or polynomial, its
/// leading one first, to a leading 1: the factor, or None, the coefficients
/// left as they are, where the leading one has no inverse: over several
/// lanes, 0 at one lane.
#[inline]
pub(crate) fn monic<F: Field>(field: &F, coefs: &mut [F::Coef]) -> Option<F::Coef> {
    debug_assert!(!coefs.is_empty(), "a nonzero row");
    let s = field.inv(coefs[0])?;
    for c in coefs {
        *c = field.mul(*c, s);
    }
    Some(s)
}

/// The most decimal digits a u64 holds whatever they are: 10^19 − 1 lies
/// below 2^64.
pub(crate) const U64_DIGITS: usize = 19;

/// The integer the decimal digits `digits`, at most `U64_DIGITS`, write.
pub(crate) fn decimal_value(digits: &[u8]) -> u64 {
    debug_assert!(
        digits.len() <= U64_DIGITS,
        "{len} digits past a u64's {U64_DIGITS}",
        len = digits.len()
    );
    digits
        .iter()
        .fold(0u64, |d, b| d * 10 + u64::from(b - b'0'))
}

/// The integer the decimal digits `digits` write, mod p, read `U64_DIGITS`
/// digits at a time.
pub(crate) fn decimal_residue(digits: &str, p: u64) -> u64 {
    digits
        .as_bytes()
        .chunks(U64_DIGITS)
        .fold(0u64, |acc, chunk| {
            let d = decimal_value(chunk);
            ((u128::from(acc) * 10u128.pow(chunk.len().narrow()) + u128::from(d)) % u128::from(p))
                .narrow()
        })
}

/// The integer whose little-endian 64-bit limbs are `limbs`, mod p, the
/// top limb first.
pub(crate) fn limbs_residue(limbs: &[u64], p: u64) -> u64 {
    debug_assert!(p > 0, "a residue mod 0");
    limbs.iter().rev().fold(0u64, |acc, &limb| {
        (((u128::from(acc) << u64::BITS) | u128::from(limb)) % u128::from(p)).narrow()
    })
}

// reduction-time.1 practice-checked: bounds-check elimination -- `load` and `sub_mul` write the dense row with no bounds check per entry, the callers' guarantee in its place, not a check per entry (log 0030-1)
// reduction-time.2 design-checked -- the write goes through `get_unchecked_mut`, not the dense row padded to a power of two and indexed by the column masked with its length less one (log 0030-1)
/// The dense row's entry at column `col`, with no bounds check outside the
/// test profile, whose debug assertions check it.
///
/// # Safety
///
/// `col` lies below `dense.len()`.
#[inline(always)]
unsafe fn entry<A>(dense: &mut [A], col: impl Column) -> &mut A {
    // SAFETY: the caller's guarantee is `entry_at`'s at column 0.
    unsafe { entry_at(dense, col, 0) }
}

/// The entry at column `col` of a dense slice that holds the columns from
/// `at` on, with no bounds check outside the test profile, whose debug
/// assertions check it.
///
/// # Safety
///
/// `col` lies in `[at, at + dense.len())`.
#[inline(always)]
unsafe fn entry_at<A>(dense: &mut [A], col: impl Column, at: usize) -> &mut A {
    let col = col.column();
    debug_assert!(
        col >= at && col - at < dense.len(),
        "column {col} outside the dense slice's {len} entries from {at}",
        len = dense.len()
    );
    // reduce-threads.21 design-checked -- the slice's start moved back by `at` once and indexed at the column, not the slice indexed at col − at, which the release build subtracted at every entry of a row operation it kept out of line (log 0185-2)
    // SAFETY: the caller's guarantee puts col − at in the slice, so the
    // pointer, derived from the slice's own by wrapping offsets, lands on one
    // of its entries.
    unsafe { &mut *dense.as_mut_ptr().wrapping_sub(at).wrapping_add(col) }
}

/// Shoup's factor ψ = ⌊c·2^64/p⌋ of a fixed multiplicand c < p, below
/// 2^64 since c < p (gfp-large-primes.5).
#[inline(always)]
pub(crate) fn shoup_factor(c: u64, p: u64) -> u64 {
    debug_assert!(c < p, "{c} ≥ {p}");
    ((u128::from(c) << 64) / u128::from(p)).narrow()
}

/// Shoup's product of any v below 2^64 by c < p, ψ = `shoup_factor(c,
/// p)`: v·c − q·p for q = ⌊v·ψ/2^64⌋, which lies in [0, 2p) and is v·c mod
/// p or that plus p. The wrapping difference is exact where 2p < 2^64.
#[inline(always)]
pub(crate) fn shoup_redundant(v: u64, c: u64, psi: u64, p: u64) -> u64 {
    let q = ((u128::from(v) * u128::from(psi)) >> 64) as u64;
    v.wrapping_mul(c).wrapping_sub(q.wrapping_mul(p))
}

/// v·c mod p by Shoup's product, for any v below 2^64, c < p < 2^63, and
/// ψ = `shoup_factor(c, p)`.
#[inline(always)]
pub(crate) fn shoup_mul(v: u64, c: u64, psi: u64, p: u64) -> u64 {
    debug_assert!(p < 1 << 63, "{p} ≥ 2^63");
    let d = shoup_redundant(v, c, psi, p);
    // d − p wraps past d unless d ≥ p.
    d.min(d.wrapping_sub(p))
}

// sig-batched-rounds-threads.3 design-checked -- one request a stream at every chunk of 16 entries, a line of columns of 4 bytes or of coefficients, not a request at every entry nor at every turn of four entries, which ask again for a line asked for already (log 0246-1)
/// The entries a row operation of `Gf31` that asks (`Field::asking`) takes
/// between two requests: sixteen columns of 4 bytes, or sixteen coefficients,
/// are one cache line.
pub(crate) const STREAM_CHUNK: usize = 16;

// sig-batched-rounds-threads.2 tuned-checked -- the request names the line 512 bytes ahead, not 256 or 1,024 bytes (log 0246-1)
/// The bytes past a chunk's first column and first coefficient whose line the
/// chunk asks for.
#[cfg(target_arch = "x86_64")]
const STREAM_AHEAD: usize = 512;

// sig-batched-rounds-threads.4 cited-checked: drepper-2007 §6.3.2 -- unnecessary prefetches should definitely be avoided, since they might reduce the effectiveness of the caches and consume memory bandwidth
/// Asks the processor, by `prefetcht0`, for the cache line `STREAM_AHEAD`
/// bytes past `from`, where that address lies below `end`, the end of the
/// array `from` points into: no line past the array is asked for, and an
/// array's last `STREAM_AHEAD` bytes ask for nothing.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn ask<T>(from: *const T, end: *const T) {
    let line = from.cast::<i8>().wrapping_add(STREAM_AHEAD);
    if line < end.cast::<i8>() {
        // SAFETY: SSE is part of baseline x86-64, which every x86-64 target
        // enables, and a prefetch reads nothing and faults at no address, so
        // it takes any address.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(line) };
    }
}

/// Elsewhere than x86-64 a row operation asks for nothing.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn ask<T>(_: *const T, _: *const T) {}

// sig-batched-rounds-threads.13 practice-checked: static dispatch by monomorphization -- a row operation names how it takes a stretch as a type, whose loop is compiled into the operation at each stretch, not as a function passed to `streams` as a value, which the release build kept out of line on the path from 2^16, nor by its asking loops written out beside the loops of the whole row (log 0246-2)
/// How a row operation of `Gf31` takes a stretch of the sparse row it
/// subtracts: `ByFours` or `ByOnes`.
trait Turns {
    /// `step` at each entry of the sparse row `cols`, `coefs`, front to back.
    fn take<I: Column>(cols: &[I], coefs: &[u32], step: &mut impl FnMut(I, u32));
}

// reduction-time.5 tuned-checked -- the row operation takes four entries per turn and the rest one by one, not two entries per turn as the compiler unrolls the loop (log 0030-1)
/// Whole turns of four entries, then a rest of up to three one by one.
struct ByFours;

impl Turns for ByFours {
    #[inline(always)]
    fn take<I: Column>(cols: &[I], coefs: &[u32], step: &mut impl FnMut(I, u32)) {
        // `cols` and `coefs` split alike, as they have one length.
        let (cc, ct) = cols.as_chunks::<4>();
        let (vc, vt) = coefs.as_chunks::<4>();
        for (k, w) in cc.iter().zip(vc) {
            step(k[0], w[0]);
            step(k[1], w[1]);
            step(k[2], w[2]);
            step(k[3], w[3]);
        }
        ByOnes::take(ct, vt, step);
    }
}

/// An entry per turn.
struct ByOnes;

impl Turns for ByOnes {
    #[inline(always)]
    fn take<I: Column>(cols: &[I], coefs: &[u32], step: &mut impl FnMut(I, u32)) {
        for (&col, &v) in cols.iter().zip(coefs) {
            step(col, v);
        }
    }
}

// sig-batched-rounds-threads.1 cited-checked: drepper-2007 §6.3.2 -- hardware prefetching needs trivial access patterns, and where a large source of cache misses is located one should try to add a prefetch instruction for the problematic memory accesses
// sig-batched-rounds-threads.5 design-checked -- a row operation asks for no entry of the dense row or the band it writes, not the entries at the columns of the chunk 1, 2, or 4 chunks ahead, which cost more instructions than the row's own lines and gained nothing (log 0246-1)
// sig-batched-rounds-threads.6 design-checked -- a row operation asks for nothing at its entry, not the lines of the row's first 256 bytes, whose loads follow the request at once (log 0246-1)
// sig-batched-rounds-threads.7 design-checked -- the sweeps ask for no line of the pivot row they take next, not its first 128, 256, or 512 bytes before a column's subtraction, which added nothing to the requests of the row operation itself (log 0246-1)
// sig-batched-rounds-threads.8 design-checked -- the dense scans ask for no line ahead of them, not the line 256 bytes past a scan's start at each call of `sweep::next_entry`, which added nothing to the requests of the row operation itself (log 0246-1)
/// A row operation of `Gf31` over the sparse row `cols`, `coefs` it
/// subtracts: `T` takes the row's entries to `step`, front to back. Where
/// `asks` is false it takes the whole row, and the row's lines are the
/// hardware's to fetch. Where `asks` holds it takes the row in chunks of
/// `STREAM_CHUNK` entries, each after a request (`ask`) for the line
/// `STREAM_AHEAD` bytes past the chunk's first column and past its first
/// coefficient, and then the rest of fewer than `STREAM_CHUNK` entries with
/// no request.
#[inline(always)]
fn streams<T: Turns, I: Column>(
    asks: bool,
    cols: &[I],
    coefs: &[u32],
    mut step: impl FnMut(I, u32),
) {
    debug_assert_eq!(cols.len(), coefs.len());
    if !asks {
        T::take(cols, coefs, &mut step);
        return;
    }
    let (cols_end, coefs_end) = (cols.as_ptr_range().end, coefs.as_ptr_range().end);
    let (cols_chunks, cols_rest) = cols.as_chunks::<STREAM_CHUNK>();
    let (coefs_chunks, coefs_rest) = coefs.as_chunks::<STREAM_CHUNK>();
    for (k, w) in cols_chunks.iter().zip(coefs_chunks) {
        ask(k.as_ptr(), cols_end);
        ask(w.as_ptr(), coefs_end);
        T::take(k, w, &mut step);
    }
    T::take(cols_rest, coefs_rest, &mut step);
}

/// The primes below which `Gf31`'s row operations take every product
/// unreduced and reduce an entry once, by `take` (gfp-unsolved.10): c·v <
/// 2^32 for c, v < p, and fewer than 2^31 subtractions keep an entry above
/// −2^63.
const DELAY_BOUND: u32 = 1 << 16;

/// Whether the row operations over GF(p) delay their reduction.
#[inline(always)]
fn delays(p: u32) -> bool {
    p < DELAY_BOUND
}

// f4-gfp.9 design-checked -- `Gf31` is GF(p) for primes 2 ≤ p < 2^31 with `u32` coefficients, not `u64` coefficients for every p < 2^64 as the checker has (checker-gfp.4) (the primes from 2^31: gfp-large-primes.1) (not measured)
/// GF(p) for a prime p < 2^31, coefficients in [0, p) as `u32`.
#[derive(Clone, Copy, Debug)]
pub struct Gf31 {
    p: u32,
    /// p² as the dense row's bound.
    p2: i64,
    // sig-batched-rounds-threads.12 design-checked -- the flag is a field of `Gf31`'s value, set by `Field::asking`, which reaches every row operation of a reduction through the reducer's field, not a second set of row operations in the `Field` trait that the callers on a crew name, nor a const parameter through the sweeps and the lanes (not measured)
    // sig-batched-rounds-threads.9 design-checked -- the requests stand in `Gf31`'s row operations alone, on both sides of 2^16, not in those of `Gf64`, `Gf64Pair`, `Gf31Pair`, `Gf8`, and `Gf2` as well, which no run measured (not measured)
    /// Whether the row operations ask for the lines of the row they subtract
    /// (`Field::asking`): false from `new` and `prime`.
    asks: bool,
}

impl Gf31 {
    /// GF(p), or None unless p is a prime below 2^31.
    #[must_use]
    pub fn new(p: u64) -> Option<Gf31> {
        if p >= 1 << 31 || !is_prime(p) {
            return None;
        }
        Some(Gf31 {
            p: p.narrow(),
            p2: (p * p).narrow(),
            asks: false,
        })
    }

    // q-lift.8 design-checked -- the lift tests a candidate prime by gfp-large-primes.10's strong probable-prime test and builds its field without testing it again, not Gf31::new's trial division at each candidate and each run (log 0016-2)
    /// GF(p) for a prime p < 2^31 the caller has tested; p is not tested
    /// again.
    pub(crate) fn prime(p: u64) -> Gf31 {
        debug_assert!(p < 1 << 31 && is_prime_64(p), "{p} is a prime below 2^31");
        Gf31 {
            p: p.narrow(),
            p2: (p * p).narrow(),
            asks: false,
        }
    }
}

// f4-gfp.10 practice-checked: trial division -- the characteristic is tested for primality by trial division by every integer from 2 up to √p
fn is_prime(p: u64) -> bool {
    if p < 2 {
        return false;
    }
    let mut d = 2;
    while d * d <= p {
        if p.is_multiple_of(d) {
            return false;
        }
        d += 1;
    }
    true
}

impl Field for Gf31 {
    type Coef = u32;
    /// A dense entry is reduced mod p once, by `take`. For p ≥ 2^16 it lies
    /// in [0, p²); below, it may be any value above −2^63.
    type Acc = i64;

    fn characteristic(&self) -> u64 {
        u64::from(self.p)
    }

    fn coef(&self, v: u64) -> u32 {
        (v % u64::from(self.p)).narrow()
    }

    fn value(&self, c: u32) -> u64 {
        u64::from(c)
    }

    fn add(&self, a: u32, b: u32) -> u32 {
        // a + b < 2^32, since both are below p < 2^31.
        let s = a + b;
        if s >= self.p { s - self.p } else { s }
    }

    fn sub(&self, a: u32, b: u32) -> u32 {
        if a >= b { a - b } else { a + self.p - b }
    }

    fn neg(&self, a: u32) -> u32 {
        if a == 0 { 0 } else { self.p - a }
    }

    fn mul(&self, a: u32, b: u32) -> u32 {
        (u64::from(a) * u64::from(b) % u64::from(self.p)).narrow()
    }

    fn inv(&self, a: u32) -> Option<u32> {
        if a == 0 {
            return None;
        }
        // The extended Euclidean algorithm on p and a.
        let (mut r0, mut r1) = (i64::from(self.p), i64::from(a));
        let (mut t0, mut t1) = (0i64, 1i64);
        while r1 != 0 {
            let q = r0 / r1;
            (r0, r1) = (r1, r0 - q * r1);
            (t0, t1) = (t1, t0 - q * t1);
        }
        debug_assert_eq!(r0, 1, "p is prime");
        Some(t0.rem_euclid(i64::from(self.p)).narrow())
    }

    unsafe fn load<I: Column>(&self, dense: &mut [i64], cols: &[I], coefs: &[u32]) {
        debug_assert_eq!(cols.len(), coefs.len());
        for (&c, &v) in cols.iter().zip(coefs) {
            // SAFETY: `load`'s condition, c < dense.len().
            unsafe { *entry(dense, c) = i64::from(v) };
        }
    }

    unsafe fn sub_mul_at<I: Column>(
        &self,
        dense: &mut [i64],
        cols: &[I],
        coefs: &[u32],
        c: u32,
        at: usize,
    ) {
        debug_assert_eq!(cols.len(), coefs.len());
        let c = i64::from(c);
        // gfp-unsolved.10 cited-checked: martani-2012 §1.2 -- over a field of 16-bit elements a dense array of 64-bit elements accumulates the products, up to 2^31 additions, and delays the modulo operation until the array is copied back to the row, so each row is reduced once; dumas-2008 §2.1.2, independently -- λ accumulations need no division where λ(p−1)² < 2^γ
        if delays(self.p) {
            // c·v < 2^32, and an entry takes fewer than 2^31 subtractions
            // between two `take`s, so it stays above −2^63.
            let step = |col: I, v: u32| {
                // SAFETY: `sub_mul_at`'s condition, every column in [at, at +
                // dense.len()).
                unsafe { *entry_at(dense, col, at) -= c * i64::from(v) };
            };
            streams::<ByFours, I>(self.asks, cols, coefs, step);
            return;
        }
        // f4-gfp.8 practice-checked: lazy modular reduction -- the dense row holds `i64` entries in [0, p²), p² added where subtracting c·a took an entry below 0, each entry reduced mod p once, when the loop reaches its column, not a reduction mod p after every product
        // The entry is in [0, p²) and c·v ≤ (p − 1)², so the difference is
        // above −p², and one addition of p² brings it back.
        let p2 = self.p2;
        let step = |col: I, v: u32| {
            // SAFETY: as above.
            let e = unsafe { entry_at(dense, col, at) };
            *e -= c * i64::from(v);
            if *e < 0 {
                *e += p2;
            }
        };
        streams::<ByFours, I>(self.asks, cols, coefs, step);
    }

    fn take(&self, entry: &mut i64) -> u32 {
        // Most entries of a dense row are zero, and they cost no division.
        if *entry == 0 {
            return 0;
        }
        // The residue whatever the entry's sign.
        let v = entry.rem_euclid(i64::from(self.p)).narrow();
        *entry = 0;
        v
    }

    fn asking(self, on: bool) -> Gf31 {
        Gf31 { asks: on, ..self }
    }

    const BANDS: bool = true;

    unsafe fn load_band<I: Column>(
        &self,
        band: &mut [[i64; BAND]],
        k: usize,
        cols: &[I],
        coefs: &[u32],
    ) {
        debug_assert_eq!(cols.len(), coefs.len());
        debug_assert!(k < BAND, "band row {k} of {BAND}");
        for (&c, &v) in cols.iter().zip(coefs) {
            // SAFETY: `load_band`'s condition, c < band.len() and k < BAND.
            unsafe { *entry(band, c).get_unchecked_mut(k) = i64::from(v) };
        }
    }

    // row-traffic-time.6 cited-checked: berthomieu-2021 §4.1 (5) -- CPU intrinsics make the basic operations on 32-bit coefficients more efficient: four multiplications and subtractions at a time into 64-bit integers, and p² added where a value is negative
    unsafe fn sub_mul_band_at<I: Column>(
        &self,
        band: &mut [[i64; BAND]],
        cols: &[I],
        coefs: &[u32],
        c: &[u32; BAND],
        at: usize,
    ) {
        debug_assert_eq!(cols.len(), coefs.len());
        // SAFETY: `sub_mul_band_at`'s condition.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            sub_mul_band_sse2(band, cols, coefs, c, self, at);
        }
        // SAFETY: as above.
        #[cfg(not(target_arch = "x86_64"))]
        unsafe {
            sub_mul_band_scalar(band, cols, coefs, c, self.p, self.p2, at);
        }
    }

    // row-traffic-time.5 cited-checked: boyer-2016 §4.2 -- where only one of a multiline's rows has an entry, a specialized AXPY reduces one row, and lightweight tests before the loop run it only on nonzero multipliers
    unsafe fn sub_mul_band_row_at<I: Column>(
        &self,
        band: &mut [[i64; BAND]],
        k: usize,
        cols: &[I],
        coefs: &[u32],
        c: u32,
        at: usize,
    ) {
        debug_assert_eq!(cols.len(), coefs.len());
        debug_assert!(k < BAND, "band row {k} of {BAND}");
        let c = i64::from(c);
        // As `sub_mul_at` steps an entry, one entry per turn.
        if delays(self.p) {
            let step = |col: I, v: u32| {
                // SAFETY: `sub_mul_band_row_at`'s condition, col − at <
                // band.len() and k < BAND.
                unsafe { *entry_at(band, col, at).get_unchecked_mut(k) -= c * i64::from(v) };
            };
            streams::<ByOnes, I>(self.asks, cols, coefs, step);
            return;
        }
        let p2 = self.p2;
        let step = |col: I, v: u32| {
            // SAFETY: as above.
            let e = unsafe { entry_at(band, col, at).get_unchecked_mut(k) };
            *e -= c * i64::from(v);
            if *e < 0 {
                *e += p2;
            }
        };
        streams::<ByOnes, I>(self.asks, cols, coefs, step);
    }
}

/// `Gf31::sub_mul_band_at` over `field` by SSE2: band rows 0 and 1
/// in one 128-bit register, 2 and 3 in another, each register's two
/// products by one `pmuludq`. Below 2^16 an entry takes the products
/// unreduced, as `Gf31::sub_mul_at` takes them; from 2^16 it gains p² where
/// the subtraction leaves it negative.
///
/// # Safety
///
/// As `Field::sub_mul_band_at`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(
    clippy::cast_ptr_alignment,
    reason = "the entry pointer is read and written by _mm_loadu_si128 and _mm_storeu_si128 alone, which take any alignment"
)]
unsafe fn sub_mul_band_sse2<I: Column>(
    band: &mut [[i64; BAND]],
    cols: &[I],
    coefs: &[u32],
    c: &[u32; BAND],
    field: &Gf31,
    at: usize,
) {
    // SAFETY: SSE2 is part of baseline x86-64, which every x86-64 target
    // enables. Every column of `cols` lies in [at, at + band.len()), the
    // caller's guarantee, and an entry of the band is 32 bytes, two unaligned
    // 128-bit halves.
    unsafe {
        // The multipliers in the low 32 bits of each 64-bit lane: c[0] and
        // c[1], c[2] and c[3].
        let m01 = _mm_set_epi64x(i64::from(c[1]), i64::from(c[0]));
        let m23 = _mm_set_epi64x(i64::from(c[3]), i64::from(c[2]));
        // v in the low 32 bits of both 64-bit lanes.
        let spread =
            |v: u32| _mm_shuffle_epi32::<0b01_00_01_00>(_mm_cvtsi32_si128(v.cast_signed()));
        if delays(field.p) {
            // c·v < 2^32, and an entry takes fewer than 2^31 subtractions
            // between two `take`s, so it stays above −2^63.
            let step = |col: I, v: u32| {
                let v_lanes = spread(v);
                let entry_ptr = entry_at(band, col, at).as_mut_ptr().cast::<__m128i>();
                let rows01 = _mm_sub_epi64(_mm_loadu_si128(entry_ptr), _mm_mul_epu32(m01, v_lanes));
                let rows23 = _mm_sub_epi64(
                    _mm_loadu_si128(entry_ptr.add(1)),
                    _mm_mul_epu32(m23, v_lanes),
                );
                _mm_storeu_si128(entry_ptr, rows01);
                _mm_storeu_si128(entry_ptr.add(1), rows23);
            };
            streams::<ByOnes, I>(field.asks, cols, coefs, step);
            return;
        }
        // An entry is in [0, p²) and c·v ≤ (p − 1)², so the difference is
        // above −p², and p² masked in by the lane's sign brings it back.
        let p2 = _mm_set1_epi64x(field.p2);
        // Each 64-bit lane all ones where it is negative: the sign of its
        // high 32 bits, spread over both halves.
        let negative =
            |lanes: __m128i| _mm_shuffle_epi32::<0b11_11_01_01>(_mm_srai_epi32::<31>(lanes));
        let step = |col: I, v: u32| {
            let v_lanes = spread(v);
            let entry_ptr = entry_at(band, col, at).as_mut_ptr().cast::<__m128i>();
            let rows01 = _mm_sub_epi64(_mm_loadu_si128(entry_ptr), _mm_mul_epu32(m01, v_lanes));
            let rows23 = _mm_sub_epi64(
                _mm_loadu_si128(entry_ptr.add(1)),
                _mm_mul_epu32(m23, v_lanes),
            );
            let rows01 = _mm_add_epi64(rows01, _mm_and_si128(negative(rows01), p2));
            let rows23 = _mm_add_epi64(rows23, _mm_and_si128(negative(rows23), p2));
            _mm_storeu_si128(entry_ptr, rows01);
            _mm_storeu_si128(entry_ptr.add(1), rows23);
        };
        streams::<ByOnes, I>(field.asks, cols, coefs, step);
    }
}

/// `Gf31::sub_mul_band_at` elsewhere than x86-64: the same arithmetic, one
/// band row at a time.
///
/// # Safety
///
/// As `Field::sub_mul_band_at`.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
unsafe fn sub_mul_band_scalar<I: Column>(
    band: &mut [[i64; BAND]],
    cols: &[I],
    coefs: &[u32],
    c: &[u32; BAND],
    p: u32,
    p2: i64,
    at: usize,
) {
    for (&col, &v) in cols.iter().zip(coefs) {
        // SAFETY: the caller's guarantee, col − at < band.len().
        let e = unsafe { entry_at(band, col, at) };
        for (e, &c) in e.iter_mut().zip(c) {
            *e -= i64::from(c) * i64::from(v);
            if !delays(p) && *e < 0 {
                *e += p2;
            }
        }
    }
}

/// The bound below which a prime takes `Gf8`.
pub(crate) const GF8_BOUND: u64 = 1 << 8;

/// The fold point of `Gf8`'s dense entries: the products a row operation adds
/// stay below 2^16, so an entry below 2^30 + 2^16 takes one more and stays
/// below 2^31, where SSE2's signed 32-bit comparison reads it
/// (`sub_mul_band_gf8_sse2`), as SSE2 has no unsigned one.
const GF8_FOLD_BELOW: u32 = 1 << 30;

/// GF(p) for a prime p < 2^8, coefficients in [0, p) as `u8`. A dense entry
/// is a `u32` that a row operation reduces only where it could overflow.
#[derive(Clone, Copy, Debug)]
pub struct Gf8 {
    p: u32,
    /// F, the largest multiple of p not above `GF8_FOLD_BELOW`: an entry at F
    /// or past it loses F.
    fold: u32,
}

impl Gf8 {
    /// GF(p), or None unless p is a prime below 2^8.
    #[must_use]
    pub fn new(p: u64) -> Option<Gf8> {
        if p >= GF8_BOUND || !is_prime(p) {
            return None;
        }
        let p: u32 = p.narrow();
        Some(Gf8 {
            p,
            fold: GF8_FOLD_BELOW - GF8_FOLD_BELOW % p,
        })
    }

    /// e + m·v, F subtracted where the sum reaches F. An entry below F + 2^16
    /// stays below it: m·v ≤ (p − 1)² < 2^16 keeps the sum below F + 2^17 <
    /// 2^31, and less F it lies below 2^17 < F.
    #[inline(always)]
    fn step(self, e: u32, m: u32, v: u8) -> u32 {
        debug_assert!(e < self.fold + (1 << 16), "an entry {e} past its bound");
        let s = e + m * u32::from(v);
        // s − F wraps past s unless s ≥ F.
        s.min(s.wrapping_sub(self.fold))
    }
}

impl Field for Gf8 {
    type Coef = u8;
    /// A dense entry below F + 2^16 (`Gf8::step`). A row operation adds
    /// (p − c)·v for c·v, so an entry never falls below 0.
    type Acc = u32;

    fn characteristic(&self) -> u64 {
        u64::from(self.p)
    }

    fn coef(&self, v: u64) -> u8 {
        (v % u64::from(self.p)).narrow()
    }

    fn value(&self, c: u8) -> u64 {
        u64::from(c)
    }

    fn add(&self, a: u8, b: u8) -> u8 {
        let s = u32::from(a) + u32::from(b);
        (if s >= self.p { s - self.p } else { s }).narrow()
    }

    fn sub(&self, a: u8, b: u8) -> u8 {
        if a >= b {
            a - b
        } else {
            (u32::from(a) + self.p - u32::from(b)).narrow()
        }
    }

    fn neg(&self, a: u8) -> u8 {
        if a == 0 {
            0
        } else {
            (self.p - u32::from(a)).narrow()
        }
    }

    fn mul(&self, a: u8, b: u8) -> u8 {
        (u32::from(a) * u32::from(b) % self.p).narrow()
    }

    fn inv(&self, a: u8) -> Option<u8> {
        (a != 0).then(|| inverse_mod(u64::from(a), u64::from(self.p)).narrow())
    }

    unsafe fn load<I: Column>(&self, dense: &mut [u32], cols: &[I], coefs: &[u8]) {
        debug_assert_eq!(cols.len(), coefs.len());
        for (&c, &v) in cols.iter().zip(coefs) {
            // SAFETY: `load`'s condition, c < dense.len().
            unsafe { *entry(dense, c) = u32::from(v) };
        }
    }

    unsafe fn sub_mul_at<I: Column>(
        &self,
        dense: &mut [u32],
        cols: &[I],
        coefs: &[u8],
        c: u8,
        at: usize,
    ) {
        debug_assert_eq!(cols.len(), coefs.len());
        let m = u32::from(self.neg(c));
        // As `Gf31::sub_mul_at`, four entries per turn and a tail.
        let (cc, ct) = cols.as_chunks::<4>();
        let (vc, vt) = coefs.as_chunks::<4>();
        // SAFETY: `sub_mul_at`'s condition, every column in [at, at +
        // dense.len()).
        unsafe {
            for (k, w) in cc.iter().zip(vc) {
                for (&col, &v) in k.iter().zip(w) {
                    let e = entry_at(dense, col, at);
                    *e = self.step(*e, m, v);
                }
            }
            for (&col, &v) in ct.iter().zip(vt) {
                let e = entry_at(dense, col, at);
                *e = self.step(*e, m, v);
            }
        }
    }

    fn take(&self, entry: &mut u32) -> u8 {
        // Most entries of a dense row are zero, and they cost no division.
        if *entry == 0 {
            return 0;
        }
        let v = (*entry % self.p).narrow();
        *entry = 0;
        v
    }

    const BANDS: bool = true;

    unsafe fn load_band<I: Column>(
        &self,
        band: &mut [[u32; BAND]],
        k: usize,
        cols: &[I],
        coefs: &[u8],
    ) {
        debug_assert_eq!(cols.len(), coefs.len());
        debug_assert!(k < BAND, "band row {k} of {BAND}");
        for (&c, &v) in cols.iter().zip(coefs) {
            // SAFETY: `load_band`'s condition, c < band.len() and k < BAND.
            unsafe { *entry(band, c).get_unchecked_mut(k) = u32::from(v) };
        }
    }

    unsafe fn sub_mul_band_at<I: Column>(
        &self,
        band: &mut [[u32; BAND]],
        cols: &[I],
        coefs: &[u8],
        c: &[u8; BAND],
        at: usize,
    ) {
        debug_assert_eq!(cols.len(), coefs.len());
        let m = c.map(|c| u32::from(self.neg(c)));
        // SAFETY: `sub_mul_band_at`'s condition.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            sub_mul_band_gf8_sse2(band, cols, coefs, &m, self.fold, at);
        }
        // SAFETY: as above.
        #[cfg(not(target_arch = "x86_64"))]
        unsafe {
            sub_mul_band_gf8_scalar(*self, band, cols, coefs, &m, at);
        }
    }

    unsafe fn sub_mul_band_row_at<I: Column>(
        &self,
        band: &mut [[u32; BAND]],
        k: usize,
        cols: &[I],
        coefs: &[u8],
        c: u8,
        at: usize,
    ) {
        debug_assert_eq!(cols.len(), coefs.len());
        debug_assert!(k < BAND, "band row {k} of {BAND}");
        let m = u32::from(self.neg(c));
        for (&col, &v) in cols.iter().zip(coefs) {
            // SAFETY: `sub_mul_band_row_at`'s condition, col − at <
            // band.len() and k < BAND.
            let e = unsafe { entry_at(band, col, at).get_unchecked_mut(k) };
            *e = self.step(*e, m, v);
        }
    }
}

/// `Gf8::sub_mul_band_at` by SSE2, the negated multipliers `m` and the fold
/// point F = `fold`: a column's four band entries in one 128-bit register.
/// Each m and v lies below 2^8 and sits in the low 16 bits of a 32-bit lane
/// whose high 16 bits are 0, so one `pmullw` makes the four products m·v <
/// 2^16 exactly, the high halves 0·0. An entry below 2^31 compares signed,
/// and F masked in where the sum reaches F folds it as `Gf8::step` does.
///
/// # Safety
///
/// As `Field::sub_mul_band_at`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(
    clippy::cast_ptr_alignment,
    reason = "the entry pointer is read and written by _mm_loadu_si128 and _mm_storeu_si128 alone, which take any alignment"
)]
unsafe fn sub_mul_band_gf8_sse2<I: Column>(
    band: &mut [[u32; BAND]],
    cols: &[I],
    coefs: &[u8],
    m: &[u32; BAND],
    fold: u32,
    at: usize,
) {
    debug_assert!(
        m.iter().all(|&m| m < 1 << 8),
        "a multiplier of {m:?} past 2^8"
    );
    debug_assert!(fold <= GF8_FOLD_BELOW, "a fold point {fold} past 2^30");
    // SAFETY: SSE2 is part of baseline x86-64, which every x86-64 target
    // enables. Every column of `cols` lies in [at, at + band.len()), the
    // caller's guarantee, and an entry of the band is 16 bytes, one unaligned
    // 128-bit register.
    unsafe {
        let m = _mm_set_epi32(
            m[3].cast_signed(),
            m[2].cast_signed(),
            m[1].cast_signed(),
            m[0].cast_signed(),
        );
        let f = _mm_set1_epi32(fold.cast_signed());
        // A lane is at F or past it where it is greater than F − 1.
        let below = _mm_set1_epi32((fold - 1).cast_signed());
        for (&col, &v) in cols.iter().zip(coefs) {
            let ptr = entry_at(band, col, at).as_mut_ptr().cast::<__m128i>();
            let s = _mm_add_epi32(
                _mm_loadu_si128(ptr),
                _mm_mullo_epi16(m, _mm_set1_epi32(i32::from(v))),
            );
            let folded = _mm_sub_epi32(s, _mm_and_si128(_mm_cmpgt_epi32(s, below), f));
            _mm_storeu_si128(ptr, folded);
        }
    }
}

/// `Gf8::sub_mul_band_at` elsewhere than x86-64, by `Gf8::step`, one band row
/// at a time.
///
/// # Safety
///
/// As `Field::sub_mul_band_at`.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
unsafe fn sub_mul_band_gf8_scalar<I: Column>(
    field: Gf8,
    band: &mut [[u32; BAND]],
    cols: &[I],
    coefs: &[u8],
    m: &[u32; BAND],
    at: usize,
) {
    for (&col, &v) in cols.iter().zip(coefs) {
        // SAFETY: the caller's guarantee, col − at < band.len().
        let e = unsafe { entry_at(band, col, at) };
        for (e, &m) in e.iter_mut().zip(m) {
            *e = field.step(*e, m, v);
        }
    }
}

// gf2-reduction-time.1 design-checked -- GF(2) computes in a field of its own, not in `Gf31` at p = 2, whose dense row holds an i64 a column and whose take divides by p at every nonzero entry (log 0125-1, 0125-2)
/// GF(2): a coefficient and a dense entry are a byte each, 0 or 1, and
/// every row operation is an exclusive or.
#[derive(Clone, Copy, Debug, Default)]
pub struct Gf2;

impl Gf2 {
    pub(crate) const P: u64 = 2;

    #[must_use]
    pub fn new() -> Gf2 {
        Gf2
    }
}

// A field that packs takes every entry's coefficient as 1 (`Field::PACKS`).
const _: () = assert!(
    !<Gf2 as Field>::PACKS || (<Gf2 as Field>::LANES == 1 && Gf2::P == 2),
    "a field that packs computes over GF(2) at one lane"
);

/// Whether every coefficient of a stored row is 1. A stored row over GF(2)
/// holds nonzero coefficients alone: an element's terms, and the entries
/// `take` returned that are not 0.
fn ones(coefs: &[u8]) -> bool {
    coefs.iter().all(|&v| v == 1)
}

impl Field for Gf2 {
    // gf2-reduction-time.2 design-checked -- a coefficient and a dense entry are a byte each, not a bit each with the dense row 64 columns to a word, where a row operation writes a column's word for every entry and two entries in one word wait on each other's write (not measured)
    type Coef = u8;
    type Acc = u8;

    fn characteristic(&self) -> u64 {
        Gf2::P
    }

    fn coef(&self, v: u64) -> u8 {
        u8::from(v % 2 == 1)
    }

    fn value(&self, c: u8) -> u64 {
        debug_assert!(c <= 1, "{c} past GF(2)");
        u64::from(c)
    }

    fn add(&self, a: u8, b: u8) -> u8 {
        debug_assert!(a <= 1 && b <= 1, "{a} or {b} past GF(2)");
        a ^ b
    }

    fn sub(&self, a: u8, b: u8) -> u8 {
        debug_assert!(a <= 1 && b <= 1, "{a} or {b} past GF(2)");
        a ^ b
    }

    fn neg(&self, a: u8) -> u8 {
        debug_assert!(a <= 1, "{a} past GF(2)");
        a
    }

    fn mul(&self, a: u8, b: u8) -> u8 {
        debug_assert!(a <= 1 && b <= 1, "{a} or {b} past GF(2)");
        a & b
    }

    fn inv(&self, a: u8) -> Option<u8> {
        debug_assert!(a <= 1, "{a} past GF(2)");
        (a == 1).then_some(1)
    }

    unsafe fn load<I: Column>(&self, dense: &mut [u8], cols: &[I], coefs: &[u8]) {
        debug_assert_eq!(cols.len(), coefs.len());
        for (&c, &v) in cols.iter().zip(coefs) {
            // SAFETY: `load`'s condition, c < dense.len().
            unsafe { *entry(dense, c) = v };
        }
    }

    // gf2-reduction-time.3 design-checked -- the row operation XORs c into each column of the row and reads no coefficient, each a 1, not each coefficient read and ANDed with c (not measured)
    unsafe fn sub_mul_at<I: Column>(
        &self,
        dense: &mut [u8],
        cols: &[I],
        coefs: &[u8],
        c: u8,
        at: usize,
    ) {
        debug_assert_eq!(cols.len(), coefs.len());
        debug_assert!(c <= 1, "a multiplier {c} past GF(2)");
        debug_assert!(ones(coefs), "a stored row's coefficient other than 1");
        // reduction-time.5 tuned-checked -- the row operation takes four entries per turn and the rest one by one, not two entries per turn as the compiler unrolls the loop (log 0030-1)
        let (cc, ct) = cols.as_chunks::<4>();
        // SAFETY: `sub_mul_at`'s condition, every column in [at, at +
        // dense.len()).
        unsafe {
            for k in cc {
                *entry_at(dense, k[0], at) ^= c;
                *entry_at(dense, k[1], at) ^= c;
                *entry_at(dense, k[2], at) ^= c;
                *entry_at(dense, k[3], at) ^= c;
            }
            for &col in ct {
                *entry_at(dense, col, at) ^= c;
            }
        }
    }

    fn take(&self, entry: &mut u8) -> u8 {
        debug_assert!(*entry <= 1, "an entry {entry} past GF(2)");
        std::mem::take(entry)
    }

    // gf2-reduction-time.4 design-checked -- `Gf2` reduces bands, a column's four band bytes XORed as one u32, not every row over GF(2) reduced on its own (log 0125-2)
    const BANDS: bool = true;

    const PACKS: bool = true;

    // gf2-update-time.1 design-checked -- over GF(2) each `enter`'s elements go by increasing leading monomial, so that one whose leading monomial a smaller element of the same `enter` divides enters divided and joins no G_min, not by decreasing, where it joins G_min, forms its pairs with G_min, and leaves G_min at the smaller element (log 0130-1, 0130-2)
    const ENTERS_ASCENDING: bool = true;

    // gf2-monomial-time.2 design-checked -- a call over GF(2) starts in `Dense4`, and a call over every other field in `Dense8`, not every call in `Dense4`, where most calls over ℚ and GF(65521) take a round past degree 7, some after half their time, and would start over (log 0136-1, 0136-2)
    const STARTS_NARROW: bool = true;

    const SPLITS_AGAIN: bool = true;

    unsafe fn load_band<I: Column>(
        &self,
        band: &mut [[u8; BAND]],
        k: usize,
        cols: &[I],
        coefs: &[u8],
    ) {
        debug_assert_eq!(cols.len(), coefs.len());
        debug_assert!(k < BAND, "band row {k} of {BAND}");
        for (&c, &v) in cols.iter().zip(coefs) {
            // SAFETY: `load_band`'s condition, c < band.len() and k < BAND.
            unsafe { *entry(band, c).get_unchecked_mut(k) = v };
        }
    }

    unsafe fn sub_mul_band_at<I: Column>(
        &self,
        band: &mut [[u8; BAND]],
        cols: &[I],
        coefs: &[u8],
        c: &[u8; BAND],
        at: usize,
    ) {
        debug_assert_eq!(cols.len(), coefs.len());
        debug_assert!(
            c.iter().all(|&m| m <= 1),
            "a multiplier of {c:?} past GF(2)"
        );
        debug_assert!(ones(coefs), "a stored row's coefficient other than 1");
        // Band row k's multiplier at byte k, where a column's element holds
        // band row k's entry.
        let c = u32::from_ne_bytes(*c);
        for &col in cols {
            // SAFETY: `sub_mul_band_at`'s condition, col − at < band.len().
            let e = unsafe { entry_at(band, col, at) };
            *e = (u32::from_ne_bytes(*e) ^ c).to_ne_bytes();
        }
    }

    unsafe fn sub_mul_band_row_at<I: Column>(
        &self,
        band: &mut [[u8; BAND]],
        k: usize,
        cols: &[I],
        coefs: &[u8],
        c: u8,
        at: usize,
    ) {
        debug_assert_eq!(cols.len(), coefs.len());
        debug_assert!(k < BAND, "band row {k} of {BAND}");
        debug_assert!(c <= 1, "a multiplier {c} past GF(2)");
        debug_assert!(ones(coefs), "a stored row's coefficient other than 1");
        for &col in cols {
            // SAFETY: `sub_mul_band_row_at`'s condition, col − at <
            // band.len() and k < BAND.
            unsafe { *entry_at(band, col, at).get_unchecked_mut(k) ^= c };
        }
    }
}

// gfp-large-primes.1 design-checked -- the primes from 2^31 to 2^64 take one field of u64 coefficients, not a field of u32 coefficients below 2^32 beside one of u64 coefficients from 2^32 (log 0015-1)
/// GF(p) for a prime p with 2^31 ≤ p < 2^64, coefficients in [0, p) as
/// `u64`.
#[derive(Clone, Copy, Debug)]
pub struct Gf64 {
    p: u64,
}

impl Gf64 {
    /// GF(p), or None unless p is a prime with 2^31 ≤ p < 2^64.
    #[must_use]
    pub fn new(p: u64) -> Option<Gf64> {
        (p >= 1 << 31 && is_prime_64(p)).then_some(Gf64 { p })
    }

    // q-modulus-time.8 design-checked -- a replay's field is built for the prime the lift's draw tested, without testing it again, not Gf64::new's strong probable-prime test at each replay (log 0036-1)
    /// GF(p) for a prime p with 2^31 ≤ p < 2^64 the caller has tested; p
    /// is not tested again.
    pub(crate) fn prime(p: u64) -> Gf64 {
        debug_assert!(p >= 1 << 31 && is_prime_64(p), "{p} is a prime past 2^31");
        Gf64 { p }
    }
}

/// a·b mod p, p > 0.
#[inline(always)]
pub(crate) fn mul_mod(a: u64, b: u64, p: u64) -> u64 {
    debug_assert!(p > 0, "a product modulo 0");
    (u128::from(a) * u128::from(b) % u128::from(p)).narrow()
}

// gfp-large-primes.9 practice-checked: modular inverse by the extended Euclidean algorithm -- an inverse comes from the extended Euclidean algorithm on p and a in `i128`, not Fermat's little theorem, a^(p−2) by square and multiply
// q-lift.41 practice-checked: modular inverse by the extended Euclidean algorithm -- M⁻¹ mod p in a Chinese remainder step and d⁻¹ mod p in `Rational::residue` come from the extended Euclidean algorithm in `i128`, not Fermat's little theorem, M^(p−2) mod p by square and multiply
/// a⁻¹ mod p for a prime p and a in [1, p).
pub(crate) fn inverse_mod(a: u64, p: u64) -> u64 {
    debug_assert!(a != 0 && a < p, "{a} is no unit below {p}");
    // The extended Euclidean algorithm on p and a in i128, which holds every
    // p < 2^64; every |t| stays at most p.
    let (mut r0, mut r1) = (i128::from(p), i128::from(a));
    let (mut t0, mut t1) = (0i128, 1i128);
    while r1 != 0 {
        let q = r0 / r1;
        (r0, r1) = (r1, r0 - q * r1);
        (t0, t1) = (t1, t0 - q * t1);
    }
    debug_assert_eq!(r0, 1, "p is prime");
    t0.rem_euclid(i128::from(p)).narrow()
}

/// The twelve prime bases from 2 to 37.
const BASES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];

// gfp-large-primes.10 practice-checked: deterministic Miller–Rabin test -- `Gf64::new` tests the characteristic by the strong probable-prime test to the twelve prime bases from 2 to 37, after trial division by them, not trial division up to √p (f4-gfp.10) nor no test, a composite found where an inverse fails (checker-gfp.5)
/// Whether n is prime, for every n < 2^64 (gfp-large-primes.10).
#[allow(
    clippy::many_single_char_names,
    reason = "n, s, d, a, x are the Miller-Rabin notation of miller-1976 the comments write"
)]
pub(crate) fn is_prime_64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for prime_base in BASES {
        if n.is_multiple_of(prime_base) {
            return n == prime_base;
        }
    }
    // n is odd and past 37: n − 1 = 2^s·d with d odd.
    let s = (n - 1).trailing_zeros();
    let d = (n - 1) >> s;
    'bases: for a in BASES {
        // x = a^d mod n by square and multiply.
        let (mut x, mut base, mut exponent) = (1, a, d);
        while exponent > 0 {
            if exponent & 1 == 1 {
                x = mul_mod(x, base, n);
            }
            base = mul_mod(base, base, n);
            exponent >>= 1;
        }
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mul_mod(x, x, n);
            if x == n - 1 {
                continue 'bases;
            }
        }
        return false;
    }
    true
}

impl Field for Gf64 {
    type Coef = u64;
    // gfp-large-primes.4 design-checked -- a dense entry of `Gf64` is a `u64`, each subtraction reduced at once, not the products accumulated in `u128` and reduced before an overflow (not measured)
    /// A dense entry lies in [0, 2p) between two operations where p < 2^62,
    /// and in [0, p) otherwise.
    type Acc = u64;

    fn characteristic(&self) -> u64 {
        self.p
    }

    fn coef(&self, v: u64) -> u64 {
        v % self.p
    }

    fn value(&self, c: u64) -> u64 {
        c
    }

    fn add(&self, a: u64, b: u64) -> u64 {
        // a − (p − b) where that does not borrow, a + b < p where it would.
        let t = self.p - b;
        if a >= t { a - t } else { a + b }
    }

    fn sub(&self, a: u64, b: u64) -> u64 {
        let (r, borrow) = a.overflowing_sub(b);
        if borrow { r.wrapping_add(self.p) } else { r }
    }

    fn neg(&self, a: u64) -> u64 {
        if a == 0 { 0 } else { self.p - a }
    }

    // gfp-large-primes.8 design-checked -- every product outside a row operation takes the u128 remainder, not Barrett's product with a pre-inverse of p (log 0015-1)
    fn mul(&self, a: u64, b: u64) -> u64 {
        mul_mod(a, b, self.p)
    }

    fn inv(&self, a: u64) -> Option<u64> {
        (a != 0).then(|| inverse_mod(a, self.p))
    }

    unsafe fn load<I: Column>(&self, dense: &mut [u64], cols: &[I], coefs: &[u64]) {
        debug_assert_eq!(cols.len(), coefs.len());
        for (&c, &v) in cols.iter().zip(coefs) {
            // SAFETY: `load`'s condition, c < dense.len().
            unsafe { *entry(dense, c) = v };
        }
    }

    #[allow(
        clippy::many_single_char_names,
        reason = "c, d, e, p, q are the notation of vanderhoeven-2016 and harvey-2014 the comments write"
    )]
    unsafe fn sub_mul_at<I: Column>(
        &self,
        dense: &mut [u64],
        cols: &[I],
        coefs: &[u64],
        c: u64,
        at: usize,
    ) {
        debug_assert_eq!(cols.len(), coefs.len());
        let p = self.p;
        // gfp-large-primes.7 cited-checked: vanderhoeven-2016 §2.2.3 -- in order to remove the branching involved in line 4 of Function 6, we replace it by d = min(d, d − p); harvey-2014 §2 -- the modular subtraction works for any p < β by using the borrow generated by the subtraction T = X − Y, from Niels Möller by personal communication
        // e − d, plus p where it borrowed: in [0, p) for e and d in [0, p).
        let subtract = |e: &mut u64, d: u64| {
            let (difference, borrow) = e.overflowing_sub(d);
            *e = difference.wrapping_add(p & 0u64.wrapping_sub(u64::from(borrow)));
        };
        // q-modulus-time.3 cited-checked: harvey-2014 §3 -- Shoup's product works for any 0 ≤ T < β, and a redundant representation in [0, 2p) removes the adjustment of its result, for p < β/4; gokavarapu-2026 §8.2, independently -- redundant representatives in [0, kp), the invariant a ≡ a_true mod p
        // q-modulus-time.4 tuned-checked -- the replays' primes lie below 2^62, a quarter of the word, not primes from [2^62, 2^63) with the correction per product (log 0036-1)
        if p < 1 << 62 {
            let psi = shoup_factor(c, p);
            let twice = 2 * p;
            // q-modulus-time.5 tuned-checked -- the redundant row operation takes one entry per turn, not four entries per turn as Gf31::sub_mul (log 0036-1)
            for (&col, &v) in cols.iter().zip(coefs) {
                // v·c − q·p lies in [0, 2p), and 2p < 2^63.
                let d = shoup_redundant(v, c, psi, p);
                // SAFETY: `sub_mul_at`'s condition, col − at < dense.len().
                let e = unsafe { entry_at(dense, col, at) };
                // e and d lie in [0, 2p), so e − d lies in (−2p, 2p), and
                // 2p added where it borrowed brings it into [0, 2p).
                let (difference, borrow) = e.overflowing_sub(d);
                *e = difference.wrapping_add(twice & 0u64.wrapping_sub(u64::from(borrow)));
            }
            return;
        }
        // gfp-large-primes.5 cited-checked: vanderhoeven-2016 §2.2.2, Function 8 and Proposition 4 -- for a fixed multiplicand y precompute ψ := ⌊2^n y/p⌋, c = (xψ) >> n, d = xy − cp, one correction; if m ≤ n − 1 line 2 is computed in one word; §2.3.1, Remark 8 -- Barrett's approach is expected to be always faster for this task; farnqvist-2005 §4.2, independently, via harvey-2014 §2, attributes it to Victor Shoup by e-mail [13] -- y_pinv = 2⌊2^(W−1)·y/p⌋ precomputed, q = ⌊x·y_pinv/2^W⌋, and r = xy − qp is the answer or p too big
        if p < 1 << 63 {
            let psi = shoup_factor(c, p);
            for (&col, &v) in cols.iter().zip(coefs) {
                let d = shoup_mul(v, c, psi, p);
                // SAFETY: `sub_mul_at`'s condition, col − at < dense.len().
                subtract(unsafe { entry_at(dense, col, at) }, d);
            }
            return;
        }
        // gfp-large-primes.6 design-checked -- where p ≥ 2^63 each product is the u128 remainder, not the pre-inverse with v·c − q·p in two words (log 0015-1)
        for (&col, &v) in cols.iter().zip(coefs) {
            let d = mul_mod(v, c, p);
            // SAFETY: as above.
            subtract(unsafe { entry_at(dense, col, at) }, d);
        }
    }

    fn take(&self, entry: &mut u64) -> u64 {
        // e − p wraps past e unless e ≥ p: e in [0, 2p) comes back in
        // [0, p), and e in [0, p) as it is.
        let e = std::mem::take(entry);
        e.min(e.wrapping_sub(self.p))
    }
}

// q-learn-time.2 design-checked -- the pair learn's field is Gf31Pair, two primes of [2^30, 2^31) with u32 residues and an i64 dense entry per lane, not Gf64Pair at two primes of [2^61, 2^62) whose first lane's image the lift could combine as a replay's (log 0036-1, 0052-1)
// q-learn-time.3 design-checked -- each lane's row operation adds p_k² where the entry goes below 0, whatever its prime, and take reduces the entry by rem_euclid, not Gf31's two loops with the delayed form below 2^16 (not measured)
/// GF(p) × GF(q) for two distinct primes below 2^31: a coefficient is a
/// pair of residues, one per lane, and every operation runs lane by lane
/// as `Gf31` runs it for a prime past 2^16.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Gf31Pair {
    lanes: [Gf31; 2],
}

impl Gf31Pair {
    // q-lift.8 design-checked -- the lift tests a candidate prime by gfp-large-primes.10's strong probable-prime test and builds its field without testing it again, not Gf31::new's trial division at each candidate and each run (log 0016-2)
    /// For two distinct primes below 2^31 the caller has tested.
    pub(crate) fn primes(p: u64, q: u64) -> Gf31Pair {
        debug_assert!(p != q, "two distinct primes");
        Gf31Pair {
            lanes: [Gf31::prime(p), Gf31::prime(q)],
        }
    }
}

impl Field for Gf31Pair {
    type Coef = [u32; 2];
    /// Each lane's entry in [0, `p_k²`) between two operations.
    type Acc = [i64; 2];

    const LANES: usize = 2;

    /// The first lane's prime.
    fn characteristic(&self) -> u64 {
        u64::from(self.lanes[0].p)
    }

    fn coef(&self, v: u64) -> [u32; 2] {
        [self.lanes[0].coef(v), self.lanes[1].coef(v)]
    }

    /// The first lane's residue.
    fn value(&self, c: [u32; 2]) -> u64 {
        u64::from(c[0])
    }

    fn add(&self, a: [u32; 2], b: [u32; 2]) -> [u32; 2] {
        [self.lanes[0].add(a[0], b[0]), self.lanes[1].add(a[1], b[1])]
    }

    fn sub(&self, a: [u32; 2], b: [u32; 2]) -> [u32; 2] {
        [self.lanes[0].sub(a[0], b[0]), self.lanes[1].sub(a[1], b[1])]
    }

    fn neg(&self, a: [u32; 2]) -> [u32; 2] {
        [self.lanes[0].neg(a[0]), self.lanes[1].neg(a[1])]
    }

    fn mul(&self, a: [u32; 2], b: [u32; 2]) -> [u32; 2] {
        [self.lanes[0].mul(a[0], b[0]), self.lanes[1].mul(a[1], b[1])]
    }

    /// None where either lane is 0.
    fn inv(&self, a: [u32; 2]) -> Option<[u32; 2]> {
        Some([self.lanes[0].inv(a[0])?, self.lanes[1].inv(a[1])?])
    }

    unsafe fn load<I: Column>(&self, dense: &mut [[i64; 2]], cols: &[I], coefs: &[[u32; 2]]) {
        debug_assert_eq!(cols.len(), coefs.len());
        for (&c, v) in cols.iter().zip(coefs) {
            // SAFETY: `load`'s condition, c < dense.len().
            unsafe { *entry(dense, c) = [i64::from(v[0]), i64::from(v[1])] };
        }
    }

    unsafe fn sub_mul_at<I: Column>(
        &self,
        dense: &mut [[i64; 2]],
        cols: &[I],
        coefs: &[[u32; 2]],
        c: [u32; 2],
        at: usize,
    ) {
        debug_assert_eq!(cols.len(), coefs.len());
        // f4-gfp.8 practice-checked: lazy modular reduction -- the dense row holds `i64` entries in [0, p²), p² added where subtracting c·a took an entry below 0, each entry reduced mod p once, when the loop reaches its column, not a reduction mod p after every product
        // At each lane the entry is in [0, p_k²) and c_k·v_k ≤ (p_k − 1)²,
        // so the difference is above −p_k², and one addition of p_k² brings
        // it back.
        let p2 = [self.lanes[0].p2, self.lanes[1].p2];
        let c = [i64::from(c[0]), i64::from(c[1])];
        // q-learn-time.15 design-checked -- each lane's correction is Gf31's branch, p² added where the entry went below 0, not monagan-2015 §2.2's branch-free form, p² & (e >> 63) added (log 0052-2)
        let step = |e: &mut [i64; 2], v: &[u32; 2]| {
            for k in 0..2 {
                e[k] -= c[k] * i64::from(v[k]);
                if e[k] < 0 {
                    e[k] += p2[k];
                }
            }
        };
        // q-learn-time.14 cited-checked: monagan-2015 §2.2 -- unrolling the innermost loop below saved up to 34%; vanderhoeven-2016 §4.2, independently -- four by four loop unrolling as a variant of a vector operation
        // Whole chunks of four entries, then a tail of up to three; `cols`
        // and `coefs` split alike, as they have one length.
        let (cc, ct) = cols.as_chunks::<4>();
        let (vc, vt) = coefs.as_chunks::<4>();
        // SAFETY: `sub_mul_at`'s condition, every column in [at, at +
        // dense.len()).
        unsafe {
            for (k, w) in cc.iter().zip(vc) {
                step(entry_at(dense, k[0], at), &w[0]);
                step(entry_at(dense, k[1], at), &w[1]);
                step(entry_at(dense, k[2], at), &w[2]);
                step(entry_at(dense, k[3], at), &w[3]);
            }
            for (&col, v) in ct.iter().zip(vt) {
                step(entry_at(dense, col, at), v);
            }
        }
    }

    fn take(&self, entry: &mut [i64; 2]) -> [u32; 2] {
        // Most entries of a dense row are zero, and they cost no division.
        if *entry == [0, 0] {
            return [0, 0];
        }
        let e = std::mem::take(entry);
        [
            e[0].rem_euclid(i64::from(self.lanes[0].p)).narrow(),
            e[1].rem_euclid(i64::from(self.lanes[1].p)).narrow(),
        ]
    }

    fn lane(&self, c: [u32; 2], k: usize) -> u64 {
        u64::from(c[k])
    }

    fn is_unit(&self, c: [u32; 2]) -> bool {
        c[0] != 0 && c[1] != 0
    }

    fn decimal(&self, digits: &str) -> [u32; 2] {
        [
            decimal_residue(digits, u64::from(self.lanes[0].p)).narrow(),
            decimal_residue(digits, u64::from(self.lanes[1].p)).narrow(),
        ]
    }

    fn limbs(&self, limbs: &[u64]) -> [u32; 2] {
        [
            limbs_residue(limbs, u64::from(self.lanes[0].p)).narrow(),
            limbs_residue(limbs, u64::from(self.lanes[1].p)).narrow(),
        ]
    }
}

// q-later-runs-time.1 cited-checked: graebe-1993 §4, via demin-2026 §4.2 -- a multimodular coefficient arithmetic over the base ring of the product of Z/p_i Z, the computations at the primes carried out in common; dekleine-2001 §1 and §3, via demin-2026 §4.2 -- Buchberger's algorithm over Z_p1 × … × Z_pb, the polynomial operations done simultaneously on b primes to amortize the monomial cost; demin-2024 §4.4, independently -- the apply stage glues the polynomial coefficients together and computes over N-tuples of primes
// q-later-runs-time.2 tuned-checked -- two primes per replay, not four as demin-2024 §4.4's multi-modular computation takes, nor more (log 0039-1)
// q-later-runs-time.3 design-checked -- the pair's primes both lie in [2^61, 2^62), each lane computing as Gf64 below 2^62, not pairs of any two primes with each lane in the row operation of its range or in Gf31 (not measured)
/// GF(p) × GF(q) for two distinct primes of [2^61, 2^62): a coefficient
/// is a pair of residues, one per lane, and every operation runs lane by
/// lane as `Gf64` runs it below 2^62.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Gf64Pair {
    lanes: [Gf64; 2],
}

impl Gf64Pair {
    // q-modulus-time.8 design-checked -- a replay's field is built for the prime the lift's draw tested, without testing it again, not Gf64::new's strong probable-prime test at each replay (log 0036-1)
    /// For two distinct primes of [2^61, 2^62) the caller has tested.
    pub(crate) fn primes(p: u64, q: u64) -> Gf64Pair {
        debug_assert!(p != q, "two distinct primes");
        debug_assert!(
            (1 << 61..1 << 62).contains(&p) && (1 << 61..1 << 62).contains(&q),
            "{p} and {q} lie in [2^61, 2^62)"
        );
        Gf64Pair {
            lanes: [Gf64::prime(p), Gf64::prime(q)],
        }
    }
}

impl Field for Gf64Pair {
    type Coef = [u64; 2];
    /// Each lane's entry in [0, `2p_k`) between two operations, as `Gf64`'s
    /// below 2^62.
    type Acc = [u64; 2];

    const LANES: usize = 2;

    /// The first lane's prime. A replay reads it for its line in the call
    /// report (`entry::Run::report_run`) and for the test of GF(2) before
    /// the squares' rule (`entry::Run::echelon`), which a prime of
    /// [2^61, 2^62) fails.
    fn characteristic(&self) -> u64 {
        self.lanes[0].p
    }

    fn coef(&self, v: u64) -> [u64; 2] {
        [self.lanes[0].coef(v), self.lanes[1].coef(v)]
    }

    /// The first lane's residue.
    fn value(&self, c: [u64; 2]) -> u64 {
        c[0]
    }

    fn add(&self, a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
        [self.lanes[0].add(a[0], b[0]), self.lanes[1].add(a[1], b[1])]
    }

    fn sub(&self, a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
        [self.lanes[0].sub(a[0], b[0]), self.lanes[1].sub(a[1], b[1])]
    }

    fn neg(&self, a: [u64; 2]) -> [u64; 2] {
        [self.lanes[0].neg(a[0]), self.lanes[1].neg(a[1])]
    }

    fn mul(&self, a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
        [self.lanes[0].mul(a[0], b[0]), self.lanes[1].mul(a[1], b[1])]
    }

    /// None where either lane is 0.
    fn inv(&self, a: [u64; 2]) -> Option<[u64; 2]> {
        Some([self.lanes[0].inv(a[0])?, self.lanes[1].inv(a[1])?])
    }

    unsafe fn load<I: Column>(&self, dense: &mut [[u64; 2]], cols: &[I], coefs: &[[u64; 2]]) {
        debug_assert_eq!(cols.len(), coefs.len());
        for (&c, &v) in cols.iter().zip(coefs) {
            // SAFETY: `load`'s condition, c < dense.len().
            unsafe { *entry(dense, c) = v };
        }
    }

    #[allow(
        clippy::many_single_char_names,
        reason = "c, d, e, p, q are the notation of harvey-2014 the comments write, k their lane"
    )]
    unsafe fn sub_mul_at<I: Column>(
        &self,
        dense: &mut [[u64; 2]],
        cols: &[I],
        coefs: &[[u64; 2]],
        c: [u64; 2],
        at: usize,
    ) {
        debug_assert_eq!(cols.len(), coefs.len());
        let p = [self.lanes[0].p, self.lanes[1].p];
        // q-modulus-time.3 cited-checked: harvey-2014 §3 -- Shoup's product works for any 0 ≤ T < β, and a redundant representation in [0, 2p) removes the adjustment of its result, for p < β/4; gokavarapu-2026 §8.2, independently -- redundant representatives in [0, kp), the invariant a ≡ a_true mod p
        let psi = [shoup_factor(c[0], p[0]), shoup_factor(c[1], p[1])];
        let twice = [2 * p[0], 2 * p[1]];
        for (&col, v) in cols.iter().zip(coefs) {
            // SAFETY: `sub_mul_at`'s condition, col − at < dense.len().
            let e = unsafe { entry_at(dense, col, at) };
            for k in 0..2 {
                // v·c − q·p lies in [0, 2p), and 2p < 2^63.
                let d = shoup_redundant(v[k], c[k], psi[k], p[k]);
                // e and d lie in [0, 2p), so e − d lies in (−2p, 2p), and 2p
                // added where it borrowed brings it into [0, 2p).
                let (difference, borrow) = e[k].overflowing_sub(d);
                e[k] = difference.wrapping_add(twice[k] & 0u64.wrapping_sub(u64::from(borrow)));
            }
        }
    }

    fn take(&self, entry: &mut [u64; 2]) -> [u64; 2] {
        let e = std::mem::take(entry);
        [
            self.lanes[0].take(&mut { e[0] }),
            self.lanes[1].take(&mut { e[1] }),
        ]
    }

    fn lane(&self, c: [u64; 2], k: usize) -> u64 {
        c[k]
    }

    fn is_unit(&self, c: [u64; 2]) -> bool {
        c[0] != 0 && c[1] != 0
    }

    fn decimal(&self, digits: &str) -> [u64; 2] {
        [
            decimal_residue(digits, self.lanes[0].p),
            decimal_residue(digits, self.lanes[1].p),
        ]
    }

    fn limbs(&self, limbs: &[u64]) -> [u64; 2] {
        [
            limbs_residue(limbs, self.lanes[0].p),
            limbs_residue(limbs, self.lanes[1].p),
        ]
    }
}
