//! The Gröbner direction at an error bound over GF(p), and over Q modulo
//! random primes (`OBJECTIVES.md`, _Checker_): every generator and the
//! S-polynomial of every pair reduce to
//! zero, checked at once in random linear combinations of them.
//!
//! Full reduction by a fixed choice of reducer per monomial is a linear
//! map. A combination Σ r·h of the polynomials h to check reduces to
//! Σ r·NF(h). Where some NF(h) is not zero, a combination whose
//! coefficients r are uniform in GF(p) reduces to zero with probability at
//! most 1/p, and L independent combinations all do with at most p^−L.

use rand_core::Rng;

use crate::checker::cheap::uniform;
use crate::checker::divisors::Divisors;
use crate::checker::field::Field;
use crate::checker::order::{Cmp, by_order};
use crate::checker::poll::Poll;
use crate::checker::poly::{self, Poly};
use crate::checker::random::Generator;
use crate::checker::table::Monomials;

/// The pairs of nonzero elements whose S-polynomials the check reduces, by
/// their positions in G, and the lcm of each pair's leading monomials,
/// back to back.
pub struct Pairs {
    pub ij: Vec<(usize, usize)>,
    pub lcms: Vec<u32>,
}

/// What the check reads: G with every nonzero element monic, and F.
pub struct Input<'a> {
    pub field: Field,
    pub w: usize,
    pub order: &'a Cmp,
    pub elements: &'a [Poly<u64>],
    pub generators: &'a [Poly<u64>],
}

/// The lanes of one monomial's sums: over GF(2) a bit of a word per
/// combination, else a residue sum per combination.
trait Lanes {
    /// The words of one monomial's sums.
    type Word: Copy + Default;
    fn width(&self) -> usize;
    /// Adds c·a to every lane, c a combination's draws or the negated sums
    /// of a column, a the coefficient of the term.
    fn add(&self, acc: &mut [Self::Word], c: &[Self::Word], a: u64);
    /// The sums reduced, into `v`, and the column cleared: whether any is
    /// nonzero.
    fn take(&self, acc: &mut [Self::Word], v: &mut [Self::Word]) -> bool;
    /// −v, for the reducer's tail to take.
    fn negate(&self, v: &mut [Self::Word]);
}

/// GF(2): the lanes as bits, a coefficient always 1.
struct Bits {
    words: usize,
}

impl Lanes for Bits {
    type Word = u64;

    fn width(&self) -> usize {
        self.words
    }

    fn add(&self, acc: &mut [u64], c: &[u64], _: u64) {
        for (x, &b) in acc.iter_mut().zip(c) {
            *x ^= b;
        }
    }

    fn take(&self, acc: &mut [u64], v: &mut [u64]) -> bool {
        let mut any = 0;
        for (value, x) in v.iter_mut().zip(acc.iter_mut()) {
            *value = std::mem::take(x);
            any |= *value;
        }
        any != 0
    }

    fn negate(&self, _: &mut [u64]) {}
}

/// The bound below which a sum of `Residues` takes another product unreduced.
const UNREDUCED: u64 = 1 << 63;

// checker-bounded.4 cited-checked: dumas-2008 §2.1.2 -- the multiply-add reduced at each step is set aside for delayed divisions: products are accumulated without a division, which comes just before an overflow or after a fixed number of accumulations
/// GF(p), p > 2: a residue sum per lane. Where p is below 2^31 a product is
/// below 2^62, so that a sum below 2^63 takes it without overflow; the sum
/// is reduced where it reaches 2^63. Where p is not, each sum is reduced at
/// each product.
struct Residues {
    field: Field,
    lanes: usize,
    lazy: bool,
}

impl Lanes for Residues {
    type Word = u64;

    fn width(&self) -> usize {
        self.lanes
    }

    fn add(&self, acc: &mut [u64], c: &[u64], a: u64) {
        let field = self.field;
        let p = field.modulus();
        for (x, &c) in acc.iter_mut().zip(c) {
            if self.lazy {
                *x += c * a;
                if *x >= UNREDUCED {
                    *x %= p;
                }
            } else {
                *x = field.add(field.mul(c, a), *x);
            }
        }
    }

    fn take(&self, acc: &mut [u64], v: &mut [u64]) -> bool {
        let p = self.field.modulus();
        let mut any = false;
        for (value, x) in v.iter_mut().zip(acc.iter_mut()) {
            *value = std::mem::take(x) % p;
            any |= *value != 0;
        }
        any
    }

    fn negate(&self, v: &mut [u64]) {
        for x in v {
            *x = self.field.neg(*x);
        }
    }
}

// checker-bounded.1 cited-checked: monagan-2017 §2, attributes it to Steel [29] -- the rows to reduce are taken in random linear combinations, and zero obtained k times discards them with a probability of error of 1/p^k
/// Whether every generator and the S-polynomial of every pair of `pairs`
/// reduce to zero modulo G in `lanes` random combinations of them: true
/// where every combination does, false where one does not. A false
/// identity, some h with NF(h) ≠ 0, passes with probability at most
/// p^−lanes over `rng`'s draws. The error is the element of G whose
/// multiple passed `u32`. Each term written into the sums, and each
/// divisor query, is work for `poll`; where it stops, the answer means
/// nothing.
pub fn holds(
    input: &Input<'_>,
    pairs: &Pairs,
    lanes: usize,
    rng: &mut Generator,
    index: &mut Divisors,
    poll: &mut Poll,
) -> Result<bool, usize> {
    debug_assert!(lanes > 0, "at least one combination");
    let combinations = pairs.ij.len() + input.generators.len();
    // checker-bounded.3 practice-checked: bit-packing -- over GF(2) each combination is a bit of a u64, and a reduction adds a reducer's tail to all of them with one exclusive or a term, not a combination at a time (not measured)
    if input.field.modulus() == 2 {
        let bits = Bits {
            words: lanes.div_ceil(64),
        };
        let draws: Vec<u64> = (0..combinations * bits.words)
            .map(|_| rng.next_u64())
            .collect();
        reduce(input, pairs, &bits, &draws, index, poll)
    } else {
        let p = input.field.modulus();
        let residues = Residues {
            field: input.field,
            lanes,
            lazy: p < 1 << 31,
        };
        let draws: Vec<u64> = (0..combinations * lanes).map(|_| uniform(rng, p)).collect();
        reduce(input, pairs, &residues, &draws, index, poll)
    }
}

// checker-bounded.18 practice-checked: symbolic preprocessing -- the monomials a full reduction of the S-polynomials and the generators can reach are counted from their supports, each reducible monomial adding its reducer's tail, which bounds the reduction's steps, not a bound from the degrees alone, which an order that is not graded does not keep (not measured)
/// How many monomials a full reduction modulo G of every generator and of
/// the S-polynomial of every pair of `pairs` can reach: their monomials,
/// and every monomial the tail of a reducer of one of them adds, the
/// reducer the first element of G whose leading monomial divides it.
/// `elements` and `generators` give each polynomial's monomials, `w`
/// words each, the leading one first. None where `poll` stopped or the
/// table is full; the error, the element whose multiple passed `u32`.
pub fn closure(
    w: usize,
    elements: &[&[u32]],
    generators: &[&[u32]],
    pairs: &Pairs,
    index: &mut Divisors,
    poll: &mut Poll,
) -> Result<Option<usize>, usize> {
    let mut table = Monomials::new(w);
    let mut work: Vec<u32> = Vec::new();
    let (mut multiplier, mut monomial) = (Vec::with_capacity(w), vec![0u32; w]);
    let enter = |table: &mut Monomials, m: &[u32], work: &mut Vec<u32>| match table.intern(m) {
        Some((id, true)) => {
            work.push(id);
            true
        }
        Some((_, false)) => true,
        None => false,
    };
    for (k, &(i, j)) in pairs.ij.iter().enumerate() {
        let lcm = &pairs.lcms[k * w..(k + 1) * w];
        for u in [i, j] {
            let g = elements[u];
            if poll.work(g.len() / w) {
                return Ok(None);
            }
            multiplier.clear();
            poly::div_into(lcm, &g[..w], &mut multiplier);
            for m in g.chunks_exact(w).skip(1) {
                product(&multiplier, m, &mut monomial).map_err(|()| u)?;
                if !enter(&mut table, &monomial, &mut work) {
                    return Ok(None);
                }
            }
        }
    }
    for f in generators {
        if poll.work(f.len() / w) {
            return Ok(None);
        }
        for m in f.chunks_exact(w) {
            if !enter(&mut table, m, &mut work) {
                return Ok(None);
            }
        }
    }
    while let Some(id) = work.pop() {
        monomial.copy_from_slice(table.key(id));
        let Some(u) = index.query(&monomial, poll) else {
            if poll.stopped() {
                return Ok(None);
            }
            continue;
        };
        let g = elements[u];
        if poll.work(g.len() / w) {
            return Ok(None);
        }
        multiplier.clear();
        poly::div_into(&monomial, &g[..w], &mut multiplier);
        for m in g.chunks_exact(w).skip(1) {
            product(&multiplier, m, &mut monomial).map_err(|()| u)?;
            if !enter(&mut table, &monomial, &mut work) {
                return Ok(None);
            }
        }
    }
    Ok(Some(table.len()))
}

/// t·m into `out`; `Err(())` where the degree passes `u32`.
fn product(t: &[u32], m: &[u32], out: &mut [u32]) -> Result<(), ()> {
    out[0] = t[0].checked_add(m[0]).ok_or(())?;
    for v in 1..out.len() {
        out[v] = t[v] + m[v];
    }
    Ok(())
}

/// The sums of the combinations by monomial, and the monomials where they
/// may be nonzero, a max-heap in the order of the check.
struct Sums<'a, L: Lanes> {
    lanes: &'a L,
    order: &'a Cmp,
    table: Monomials,
    acc: Vec<L::Word>,
    /// Whether a monomial is in the heap or was taken from it.
    queued: Vec<bool>,
    heap: Vec<u32>,
}

impl<L: Lanes> Sums<'_, L> {
    /// Adds c·a at the monomial m; false where the table is full.
    fn add(&mut self, m: &[u32], c: &[L::Word], a: u64) -> bool {
        let Some((id, new)) = self.table.intern(m) else {
            return false;
        };
        let width = self.lanes.width();
        if new {
            self.acc.resize(self.acc.len() + width, L::Word::default());
            self.queued.push(false);
        }
        let at = id as usize;
        self.lanes
            .add(&mut self.acc[at * width..(at + 1) * width], c, a);
        if !self.queued[at] {
            self.queued[at] = true;
            self.push(id);
        }
        true
    }

    fn greater(&self, a: u32, b: u32) -> bool {
        by_order!(self.order, cmp => cmp(self.table.key(a), self.table.key(b)).is_gt())
    }

    fn push(&mut self, id: u32) {
        self.heap.push(id);
        let mut i = self.heap.len() - 1;
        while i > 0 {
            let parent = (i - 1) / 2;
            if !self.greater(self.heap[i], self.heap[parent]) {
                break;
            }
            self.heap.swap(i, parent);
            i = parent;
        }
    }

    fn pop(&mut self) -> Option<u32> {
        let last = self.heap.pop()?;
        let Some(&top) = self.heap.first() else {
            return Some(last);
        };
        self.heap[0] = last;
        let n = self.heap.len();
        let mut i = 0;
        loop {
            let (left, right) = (2 * i + 1, 2 * i + 2);
            let mut largest = i;
            if left < n && self.greater(self.heap[left], self.heap[largest]) {
                largest = left;
            }
            if right < n && self.greater(self.heap[right], self.heap[largest]) {
                largest = right;
            }
            if largest == i {
                break;
            }
            self.heap.swap(i, largest);
            i = largest;
        }
        Some(top)
    }
}

// checker-bounded.2 practice-checked: top-reduction -- the combinations are reduced from the largest monomial down, a heap holding the monomials where a sum may be nonzero, and a monomial gets its reducer only where a sum there is nonzero, not every monomial the supports reach given one beforehand
/// The combinations of `pairs`' S-polynomials and the generators, each
/// polynomial's coefficients in the lanes its draws in `draws` give,
/// reduced from the largest monomial down: whether every lane reaches 0.
fn reduce<L: Lanes>(
    input: &Input<'_>,
    pairs: &Pairs,
    lanes: &L,
    draws: &[L::Word],
    index: &mut Divisors,
    poll: &mut Poll,
) -> Result<bool, usize> {
    let (field, w) = (input.field, input.w);
    let width = lanes.width();
    let mut sums = Sums {
        lanes,
        order: input.order,
        table: Monomials::new(w),
        acc: Vec::new(),
        queued: Vec::new(),
        heap: Vec::new(),
    };
    let mut multiplier = Vec::with_capacity(w);
    let mut monomial = vec![0u32; w];
    // The S-polynomials, their leading terms left out, which cancel.
    for (k, &(i, j)) in pairs.ij.iter().enumerate() {
        let lcm = &pairs.lcms[k * w..(k + 1) * w];
        let c = &draws[k * width..(k + 1) * width];
        for (u, negative) in [(i, false), (j, true)] {
            let g = &input.elements[u];
            if poll.work(g.len() * width) {
                return Ok(false);
            }
            multiplier.clear();
            poly::div_into(lcm, g.mono(0, w), &mut multiplier);
            for e in 1..g.len() {
                product(&multiplier, g.mono(e, w), &mut monomial).map_err(|()| u)?;
                let a = if negative {
                    field.neg(g.coefs[e])
                } else {
                    g.coefs[e]
                };
                if !sums.add(&monomial, c, a) {
                    return Ok(false);
                }
            }
        }
    }
    let base = pairs.ij.len();
    for (j, f) in input.generators.iter().enumerate() {
        if poll.work(f.len() * width) {
            return Ok(false);
        }
        let c = &draws[(base + j) * width..(base + j + 1) * width];
        for e in 0..f.len() {
            if !sums.add(f.mono(e, w), c, f.coefs[e]) {
                return Ok(false);
            }
        }
    }
    let mut v = vec![L::Word::default(); width];
    while let Some(id) = sums.pop() {
        let at = id as usize;
        if !lanes.take(&mut sums.acc[at * width..(at + 1) * width], &mut v) {
            continue;
        }
        monomial.copy_from_slice(sums.table.key(id));
        let Some(u) = index.query(&monomial, poll) else {
            return Ok(false);
        };
        let g = &input.elements[u];
        if poll.work(g.len() * width) {
            return Ok(false);
        }
        lanes.negate(&mut v);
        multiplier.clear();
        poly::div_into(&monomial, g.mono(0, w), &mut multiplier);
        // The reducer is monic: its leading term cancels the sums at the
        // monomial, which `take` has cleared; its tail takes −v times each
        // term.
        for e in 1..g.len() {
            product(&multiplier, g.mono(e, w), &mut monomial).map_err(|()| u)?;
            if !sums.add(&monomial, &v, g.coefs[e]) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}
