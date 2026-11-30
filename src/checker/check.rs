//! The two verdicts: whether G is a Gröbner basis of ⟨F⟩, and whether G is
//! reduced. The driver here is the same over both fields. Each field's side
//! does the arithmetic: `gfp.rs` over GF(p), `q.rs` over Q.

use crate::checker::cheap::{self, Heights, Point};
use crate::checker::combined::Pairs;
use crate::checker::divisors::{Divisors, MASKS};
use crate::checker::field::Field;
use crate::checker::gf2x;
use crate::checker::gfp::Gfp;
use crate::checker::poll::Poll;
use crate::checker::poly::{self, Overflow};
use crate::checker::q::Q;
use crate::checker::random::{self, Generator, Seed, Stream};
use crate::checker::rational::Rationals;
use crate::checker::read::{self, Numbers, Ring, Steps, Summand};
use crate::checker::{Error, Flaw, Mode, Order, Part, Verdict};
use crate::terms::{Basis, Derivation, Instance};

/// How a check rules: in a mode, or at an error bound in (0, 1) with the
/// seed of its draws.
#[derive(Clone, Copy, Debug)]
pub enum Plan {
    Mode(Mode),
    Bounded { error: f64, seed: Seed },
}

/// The verdict, or None where the poll stopped the check.
pub fn check(
    instance: &Instance,
    basis: &Basis,
    derivation: &Derivation,
    order: &Order,
    plan: Plan,
    poll: &mut Poll,
) -> Result<Option<Verdict>, Error> {
    let ring = read::ring(instance, order)?;
    match ring.characteristic {
        0 => run::<Q>(instance, &ring, Rationals, basis, derivation, plan, poll),
        p => run::<Gfp>(
            instance,
            &ring,
            Field::new(p),
            basis,
            derivation,
            plan,
            poll,
        ),
    }
}

/// A stage's result: the first flaw or none, or None where the poll stopped
/// the check.
pub type Stage = Option<Result<(), Flaw>>;

/// A polynomial as a side reads it.
pub type Read<S> = <<S as Side>::Numbers as Numbers>::Poly;

// checker-q.14 design-checked -- the checks are one driver generic over the field's arithmetic (not measured)
/// The arithmetic of the checks over one field. The driver keeps the rest:
/// the order of the checks, the shape of the cofactor matrix, zero elements,
/// the pairs and their criteria, and divisibility.
pub trait Side: Sized {
    type Numbers: Numbers;

    /// The side for the generators and the elements of G as read, in the
    /// ring's order. A term is a unit of work for `poll`: over GF(p) a term
    /// of an element made monic, over Q a term of a polynomial whose units
    /// at a point it computes. Where it stops, the side means nothing.
    fn new(
        numbers: Self::Numbers,
        ring: &Ring,
        generators: Vec<Read<Self>>,
        elements: Vec<Read<Self>>,
        poll: &mut Poll,
    ) -> Self;

    fn numbers(&self) -> &Self::Numbers;

    /// How many elements G has.
    fn len(&self) -> usize;

    /// The monomials of element i, back to back, the leading one first; none
    /// where element i is zero.
    fn monos(&self, i: usize) -> &[u32];

    /// How many generators F has.
    fn generators(&self) -> usize;

    /// The monomials of generator j, back to back, the leading one first;
    /// none where generator j is zero.
    fn generator_monos(&self, j: usize) -> &[u32];

    // checker-stop-latency.12 design-checked -- the values of F and G at a point count a polynomial's units before it, over GF(p) a unit a term, over Q a unit a term, one per 8 of each coefficient's limbs, and its fraction's limbs, computed once per polynomial, not a point's values counted as one step or the units summed at every point (log 0059-1)
    /// The value at `point` of every generator into `generators` and of
    /// every element of G, as read, into `elements`; false where a
    /// denominator of one of them has no inverse modulo the point's modulus.
    /// A polynomial's terms are work for `poll`, counted before it is
    /// evaluated: a unit a term, over Q with one per 8 of a coefficient's
    /// limbs and its fraction's limbs. Where it stops, the answer means
    /// nothing.
    fn values(
        &self,
        point: &Point,
        generators: &mut Vec<u64>,
        elements: &mut Vec<u64>,
        poll: &mut Poll,
    ) -> bool;

    /// Whether element i is nonzero and scaled as the canonical basis text.
    fn scaled(&self, i: usize) -> bool;

    /// Whether generator j reduces to zero modulo G, or the element of G
    /// whose multiple in a reduction step passed `u32`. The sum's terms,
    /// its products over Q, and the divisor queries are work for `poll`;
    /// where it stops, the answer means nothing.
    fn generator(&mut self, j: usize, index: &mut Divisors, poll: &mut Poll)
    -> Result<bool, usize>;

    // checker-derivation.3 practice-checked: memoization -- a step is expanded once and kept, and every later step and the basis read it, not each element of G expanded down to the generators on its own (not measured)
    /// Expands the next step of a derivation, Σ ±q·r over `summands`, r a
    /// generator as read or an earlier step, and keeps it. The sum's terms,
    /// and over Q its products, are work for `poll`; where it stops, the
    /// step means nothing.
    fn step(&mut self, summands: &[Summand<Read<Self>>], poll: &mut Poll) -> Result<(), Overflow>;

    /// Whether element i of G, as read, is step k.
    fn is_step(&self, i: usize, k: usize) -> bool;

    /// What bounds the coefficients of F and G as read (`cheap::Heights`).
    fn heights(&self) -> Heights;

    /// Whether every generator and the S-polynomial of every pair of
    /// `pairs` reduce to zero modulo G, checked in random combinations drawn
    /// from `rng` (`combined::holds`) that pass a false identity with
    /// probability at most `error`, or the element whose multiple passed
    /// `u32`; None where the bound asks for more than the side takes, and
    /// the exact stages rule. Where `poll` stops, the answer means nothing.
    fn combined(
        &mut self,
        pairs: &Pairs,
        error: f64,
        rng: &mut Generator,
        index: &mut Divisors,
        poll: &mut Poll,
    ) -> Option<Result<bool, usize>>;

    /// Whether the S-polynomial of the nonzero elements i and j, whose leading
    /// monomials have the lcm `lcm`, reduces to zero modulo G, or the element
    /// of G whose multiple passed `u32` in it or in a reduction step. The
    /// sum's terms, its products over Q, and the divisor queries are work for
    /// `poll`; where it stops, the answer means nothing.
    fn spair(
        &mut self,
        i: usize,
        j: usize,
        lcm: &[u32],
        index: &mut Divisors,
        poll: &mut Poll,
    ) -> Result<bool, usize>;
}

/// The side for the generators of the instance and the elements of `basis`;
/// None where `poll` stopped the reading or the side's making.
pub fn side<S: Side>(
    instance: &Instance,
    ring: &Ring,
    numbers: S::Numbers,
    basis: &Basis,
    poll: &mut Poll,
) -> Result<Option<S>, Error> {
    let generators = read::generators(instance, ring, &numbers, poll)?;
    if poll.stopped() {
        return Ok(None);
    }
    let elements = read::basis(basis, ring, &numbers, poll)?;
    if poll.stopped() {
        return Ok(None);
    }
    let side = S::new(numbers, ring, generators, elements, poll);
    if poll.stopped() {
        return Ok(None);
    }
    Ok(Some(side))
}

fn run<S: Side>(
    instance: &Instance,
    ring: &Ring,
    numbers: S::Numbers,
    basis: &Basis,
    derivation: &Derivation,
    plan: Plan,
    poll: &mut Poll,
) -> Result<Option<Verdict>, Error> {
    let Some(mut side) = side::<S>(instance, ring, numbers, basis, poll)? else {
        return Ok(None);
    };
    let mut index = Divisors::new(ring.w, (0..side.len()).map(|i| side.monos(i)));
    let Some(reduced) = reduced(&side, &mut index, ring.w, poll) else {
        return Ok(None);
    };
    let stage = match plan {
        Plan::Mode(mode) => groebner(&mut side, &mut index, ring, derivation, mode, poll)?,
        Plan::Bounded { error, seed } => {
            bounded(&mut side, &mut index, ring, derivation, error, seed, poll)?
        }
    };
    let Some(groebner) = stage else {
        return Ok(None);
    };
    // A poll that answered true in the last step stops the check too.
    if poll.stopped() {
        return Ok(None);
    }
    Ok(Some(Verdict { groebner, reduced }))
}

fn reduced<S: Side>(side: &S, index: &mut Divisors, w: usize, poll: &mut Poll) -> Stage {
    for i in 0..side.len() {
        if poll.step() {
            return None;
        }
        // checker-gfp.18 design-checked -- a zero element of G is left out of the Gröbner checks and fails the reduced verdict (not measured)
        if !side.scaled(i) {
            return Some(Err(Flaw::Scale(i)));
        }
        let monos = side.monos(i);
        // checker-stop-latency.7 design-checked -- a divisor query the memo does not answer counts 1 + n/32 units before its scan, n the divmasks of the index, the chain criterion 1 + n/32 a pair, the memo's growth a unit per monomial it moves, a block of 4096 at a time, and an answer from the memo nothing, not a unit per query or the growth counted at once (log 0059-1)
        if poll.work(1 + index.masks.len() / MASKS) {
            return None;
        }
        if let Some(by) = index.divisor_other(&monos[..w], i) {
            return Some(Err(Flaw::Divisible { element: i, by }));
        }
        for m in monos[w..].chunks_exact(w) {
            if let Some(by) = index.query(m, poll) {
                return Some(Err(Flaw::Divisible { element: i, by }));
            }
            if poll.stopped() {
                return None;
            }
        }
    }
    Some(Ok(()))
}

// checker-gfp.16 design-checked -- the Gröbner checks run generators, cofactor rows, S-pairs, and the first flaw ends the check (not measured)
fn groebner<S: Side>(
    side: &mut S,
    index: &mut Divisors,
    ring: &Ring,
    derivation: &Derivation,
    mode: Mode,
    poll: &mut Poll,
) -> Result<Stage, Error> {
    groebner_with(side, index, poll, |side, poll| match mode {
        Mode::Exact => rows(side, ring, derivation, poll),
    })
}

/// The Gröbner checks in their order, the rows stage `rows`: the
/// generators, the derivation, and the pairs, the first flaw ending them.
fn groebner_with<S: Side>(
    side: &mut S,
    index: &mut Divisors,
    poll: &mut Poll,
    rows: impl FnOnce(&mut S, &mut Poll) -> Result<Stage, Error>,
) -> Result<Stage, Error> {
    // ⟨F⟩ ⊆ ⟨G⟩: every generator reduces to zero modulo G.
    for j in 0..side.generators() {
        if poll.step() {
            return Ok(None);
        }
        let zero = side.generator(j, index, poll).map_err(overflow)?;
        if poll.stopped() {
            return Ok(None);
        }
        if !zero {
            return Ok(Some(Err(Flaw::Generator(j))));
        }
    }

    // ⟨G⟩ ⊆ ⟨F⟩: every nonzero element of G is a step of the derivation.
    match rows(side, poll)? {
        Some(Ok(())) => {}
        stage @ (Some(Err(_)) | None) => return Ok(stage),
    }

    pairs(side, index, poll)
}

/// The most random combinations the Gröbner direction takes; past it the
/// exact stages run, whose bound is 0.
const MOST_LANES: usize = 256;

/// The random combinations whose failures together stay within `error`:
/// each fails with probability at most 1/p, and p^−L ≤ error where L is the
/// bits of 1/error over the bits of p rounded down, rounded up. None where
/// more than `MOST_LANES` would do, as where `error` is 0, which halving
/// the least float above 0 gives.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "the count is positive and at most MOST_LANES where it is taken"
)]
pub fn lanes(error: f64, p: u64) -> Option<usize> {
    debug_assert!((0.0..1.0).contains(&error), "an error bound in [0, 1)");
    debug_assert!(p >= 2, "a prime");
    let bits = -error.log2();
    let lanes = (bits / f64::from(p.ilog2())).ceil().max(1.0);
    (lanes <= MOST_LANES as f64).then_some(lanes as usize)
}

// checker-bounded.5 design-checked -- at an error bound the Gröbner direction runs in random combinations first, and where one does not reduce to zero the exact stages run to name the flaw, so that the verdict is the exact one save with the probability the bound allows, not a flaw named by the combinations (not measured)
// checker-bounded.11 design-checked -- the bound is split in halves, one for the combinations and one for the points, so that the two stages together keep it, not a split by the stages' sizes (not measured)
/// The Gröbner direction at the error bound `error`, its draws from `seed`:
/// the generators and the S-pairs in random combinations
/// (`Side::combined`) at `error`/2, then the derivation at points
/// (`derivation_bounded`) at `error`/2, or the rows stage exactly where the
/// points do not suffice. Where a combination does not reduce to zero, the
/// stages of `Mode::Exact` name the flaw, the derivation still read at
/// points (`groebner_with`).
fn bounded<S: Side>(
    side: &mut S,
    index: &mut Divisors,
    ring: &Ring,
    derivation: &Derivation,
    error: f64,
    seed: Seed,
    poll: &mut Poll,
) -> Result<Stage, Error> {
    let half = error / 2.0;
    let Some(pairs) = surviving(index, poll)? else {
        return Ok(None);
    };
    let mut draws = random::generator(seed, Stream::Combinations);
    match side.combined(&pairs, half, &mut draws, index, poll) {
        Some(Ok(true)) => {
            if poll.stopped() {
                return Ok(None);
            }
            return derivation_bounded(side, ring, derivation, half, seed, poll);
        }
        Some(Err(u)) => return Err(overflow(u)),
        Some(Ok(false)) | None => {
            if poll.stopped() {
                return Ok(None);
            }
        }
    }
    groebner_with(side, index, poll, |side, poll| {
        derivation_bounded(side, ring, derivation, half, seed, poll)
    })
}

/// The rows stage at the error bound `error`, its draws from `seed`: the
/// derivation at points, over GF(2) points of GF(2^64) (`gf2x::steps`),
/// over GF(p) points of GF(p) (`cheap::steps`), over Q points modulo primes
/// of their own (`cheap::steps_q`); exactly where the points do not
/// suffice.
fn derivation_bounded<S: Side>(
    side: &mut S,
    ring: &Ring,
    derivation: &Derivation,
    error: f64,
    seed: Seed,
    poll: &mut Poll,
) -> Result<Stage, Error> {
    let at_points = match ring.characteristic {
        0 => cheap::steps_q(side, ring, derivation, error, seed, poll)?,
        2 => gf2x::steps(side, ring, derivation, error, seed, poll)?,
        _ => cheap::steps(side, ring, derivation, error, seed, poll)?,
    };
    match at_points {
        cheap::Steps::Stage(stage) => Ok(stage),
        cheap::Steps::Exact => rows(side, ring, derivation, poll),
    }
}

/// The rows stage: each step expanded, and every nonzero element of G the
/// step the derivation names for it, or the first flaw. A derivation that
/// names no step for each element is `Shape`.
fn rows<S: Side>(
    side: &mut S,
    ring: &Ring,
    derivation: &Derivation,
    poll: &mut Poll,
) -> Result<Stage, Error> {
    let mut steps = Steps::<S::Numbers>::new(derivation, ring, side.generators())?;
    let mut summands = Vec::new();
    while let Some((at, k)) = steps.next(ring, side.numbers(), &mut summands, poll)? {
        if poll.stopped() || poll.step() {
            return Ok(None);
        }
        side.step(&summands[..k], poll)
            .map_err(|_| Error::Overflow {
                part: Part::Derivation,
                at,
            })?;
        if poll.stopped() {
            return Ok(None);
        }
    }
    let basis = steps.basis()?;
    if basis.len() != side.len() {
        return Ok(Some(Err(Flaw::Shape)));
    }
    for (i, &k) in basis.iter().enumerate() {
        if poll.step() {
            return Ok(None);
        }
        // A zero element is left out of the Gröbner checks (checker-gfp.18).
        if !side.monos(i).is_empty() && !side.is_step(i, k) {
            return Ok(Some(Err(Flaw::Cofactors(i))));
        }
    }
    Ok(Some(Ok(())))
}

// checker-gfp.9 cited-checked: buchberger-2006 Lemma 5.13, via buchberger-1985 Theorem 6.2 -- a basis is a Gröbner basis exactly when the S-polynomials of all pairs reduce to zero
/// G is a Gröbner basis: every S-polynomial the criteria do not excuse
/// reduces to zero.
fn pairs<S: Side>(side: &mut S, index: &mut Divisors, poll: &mut Poll) -> Result<Stage, Error> {
    let live = index.elements.clone();
    let mut lcm = Vec::new();
    // checker-gfp.24 design-checked -- the pairs are visited in the order of their positions in G, i then j (not measured)
    for a in 0..live.len() {
        for b in a + 1..live.len() {
            if poll.step() {
                return Ok(None);
            }
            match excused(index, a, b, &mut lcm, poll)? {
                None => return Ok(None),
                Some(true) => continue,
                Some(false) => {}
            }
            let (i, j) = (live[a], live[b]);
            let zero = side.spair(i, j, &lcm, index, poll).map_err(overflow)?;
            if poll.stopped() {
                return Ok(None);
            }
            if !zero {
                return Ok(Some(Err(Flaw::SPair(i, j))));
            }
        }
    }
    Ok(Some(Ok(())))
}

/// Whether the criteria excuse the pair of entries a < b of the index,
/// with the lcm of their leading monomials into `lcm`; None where `poll`
/// stopped.
fn excused(
    index: &Divisors,
    a: usize,
    b: usize,
    lcm: &mut Vec<u32>,
    poll: &mut Poll,
) -> Result<Option<bool>, Error> {
    let (lt_a, lt_b) = (index.lt(a), index.lt(b));
    // checker-gfp.10 cited-checked: buchberger-2006 Lemma 5.11, via buchberger-1985 Lemma 6.4 -- when the lcm of the leading power products is their product, the S-polynomial reduces to zero
    if index.masks[a] & index.masks[b] == 0 && poly::coprime(lt_a, lt_b) {
        return Ok(Some(true));
    }
    lcm.clear();
    poly::lcm_into(lt_a, lt_b, lcm).map_err(|_| Error::Overflow {
        part: Part::Basis,
        at: index.elements[b] + 1,
    })?;
    // checker-stop-latency.7 design-checked -- a divisor query the memo does not answer counts 1 + n/32 units before its scan, n the divmasks of the index, the chain criterion 1 + n/32 a pair, the memo's growth a unit per monomial it moves, a block of 4096 at a time, and an answer from the memo nothing, not a unit per query or the growth counted at once (log 0059-1)
    if poll.work(1 + index.masks.len() / MASKS) {
        return Ok(None);
    }
    Ok(Some(index.chain(a, b, lcm)))
}

/// The pairs the criteria do not excuse, in the order `pairs` visits
/// them, with their lcms; None where `poll` stopped. An lcm past `u32` is
/// the error, whatever pair comes before it.
fn surviving(index: &Divisors, poll: &mut Poll) -> Result<Option<Pairs>, Error> {
    let live = &index.elements;
    let mut out = Pairs {
        ij: Vec::new(),
        lcms: Vec::new(),
    };
    let mut lcm = Vec::new();
    for a in 0..live.len() {
        for b in a + 1..live.len() {
            if poll.step() {
                return Ok(None);
            }
            match excused(index, a, b, &mut lcm, poll)? {
                None => return Ok(None),
                Some(true) => {}
                Some(false) => {
                    out.ij.push((live[a], live[b]));
                    out.lcms.extend_from_slice(&lcm);
                }
            }
        }
    }
    Ok(Some(out))
}

// checker-orders.12 cited-checked: bigatti-2025 §1.1, Remark 1.5 -- term orders that are not degree compatible behave unorthodoxly: under Lex xy >_Lex z^n for every n, so infinitely many terms of higher degree lie below xy
/// A multiple of element u of G past `u32`, in a reduction step or an
/// S-polynomial. In an order that is not degree compatible a tail term can
/// have a larger degree than its leading term.
fn overflow(u: usize) -> Error {
    Error::Overflow {
        part: Part::Basis,
        at: u + 1,
    }
}
