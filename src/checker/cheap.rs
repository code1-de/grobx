//! The steps form of a derivation checked at random points at an error
//! bound (`OBJECTIVES.md`, _Checker_; `certify`): the points, their draws,
//! and the bound on how many it takes.

use std::cell::Cell;

use rand_core::Rng;

use crate::checker::check::{Side, Stage};
use crate::checker::field::{self, DIGITS, Field};
use crate::checker::gfp::INVERSE;
use crate::checker::poll::Poll;
use crate::checker::random::{self, Generator, Seed, Stream};
use crate::checker::read::{Numbers, Ref, Ring, Steps as StepReader};
use crate::checker::{Error, Flaw, Part};
use crate::terms::Derivation;

/// The largest exponent a power table holds.
const TABLE: u32 = 1024;

/// A point: its modulus, its coordinates, and the values of F and G at it.
pub struct Point {
    pub field: Field,
    coords: Vec<u64>,
    /// Per variable the powers a⁰, a¹, …, a^E of its coordinate, back to back.
    powers: Vec<u64>,
    /// E + 1.
    stride: usize,
    /// The value of each generator.
    f: Vec<u64>,
    /// The value of each element of G as read.
    g: Vec<u64>,
}

impl Point {
    /// The value of the monomial m.
    #[inline]
    pub fn mono(&self, m: &[u32]) -> u64 {
        let mut value = None;
        for (v, &e) in m[1..].iter().enumerate() {
            if e == 0 {
                continue;
            }
            let power = if (e as usize) < self.stride {
                self.powers[v * self.stride + e as usize]
            } else {
                self.field.pow(self.coords[v], u64::from(e))
            };
            value = Some(match value {
                None => power,
                Some(x) => self.field.mul(x, power),
            });
        }
        value.unwrap_or(1)
    }

    /// c times the value of the monomial whose variable factors are
    /// `factors`, each a variable and its exponent.
    #[inline]
    fn term(&self, c: u64, factors: &[(usize, u32)]) -> u64 {
        let mut value = c;
        for &(v, e) in factors {
            let power = if (e as usize) < self.stride {
                self.powers[v * self.stride + e as usize]
            } else {
                self.field.pow(self.coords[v], u64::from(e))
            };
            value = self.field.mul(value, power);
        }
        value
    }

    /// The value of a polynomial given as its monomials, back to back, and
    /// its coefficients reduced modulo the point's modulus.
    pub fn value(&self, monos: &[u32], coefs: impl Iterator<Item = u64>) -> u64 {
        let w = self.coords.len() + 1;
        let mut acc = 0;
        for (m, c) in monos.chunks_exact(w).zip(coefs) {
            acc = self.field.add(acc, self.field.mul(c, self.mono(m)));
        }
        acc
    }
}

// checker-cheap.14 practice-checked: rejection sampling -- a residue is drawn by rejection, a draw below 2^64 mod m drawn again, not taken mod m at once
/// A residue in [0, m), every one equally likely.
pub fn uniform(rng: &mut Generator, m: u64) -> u64 {
    debug_assert!(m > 0, "m > 0");
    let r = m.wrapping_neg() % m;
    loop {
        let x = rng.next_u64();
        if x >= r {
            return x % m;
        }
    }
}

/// The lower end of the range of the bounded mode's primes over Q, 2^61.
pub const LEAST_WIDE: u64 = 1 << 61;

// checker-bounded.14 design-checked -- the bounded mode's points over Q have primes uniform in [2^61, 2^62), tested by `field::is_prime`, so that a prime that divides a nonzero numerator falls among far more primes, not primes in [2^31, 2^32) tested by trial division (not measured)
/// A prime drawn uniformly from those in [2^61, 2^62).
pub fn wide_prime(rng: &mut Generator) -> u64 {
    loop {
        // The draw's top 61 bits, an offset below `LEAST_WIDE`.
        let x = LEAST_WIDE + (rng.next_u64() >> (u64::BITS - LEAST_WIDE.trailing_zeros()));
        if field::is_prime(x) {
            return x;
        }
    }
}

// checker-bounded.16 design-checked -- the primes in [2^61, 2^62) are counted as 3.8·10^16, below the 5.4·10^16 that the tables of π(2^n) give for π(2^62) − π(2^61), not the count itself, which no source in lit/ states (not measured)
/// A lower bound on the primes in [2^61, 2^62).
pub const WIDE_PRIMES: f64 = 3.8e16;

/// The points of the steps form, drawn from the seed a batch at a time. The
/// points of the batches, one after the other, are the points one batch of
/// them all holds: the generator runs on from batch to batch. Over Q each
/// point has a prime of its own in [2^61, 2^62) (`wide_prime`).
struct Draws {
    rng: Generator,
    characteristic: u64,
    /// The number of variables.
    n: usize,
    /// The power table's stride, E + 1.
    stride: usize,
}

impl Draws {
    /// The draws from `seed`. A term of F and G is a unit of work for
    /// `poll`; where it stops, the draws mean nothing.
    fn new<S: Side>(side: &S, ring: &Ring, seed: Seed, poll: &mut Poll) -> Draws {
        // checker-cheap.10 design-checked -- each point keeps a table of its coordinates' powers up to the largest exponent in F and G, at most 1024, not square-and-multiply for every factor (not measured)
        let largest = (0..side.generators())
            .map(|j| side.generator_monos(j))
            .chain((0..side.len()).map(|i| side.monos(i)))
            .take_while(|monos| !poll.work(monos.len() / ring.w))
            .flat_map(|monos| monos.chunks_exact(ring.w))
            .flat_map(|m| m[1..].iter().copied())
            .max()
            .unwrap_or(0)
            .min(TABLE);
        Draws {
            rng: random::generator(seed, Stream::Points),
            characteristic: ring.characteristic,
            n: ring.w - 1,
            stride: largest as usize + 1,
        }
    }

    /// The next `count` points, in order, each with the values of F and G
    /// at it; None where `poll`, asked once per draw, a point drawn again
    /// included, stops.
    fn next<S: Side>(&mut self, side: &S, count: usize, poll: &mut Poll) -> Option<Vec<Point>> {
        let mut points = Vec::with_capacity(count);
        while points.len() < count {
            if poll.step() {
                return None;
            }
            // checker-cheap.5 cited-checked: parisse-2013 §2 _Probabilistic checking algorithm_ -- the check runs modulo several primes and stops once the inverse of their product is below a fixed ε
            let field = match self.characteristic {
                0 => Field::new(wide_prime(&mut self.rng)),
                p => Field::new(p),
            };
            let coords: Vec<u64> = (0..self.n)
                .map(|_| uniform(&mut self.rng, field.modulus()))
                .collect();
            let mut powers = Vec::with_capacity(self.n * self.stride);
            for &a in &coords {
                let mut x = 1;
                for _ in 0..self.stride {
                    powers.push(x);
                    x = field.mul(x, a);
                }
            }
            let mut point = Point {
                field,
                coords,
                powers,
                stride: self.stride,
                f: Vec::new(),
                g: Vec::new(),
            };
            let (mut f, mut g) = (Vec::new(), Vec::new());
            // checker-cheap.7 practice-checked: discarding bad primes -- a point whose prime divides a denominator of F or G is drawn again, prime and coordinates, not every row checked exactly
            let defined = side.values(&point, &mut f, &mut g, poll);
            if poll.stopped() {
                return None;
            }
            if defined {
                point.f = f;
                point.g = g;
                points.push(point);
            }
        }
        Some(points)
    }
}

// checker-cheap.9 design-checked -- a row's entries are evaluated at the points as they are read, not read into polynomials and evaluated (not measured)
// checker-stop-latency.9 design-checked -- the `Numbers` functions take the poll as a parameter, not a poll held in `Eval` behind a `RefCell` or a `Numbers` wrapper that holds the poll for the exact reading (not measured)
/// The numbers a step's summands are read with at points: each term's value
/// at the points is added to its summand's as the term is read. Once the
/// check's poll has stopped, no term is evaluated.
struct Eval<'a> {
    points: &'a [Point],
    /// Over GF(p) the field every point shares; None over Q, where every
    /// point has a modulus of its own.
    gfp: Option<Field>,
    /// The residues of the last term, kept for the next.
    spare: Cell<Vec<u64>>,
    /// The variable factors of the last term, kept for the next.
    factors: Cell<Vec<(usize, u32)>>,
}

/// A term's coefficient while the term is read.
struct Coef {
    /// Its residue modulo each modulus: over GF(p) one, over Q one per point.
    res: Vec<u64>,
    /// Over Q: a factor was the integer 0.
    zero: bool,
    /// Over Q: a denominator read before any factor 0 is 0 modulo a
    /// point's prime.
    vanished: bool,
    /// The decimal digits of its numerators and of its denominators, which
    /// bound their bits.
    num_digits: u64,
    den_digits: u64,
}

/// An entry of a row as read.
#[derive(Default)]
pub struct Entry {
    /// Its value at each point; empty while no term has been added.
    values: Vec<u64>,
    /// The largest degree of its nonzero terms.
    degree: Option<u32>,
    /// Over Q: a denominator of a term, read before any factor 0 of it, is
    /// 0 modulo a point's prime.
    vanished: bool,
    /// The most digits of a nonzero term's numerators, the nonzero terms,
    /// and the digits of every nonzero term's denominator (`Height`).
    height: Height,
}

/// What bounds a polynomial's coefficients as read: the most decimal
/// digits of a nonzero term's numerators, the nonzero terms, and the
/// digits of every nonzero term's denominator. The polynomial's 1-norm is below
/// terms·10^`num_digits`, and the product of its denominators below
/// 10^`den_digits`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Height {
    pub num_digits: u64,
    pub terms: u64,
    pub den_digits: u64,
}

// checker-points-abort.7 design-checked -- the poll is asked as a row's terms are evaluated at the points, a term at a point a unit, and 19 digits of a numerator, and over Q of a denominator, a unit at each point over Q and once for the batch over GF(p), not once per row alone (log 0047-2)
impl Numbers for Eval<'_> {
    type Term = Coef;
    type Terms = Entry;
    type Poly = Entry;

    fn one(&self) -> Coef {
        let mut res = self.spare.take();
        res.clear();
        let len = match self.gfp {
            Some(_) => 1,
            None => self.points.len(),
        };
        res.resize(len, 1);
        Coef {
            res,
            zero: false,
            vanished: false,
            num_digits: 0,
            den_digits: 0,
        }
    }

    fn times(&self, c: &mut Coef, digits: &[u8], poll: &mut Poll) {
        c.num_digits += digits.len() as u64;
        if self.gfp.is_none() && digits.iter().all(|&b| b == b'0') {
            c.zero = true;
        }
        if c.zero || poll.work(c.res.len() * digits.len().div_ceil(DIGITS)) {
            return;
        }
        match self.gfp {
            Some(field) => c.res[0] = field.mul(c.res[0], field.decimal(digits)),
            None => {
                for (r, point) in c.res.iter_mut().zip(self.points) {
                    *r = point.field.mul(*r, point.field.decimal(digits));
                }
            }
        }
    }

    fn over(&self, c: &mut Coef, digits: &[u8], poll: &mut Poll) -> Option<()> {
        c.den_digits += digits.len() as u64;
        if let Some(field) = self.gfp {
            if poll.work(INVERSE) {
                return Some(());
            }
            let inverse = field.inv(field.decimal(digits))?;
            c.res[0] = field.mul(c.res[0], inverse);
            return Some(());
        }
        // checker-cheap.17 design-checked -- over Q a denominator that is the integer 0 is refused as it is read, not marked and refused when the row is read again (not measured)
        if digits.iter().all(|&b| b == b'0') {
            return None;
        }
        if c.zero || poll.work(c.res.len() * (digits.len().div_ceil(DIGITS) + INVERSE)) {
            return Some(());
        }
        for (r, point) in c.res.iter_mut().zip(self.points) {
            match point.field.inv(point.field.decimal(digits)) {
                Some(inverse) => *r = point.field.mul(*r, inverse),
                None => c.vanished = true,
            }
        }
        Some(())
    }

    fn push(&self, entry: &mut Entry, m: &[u32], c: Coef, negative: bool, poll: &mut Poll) {
        let Coef {
            res,
            zero,
            vanished,
            num_digits,
            den_digits,
        } = c;
        // Over GF(p) a residue of 0 is a zero coefficient.
        let zero = zero || self.gfp.is_some() && res[0] == 0;
        if vanished {
            entry.vanished = true;
        } else if !zero && !entry.vanished && !poll.work(self.points.len()) {
            entry.degree = entry.degree.max(Some(m[0]));
            entry.height.num_digits = entry.height.num_digits.max(num_digits);
            entry.height.terms += 1;
            entry.height.den_digits += den_digits;
            if entry.values.is_empty() {
                entry.values.resize(self.points.len(), 0);
            }
            let mut factors = self.factors.take();
            factors.clear();
            factors.extend(
                m[1..]
                    .iter()
                    .enumerate()
                    .filter(|&(_, &e)| e > 0)
                    .map(|(v, &e)| (v, e)),
            );
            for (t, (point, value)) in self.points.iter().zip(&mut entry.values).enumerate() {
                let field = point.field;
                let c = match self.gfp {
                    Some(_) => res[0],
                    None => res[t],
                };
                let x = point.term(c, &factors);
                *value = field.add(*value, if negative { field.neg(x) } else { x });
            }
            self.factors.set(factors);
        }
        self.spare.set(res);
    }

    fn finish(&self, entry: &mut Entry, _: &Ring, out: &mut Entry, _: &mut Poll) {
        if entry.values.is_empty() {
            entry.values.resize(self.points.len(), 0);
        }
        std::mem::swap(entry, out);
        entry.values.clear();
        entry.degree = None;
        entry.vanished = false;
        entry.height = Height::default();
    }
}

/// The largest degree of a term of the polynomial whose monomials, `w`
/// words each, are `monos`; None where it has no term.
fn degree(monos: &[u32], w: usize) -> Option<u32> {
    debug_assert!(
        w > 0 && monos.len().is_multiple_of(w),
        "whole monomials of w words"
    );
    monos.chunks_exact(w).map(|m| m[0]).max()
}

/// What the steps form at points rules: the stage, or that the bound needs
/// the exact check, where a step's degree reaches the size of the points'
/// field or more points than `MOST` would do.
pub enum Steps {
    Stage(Stage),
    Exact,
}

/// The most points the steps form takes at an error bound; past it the
/// exact check runs.
const MOST: usize = 256;

/// The arithmetic of the field the points lie in, on its values as `u64`.
pub trait Arith {
    fn add(&self, a: u64, b: u64) -> u64;
    fn mul(&self, a: u64, b: u64) -> u64;
}

impl Arith for Field {
    fn add(&self, a: u64, b: u64) -> u64 {
        Field::add(*self, a, b)
    }

    fn mul(&self, a: u64, b: u64) -> u64 {
        Field::mul(*self, a, b)
    }
}

/// A multiplier as a reading at points gives it: its value at each point,
/// its largest degree of a nonzero term, whether a denominator of it
/// vanished at a point, over Q, and what bounds its coefficients, over Q.
pub trait Valued {
    fn values(&self) -> &[u64];
    fn degree(&self) -> Option<u32>;
    fn vanished(&self) -> bool {
        false
    }
    fn height(&self) -> Height {
        Height::default()
    }
}

impl Valued for Entry {
    fn values(&self) -> &[u64] {
        &self.values
    }

    fn degree(&self) -> Option<u32> {
        self.degree
    }

    fn vanished(&self) -> bool {
        self.vanished
    }

    fn height(&self) -> Height {
        self.height
    }
}

/// log2 of 10, rounded up: a decimal digit's bits.
const DIGIT_BITS: f64 = 3.322;

/// What bounds the coefficients of F and G over Q: per generator and per
/// element of G as read, log2 of a bound on its largest coefficient's
/// absolute value, and the bits of all their denominators together. Over
/// GF(p) every bound is 0.
pub struct Heights {
    pub generators: Vec<f64>,
    pub elements: Vec<f64>,
    pub den_bits: f64,
}

/// The steps at the points of one evaluation: the stage, the largest
/// degree bound d of an element and its step, log2 of a bound on the
/// numerator of any nonzero coefficient of an element less its step, and
/// whether a denominator vanished at a point, so that the point is drawn
/// again.
pub struct Evaluated {
    pub stage: Stage,
    pub degree: u64,
    pub bits: f64,
    pub vanished: bool,
}

impl Evaluated {
    /// The evaluation `poll` stopped.
    pub fn stopped() -> Evaluated {
        Evaluated {
            stage: None,
            degree: 0,
            bits: 0.0,
            vanished: false,
        }
    }
}

// where |I| ≥ c·deg(Q), a Q not identical to zero has at most c^-1·|I|^n zeros in I × … × I (schwartz-1980 Corollary 1)
/// The points at which a false identity passes all with probability at
/// most `error` where it passes each with at most `fail`: the least k with
/// fail^k ≤ `error`; None where `fail` is not below 1 or more than `MOST`
/// would do.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "k is a positive count at most MOST where it is taken"
)]
pub fn needed(error: f64, fail: f64) -> Option<usize> {
    // A point's bits, rounded down by a margin past f64's error.
    let per = -fail.log2() - 1e-9;
    if per.is_nan() || per <= 0.0 {
        return None;
    }
    let k = (-error.log2() / per).ceil().max(1.0);
    (k <= MOST as f64).then_some(k as usize)
}

/// A point's chance of passing a false identity in a field of 2^`bits`
/// elements, d its degree bound: d/2^bits.
#[allow(
    clippy::cast_precision_loss,
    reason = "f64 holds d closely enough for the bound, a chance well below 1 where it is taken"
)]
pub fn in_field(bits: f64, d: u64) -> f64 {
    (d.max(1) as f64) / bits.exp2()
}

/// The steps form at points drawn by `evaluate`, to the error bound
/// `error`: `evaluate(k)` draws k points past those drawn before and
/// evaluates the steps at them (`Evaluated`), and `fail(d, b)` is a point's
/// chance of passing a false identity of degree bound d whose nonzero
/// coefficients have numerators of at most b bits. The first count is for
/// `first`, the bounds most steps keep; where the bounds read leave the
/// chance of the points drawn above `error`, more are drawn. A flaw at a
/// point is the stage whatever the bound.
pub fn adaptive(
    error: f64,
    first: (u64, f64),
    fail: impl Fn(u64, f64) -> f64,
    mut evaluate: impl FnMut(usize) -> Result<Evaluated, Error>,
) -> Result<Steps, Error> {
    let Some(mut want) = needed(error, fail(first.0, first.1)) else {
        return Ok(Steps::Exact);
    };
    let mut have = 0;
    loop {
        let evaluated = evaluate(want - have)?;
        match evaluated.stage {
            Some(Ok(())) => {}
            other @ (Some(Err(_)) | None) => return Ok(Steps::Stage(other)),
        }
        have = want;
        let Some(need) = needed(error, fail(evaluated.degree, evaluated.bits)) else {
            return Ok(Steps::Exact);
        };
        if need <= have {
            return Ok(Steps::Stage(Some(Ok(()))));
        }
        want = need;
    }
}

/// The largest degree of F and G.
pub fn largest<S: Side>(side: &S, w: usize) -> u32 {
    (0..side.generators())
        .filter_map(|j| degree(side.generator_monos(j), w))
        .chain((0..side.len()).filter_map(|i| degree(side.monos(i), w)))
        .max()
        .unwrap_or(0)
}

// checker-bounded.10 cited-checked: schwartz-1980 §1 -- a purported polynomial identity is tested at points chosen at random, as simplification by direct expansion is hopeless
/// The rows stage for a derivation in the steps form at an error bound
/// over GF(p): every step evaluated at random points of GF(p) drawn from
/// `seed`, and every nonzero element of G equal to its step at each point,
/// or the first flaw (`adaptive`, `at_steps`). `Steps::Exact` where the
/// degree bound reaches p or asks for more than `MOST` points. A step's
/// degree past `u32` is the `Error::Overflow` the exact check reports. Each
/// summand's value at a point is a unit of work for `poll` beside the
/// reading's; where it stops, the stage is None.
#[allow(
    clippy::cast_precision_loss,
    reason = "f64 holds p closely enough for its logarithm, which `needed` rounds down"
)]
pub fn steps<S: Side>(
    side: &mut S,
    ring: &Ring,
    derivation: &Derivation,
    error: f64,
    seed: Seed,
    poll: &mut Poll,
) -> Result<Steps, Error> {
    let p = ring.characteristic;
    debug_assert!(p != 0, "the steps form at points over GF(p)");
    let mut draws = Draws::new(side, ring, seed, poll);
    if poll.stopped() {
        return Ok(Steps::Stage(None));
    }
    let field = Field::new(p);
    let degree = largest(side, ring.w);
    let bits = (p as f64).log2();
    let heights = side.heights();
    let first = (2 * u64::from(degree), 0.0);
    let fail = |d: u64, _: f64| in_field(bits, d);
    adaptive(error, first, fail, |count| {
        let Some(points) = draws.next(side, count, poll) else {
            return Ok(Evaluated::stopped());
        };
        let eval = Eval {
            points: &points,
            gfp: Some(field),
            spare: Cell::default(),
            factors: Cell::default(),
        };
        let generators = |j: usize, t: usize| points[t].f[j];
        let elements = |i: usize, out: &mut Vec<u64>| {
            out.clear();
            out.extend(points.iter().map(|point| point.g[i]));
        };
        at_steps(
            side,
            ring,
            derivation,
            &eval,
            &field,
            (points.len(), &heights),
            generators,
            elements,
            poll,
        )
    })
}

/// A point's chance over Q of passing a false identity of degree bound d
/// whose nonzero coefficients have numerators of at most b bits: d/2^61
/// at its coordinates, and the share of the primes in [2^61, 2^62) that
/// divide a numerator, b/61 of them at most, among those left once the
/// primes that divide a denominator, b/61 at most too, are drawn again.
#[allow(
    clippy::cast_precision_loss,
    reason = "f64 holds d closely enough for the bound, a chance well below 1 where it is taken"
)]
fn over_q(d: u64, b: f64) -> f64 {
    let bits = f64::from(LEAST_WIDE.trailing_zeros());
    let share = b / bits;
    in_field(bits, d) + share / (WIDE_PRIMES - share)
}

// checker-bounded.17 design-checked -- over Q each point of the steps form is a pass over the text of its own, its prime's residues the reading's, and a point at which a denominator vanishes is drawn again, not the points of a batch read in one pass, which shares no arithmetic over their primes (not measured)
/// The rows stage for a derivation in the steps form at an error bound
/// over Q, as `steps` over GF(p): each point has a prime of its own,
/// uniform in [2^61, 2^62), and coordinates uniform modulo it, and passes
/// a false identity with at most the chance `over_q` gives. A point whose
/// prime divides a denominator of F, of G, or of the text is drawn again.
pub fn steps_q<S: Side>(
    side: &mut S,
    ring: &Ring,
    derivation: &Derivation,
    error: f64,
    seed: Seed,
    poll: &mut Poll,
) -> Result<Steps, Error> {
    debug_assert_eq!(ring.characteristic, 0, "the steps form at points over Q");
    let mut draws = Draws::new(side, ring, seed, poll);
    if poll.stopped() {
        return Ok(Steps::Stage(None));
    }
    let heights = side.heights();
    let largest_bits = heights
        .generators
        .iter()
        .chain(&heights.elements)
        .fold(0f64, |a, &b| a.max(b));
    let first = (
        2 * u64::from(largest(side, ring.w)),
        2.0 * largest_bits + heights.den_bits,
    );
    adaptive(error, first, over_q, |count| {
        let (mut degree, mut bits) = (0, 0f64);
        let mut done = 0;
        while done < count {
            let Some(mut points) = draws.next(side, 1, poll) else {
                return Ok(Evaluated::stopped());
            };
            #[allow(
                clippy::expect_used,
                reason = "draws.next returns as many points as asked, one here"
            )]
            let point = points.pop().expect("one point drawn");
            let field = point.field;
            let at = std::slice::from_ref(&point);
            let eval = Eval {
                points: at,
                gfp: None,
                spare: Cell::default(),
                factors: Cell::default(),
            };
            let generators = |j: usize, _: usize| point.f[j];
            let elements = |i: usize, out: &mut Vec<u64>| {
                out.clear();
                out.push(point.g[i]);
            };
            let evaluated = at_steps(
                side,
                ring,
                derivation,
                &eval,
                &field,
                (1, &heights),
                generators,
                elements,
                poll,
            )?;
            if evaluated.vanished {
                continue;
            }
            match evaluated.stage {
                Some(Ok(())) => {}
                Some(Err(_)) | None => return Ok(evaluated),
            }
            degree = degree.max(evaluated.degree);
            bits = bits.max(evaluated.bits);
            done += 1;
        }
        Ok(Evaluated {
            stage: Some(Ok(())),
            degree,
            bits,
            vanished: false,
        })
    })
}

// checker-bounded.15 design-checked -- over Q an identity's numerators are bounded as it is read: a step's largest coefficient by its summands' 1-norms times their references' largest coefficients, an exponent of 2 apiece, and the common denominator by the product of every denominator read, not a bound taken from the texts' lengths alone (not measured)
/// The steps of `derivation` read by `numbers` at the `count` points of the field
/// of `arith`, `heights` the heights of F and G, generator
/// j's value at point t `generator(j, t)` and element i's values at the
/// points those `element(i, out)` writes into `out`: whether every nonzero
/// element is its step at every point, or the first flaw, None where `poll`
/// stopped; the largest degree bound of an element of G and the step the
/// derivation names for it; and log2 of a bound on the numerator of any nonzero
/// coefficient of an element less its step, in lowest terms: the bits of
/// every denominator read, of F, and of G, which bound the common
/// denominator, and one past the larger of the element's bound and its
/// step's. A step's bound is the largest of a summand's 1-norm, below its
/// terms times 10 to its numerators' digits, times its reference's bound,
/// times the summands. A denominator that vanishes at a point stops the
/// reading at once, `vanished`.
#[allow(
    clippy::too_many_arguments,
    reason = "the side, the ring, the text, the reading's numbers, the arithmetic, the count and the heights, the values of F and G, and the poll, none of which belongs with another"
)]
#[allow(
    clippy::cast_precision_loss,
    reason = "f64 holds counts of terms and digits closely enough for an upper bound in bits"
)]
pub fn at_steps<S: Side, N: Numbers>(
    side: &mut S,
    ring: &Ring,
    derivation: &Derivation,
    numbers: &N,
    arith: &impl Arith,
    (count, heights): (usize, &Heights),
    generator: impl Fn(usize, usize) -> u64,
    mut element: impl FnMut(usize, &mut Vec<u64>),
    poll: &mut Poll,
) -> Result<Evaluated, Error>
where
    N::Poly: Valued,
{
    let degrees: Vec<Option<u64>> = (0..side.generators())
        .map(|j| degree(side.generator_monos(j), ring.w).map(u64::from))
        .collect();
    let mut reader = StepReader::<N>::new(derivation, ring, side.generators())?;
    let mut summands = Vec::new();
    // Per step its values at the points, back to back, its degree bound,
    // None for a step all of whose summands are zero, and log2 of a bound
    // on its largest coefficient.
    let mut values: Vec<u64> = Vec::new();
    let mut bounds: Vec<Option<u64>> = Vec::new();
    let mut norms: Vec<f64> = Vec::new();
    let mut den_bits = heights.den_bits;
    while let Some((at, n)) = reader.next(ring, numbers, &mut summands, poll)? {
        if poll.stopped() || poll.step() || poll.work(n * count) {
            return Ok(Evaluated::stopped());
        }
        let start = values.len();
        values.resize(start + count, 0);
        let (mut bound, mut norm) = (None, 0f64);
        for summand in &summands[..n] {
            if summand.q.vanished() {
                return Ok(Evaluated {
                    vanished: true,
                    ..Evaluated::stopped()
                });
            }
            let height = summand.q.height();
            den_bits += height.den_digits as f64 * DIGIT_BITS;
            let Some(multiplier) = summand.q.degree() else {
                continue;
            };
            let (reference, reach) = match summand.r {
                Ref::Generator(j) => (degrees[j], heights.generators[j]),
                Ref::Step(i) => (bounds[i], norms[i]),
            };
            let Some(reference) = reference else {
                continue;
            };
            let sum = u64::from(multiplier) + reference;
            if sum > u64::from(u32::MAX) {
                return Err(Error::Overflow {
                    part: Part::Derivation,
                    at,
                });
            }
            bound = bound.max(Some(sum));
            let one = height.num_digits as f64 * DIGIT_BITS + (height.terms.max(1) as f64).log2();
            norm = norm.max(one + reach);
            for point in 0..count {
                let value = match summand.r {
                    Ref::Generator(j) => generator(j, point),
                    Ref::Step(i) => values[i * count + point],
                };
                let term = arith.mul(summand.q.values()[point], value);
                values[start + point] = arith.add(values[start + point], term);
            }
        }
        bounds.push(bound);
        norms.push(norm + (n.max(1) as f64).log2());
    }
    let basis = reader.basis()?;
    if basis.len() != side.len() {
        return Ok(Evaluated {
            stage: Some(Err(Flaw::Shape)),
            ..Evaluated::stopped()
        });
    }
    let (mut largest, mut bits) = (0, 0f64);
    let mut at: Vec<u64> = Vec::with_capacity(count);
    for (i, &step) in basis.iter().enumerate() {
        let Some(own) = degree(side.monos(i), ring.w) else {
            continue;
        };
        largest = largest.max(u64::from(own)).max(bounds[step].unwrap_or(0));
        bits = bits.max(den_bits + norms[step].max(heights.elements[i]) + 1.0);
        element(i, &mut at);
        if values[step * count..(step + 1) * count] != at[..] {
            return Ok(Evaluated {
                stage: Some(Err(Flaw::Cofactors(i))),
                degree: largest,
                bits,
                vanished: false,
            });
        }
    }
    Ok(Evaluated {
        stage: Some(Ok(())),
        degree: largest,
        bits,
        vanished: false,
    })
}
