//! The steps form at an error bound over GF(2): every step and every
//! element of G evaluated at random points of GF(2^64)^n, the field of 2^64
//! elements, where a false identity of degree d vanishes with probability
//! at most d/2^64, against d/2 at points of GF(2)^n, no bound once d ≥ 2.

use rand_core::Rng;

use crate::checker::Error;
use crate::checker::cheap::{
    Arith, Evaluated, Steps, Valued, adaptive, at_steps, in_field, largest,
};
use crate::checker::check::Side;
use crate::checker::field::power;
use crate::checker::narrow::Narrow;
use crate::checker::poll::Poll;
use crate::checker::random::{self, Seed, Stream};
use crate::checker::read::{Numbers, Ring};
use crate::terms::Derivation;

// checker-bounded.12 practice-checked: pentanomial reduction polynomial -- the modulus is x^64 + x^4 + x^3 + x + 1, a pentanomial whose reduction folds the high word by four shifts, irreducible by Rabin's test (x^(2^64) ≡ x mod f, gcd(x^(2^32) − x, f) = 1), not a modulus of more terms (not measured)
/// a·b in GF(2^64): the carry-less product, reduced by the modulus.
fn mul(a: u64, b: u64) -> u64 {
    let mut product = 0u128;
    let wide = u128::from(a);
    for i in 0..64 {
        // All ones where bit i of b is set.
        let mask = 0u128.wrapping_sub(u128::from((b >> i) & 1));
        product ^= (wide << i) & mask;
    }
    reduce(product)
}

/// A carry-less product reduced by the modulus: x^64 ≡ x^4 + x^3 + x + 1.
fn reduce(x: u128) -> u64 {
    let fold = |hi: u128| hi << 4 ^ hi << 3 ^ hi << 1 ^ hi;
    let low = x & u128::from(u64::MAX);
    let x = low ^ fold(x >> 64);
    let low = x & u128::from(u64::MAX);
    (low ^ fold(x >> 64)).narrow()
}

/// The value of the monomial m at the point `coords`.
fn monomial(coords: &[u64], m: &[u32]) -> u64 {
    let mut value = 1;
    for (v, &e) in m[1..].iter().enumerate() {
        if e > 0 {
            value = mul(value, power(coords[v], u64::from(e), mul));
        }
    }
    value
}

/// The value at each point of the polynomial over GF(2) whose monomials,
/// `w` words each, are `monos`: every nonzero coefficient is 1.
fn values(points: &[Vec<u64>], monos: &[u32], w: usize, out: &mut Vec<u64>) {
    out.clear();
    for coords in points {
        let mut acc = 0;
        for m in monos.chunks_exact(w) {
            acc ^= monomial(coords, m);
        }
        out.push(acc);
    }
}

/// The numbers a step's multipliers are read with: each term's value at
/// the points added to its polynomial's as the term is read.
struct Eval<'a> {
    points: &'a [Vec<u64>],
}

/// A multiplier as read: its value at each point, and its largest degree
/// of a nonzero term.
#[derive(Default)]
pub struct Entry {
    values: Vec<u64>,
    degree: Option<u32>,
}

impl Numbers for Eval<'_> {
    /// The coefficient mod 2.
    type Term = bool;
    type Terms = Entry;
    type Poly = Entry;

    fn one(&self) -> bool {
        true
    }

    fn times(&self, c: &mut bool, digits: &[u8], _: &mut Poll) {
        let odd = digits.last().is_some_and(|d| (d - b'0') % 2 == 1);
        *c &= odd;
    }

    fn over(&self, _: &mut bool, digits: &[u8], _: &mut Poll) -> Option<()> {
        // An even denominator has no inverse mod 2.
        let odd = digits.last().is_some_and(|d| (d - b'0') % 2 == 1);
        odd.then_some(())
    }

    fn push(&self, entry: &mut Entry, m: &[u32], c: bool, _: bool, poll: &mut Poll) {
        if !c || poll.work(self.points.len()) {
            return;
        }
        entry.degree = entry.degree.max(Some(m[0]));
        if entry.values.is_empty() {
            entry.values.resize(self.points.len(), 0);
        }
        for (value, coords) in entry.values.iter_mut().zip(self.points) {
            *value ^= monomial(coords, m);
        }
    }

    fn finish(&self, entry: &mut Entry, _: &Ring, out: &mut Entry, _: &mut Poll) {
        if entry.values.is_empty() {
            entry.values.resize(self.points.len(), 0);
        }
        std::mem::swap(entry, out);
        entry.values.clear();
        entry.degree = None;
    }
}

impl Valued for Entry {
    fn values(&self) -> &[u64] {
        &self.values
    }

    fn degree(&self) -> Option<u32> {
        self.degree
    }
}

/// GF(2^64)'s arithmetic for `cheap::at_steps`: addition is exclusive or,
/// and −a is a.
struct Gf64;

impl Arith for Gf64 {
    fn add(&self, a: u64, b: u64) -> u64 {
        a ^ b
    }

    fn mul(&self, a: u64, b: u64) -> u64 {
        mul(a, b)
    }
}

// checker-bounded.13 practice-checked: sampling from an extension field -- the steps over GF(2) are evaluated at points of GF(2^64), where the identity keeps its coefficients and the chance of a zero falls to d/2^64
/// The rows stage for a derivation in the steps form at an error bound
/// over GF(2), as `cheap::steps` over GF(p), at points of GF(2^64) drawn
/// from `seed`. A step's degree past `u32` is the `Error::Overflow` the
/// exact check reports.
pub fn steps<S: Side>(
    side: &mut S,
    ring: &Ring,
    derivation: &Derivation,
    error: f64,
    seed: Seed,
    poll: &mut Poll,
) -> Result<Steps, Error> {
    debug_assert_eq!(ring.characteristic, 2, "points of GF(2^64) over GF(2)");
    let mut draws = random::generator(seed, Stream::Points);
    let w = ring.w;
    let first = (2 * u64::from(largest(side, w)), 0.0);
    let fail = |d: u64, _: f64| in_field(f64::from(u64::BITS), d);
    let heights = side.heights();
    adaptive(error, first, fail, |count| {
        let mut points: Vec<Vec<u64>> = Vec::with_capacity(count);
        for _ in 0..count {
            if poll.step() {
                return Ok(Evaluated::stopped());
            }
            points.push((0..w - 1).map(|_| draws.next_u64()).collect());
        }
        let mut f: Vec<Vec<u64>> = Vec::with_capacity(side.generators());
        for j in 0..side.generators() {
            if poll.work(count * side.generator_monos(j).len() / w) {
                return Ok(Evaluated::stopped());
            }
            let mut out = Vec::new();
            values(&points, side.generator_monos(j), w, &mut out);
            f.push(out);
        }
        let monos: Vec<Vec<u32>> = (0..side.len()).map(|i| side.monos(i).to_vec()).collect();
        let eval = Eval { points: &points };
        let generators = |j: usize, t: usize| f[j][t];
        let elements = |i: usize, out: &mut Vec<u64>| values(&points, &monos[i], w, out);
        at_steps(
            side,
            ring,
            derivation,
            &eval,
            &Gf64,
            (count, &heights),
            generators,
            elements,
            poll,
        )
    })
}
