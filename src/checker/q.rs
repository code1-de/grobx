//! Q's side of the checks: exact reductions of integer polynomials, their
//! products merged in the heap.

use num_bigint::{BigInt, Sign};
use num_integer::Integer;
use num_traits::{One, Zero};

use crate::checker::cheap::{self, Heights, Point};
use crate::checker::check::Side;
use crate::checker::combined::{self, Input, Pairs};
use crate::checker::divisors::Divisors;
use crate::checker::field::Field;
use crate::checker::heap::Heap;
use crate::checker::order::Cmp;
use crate::checker::poll::Poll;
use crate::checker::poly::{self, Overflow, Poly};
use crate::checker::random::Generator;
use crate::checker::rational::{QPoly, Rationals, cost, gcd_cost, limbs, primitive};
use crate::checker::read::{Ref, Ring, Summand};

/// Limbs of a residue's pass that count as one unit of work (`Poll`).
const LIMBS: usize = 8;

pub struct Q {
    w: usize,
    order: Cmp,
    /// F, each generator as its content times its primitive part.
    generators: Vec<QPoly>,
    /// G likewise. The primitive parts are the reducers.
    elements: Vec<QPoly>,
    // checker-stop-latency.12 design-checked -- the values of F and G at a point count a polynomial's units before it, over GF(p) a unit a term, over Q a unit a term, one per 8 of each coefficient's limbs, and its fraction's limbs, computed once per polynomial, not a point's values counted as one step or the units summed at every point (log 0059-1)
    /// The units of work of each generator's value at a point, then of each
    /// element's: a unit a term, one per `LIMBS` of its coefficient's
    /// limbs, and its fraction's limbs.
    units: Vec<usize>,
    one: Vec<u32>,
    monomial: Vec<u32>,
    quotient: Vec<u32>,
    /// The derivation's steps expanded so far.
    steps: Vec<QPoly>,
}

impl Side for Q {
    type Numbers = Rationals;

    fn new(
        _: Rationals,
        ring: &Ring,
        generators: Vec<QPoly>,
        elements: Vec<QPoly>,
        poll: &mut Poll,
    ) -> Q {
        let mut units = Vec::with_capacity(generators.len() + elements.len());
        for f in generators.iter().chain(&elements) {
            if poll.work(f.r.len()) {
                break;
            }
            let terms: usize = f.r.coefs.iter().map(|c| 1 + limbs(c) / LIMBS).sum();
            units.push(terms + limbs(&f.num) + limbs(&f.den));
        }
        Q {
            w: ring.w,
            order: ring.order.clone(),
            generators,
            elements,
            units,
            one: vec![0; ring.w],
            monomial: Vec::new(),
            quotient: Vec::new(),
            steps: Vec::new(),
        }
    }

    fn numbers(&self) -> &Rationals {
        &Rationals
    }

    fn len(&self) -> usize {
        self.elements.len()
    }

    fn monos(&self, i: usize) -> &[u32] {
        &self.elements[i].r.monos
    }

    fn generators(&self) -> usize {
        self.generators.len()
    }

    fn generator_monos(&self, j: usize) -> &[u32] {
        &self.generators[j].r.monos
    }

    fn values(
        &self,
        point: &Point,
        generators: &mut Vec<u64>,
        elements: &mut Vec<u64>,
        poll: &mut Poll,
    ) -> bool {
        let field = point.field;
        let mut units = self.units.iter();
        for (out, polys) in [(generators, &self.generators), (elements, &self.elements)] {
            out.clear();
            for f in polys {
                #[allow(
                    clippy::expect_used,
                    reason = "Q::new fills the units of every polynomial unless the poll stops, and then side() returns None"
                )]
                let cost = *units
                    .next()
                    .expect("a side made whole has every polynomial's units");
                // A residue takes a pass over its limbs.
                if poll.work(cost) {
                    return false;
                }
                // (num/den)·r is defined at the point where den is a unit.
                let Some(inverse) = field.inv(residue(field, &f.den)) else {
                    return false;
                };
                let r = point.value(&f.r.monos, f.r.coefs.iter().map(|c| residue(field, c)));
                out.push(field.mul(field.mul(residue(field, &f.num), inverse), r));
            }
        }
        true
    }

    fn scaled(&self, i: usize) -> bool {
        self.elements[i].is_primitive()
    }

    fn generator(
        &mut self,
        j: usize,
        index: &mut Divisors,
        poll: &mut Poll,
    ) -> Result<bool, usize> {
        let elements = &self.elements;
        let mut heap = Heap::new(self.w, &self.order);
        #[allow(clippy::expect_used, reason = "a monomial times 1 passes no u32")]
        heap.add(
            &self.generators[j].r,
            &self.one,
            0,
            BigInt::one(),
            BigInt::one(),
            None,
            poll,
        )
        .expect("a monomial times 1 does not overflow");
        let (monomial, quotient) = (&mut self.monomial, &mut self.quotient);
        reduces_to_zero(elements, self.w, &mut heap, index, monomial, quotient, poll)
    }

    fn step(&mut self, summands: &[Summand<QPoly>], poll: &mut Poll) -> Result<(), Overflow> {
        let w = self.w;
        let mut heap = Heap::new(w, &self.order);
        for s in summands {
            let r = match s.r {
                Ref::Generator(j) => &self.generators[j],
                Ref::Step(i) => &self.steps[i],
            };
            if s.q.r.is_zero() || r.r.is_zero() {
                continue;
            }
            // q·r = (num/den)·Q·R with the fraction in lowest terms, since
            // each of the two fractions is.
            if poll.work(
                gcd_cost(&s.q.num, &r.den)
                    + gcd_cost(&r.num, &s.q.den)
                    + 4 * cost(&s.q.num, &r.num),
            ) {
                return Ok(());
            }
            let g1 = s.q.num.gcd(&r.den);
            let g2 = r.num.gcd(&s.q.den);
            let num = (&s.q.num / &g1) * (&r.num / &g2);
            let den = (&s.q.den / &g2) * (&r.den / &g1);
            for t in 0..s.q.r.len() {
                let coef = &s.q.r.coefs[t];
                if poll.work(gcd_cost(coef, &den) + cost(coef, &num)) {
                    return Ok(());
                }
                let common = coef.gcd(&den);
                let (term_num, term_den) = if common.is_one() {
                    (coef * &num, den.clone())
                } else {
                    (coef / &common * &num, &den / &common)
                };
                heap.add(&r.r, s.q.r.mono(t, w), 0, term_num, term_den, None, poll)?;
                if poll.stopped() {
                    return Ok(());
                }
            }
        }
        let mut sum = Poly::default();
        while let Some(c) = heap.next(&mut self.monomial, poll).map_err(|_| Overflow)? {
            sum.push(&self.monomial, c);
        }
        let step = primitive(sum, heap.s().clone(), poll);
        self.steps.push(step);
        Ok(())
    }

    fn is_step(&self, i: usize, k: usize) -> bool {
        let (g, step) = (&self.elements[i], &self.steps[k]);
        g.num == step.num
            && g.den == step.den
            && g.r.monos == step.r.monos
            && g.r.coefs == step.r.coefs
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "f64 holds a count of bits closely enough for an upper bound"
    )]
    fn heights(&self) -> Heights {
        // (num/den)·r has coefficients at most |num|·‖r‖∞, as den ≥ 1.
        let bound = |f: &QPoly| {
            let r = f.r.coefs.iter().map(BigInt::bits).max().unwrap_or(0);
            (f.num.bits() + r) as f64
        };
        let den_bits = self
            .generators
            .iter()
            .chain(&self.elements)
            .map(|f| f.den.bits() as f64)
            .sum();
        Heights {
            generators: self.generators.iter().map(bound).collect(),
            elements: self.elements.iter().map(bound).collect(),
            den_bits,
        }
    }

    // checker-bounded.6 cited-checked: parisse-2013 §2 _Checking a reconstructed Groebner basis_ -- the probabilistic check reduces the s-polys modulo primes, with an error probability; carried here into random combinations modulo random primes of [2^61, 2^62), as many as the bound asks, not the exact reduction over Q
    // a prime is bad for a polynomial whose normal form is not zero where it divides every numerator of it, and a numerator's bits are bounded by the polynomial's and a step's growth, log2 of the largest leading coefficient plus the largest coefficient, times the monomials a reduction reaches (`combined::closure`)
    /// Over Q: the combinations of `combined::holds` modulo k random primes
    /// q in [2^61, 2^62), each dividing no leading coefficient of G and no
    /// denominator of F, at two lanes each, G made monic and each generator
    /// its primitive part. A false identity passes a prime where the prime
    /// is bad for it or both lanes miss; a polynomial h of b bits whose
    /// normal form is not zero has at most (b + C·(log2(A + B) + 1))/61 bad
    /// primes, C the monomials its reduction reaches, A the largest leading
    /// coefficient of G, and B its largest coefficient. k is the least with
    /// (bad share + 2^−122)^k ≤ `error`; None where none to 256 does.
    #[allow(
        clippy::cast_precision_loss,
        reason = "f64 holds counts of bits and monomials closely enough for an upper bound"
    )]
    fn combined(
        &mut self,
        pairs: &Pairs,
        error: f64,
        rng: &mut Generator,
        index: &mut Divisors,
        poll: &mut Poll,
    ) -> Option<Result<bool, usize>> {
        let w = self.w;
        let elements: Vec<&[u32]> = self.elements.iter().map(|g| &g.r.monos[..]).collect();
        let generators: Vec<&[u32]> = self.generators.iter().map(|f| &f.r.monos[..]).collect();
        let reached = match combined::closure(w, &elements, &generators, pairs, index, poll) {
            Ok(Some(c)) => c,
            Ok(None) => return Some(Ok(false)),
            Err(u) => return Some(Err(u)),
        };
        let bits = |c: &BigInt| c.bits();
        let lead = self
            .elements
            .iter()
            .filter_map(|g| g.r.coefs.first().map(bits))
            .max()
            .unwrap_or(0);
        let largest = self
            .elements
            .iter()
            .flat_map(|g| g.r.coefs.iter().map(bits))
            .max()
            .unwrap_or(0);
        let generator = self
            .generators
            .iter()
            .flat_map(|f| f.r.coefs.iter().map(bits))
            .max()
            .unwrap_or(0);
        // An S-polynomial over the integers, (c_j/γ)·t_i·g_i − (c_i/γ)·t_j·g_j.
        let h = (lead + largest + 1).max(generator) as f64;
        let numerator = h + reached as f64 * (lead.max(largest) + 2) as f64;
        let excluded: u64 = self
            .elements
            .iter()
            .filter_map(|g| g.r.coefs.first().map(bits))
            .chain(self.generators.iter().map(|f| f.den.bits()))
            .sum();
        let per = f64::from(cheap::LEAST_WIDE.trailing_zeros());
        let share = numerator / per;
        let left = cheap::WIDE_PRIMES - share - excluded as f64 / per;
        let fail = share / left + (2.0 * per).exp2().recip();
        let primes = if left > 0.0 {
            cheap::needed(error, fail)?
        } else {
            return None;
        };
        for _ in 0..primes {
            if poll.step() {
                return Some(Ok(false));
            }
            let field = loop {
                let field = Field::new(cheap::wide_prime(rng));
                let fits = self
                    .elements
                    .iter()
                    .filter_map(|g| g.r.coefs.first())
                    .all(|c| residue(field, c) != 0)
                    && self.generators.iter().all(|f| residue(field, &f.den) != 0);
                if fits {
                    break field;
                }
            };
            let reduce = |f: &QPoly, monic: bool| {
                let mut coefs: Vec<u64> = f.r.coefs.iter().map(|c| residue(field, c)).collect();
                if monic && let Some(&lc) = coefs.first() {
                    #[allow(
                        clippy::expect_used,
                        reason = "the prime divides no leading coefficient"
                    )]
                    let inverse = field.inv(lc).expect("a unit leading coefficient");
                    for c in &mut coefs {
                        *c = field.mul(*c, inverse);
                    }
                }
                Poly {
                    monos: f.r.monos.clone(),
                    coefs,
                }
            };
            let monic: Vec<Poly<u64>> = self.elements.iter().map(|g| reduce(g, true)).collect();
            let parts: Vec<Poly<u64>> = self.generators.iter().map(|f| reduce(f, false)).collect();
            let input = Input {
                field,
                w,
                order: &self.order,
                elements: &monic,
                generators: &parts,
            };
            match combined::holds(&input, pairs, 2, rng, index, poll) {
                Ok(true) => {}
                other @ (Ok(false) | Err(_)) => return Some(other),
            }
        }
        Some(Ok(true))
    }

    // checker-q.10 practice-checked: fraction-free arithmetic -- the S-polynomial is formed with the integer quotients c_b/γ and −c_a/γ, γ = gcd(c_a, c_b), not the monic S-polynomial with the quotients 1/c_a and −1/c_b
    fn spair(
        &mut self,
        i: usize,
        j: usize,
        lcm: &[u32],
        index: &mut Divisors,
        poll: &mut Poll,
    ) -> Result<bool, usize> {
        let w = self.w;
        let elements = &self.elements;
        let (first, second) = (&elements[i].r, &elements[j].r);
        let gamma = first.coefs[0].gcd(&second.coefs[0]);
        let mut heap = Heap::new(w, &self.order);
        for (element, element_poly, multiplier) in [
            (i, first, &second.coefs[0] / &gamma),
            (j, second, -(&first.coefs[0] / &gamma)),
        ] {
            self.quotient.clear();
            poly::div_into(lcm, element_poly.mono(0, w), &mut self.quotient);
            heap.add(
                element_poly,
                &self.quotient,
                1,
                multiplier,
                BigInt::one(),
                Some(element),
                poll,
            )
            .map_err(|_| element)?;
        }
        reduces_to_zero(
            elements,
            w,
            &mut heap,
            index,
            &mut self.monomial,
            &mut self.quotient,
            poll,
        )
    }
}

/// n mod p.
fn residue(field: Field, n: &BigInt) -> u64 {
    let r = field.limbs(n.iter_u64_digits().rev());
    match n.sign() {
        Sign::Minus => field.neg(r),
        Sign::NoSign | Sign::Plus => r,
    }
}

// checker-q.4 cited-checked: parisse-2013 §2 _Checking a reconstructed Groebner basis_ -- the deterministic check reduces the s-polys to 0 over Q; the probabilistic one reduces them modulo primes, with an error probability
// checker-q.5 cited-checked: parisse-2013 §4 -- integer certification is significantly faster than modular certification for Cyclic examples, and almost as fast for Katsura
// checker-gfp.14 practice-checked: top-reduction -- reduction to zero reduces only leading terms, and a leading term with no divisor ends it, not full reduction of every term
/// Top-reduces the heap's sum modulo G, exactly over Q: whether it reaches
/// zero, or the element of G whose multiple passed `u32`. Its work is
/// counted for `poll` as it is done; where it stops, the answer means
/// nothing.
fn reduces_to_zero<'a>(
    elements: &'a [QPoly],
    w: usize,
    heap: &mut Heap<'a>,
    index: &mut Divisors,
    monomial: &mut Vec<u32>,
    quotient: &mut Vec<u32>,
    poll: &mut Poll,
) -> Result<bool, usize> {
    loop {
        #[allow(
            clippy::expect_used,
            reason = "a stream with no element is the generator times 1, which passes no u32"
        )]
        let next = heap
            .next(monomial, poll)
            .map_err(|element| element.expect("the terms of a polynomial as read fit `u32`"))?;
        let Some(c) = next else {
            return Ok(true);
        };
        let Some(reducer) = index.query(monomial, poll) else {
            return Ok(false);
        };
        let reducer_poly = &elements[reducer].r;
        let a = &reducer_poly.coefs[0];
        quotient.clear();
        poly::div_into(monomial, reducer_poly.mono(0, w), quotient);
        // The term is C/s. The quotient −C/(s·a) cancels it with the
        // reducer's leading product, which is left out.
        let s = heap.s();
        // checker-q.9 design-checked -- a quotient whose numerator lc(g) does not divide is brought to lowest terms, and s becomes the lcm of the denominators (log 0002-1)
        let (num, den) = if a.is_one() {
            (-c, s.clone())
        } else {
            if poll.work(cost(&c, a)) {
                return Ok(false);
            }
            let (quotient, remainder) = c.div_rem(a);
            if remainder.is_zero() {
                (-quotient, s.clone())
            } else {
                if poll.work(cost(s, a)) {
                    return Ok(false);
                }
                let sa = s * a;
                if poll.work(gcd_cost(&c, &sa) + 2 * cost(&c, &sa)) {
                    return Ok(false);
                }
                let common = c.gcd(&sa);
                (-(c / &common), sa / common)
            }
        };
        // checker-orders.12 cited-checked: bigatti-2025 §1.1, Remark 1.5 -- Lex is not degree compatible: xy >_Lex z^n for every n, so a smaller term can have a far larger degree
        // A tail term may have a larger degree than the leading term, so a
        // key may pass the degree of `monomial` and `u32`.
        heap.add(reducer_poly, quotient, 1, num, den, Some(reducer), poll)
            .map_err(|_| reducer)?;
    }
}
