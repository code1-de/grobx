//! GF(p)'s side of the checks: residues as read, monic elements, and the
//! geobucket.

use crate::checker::cheap::{Heights, Point};
use crate::checker::check::{Side, lanes};
use crate::checker::combined::{self, Input, Pairs};
use crate::checker::divisors::Divisors;
use crate::checker::field::Field;
use crate::checker::order::Cmp;
use crate::checker::poll::Poll;
use crate::checker::poly::{self, Geobucket, Overflow, Poly};
use crate::checker::random::Generator;
use crate::checker::read::{Numbers, Ref, Ring, Summand};

/// The units of work of an inverse modulo p (`Poll`).
pub const INVERSE: usize = 8;

impl Numbers for Field {
    type Term = u64;
    type Terms = Poly<u64>;
    type Poly = Poly<u64>;

    fn one(&self) -> u64 {
        1
    }

    fn times(&self, c: &mut u64, digits: &[u8], _: &mut Poll) {
        *c = self.mul(*c, self.decimal(digits));
    }

    fn over(&self, c: &mut u64, digits: &[u8], poll: &mut Poll) -> Option<()> {
        poll.count(INVERSE);
        let inverse = self.inv(self.decimal(digits))?;
        *c = self.mul(*c, inverse);
        Some(())
    }

    fn push(&self, terms: &mut Poly<u64>, m: &[u32], c: u64, negative: bool, _: &mut Poll) {
        let c = if negative { self.neg(c) } else { c };
        if c != 0 {
            terms.push(m, c);
        }
    }

    fn finish(&self, terms: &mut Poly<u64>, ring: &Ring, out: &mut Poly<u64>, poll: &mut Poll) {
        let add = |a: &mut u64, b| *a = self.add(*a, b);
        terms.normalize(ring.w, &ring.order, add, |c| *c == 0, poll);
        std::mem::swap(terms, out);
        terms.clear();
    }
}

pub struct Gfp {
    field: Field,
    w: usize,
    generators: Vec<Poly<u64>>,
    /// G, every nonzero element monic.
    elements: Vec<Poly<u64>>,
    /// The leading coefficient of each element as read, 0 for a zero element.
    leading: Vec<u64>,
    bucket: Geobucket,
    order: Cmp,
    one: Vec<u32>,
    m: Vec<u32>,
    q: Vec<u32>,
    /// The derivation's steps expanded so far, each decreasing.
    steps: Vec<Poly<u64>>,
}

impl Side for Gfp {
    type Numbers = Field;

    fn new(
        field: Field,
        ring: &Ring,
        generators: Vec<Poly<u64>>,
        mut elements: Vec<Poly<u64>>,
        poll: &mut Poll,
    ) -> Gfp {
        // checker-gfp.15 design-checked -- the Gröbner checks run on monic elements, one inverse per element (not measured)
        // Each element is made monic in place and its leading coefficient kept,
        // so that G is held once.
        let mut leading = Vec::with_capacity(elements.len());
        for g in &mut elements {
            let lc = g.coefs.first().copied().unwrap_or(0);
            leading.push(lc);
            if lc > 1 && !poll.work(g.len()) {
                #[allow(clippy::expect_used, reason = "lc lies in 2..p, and p is prime")]
                let inverse = field.inv(lc).expect("a nonzero residue mod a prime");
                for c in &mut g.coefs {
                    *c = field.mul(*c, inverse);
                }
            }
        }
        let w = ring.w;
        Gfp {
            field,
            w,
            generators,
            elements,
            leading,
            bucket: Geobucket::new(field, w, ring.order.clone()),
            order: ring.order.clone(),
            one: vec![0; w],
            m: Vec::new(),
            q: Vec::new(),
            steps: Vec::new(),
        }
    }

    fn numbers(&self) -> &Field {
        &self.field
    }

    fn len(&self) -> usize {
        self.elements.len()
    }

    fn monos(&self, i: usize) -> &[u32] {
        &self.elements[i].monos
    }

    fn generators(&self) -> usize {
        self.generators.len()
    }

    fn generator_monos(&self, j: usize) -> &[u32] {
        &self.generators[j].monos
    }

    fn values(
        &self,
        point: &Point,
        generators: &mut Vec<u64>,
        elements: &mut Vec<u64>,
        poll: &mut Poll,
    ) -> bool {
        let value = |f: &Poly<u64>| point.value(&f.monos, f.coefs.iter().copied());
        generators.clear();
        for f in &self.generators {
            if poll.work(f.len()) {
                return false;
            }
            generators.push(value(f));
        }
        elements.clear();
        // An element as read is its leading coefficient times its monic form.
        for (g, &lc) in self.elements.iter().zip(&self.leading) {
            if poll.work(g.len()) {
                return false;
            }
            elements.push(point.field.mul(lc, value(g)));
        }
        true
    }

    fn scaled(&self, i: usize) -> bool {
        self.leading[i] == 1
    }

    fn generator(
        &mut self,
        j: usize,
        index: &mut Divisors,
        poll: &mut Poll,
    ) -> Result<bool, usize> {
        self.bucket.clear();
        #[allow(clippy::expect_used, reason = "a monomial times 1 passes no u32")]
        self.bucket
            .add(1, &self.one, &self.generators[j], 0, poll)
            .expect("a monomial times 1 does not overflow");
        self.reduces_to_zero(index, poll)
    }

    fn step(&mut self, summands: &[Summand<Poly<u64>>], poll: &mut Poll) -> Result<(), Overflow> {
        let w = self.w;
        self.bucket.clear();
        for s in summands {
            let r = match s.r {
                Ref::Generator(j) => &self.generators[j],
                Ref::Step(i) => &self.steps[i],
            };
            for t in 0..s.q.len() {
                self.bucket.add(s.q.coefs[t], s.q.mono(t, w), r, 0, poll)?;
                if poll.stopped() {
                    return Ok(());
                }
            }
        }
        let mut step = Poly::default();
        while let Some(c) = self.bucket.lead(&mut self.m, poll) {
            step.push(&self.m, c);
        }
        self.steps.push(step);
        Ok(())
    }

    fn is_step(&self, i: usize, k: usize) -> bool {
        let (g, step, lc) = (&self.elements[i], &self.steps[k], self.leading[i]);
        g.monos == step.monos
            && g.coefs
                .iter()
                .zip(&step.coefs)
                .all(|(&c, &d)| self.field.mul(lc, c) == d)
    }

    fn heights(&self) -> Heights {
        Heights {
            generators: vec![0.0; self.generators.len()],
            elements: vec![0.0; self.elements.len()],
            den_bits: 0.0,
        }
    }

    fn combined(
        &mut self,
        pairs: &Pairs,
        error: f64,
        rng: &mut Generator,
        index: &mut Divisors,
        poll: &mut Poll,
    ) -> Option<Result<bool, usize>> {
        let lanes = lanes(error, self.field.modulus())?;
        let input = Input {
            field: self.field,
            w: self.w,
            order: &self.order,
            elements: &self.elements,
            generators: &self.generators,
        };
        Some(combined::holds(&input, pairs, lanes, rng, index, poll))
    }

    fn spair(
        &mut self,
        i: usize,
        j: usize,
        lcm: &[u32],
        index: &mut Divisors,
        poll: &mut Poll,
    ) -> Result<bool, usize> {
        let w = self.w;
        self.bucket.clear();
        for (u, c) in [(i, 1), (j, self.field.neg(1))] {
            self.q.clear();
            poly::div_into(lcm, self.elements[u].mono(0, w), &mut self.q);
            self.bucket
                .add(c, &self.q, &self.elements[u], 1, poll)
                .map_err(|_| u)?;
        }
        self.reduces_to_zero(index, poll)
    }
}

impl Gfp {
    // checker-gfp.14 practice-checked: top-reduction -- reduction to zero reduces only leading terms and ends at a leading term with no divisor, not a full reduction of every term
    /// Top-reduces the geobucket modulo G: whether it reaches zero, or the
    /// element of G whose multiple passed `u32`. Its work is counted for
    /// `poll` as it is done; where it stops, the answer means nothing.
    fn reduces_to_zero(&mut self, index: &mut Divisors, poll: &mut Poll) -> Result<bool, usize> {
        let w = self.w;
        loop {
            let Some(c) = self.bucket.lead(&mut self.m, poll) else {
                return Ok(true);
            };
            let Some(u) = index.query(&self.m, poll) else {
                return Ok(false);
            };
            self.q.clear();
            poly::div_into(&self.m, self.elements[u].mono(0, w), &mut self.q);
            // The leading term c·m is already taken out, and g_u is monic.
            // checker-orders.12 cited-checked: bigatti-2025 §1.1, Remark 1.5 -- term orders that are not degree compatible behave unorthodoxly: under Lex xy >_Lex z^n for every n, so infinitely many terms of higher degree lie below xy
            // A tail term may have a larger degree than the leading term, so
            // a product may pass deg m and `u32`.
            self.bucket
                .add(self.field.neg(c), &self.q, &self.elements[u], 1, poll)
                .map_err(|_| u)?;
        }
    }
}
