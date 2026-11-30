//! The bridge against the fake FLINT: the basis it writes is the basis of
//! the same generators as an instance text, the cofactors it writes give that
//! basis, and it refuses what it cannot take.

use std::ffi::{c_int, c_void};

use grobx::bridge::flint::{
    Bridge, Fmpq as FmpqBridge, Nmod as NmodBridge, ORD_DEGLEX, ORD_DEGREVLEX, ORD_LEX, Refusal,
    grobx_fmpq_mpoly_fns, grobx_nmod_mpoly_fns, groebner,
};
use grobx::terms::Basis;
use grobx::{BadGenerator, Error, MonomialOrder, Params, Threads};
use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Signed, Zero};

use super::fake::{
    Fmpq, FmpqCtx, Nmod, NmodCtx, Value, ZCtx, add_product, fmpq_fns, fmpq_value, live_fmpz,
    nmod_fns, nmod_value,
};
use super::texts::{basis_text, instance_text, poly_text};

const ORDS: [c_int; 3] = [ORD_DEGREVLEX, ORD_DEGLEX, ORD_LEX];

fn order(ord: c_int) -> MonomialOrder {
    match ord {
        ORD_LEX => MonomialOrder::Lex,
        ORD_DEGLEX => MonomialOrder::Deglex,
        _ => MonomialOrder::Grevlex,
    }
}

fn params() -> Params {
    Params::new(
        MonomialOrder::Grevlex,
        Threads::Count(1.try_into().unwrap()),
        3,
    )
}

/// The refusal of the generator `g`, whose exponents the bridge cannot
/// read.
fn unread(g: usize) -> Refusal {
    Refusal::Call(Error::Overflow {
        at: Some(BadGenerator::new(g, "(an exponent past 2^63 - 1)")),
    })
}

/// A generator of xorshift64 draws.
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, k: u64) -> u64 {
        self.next() % k
    }

    /// Random exponent vectors of `n` variables, each exponent 0 or 1,
    /// `terms` of them or the 2^n there are, distinct.
    fn monomials(&mut self, n: usize, terms: usize) -> Vec<Vec<u64>> {
        let mut out: Vec<Vec<u64>> = Vec::new();
        while out.len() < terms.min(1 << n) {
            let e: Vec<u64> = (0..n).map(|_| self.below(3).saturating_sub(1)).collect();
            if !out.contains(&e) {
                out.push(e);
            }
        }
        out
    }
}

/// The basis `bridge` reads from `gens` of `ctx` and writes into fresh
/// polynomials: the computed basis and the polynomials written.
fn nmod_basis(gens: &[Nmod], ctx: &NmodCtx) -> Result<(Basis, Vec<Nmod>), Refusal> {
    let bridge = NmodBridge::new(&nmod_fns())?;
    let ptrs: Vec<*const c_void> = gens.iter().map(|g| (&raw const *g).cast()).collect();
    let c = (&raw const *ctx).cast();
    let (instance, order, _) = unsafe { bridge.read(&ptrs, c) }?;
    let basis = groebner(&instance, order, &params())?.basis;
    let mut out = vec![Nmod::default(); basis.len()];
    for (i, o) in out.iter_mut().enumerate() {
        unsafe { bridge.write(&basis, i, (&raw mut *o).cast(), c) }?;
    }
    Ok((basis, out))
}

fn fmpq_basis(gens: &[Fmpq], ctx: &FmpqCtx) -> Result<(Basis, Vec<Fmpq>), Refusal> {
    let bridge = FmpqBridge::new(&fmpq_fns())?;
    let ptrs: Vec<*const c_void> = gens.iter().map(|g| (&raw const *g).cast()).collect();
    let c = (&raw const *ctx).cast();
    let (instance, order, _) = unsafe { bridge.read(&ptrs, c) }?;
    let basis = groebner(&instance, order, &params())?.basis;
    let mut out: Vec<Fmpq> = (0..basis.len()).map(|_| Fmpq::zero()).collect();
    for (i, o) in out.iter_mut().enumerate() {
        unsafe { bridge.write(&basis, i, (&raw mut *o).cast(), c) }?;
    }
    Ok((basis, out))
}

#[test]
fn an_nmod_basis_is_the_basis_of_its_text() {
    let mut failures = Vec::new();
    let mut draws = Draws(0x9e37_79b9_7f4a_7c15);
    for p in [2, 65_521, (1 << 61) - 1, u64::MAX - 58] {
        for &ord in &ORDS {
            // n + 1 generators, which leave the ideal zero-dimensional where
            // they are generic (`terms_tests::random_generators`).
            for n in [1, 2, 3] {
                for _ in 0..3 {
                    let gens: Vec<Nmod> = (0..=n)
                        .map(|_| {
                            let terms = 1 + draws.below(4) as usize;
                            let ms = draws.monomials(n, terms);
                            Nmod::new(
                                ms.into_iter()
                                    .map(|e| (e, 1 + draws.below(p - 1)))
                                    .collect(),
                            )
                        })
                        .collect();
                    let ctx = NmodCtx {
                        nvars: n as i64,
                        ord,
                        modulus: p,
                    };
                    let polys: Vec<String> = gens.iter().map(|g| poly_text(&g.terms)).collect();
                    let text = instance_text(n, p, &polys);
                    let mut text_params = params();
                    text_params.order = order(ord);
                    let want = grobx::groebner(&text, &text_params).unwrap().basis;
                    match nmod_basis(&gens, &ctx) {
                        Ok((basis, out)) => {
                            let elements: Vec<Vec<(Vec<u64>, BigInt)>> = out
                                .iter()
                                .map(|o| {
                                    o.terms
                                        .iter()
                                        .map(|(e, c)| (e.clone(), BigInt::from(*c)))
                                        .collect()
                                })
                                .collect();
                            if basis_text(&elements) != want || basis.len() != out.len() {
                                let got = basis_text(&elements);
                                failures.push(format!("{text}: {got}, not {want}"));
                            }
                        }
                        Err(e) => failures.push(format!("{text}: {e}")),
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

#[test]
fn an_fmpq_basis_is_the_basis_of_its_text() {
    let mut failures = Vec::new();
    let mut draws = Draws(0x2545_f491_4f6c_dd1d);
    for &ord in &ORDS {
        for n in [1, 2, 3] {
            for _ in 0..4 {
                let coefficient = |draws: &mut Draws| {
                    let c = match draws.below(3) {
                        0 => (BigInt::from(draws.next()) << 64u32) + BigInt::from(draws.next()) + 1,
                        _ => BigInt::from(1 + draws.below(40)),
                    };
                    if draws.below(2) == 0 { -c } else { c }
                };
                let gens: Vec<Fmpq> = (0..=n)
                    .map(|_| {
                        let terms = 1 + draws.below(4) as usize;
                        let ms = draws.monomials(n, terms);
                        let terms: Vec<(Vec<u64>, BigInt)> = ms
                            .into_iter()
                            .map(|e| (e, coefficient(&mut draws)))
                            .collect();
                        let content = (
                            BigInt::from(1 + draws.below(9)),
                            BigInt::from(1 + draws.below(9)),
                        );
                        Fmpq::new(content, terms)
                    })
                    .collect();
                let ctx = FmpqCtx {
                    zctx: ZCtx {
                        nvars: n as i64,
                        ord,
                    },
                };
                // The generator's value, its content times its integers.
                let polys: Vec<String> = gens
                    .iter()
                    .map(|g| {
                        let (num, den) = g.content();
                        let terms: Vec<(Vec<u64>, String)> = g
                            .integers()
                            .into_iter()
                            .map(|(e, c)| (e, format!("{c}/{den}", c = c * &num)))
                            .collect();
                        poly_text(&terms)
                    })
                    .collect();
                let text = instance_text(n, 0, &polys);
                let mut text_params = params();
                text_params.order = order(ord);
                let want = grobx::groebner(&text, &text_params).unwrap().basis;
                match fmpq_basis(&gens, &ctx) {
                    Ok((_, out)) => {
                        let elements: Vec<Vec<(Vec<u64>, BigInt)>> =
                            out.iter().map(Fmpq::integers).collect();
                        let got = basis_text(&elements);
                        if got != want {
                            failures.push(format!("{text}: {got}, not {want}"));
                        }
                        for o in &out {
                            let lead = o
                                .integers()
                                .first()
                                .map_or(BigInt::zero(), |(_, c)| c.clone());
                            let want = if lead.is_zero() {
                                (BigInt::ZERO, BigInt::one())
                            } else {
                                (BigInt::one(), lead)
                            };
                            if o.content() != want {
                                failures.push(format!(
                                    "{text}: content {content:?}, not {want:?}",
                                    content = o.content()
                                ));
                            }
                        }
                    }
                    Err(e) => failures.push(format!("{text}: {e}")),
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

#[test]
fn the_bridge_refuses_what_it_cannot_take() {
    let mut failures = Vec::new();
    let mut check = |what: &str, got: Option<Refusal>, want: Refusal| {
        if got.as_ref() != Some(&want) {
            failures.push(format!("{what}: {got:?}, not {want:?}"));
        }
    };
    let argument = |s: &str| Refusal::Argument(s.to_string());

    let fns = grobx_nmod_mpoly_fns {
        ctx_nvars: None,
        ..nmod_fns()
    };
    check(
        "no ctx_nvars",
        NmodBridge::new(&fns).err(),
        argument("grobx_nmod_mpoly_fns.ctx_nvars is NULL"),
    );
    let fns = grobx_nmod_mpoly_fns {
        push_term_ui_ui: None,
        ..nmod_fns()
    };
    check(
        "no push_term_ui_ui",
        NmodBridge::new(&fns).err(),
        argument("grobx_nmod_mpoly_fns.push_term_ui_ui is NULL"),
    );
    let fns = grobx_fmpq_mpoly_fns {
        fmpq_set_fmpz_frac: None,
        ..fmpq_fns()
    };
    check(
        "no fmpq_set_fmpz_frac",
        FmpqBridge::new(&fns).err(),
        argument("grobx_fmpq_mpoly_fns.fmpq_set_fmpz_frac is NULL"),
    );

    let bridge = NmodBridge::new(&nmod_fns()).unwrap();
    let ctx = NmodCtx {
        nvars: 2,
        ord: ORD_LEX,
        modulus: 7,
    };
    let c: *const c_void = (&raw const ctx).cast();
    let x = Nmod::new(vec![(vec![1, 0], 1)]);
    let first: *const c_void = (&raw const x).cast();
    check(
        "NULL ctx",
        unsafe { bridge.read(&[first], std::ptr::null()) }.err(),
        argument("ctx is NULL"),
    );
    check(
        "a NULL generator",
        unsafe { bridge.read(&[first, std::ptr::null()], c) }.err(),
        argument("generator 1 is NULL"),
    );
    let mut far = Nmod::new(vec![(vec![1, 0], 1)]);
    far.fits = false;
    let far: *const c_void = (&raw const far).cast();
    check(
        "exponents past an slong",
        unsafe { bridge.read(&[first, far], c) }.err(),
        unread(1),
    );
    for (nvars, ord, want) in [
        (-1, ORD_LEX, "the context's variables number -1"),
        (
            2,
            7,
            "the context's order 7: ORD_LEX, ORD_DEGLEX, or ORD_DEGREVLEX",
        ),
    ] {
        let bad = NmodCtx {
            nvars,
            ord,
            modulus: 7,
        };
        let got = unsafe { bridge.read(&[], (&raw const bad).cast()) }.err();
        check(want, got, argument(want));
    }
    let composite = NmodCtx {
        nvars: 2,
        ord: ORD_LEX,
        modulus: 15,
    };
    let (instance, order, _) =
        unsafe { bridge.read(&[first], (&raw const composite).cast()) }.unwrap();
    check(
        "a modulus 15",
        groebner(&instance, order, &params())
            .err()
            .map(Refusal::Call),
        Refusal::Call(Error::Characteristic {
            value: "15".to_string(),
        }),
    );

    // What a write refuses, before it touches the polynomial.
    let (basis, _) = nmod_basis(std::slice::from_ref(&x), &ctx).unwrap();
    let mut out = Nmod::new(vec![(vec![5, 5], 3)]);
    let o: *mut c_void = (&raw mut out).cast();
    check(
        "NULL poly",
        unsafe { bridge.write(&basis, 0, std::ptr::null_mut(), c) }.err(),
        argument("poly is NULL"),
    );
    check(
        "NULL ctx of a write",
        unsafe { bridge.write(&basis, 0, o, std::ptr::null()) }.err(),
        argument("ctx is NULL"),
    );
    check(
        "an element past the last",
        unsafe { bridge.write(&basis, 1, o, c) }.err(),
        argument("element 1 past the basis's 1"),
    );
    let three = NmodCtx {
        nvars: 3,
        ord: ORD_LEX,
        modulus: 7,
    };
    check(
        "another count of variables",
        unsafe { bridge.write(&basis, 0, o, (&raw const three).cast()) }.err(),
        argument("a basis on 2 variables does not go into a context of 3"),
    );
    let q = FmpqCtx {
        zctx: ZCtx {
            nvars: 2,
            ord: ORD_LEX,
        },
    };
    let fmpq = FmpqBridge::new(&fmpq_fns()).unwrap();
    let mut out_q = Fmpq::zero();
    check(
        "a basis over GF(p) into an fmpq_mpoly",
        unsafe { fmpq.write(&basis, 0, (&raw mut out_q).cast(), (&raw const q).cast()) }.err(),
        argument("a basis over GF(p) does not go into an fmpq_mpoly"),
    );
    let half = Fmpq::new(
        (BigInt::one(), BigInt::one()),
        vec![
            (vec![1, 0], BigInt::from(2)),
            (vec![0, 0], BigInt::from(-1)),
        ],
    );
    let (basis_q, _) = fmpq_basis(std::slice::from_ref(&half), &q).unwrap();
    check(
        "a basis over Q into an nmod_mpoly",
        unsafe { bridge.write(&basis_q, 0, o, c) }.err(),
        argument("a basis over Q does not go into an nmod_mpoly"),
    );
    if out.terms != [(vec![5, 5], 3)] {
        failures.push(format!("a refused write touched the polynomial: {out:?}"));
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

#[test]
fn the_zero_ideal_has_no_element() {
    let mut failures = Vec::new();
    let ctx = NmodCtx {
        nvars: 2,
        ord: ORD_DEGREVLEX,
        modulus: 7,
    };
    match nmod_basis(&[Nmod::new(Vec::new())], &ctx) {
        Ok((basis, out)) if basis.is_empty() && out.is_empty() => {}
        Ok(got) => failures.push(format!("over GF(7): {got:?}")),
        Err(e) => failures.push(format!("over GF(7): {e}")),
    }
    let q = FmpqCtx {
        zctx: ZCtx {
            nvars: 2,
            ord: ORD_DEGREVLEX,
        },
    };
    match fmpq_basis(&[Fmpq::zero()], &q) {
        Ok((basis, out)) if basis.is_empty() && out.is_empty() => {}
        Ok(got) => failures.push(format!("over Q: {got:?}")),
        Err(e) => failures.push(format!("over Q: {e}")),
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

fn cofactor_params() -> Params {
    let mut params = params();
    params.options.cofactors = true;
    params
}

#[test]
fn the_cofactors_written_give_the_basis() {
    let mut failures = Vec::new();
    let mut draws = Draws(0x6a09_e667_f3bc_c909);
    // The entries written that are zero, and the contents that are negative:
    // each a way of the write that the draws must reach.
    let (mut zeros, mut negatives) = (0, 0);
    for p in [2, 65_521, u64::MAX - 58] {
        for &ord in &ORDS {
            for n in [1, 2, 3] {
                // n + 1 generators and the zero generator.
                let mut gens: Vec<Nmod> = (0..=n)
                    .map(|_| {
                        let terms = 1 + draws.below(4) as usize;
                        let ms = draws.monomials(n, terms);
                        Nmod::new(
                            ms.into_iter()
                                .map(|e| (e, 1 + draws.below(p - 1)))
                                .collect(),
                        )
                    })
                    .collect();
                gens.push(Nmod::new(Vec::new()));
                let ctx = NmodCtx {
                    nvars: n as i64,
                    ord,
                    modulus: p,
                };
                let c: *const c_void = (&raw const ctx).cast();
                let ptrs: Vec<*const c_void> =
                    gens.iter().map(|g| (&raw const *g).cast()).collect();
                let bridge = Bridge::Nmod(NmodBridge::new(&nmod_fns()).unwrap());
                let (instance, order, contents) = unsafe { bridge.read(&ptrs, c) }.unwrap();
                let outcome = groebner(&instance, order, &cofactor_params()).unwrap();
                let (basis, cofactors) = (outcome.basis, outcome.cofactors.unwrap());
                for i in 0..basis.len() {
                    let mut element = Nmod::default();
                    unsafe { bridge.write(&basis, i, (&raw mut element).cast(), c) }.unwrap();
                    let mut sum = Value::new();
                    for (j, generator) in gens.iter().enumerate() {
                        // What a write replaces.
                        let mut entry = Nmod::new(vec![(vec![9; n], 1)]);
                        let of = (&cofactors, &basis, &contents);
                        let out = (&raw mut entry).cast();
                        unsafe { bridge.write_cofactor(of, (i, j), out, c) }.unwrap();
                        zeros += usize::from(entry.terms.is_empty());
                        add_product(&mut sum, &nmod_value(&entry), &nmod_value(generator), p);
                    }
                    if sum != nmod_value(&element) {
                        failures.push(format!("GF({p}), {gens:?}, element {i}: {sum:?}"));
                    }
                }
            }
        }
    }
    let live = live_fmpz();
    for &ord in &ORDS {
        for n in [1, 2, 3] {
            for _ in 0..4 {
                // n + 1 generators, of contents of either sign, and the zero
                // generator.
                let mut gens: Vec<Fmpq> = (0..=n)
                    .map(|_| {
                        let terms = 1 + draws.below(4) as usize;
                        let ms = draws.monomials(n, terms);
                        let terms: Vec<(Vec<u64>, BigInt)> = ms
                            .into_iter()
                            .map(|e| {
                                let high = BigInt::from(draws.below(2) * draws.next()) << 64u32;
                                let c = high + BigInt::from(1 + draws.below(40));
                                (e, if draws.below(2) == 0 { -c } else { c })
                            })
                            .collect();
                        let num = BigInt::from(1 + draws.below(9));
                        let num = if draws.below(2) == 0 { -num } else { num };
                        Fmpq::new((num, BigInt::from(1 + draws.below(9))), terms)
                    })
                    .collect();
                gens.push(Fmpq::zero());
                let ctx = FmpqCtx {
                    zctx: ZCtx {
                        nvars: n as i64,
                        ord,
                    },
                };
                let c: *const c_void = (&raw const ctx).cast();
                let ptrs: Vec<*const c_void> =
                    gens.iter().map(|g| (&raw const *g).cast()).collect();
                let bridge = Bridge::Fmpq(FmpqBridge::new(&fmpq_fns()).unwrap());
                let (instance, order, contents) = unsafe { bridge.read(&ptrs, c) }.unwrap();
                let outcome = groebner(&instance, order, &cofactor_params()).unwrap();
                let (basis, cofactors) = (outcome.basis, outcome.cofactors.unwrap());
                for i in 0..basis.len() {
                    let mut element = Fmpq::zero();
                    unsafe { bridge.write(&basis, i, (&raw mut element).cast(), c) }.unwrap();
                    let mut sum = Value::new();
                    for (j, generator) in gens.iter().enumerate() {
                        // What a write replaces.
                        let junk = vec![(vec![9; n], BigInt::from(5))];
                        let mut entry = Fmpq::new((BigInt::from(3), BigInt::one()), junk);
                        let of = (&cofactors, &basis, &contents);
                        let out = (&raw mut entry).cast();
                        unsafe { bridge.write_cofactor(of, (i, j), out, c) }.unwrap();
                        // As FLINT holds a polynomial: integers of no common
                        // factor, the leading one positive, times a content in
                        // lowest terms, and zero as no integer times 0.
                        let integers = entry.integers();
                        let (num, den) = entry.content();
                        let canonical = if integers.is_empty() {
                            num.is_zero() && den.is_one()
                        } else {
                            let common = integers.iter().fold(BigInt::ZERO, |g, (_, x)| g.gcd(x));
                            common.is_one()
                                && integers[0].1.is_positive()
                                && !num.is_zero()
                                && den.is_positive()
                                && num.gcd(&den).is_one()
                        };
                        if !canonical {
                            failures.push(format!("{gens:?}, entry ({i}, {j}): {entry:?}"));
                        }
                        zeros += usize::from(integers.is_empty());
                        negatives += usize::from(num.is_negative());
                        add_product(&mut sum, &fmpq_value(&entry), &fmpq_value(generator), 0);
                    }
                    if sum != fmpq_value(&element) {
                        failures.push(format!("Q, {gens:?}, element {i}: {sum:?}"));
                    }
                }
            }
        }
    }
    if live_fmpz() != live {
        let left = live_fmpz() - live;
        failures.push(format!("{left} fmpz left unfreed"));
    }
    if zeros == 0 || negatives == 0 {
        failures.push(format!(
            "{zeros} zero entries, {negatives} negative contents"
        ));
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

#[test]
fn the_bridge_refuses_a_cofactor_it_cannot_write() {
    let mut failures = Vec::new();
    let mut check = |what: &str, got: Result<(), Refusal>, want: &str| {
        let want = Err(Refusal::Argument(want.to_string()));
        if got != want {
            failures.push(format!("{what}: {got:?}, not {want:?}"));
        }
    };
    let ctx = NmodCtx {
        nvars: 2,
        ord: ORD_LEX,
        modulus: 7,
    };
    let c: *const c_void = (&raw const ctx).cast();
    let q = FmpqCtx {
        zctx: ZCtx {
            nvars: 2,
            ord: ORD_LEX,
        },
    };
    let cq: *const c_void = (&raw const q).cast();
    let nmod = Bridge::Nmod(NmodBridge::new(&nmod_fns()).unwrap());
    let fmpq = Bridge::Fmpq(FmpqBridge::new(&fmpq_fns()).unwrap());

    let x = Nmod::new(vec![(vec![1, 0], 1)]);
    let (instance, order, contents) = unsafe { nmod.read(&[(&raw const x).cast()], c) }.unwrap();
    let outcome = groebner(&instance, order, &cofactor_params()).unwrap();
    let (basis, cofactors) = (outcome.basis, outcome.cofactors.unwrap());
    let half = Fmpq::new(
        (BigInt::one(), BigInt::from(2)),
        vec![(vec![1, 0], BigInt::one())],
    );
    let (instance, order, contents_q) =
        unsafe { fmpq.read(&[(&raw const half).cast()], cq) }.unwrap();
    let outcome = groebner(&instance, order, &cofactor_params()).unwrap();
    let (basis_q, cofactors_q) = (outcome.basis, outcome.cofactors.unwrap());
    let of = (&cofactors, &basis, &contents);
    let of_q = (&cofactors_q, &basis_q, &contents_q);

    let mut out = Nmod::new(vec![(vec![5, 5], 3)]);
    let o: *mut c_void = (&raw mut out).cast();
    let junk = vec![(vec![5, 5], BigInt::from(3))];
    let mut out_q = Fmpq::new((BigInt::one(), BigInt::one()), junk.clone());
    let oq: *mut c_void = (&raw mut out_q).cast();
    check(
        "a row past the last",
        unsafe { nmod.write_cofactor(of, (1, 0), o, c) },
        "entry (1, 0) past the cofactors' 1 rows of 1",
    );
    check(
        "a column past the last over Q",
        unsafe { fmpq.write_cofactor(of_q, (0, 1), oq, cq) },
        "entry (0, 1) past the cofactors' 1 rows of 1",
    );
    check(
        "NULL poly",
        unsafe { nmod.write_cofactor(of, (0, 0), std::ptr::null_mut(), c) },
        "poly is NULL",
    );
    check(
        "NULL ctx over Q",
        unsafe { fmpq.write_cofactor(of_q, (0, 0), oq, std::ptr::null()) },
        "ctx is NULL",
    );
    let three = NmodCtx {
        nvars: 3,
        ord: ORD_LEX,
        modulus: 7,
    };
    check(
        "another count of variables",
        unsafe { nmod.write_cofactor(of, (0, 0), o, (&raw const three).cast()) },
        "cofactors on 2 variables does not go into a context of 3",
    );
    check(
        "cofactors over GF(p) into an fmpq_mpoly",
        unsafe { fmpq.write_cofactor(of, (0, 0), oq, cq) },
        "cofactors over GF(p) does not go into an fmpq_mpoly",
    );
    check(
        "cofactors over Q into an nmod_mpoly",
        unsafe { nmod.write_cofactor(of_q, (0, 0), o, c) },
        "cofactors over Q does not go into an nmod_mpoly",
    );
    check(
        "cofactors over Q with a basis over GF(p)",
        unsafe { fmpq.write_cofactor((&cofactors_q, &basis, &contents_q), (0, 0), oq, cq) },
        "element 0 of a basis over Q has no leading integer",
    );
    if out.terms != [(vec![5, 5], 3)] || out_q.integers() != junk {
        failures.push(format!(
            "a refused write touched a polynomial: {out:?}, {out_q:?}"
        ));
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

#[test]
fn a_refused_read_over_q_frees_its_fmpz() {
    let mut failures = Vec::new();
    let live = live_fmpz();
    {
        let q = FmpqCtx {
            zctx: ZCtx {
                nvars: 2,
                ord: ORD_LEX,
            },
        };
        let c: *const c_void = (&raw const q).cast();
        let bridge = FmpqBridge::new(&fmpq_fns()).unwrap();
        // The first generator's read leaves the bridge's fmpz in use.
        let big = Fmpq::new(
            (BigInt::one(), BigInt::one()),
            vec![(vec![1, 0], BigInt::one() << 100u32)],
        );
        let mut far = Fmpq::zero();
        far.zpoly.fits = false;
        let first: *const c_void = (&raw const big).cast();
        for (second, want) in [
            (
                std::ptr::null(),
                Refusal::Argument("generator 1 is NULL".to_string()),
            ),
            ((&raw const far).cast(), unread(1)),
        ] {
            let got = unsafe { bridge.read(&[first, second], c) }.err();
            if got.as_ref() != Some(&want) {
                failures.push(format!("{got:?}, not {want:?}"));
            }
        }
    }
    if live_fmpz() != live {
        let left = live_fmpz() - live;
        failures.push(format!("{left} fmpz left unfreed"));
    }
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}
