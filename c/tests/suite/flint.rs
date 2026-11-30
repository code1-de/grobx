//! The C interface's FLINT calls against the fake FLINT of grobx's tests of
//! the bridge: the basis they write is the basis of the same generators as an
//! instance text, and each refuses what it cannot take. `tests/flint/`
//! runs the header against FLINT itself.

use std::ffi::{CStr, c_void};
use std::mem::MaybeUninit;
use std::ptr;

use grobx::bridge::flint::{ORD_DEGREVLEX, ORD_LEX, grobx_nmod_mpoly_fns};
use grobx::{MonomialOrder, Params, Threads};
use grobxc::{
    GROBX_ARGUMENT, GROBX_CHARACTERISTIC, GROBX_CHECKER_ON, GROBX_COFACTORS, GROBX_GREVLEX,
    GROBX_OK, GROBX_STOP_DEADLINE, GROBX_STOP_NONE, GROBX_STOPPED, grobx_basis_len,
    grobx_basis_write_fmpq_mpoly, grobx_basis_write_nmod_mpoly, grobx_cofactors_columns,
    grobx_cofactors_write_fmpq_mpoly, grobx_cofactors_write_nmod_mpoly, grobx_flint_result,
    grobx_flint_result_free, grobx_groebner_fmpq_mpoly, grobx_groebner_nmod_mpoly, grobx_params,
    grobx_params_new,
};
use num_bigint::BigInt;
use num_traits::{One, Zero};

use crate::fake::{
    Fmpq, FmpqCtx, Nmod, NmodCtx, Value, ZCtx, add_product, fmpq_fns, fmpq_value, live_fmpz,
    nmod_fns, nmod_value,
};
use crate::texts::{basis_text, instance_text, poly_text};

/// A call of the C interface that writes the result it is given.
type Call<'a> = &'a dyn Fn(*mut grobx_flint_result) -> i32;

/// The cyclic system of four variables, over GF(p) or Q.
fn cyclic() -> Vec<Vec<(Vec<u64>, i64)>> {
    let mut out = Vec::new();
    for k in 1..4 {
        out.push(
            (0..4)
                .map(|start| {
                    let mut e = vec![0; 4];
                    for j in 0..k {
                        e[(start + j) % 4] = 1;
                    }
                    (e, 1)
                })
                .collect(),
        );
    }
    out.push(vec![(vec![1, 1, 1, 1], 1), (vec![0, 0, 0, 0], -1)]);
    out
}

/// The cyclic system as fake `nmod_mpoly`s mod `p`.
fn cyclic_nmod(p: u64) -> Vec<Nmod> {
    cyclic()
        .into_iter()
        .map(|terms| {
            let terms = terms
                .into_iter()
                .map(|(e, c)| (e, c.rem_euclid(p as i64) as u64))
                .collect();
            Nmod::new(terms)
        })
        .collect()
}

/// The basis text the core computes of `polys` over `p` in `order`.
fn text_basis(polys: &[String], p: u64, order: MonomialOrder) -> String {
    let params = Params::new(order, Threads::Count(1.try_into().unwrap()), 3);
    grobx::groebner(&instance_text(4, p, polys), &params)
        .unwrap()
        .basis
}

/// The status and the result of `call`.
fn called(call: Call<'_>) -> (i32, grobx_flint_result) {
    let mut result = MaybeUninit::<grobx_flint_result>::uninit();
    let status = call(result.as_mut_ptr());
    (status, unsafe { result.assume_init() })
}

fn message(result: &grobx_flint_result) -> String {
    if result.error.is_null() {
        return "no message".to_string();
    }
    unsafe { CStr::from_ptr(result.error) }
        .to_string_lossy()
        .into_owned()
}

#[test]
fn a_flint_call_writes_the_basis_of_its_text() {
    let mut failures = Vec::new();
    let params = grobx_params_new(GROBX_GREVLEX, 1, 3);
    let params = &raw const params;

    // Over GF(65521) in lex, whose order the context gives, not params.
    let p = 65_521;
    let gens = cyclic_nmod(p);
    let ctx = NmodCtx {
        nvars: 4,
        ord: ORD_LEX,
        modulus: p,
    };
    let ptrs: Vec<*const c_void> = gens.iter().map(|g| (&raw const *g).cast()).collect();
    let c: *const c_void = (&raw const ctx).cast();
    let fns = nmod_fns();
    let fns = &raw const fns;
    let (status, mut result) = called(&|r| unsafe {
        grobx_groebner_nmod_mpoly(ptrs.as_ptr(), ptrs.len(), c, fns, params, r)
    });
    if status == GROBX_OK && result.stopped == GROBX_STOP_NONE {
        let n = unsafe { grobx_basis_len(result.basis) };
        let mut out = vec![Nmod::default(); n];
        for (i, o) in out.iter_mut().enumerate() {
            let written = unsafe {
                grobx_basis_write_nmod_mpoly(result.basis, i, (&raw mut *o).cast(), c, fns)
            };
            if written != GROBX_OK {
                failures.push(format!("the write of element {i}: {written}"));
            }
        }
        let elements: Vec<Vec<(Vec<u64>, BigInt)>> = out
            .iter()
            .map(|o| {
                o.terms
                    .iter()
                    .map(|(e, v)| (e.clone(), BigInt::from(*v)))
                    .collect()
            })
            .collect();
        let polys: Vec<String> = gens.iter().map(|g| poly_text(&g.terms)).collect();
        let want = text_basis(&polys, p, MonomialOrder::Lex);
        let got = basis_text(&elements);
        if got != want {
            failures.push(format!("over GF(p): {got}, not {want}"));
        }
    } else {
        failures.push(format!(
            "over GF(p): status {status}: {why}",
            why = message(&result)
        ));
    }
    unsafe { grobx_flint_result_free(&raw mut result) };

    // Over Q in grevlex, each generator its content times its integers.
    let gens: Vec<Fmpq> = cyclic()
        .into_iter()
        .map(|terms| {
            let terms = terms
                .into_iter()
                .map(|(e, c)| (e, BigInt::from(c * 3)))
                .collect();
            Fmpq::new((BigInt::one(), BigInt::from(7)), terms)
        })
        .collect();
    let ctx = FmpqCtx {
        zctx: ZCtx {
            nvars: 4,
            ord: ORD_DEGREVLEX,
        },
    };
    let ptrs: Vec<*const c_void> = gens.iter().map(|g| (&raw const *g).cast()).collect();
    let c: *const c_void = (&raw const ctx).cast();
    let fns = fmpq_fns();
    let fns = &raw const fns;
    let (status, mut result) = called(&|r| unsafe {
        grobx_groebner_fmpq_mpoly(ptrs.as_ptr(), ptrs.len(), c, fns, params, r)
    });
    if status == GROBX_OK {
        let n = unsafe { grobx_basis_len(result.basis) };
        let mut out: Vec<Fmpq> = (0..n).map(|_| Fmpq::zero()).collect();
        for (i, o) in out.iter_mut().enumerate() {
            let written = unsafe {
                grobx_basis_write_fmpq_mpoly(result.basis, i, (&raw mut *o).cast(), c, fns)
            };
            if written != GROBX_OK {
                failures.push(format!("the write of element {i} over Q: {written}"));
            }
        }
        let elements: Vec<Vec<(Vec<u64>, BigInt)>> = out.iter().map(Fmpq::integers).collect();
        let polys: Vec<String> = cyclic().iter().map(|t| poly_text(t)).collect();
        let want = text_basis(&polys, 0, MonomialOrder::Grevlex);
        let got = basis_text(&elements);
        if got != want {
            failures.push(format!("over Q: {got}, not {want}"));
        }
        // Monic: the content is 1 over the leading integer.
        for o in &out {
            let lead = o
                .integers()
                .first()
                .map_or(BigInt::zero(), |(_, c)| c.clone());
            if o.content() != (BigInt::one(), lead.clone()) {
                failures.push(format!(
                    "over Q: content {content:?}, not 1/{lead}",
                    content = o.content()
                ));
            }
        }
    } else {
        failures.push(format!(
            "over Q: status {status}: {why}",
            why = message(&result)
        ));
    }
    unsafe { grobx_flint_result_free(&raw mut result) };
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

#[test]
fn a_flint_call_refuses_what_it_cannot_take() {
    let mut failures = Vec::new();
    let gens = cyclic_nmod(65_521);
    let ctx = NmodCtx {
        nvars: 4,
        ord: ORD_DEGREVLEX,
        modulus: 65_521,
    };
    let ptrs: Vec<*const c_void> = gens.iter().map(|g| (&raw const *g).cast()).collect();
    let g = ptrs.as_ptr();
    let c: *const c_void = (&raw const ctx).cast();
    let fns = nmod_fns();
    let fns = &raw const fns;
    let ok = grobx_params_new(GROBX_GREVLEX, 1, 3);
    let mut cofactors = ok;
    cofactors.flags |= GROBX_COFACTORS;
    let mut checker = ok;
    checker.checker = GROBX_CHECKER_ON;
    let mut stopped = ok;
    stopped.deadline = 0;
    let (ok, checker, cofactors, stopped): (*const grobx_params, _, _, _) = (
        &raw const ok,
        &raw const checker,
        &raw const cofactors,
        &raw const stopped,
    );
    let missing = grobx_nmod_mpoly_fns {
        zero: None,
        ..nmod_fns()
    };
    let missing = &raw const missing;
    let composite = NmodCtx {
        nvars: 4,
        ord: ORD_DEGREVLEX,
        modulus: 15,
    };
    let composite: *const c_void = (&raw const composite).cast();
    let with_null = [ptrs[0], ptr::null()];
    let with_null = with_null.as_ptr();
    let cases: [(&str, i32, Call<'_>); 7] = [
        ("NULL gens", GROBX_ARGUMENT, &|r| unsafe {
            grobx_groebner_nmod_mpoly(ptr::null(), 4, c, fns, ok, r)
        }),
        ("a NULL generator", GROBX_ARGUMENT, &|r| unsafe {
            grobx_groebner_nmod_mpoly(with_null, 2, c, fns, ok, r)
        }),
        ("NULL ctx", GROBX_ARGUMENT, &|r| unsafe {
            grobx_groebner_nmod_mpoly(g, 4, ptr::null(), fns, ok, r)
        }),
        ("NULL fns", GROBX_ARGUMENT, &|r| unsafe {
            grobx_groebner_nmod_mpoly(g, 4, c, ptr::null(), ok, r)
        }),
        ("NULL params", GROBX_ARGUMENT, &|r| unsafe {
            grobx_groebner_nmod_mpoly(g, 4, c, fns, ptr::null(), r)
        }),
        ("a NULL function", GROBX_ARGUMENT, &|r| unsafe {
            grobx_groebner_nmod_mpoly(g, 4, c, missing, ok, r)
        }),
        ("a modulus 15", GROBX_CHARACTERISTIC, &|r| unsafe {
            grobx_groebner_nmod_mpoly(g, 4, composite, fns, ok, r)
        }),
    ];
    for (what, want, call) in cases {
        let (status, mut result) = called(call);
        if status != want || !result.basis.is_null() || result.error.is_null() {
            failures.push(format!(
                "{what}: status {status}, not {want}: {why}",
                why = message(&result)
            ));
        }
        unsafe { grobx_flint_result_free(&raw mut result) };
    }
    // The checker rules on FLINT's polynomials and accepts their basis.
    let (status, mut result) =
        called(&|r| unsafe { grobx_groebner_nmod_mpoly(g, 4, c, fns, checker, r) });
    if status != GROBX_OK || result.basis.is_null() || !result.flaw.is_null() {
        failures.push(format!(
            "the checker: status {status}: {why}",
            why = message(&result)
        ));
    }
    unsafe { grobx_flint_result_free(&raw mut result) };
    // The cofactors come with the basis, a column per generator.
    let (status, mut result) =
        called(&|r| unsafe { grobx_groebner_nmod_mpoly(g, 4, c, fns, cofactors, r) });
    let columns = unsafe { grobx_cofactors_columns(result.cofactors) };
    if status != GROBX_OK || result.cofactors.is_null() || columns != 4 {
        failures.push(format!(
            "the cofactors: status {status}, {columns} columns: {why}",
            why = message(&result)
        ));
    }
    unsafe { grobx_flint_result_free(&raw mut result) };
    let null_result = unsafe { grobx_groebner_nmod_mpoly(g, 4, c, fns, ok, ptr::null_mut()) };
    if null_result != GROBX_ARGUMENT {
        failures.push(format!("a NULL result: {null_result}"));
    }

    // What a write refuses, the polynomial untouched.
    let (status, mut result) =
        called(&|r| unsafe { grobx_groebner_nmod_mpoly(g, 4, c, fns, ok, r) });
    if status == GROBX_OK {
        let basis = result.basis;
        let n = unsafe { grobx_basis_len(basis) };
        let mut out = Nmod::new(vec![(vec![5, 5, 5, 5], 3)]);
        let o: *mut c_void = (&raw mut out).cast();
        let q = FmpqCtx {
            zctx: ZCtx {
                nvars: 4,
                ord: ORD_DEGREVLEX,
            },
        };
        let mut out_q = Fmpq::zero();
        let q_fns = fmpq_fns();
        let writes = [
            ("past the last", unsafe {
                grobx_basis_write_nmod_mpoly(basis, n, o, c, fns)
            }),
            ("of NULL", unsafe {
                grobx_basis_write_nmod_mpoly(ptr::null(), 0, o, c, fns)
            }),
            ("into NULL", unsafe {
                grobx_basis_write_nmod_mpoly(basis, 0, ptr::null_mut(), c, fns)
            }),
            ("through NULL", unsafe {
                grobx_basis_write_nmod_mpoly(basis, 0, o, c, ptr::null())
            }),
            ("into an fmpq_mpoly", unsafe {
                grobx_basis_write_fmpq_mpoly(
                    basis,
                    0,
                    (&raw mut out_q).cast(),
                    (&raw const q).cast(),
                    &raw const q_fns,
                )
            }),
        ];
        for (what, got) in writes {
            if got != GROBX_ARGUMENT {
                failures.push(format!("a write {what}: {got}"));
            }
        }
        if out.terms != [(vec![5, 5, 5, 5], 3)] || !out_q.integers().is_empty() {
            failures.push("a refused write touched the polynomial".to_string());
        }
    } else {
        failures.push(format!("cyclic-4: {status}: {why}", why = message(&result)));
    }
    unsafe { grobx_flint_result_free(&raw mut result) };
    unsafe { grobx_flint_result_free(&raw mut result) };
    unsafe { grobx_flint_result_free(ptr::null_mut()) };
    if unsafe { grobx_basis_len(ptr::null()) } != 0 {
        failures.push("the length of NULL".to_string());
    }

    // A deadline 0 stops the call: GROBX_STOPPED, the error's message, no basis.
    let (status, mut result) =
        called(&|r| unsafe { grobx_groebner_nmod_mpoly(g, 4, c, fns, stopped, r) });
    if status != GROBX_STOPPED
        || !result.basis.is_null()
        || result.stopped != GROBX_STOP_DEADLINE
        || !result.flaw.is_null()
        || result.error.is_null()
    {
        failures.push(format!(
            "a deadline 0: {status}, stopped {stop}",
            stop = result.stopped
        ));
    }
    unsafe { grobx_flint_result_free(&raw mut result) };
    assert!(
        failures.is_empty(),
        "{failed}",
        failed = failures.join("\n")
    );
}

#[test]
fn a_flint_call_writes_cofactors_that_give_its_basis() {
    let mut failures = Vec::new();
    let mut params = grobx_params_new(GROBX_GREVLEX, 1, 3);
    params.flags |= GROBX_COFACTORS;
    let params = &raw const params;

    let p = 65_521;
    let gens = cyclic_nmod(p);
    let ctx = NmodCtx {
        nvars: 4,
        ord: ORD_DEGREVLEX,
        modulus: p,
    };
    let ptrs: Vec<*const c_void> = gens.iter().map(|g| (&raw const *g).cast()).collect();
    let c: *const c_void = (&raw const ctx).cast();
    let fns = nmod_fns();
    let fns = &raw const fns;
    let (status, mut result) = called(&|r| unsafe {
        grobx_groebner_nmod_mpoly(ptrs.as_ptr(), ptrs.len(), c, fns, params, r)
    });
    if status == GROBX_OK {
        let cofactors = result.cofactors;
        let n = unsafe { grobx_basis_len(result.basis) };
        for i in 0..n {
            let mut element = Nmod::default();
            let out = (&raw mut element).cast();
            let mut statuses =
                vec![unsafe { grobx_basis_write_nmod_mpoly(result.basis, i, out, c, fns) }];
            let mut sum = Value::new();
            for (j, generator) in gens.iter().enumerate() {
                let mut entry = Nmod::default();
                let out = (&raw mut entry).cast();
                statuses.push(unsafe {
                    grobx_cofactors_write_nmod_mpoly(cofactors, i, j, out, c, fns)
                });
                add_product(&mut sum, &nmod_value(&entry), &nmod_value(generator), p);
            }
            if statuses.iter().any(|&s| s != GROBX_OK) || sum != nmod_value(&element) {
                failures.push(format!("over GF(p), element {i}: {statuses:?}, {sum:?}"));
            }
        }
        let mut entry = Nmod::default();
        let out: *mut c_void = (&raw mut entry).cast();
        let refused = [
            ("of NULL", unsafe {
                grobx_cofactors_write_nmod_mpoly(ptr::null(), 0, 0, out, c, fns)
            }),
            ("past the matrix", unsafe {
                grobx_cofactors_write_nmod_mpoly(cofactors, n, 0, out, c, fns)
            }),
            ("through NULL", unsafe {
                grobx_cofactors_write_nmod_mpoly(cofactors, 0, 0, out, c, ptr::null())
            }),
        ];
        for (what, got) in refused {
            if got != GROBX_ARGUMENT {
                failures.push(format!("a cofactor write {what}: {got}"));
            }
        }
    } else {
        failures.push(format!(
            "over GF(p): status {status}: {why}",
            why = message(&result)
        ));
    }
    unsafe { grobx_flint_result_free(&raw mut result) };

    let live = live_fmpz();
    {
        let gens: Vec<Fmpq> = cyclic()
            .into_iter()
            .map(|terms| {
                let terms = terms
                    .into_iter()
                    .map(|(e, c)| (e, BigInt::from(c * 3)))
                    .collect();
                Fmpq::new((BigInt::from(-2), BigInt::from(7)), terms)
            })
            .collect();
        let ctx = FmpqCtx {
            zctx: ZCtx {
                nvars: 4,
                ord: ORD_DEGREVLEX,
            },
        };
        let ptrs: Vec<*const c_void> = gens.iter().map(|g| (&raw const *g).cast()).collect();
        let c: *const c_void = (&raw const ctx).cast();
        let fns = fmpq_fns();
        let fns = &raw const fns;
        let (status, mut result) = called(&|r| unsafe {
            grobx_groebner_fmpq_mpoly(ptrs.as_ptr(), ptrs.len(), c, fns, params, r)
        });
        if status == GROBX_OK {
            let cofactors = result.cofactors;
            for i in 0..unsafe { grobx_basis_len(result.basis) } {
                let mut element = Fmpq::zero();
                let out = (&raw mut element).cast();
                let mut statuses =
                    vec![unsafe { grobx_basis_write_fmpq_mpoly(result.basis, i, out, c, fns) }];
                let mut sum = Value::new();
                for (j, generator) in gens.iter().enumerate() {
                    let mut entry = Fmpq::zero();
                    let out = (&raw mut entry).cast();
                    statuses.push(unsafe {
                        grobx_cofactors_write_fmpq_mpoly(cofactors, i, j, out, c, fns)
                    });
                    add_product(&mut sum, &fmpq_value(&entry), &fmpq_value(generator), 0);
                }
                if statuses.iter().any(|&s| s != GROBX_OK) || sum != fmpq_value(&element) {
                    failures.push(format!("over Q, element {i}: {statuses:?}, {sum:?}"));
                }
            }
        } else {
            failures.push(format!(
                "over Q: status {status}: {why}",
                why = message(&result)
            ));
        }
        unsafe { grobx_flint_result_free(&raw mut result) };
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
