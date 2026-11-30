//! sig-batched-rounds-threads, the item's test code: `Gf31`'s row operations, with and without
//! their requests for the lines of the row they subtract (`Field::asking`), return what a model
//! computed entry by entry returns, on rows of every length around their chunk of `STREAM_CHUNK`
//! entries, over narrow and wide columns, and on a dense slice that starts past column 0; and a
//! call on more than one thread, whose reductions ask, returns the basis of the call on one
//! thread, certified by the checker, with the call's bounds kept
//! (`iterations/0246-sig-batched-rounds-threads/plan.md`, _Test code_, 1 to 5). The oracle is the
//! model's arithmetic in `u64`, the call on one thread, and the checker. The systems are
//! `systems::dense` and `reduce_threads_tests::edge`, of no family of the instance corpus
//! (`WORKFLOW.md`, step 5), each call in milliseconds. Tests 2 to 5 set `FANOUT_FORCED`, so that
//! every round that may fan out does.

#![allow(
    clippy::cast_possible_truncation,
    reason = "test code: its casts narrow small indices, counts, and draws"
)]

use std::time::Duration;

use crate::band_tests::{PRIMES, multiplier};
use crate::fanout::FANOUT_FORCED;
use crate::field::{BAND, Field, Gf31, STREAM_CHUNK};
use crate::id::{Column, MonoId};
use crate::q_replays_threads_tests::{COUNTS, SEEDS, basis, count};
use crate::reduce_threads_tests::{CancelAtRound, edge, params};
use crate::shared_round_setup_tests::BANDLESS;
use crate::shared_tests::{COMBINING, stop_of};
use crate::systems::{Rng, dense};
use crate::{Cancel, CheckerMode, ReportSink, Stop, Threads, groebner};

/// The first columns of test 1's dense slices: column 0, and two past it, as a thread's range of
/// a dense row shared over threads starts.
const STARTS: [usize; 3] = [0, 5, 1000];

/// The rounds of row operations test 1 runs into one dense row and one band before it reads them.
const ROUNDS: usize = 6;

/// The lengths of test 1's rows: none, one entry, the four entries of a turn, those around one,
/// two, four, and eight chunks of `STREAM_CHUNK` entries, and rows of many chunks.
fn lengths() -> Vec<usize> {
    let mut out = vec![0, 1, 3, 4, 5, 300, 1000];
    for chunks in [1, 2, 4, 8] {
        let n = chunks * STREAM_CHUNK;
        out.extend([n - 1, n, n + 1]);
    }
    out.sort_unstable();
    out
}

/// A random sparse row of `len` entries: increasing columns of `[at, at + width)`, each column
/// of the range as likely as another, and nonzero coefficients. `width` is at least `len`.
fn sparse<I: Column>(
    f: &Gf31,
    rng: &mut Rng,
    len: usize,
    (at, width): (usize, usize),
) -> (Vec<I>, Vec<u32>) {
    let p = f.characteristic();
    let (mut cols, mut coefs) = (Vec::with_capacity(len), Vec::with_capacity(len));
    for c in 0..width {
        let (need, left) = (len - cols.len(), width - c);
        if rng.below(left as u64) < need as u64 {
            cols.push(I::of(at + c));
            coefs.push(f.coef(1 + rng.below(p - 1)));
        }
    }
    assert_eq!(cols.len(), len, "a row of {len} entries");
    (cols, coefs)
}

// sig-batched-rounds-threads.11 practice-checked: testing against a reference model -- the test code checks the row operations against a model computed entry by entry in `u64`, and calls on threads against the call on one thread and the checker, not the row operations against `sub_mul` of the same file alone, as `band_tests.rs` checks the band, since the item changes every row operation of `Gf31` at once (not measured)
/// e − c·v modulo p, for e, c, and v in [0, p), p below 2^31.
fn model_sub(e: u64, c: u32, v: u32, p: u64) -> u64 {
    (e + p - u64::from(c) * u64::from(v) % p) % p
}

/// Test 1's cases over GF(p) with columns of type `I`, the field asking as `asks` says: for each
/// start of `STARTS` and each length of `lengths`, a dense row and a band of residues drawn in
/// [0, p) take `ROUNDS` rounds, each a fresh row of that length subtracted by `sub_mul_at`, by
/// `sub_mul_band_at`, and from one band row by `sub_mul_band_row_at`; then every entry read by
/// `take` is the model's.
fn row_operations<I: Column>(p: u64, kind: &str, asks: bool) {
    let f = Gf31::new(p).expect("a prime below 2^31").asking(asks);
    let mut rng = Rng::new(p.rotate_left(17) ^ 0x51b8 ^ kind.len() as u64);
    for at in STARTS {
        for len in lengths() {
            let name =
                format!("p {p}, {kind} columns, asking {asks}, {len} entries from column {at}");
            let width = 2 * len + 8;
            // Lane k below BAND is band row k, lane BAND the dense row.
            let mut model = vec![[0u64; BAND + 1]; width];
            let mut dense = vec![0i64; width];
            let mut band = vec![[0i64; BAND]; width];
            for c in 0..width {
                for k in 0..=BAND {
                    let v = rng.below(p);
                    model[c][k] = v;
                    if k == BAND {
                        dense[c] = v.cast_signed();
                    } else {
                        band[c][k] = v.cast_signed();
                    }
                }
            }
            for _ in 0..ROUNDS {
                let (cols, coefs) = sparse::<I>(&f, &mut rng, len, (at, width));
                let one = multiplier(&f, &mut rng);
                let all: [u32; BAND] = std::array::from_fn(|_| multiplier(&f, &mut rng));
                let k = rng.below(BAND as u64) as usize;
                let row = multiplier(&f, &mut rng);
                // SAFETY: every column lies in [at, at + width), the dense row's and the band's
                // columns, a coefficient each, and k < BAND.
                unsafe {
                    f.sub_mul_at(&mut dense, &cols, &coefs, one, at);
                    f.sub_mul_band_at(&mut band, &cols, &coefs, &all, at);
                    f.sub_mul_band_row_at(&mut band, k, &cols, &coefs, row, at);
                }
                for (col, &v) in cols.iter().zip(&coefs) {
                    let m = &mut model[col.column() - at];
                    m[BAND] = model_sub(m[BAND], one, v, p);
                    for (lane, &c) in all.iter().enumerate() {
                        m[lane] = model_sub(m[lane], c, v, p);
                    }
                    m[k] = model_sub(m[k], row, v, p);
                }
            }
            for c in 0..width {
                assert_eq!(
                    u64::from(f.take(&mut dense[c])),
                    model[c][BAND],
                    "{name}: the dense row at {c}"
                );
                for k in 0..BAND {
                    assert_eq!(
                        u64::from(f.take(&mut band[c][k])),
                        model[c][k],
                        "{name}: band row {k} at {c}"
                    );
                }
            }
        }
    }
}

/// Test 1, sig-batched-rounds-threads.1, .3, .4, .9, and .10: `Gf31`'s row operations against the
/// model, over the primes of `band_tests::PRIMES`, on both sides of 2^16, with narrow and wide
/// columns, asking and not.
#[test]
fn row_operations_agree_with_a_model() {
    for p in PRIMES {
        for asks in [false, true] {
            row_operations::<u16>(p, "narrow", asks);
            row_operations::<MonoId>(p, "wide", asks);
        }
    }
}

/// The systems of tests 2 and 3 over p under seed, with their names.
fn systems(p: u64, seed: u64) -> [(String, String); 2] {
    [
        (format!("dense(6, 3, {p}, {seed})"), dense(6, 3, p, seed)),
        (format!("dense(5, 4, {p}, {seed})"), dense(5, 4, p, seed)),
    ]
}

/// Test 2, sig-batched-rounds-threads.1 and .11: `dense(6, 3, p, seed)` and `dense(5, 4, p,
/// seed)` over each of `COMBINING`, the seeds of `SEEDS`, signatures on and off, on the thread
/// counts of `COUNTS`: the basis of the call on one thread.
#[test]
fn calls_on_threads() {
    FANOUT_FORCED.set(true);
    for p in COMBINING {
        for seed in SEEDS {
            for (name, text) in systems(p, seed) {
                for signatures in [true, false] {
                    let case = format!("{name}, signatures {signatures}");
                    let one = basis(&case, &groebner(&text, &params(count(1), seed, signatures)));
                    for n in COUNTS {
                        let got = groebner(&text, &params(count(n), seed, signatures));
                        assert_eq!(basis(&case, &got), one, "{case}, {n} threads");
                    }
                }
            }
        }
    }
    FANOUT_FORCED.set(false);
}

/// Test 3, sig-batched-rounds-threads.1: `dense(4, 4, 65521, seed)` and `dense(5, 3, 2^31 − 1,
/// seed)`, the seeds of `SEEDS`, with cofactors and the exact checker, on one thread and on
/// eight: certified, and on eight threads the basis of the call on one.
#[test]
#[cfg_attr(
    not(all(feature = "cofactors", feature = "checker")),
    ignore = "the build leaves out the cofactors or the checker"
)]
fn calls_are_certified() {
    FANOUT_FORCED.set(true);
    for seed in SEEDS {
        for (p, text) in [
            (65521u64, dense(4, 4, 65521, seed)),
            (2_147_483_647, dense(5, 3, 2_147_483_647, seed)),
        ] {
            let with = |threads: Threads| {
                let mut q = params(threads, seed, true);
                q.options.cofactors = true;
                q.options.checker = Some(CheckerMode::Exact);
                groebner(&text, &q).unwrap_or_else(|e| panic!("over {p}, seed {seed}: {e:?}"))
            };
            let (a, b) = (with(count(1)), with(count(8)));
            assert_eq!(b.basis, a.basis, "over {p}, seed {seed}");
        }
    }
    FANOUT_FORCED.set(false);
}

/// Test 4, sig-batched-rounds-threads.1: the edge cases over 65521, 2^31 − 1, 2^61 − 1, 2, and ℚ
/// on the thread counts of `COUNTS`, signatures on and off: the basis of the call on one thread.
#[test]
fn edge_cases_on_threads() {
    FANOUT_FORCED.set(true);
    for p in [65521, 2_147_483_647, BANDLESS, 2, 0] {
        for (name, text) in edge(p) {
            for signatures in [true, false] {
                let case = format!("{name} over {p}, signatures {signatures}");
                let one = basis(&case, &groebner(&text, &params(count(1), 1, signatures)));
                for n in COUNTS {
                    let got = basis(&case, &groebner(&text, &params(count(n), 1, signatures)));
                    assert_eq!(got, one, "{case}, {n} threads");
                }
            }
        }
    }
    FANOUT_FORCED.set(false);
}

/// Test 5, sig-batched-rounds-threads.1: on 3 threads, signatures on, `dense(6, 3, 65521, 1)`: a
/// cancel the report's sink raises at the first `round` line returns `Cancel`, a deadline of 1 ms
/// `Deadline`, and a memory ceiling of one page `Memory`; a call after each returns the basis of
/// the call on one thread.
#[test]
fn bounds_on_threads() {
    FANOUT_FORCED.set(true);
    let text = dense(6, 3, 65521, 1);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1, true)));
    let again = || basis("again", &groebner(&text, &params(count(3), 1, true)));
    let cancel = Cancel::new();
    let mut p = params(count(3), 1, true);
    p.options.cancel = Some(cancel.clone());
    p.options.report_sink = Some(ReportSink::new(CancelAtRound(cancel)));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(3), 1, true);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(
        stop_of(&got).map(|(s, _)| s),
        Some(Stop::Deadline),
        "{got:?}"
    );
    assert_eq!(again(), one);
    let mut p = params(count(3), 1, true);
    p.options.memory = Some(4096);
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|(s, _)| s), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
    FANOUT_FORCED.set(false);
}
