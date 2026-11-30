//! checker-stop-latency, the checker's test code: the check counts its work
//! in units, about a term's work each, and asks its poll once per 4096
//! units, so that one step whose work is a long polynomial no longer passes
//! as one (checker-stop-latency.1 to .12). On texts built so that one step
//! of a reading, an expansion, or an extraction takes N terms, the check asks its poll at least once per 4096 terms it
//! reads and writes; a poll that answers true anywhere stops the check; a
//! reading error before a stop is the error; and the edge cases of
//! `OBJECTIVES.md` (plan.md, _Test code_, 1 to 4).

use std::cell::Cell;

use crate::checker::check::side;
use crate::checker::field::Field;
use crate::checker::gfp::Gfp;
use crate::checker::poll::Poll;
use crate::checker::tests::common::{check, check_polled, parts, seed_of};
use crate::checker::{
    Error, Flaw, Mode, Order, Part, Verdict, cheap, check_polled as check_parts, gf2x, read,
};
use crate::terms::{Basis, Instance};

/// The units between two calls of the poll (`Poll`).
const STEPS: usize = 4096;

/// The terms of the long polynomials.
const N: usize = 1 << 15;

/// The characteristics the cases are read over: GF(65521), GF(2^31 − 1),
/// and ℚ.
const FIELDS: [u64; 3] = [65521, (1 << 31) - 1, 0];

/// x^(n−1) + … + x + 1, its terms in decreasing order, each times `x^shift`
/// and `y` where `y` is set.
fn powers(n: usize, shift: usize, y: bool) -> String {
    let mut out = String::new();
    for i in (0..n).rev() {
        if !out.is_empty() {
            out.push('+');
        }
        let e = i + shift;
        let x = match e {
            0 => String::new(),
            1 => "x".to_string(),
            e => format!("x^{e}"),
        };
        match (y, x.is_empty()) {
            (false, true) => out.push('1'),
            (false, false) => out.push_str(&x),
            (true, true) => out.push('y'),
            (true, false) => {
                out.push_str("y*");
                out.push_str(&x);
            }
        }
    }
    out
}

/// A case: its texts, the verdict the check gives, and the terms its
/// texts hold and the terms its expansions write, each at the least.
struct Case {
    name: &'static str,
    instance: String,
    basis: String,
    cofactors: String,
    verdict: Verdict,
    read: usize,
    written: usize,
}

const ACCEPT: Verdict = Verdict {
    groebner: Ok(()),
    reduced: Ok(()),
};

/// The cases over the characteristic p, each with N-term polynomials.
fn cases(p: u64) -> Vec<Case> {
    let c = powers(N, 0, false);
    // 1 − c: the constant cancels.
    let minus = format!(
        "-{terms}",
        terms = powers(N - 1, 1, false).replace('+', "-")
    );
    vec![
        // c·f + (1 − c)·f = g, f = g = x − 1: the row's expansion writes
        // 4N − 2 products and g's two terms, which cancel to zero.
        Case {
            name: "long entries",
            instance: format!("x\n{p}\nx-1,\nx-1\n"),
            basis: "[x-1]:\n".to_string(),
            cofactors: format!("[[{c},{minus}]]:\n"),
            verdict: ACCEPT,
            read: 2 * N,
            written: 4 * N,
        },
        // A row past the last element is read and not expanded.
        Case {
            name: "a row past the last",
            instance: format!("x\n{p}\nx-1\n"),
            basis: "[x-1]:\n".to_string(),
            cofactors: format!("[[1],\n[{c}]]:\n"),
            verdict: Verdict {
                groebner: Err(Flaw::Shape),
                reduced: Ok(()),
            },
            read: N,
            written: 0,
        },
        // F = G = {c}: the generator reduces by g in one step, and the row
        // 1·f − g cancels.
        Case {
            name: "a long element",
            instance: format!("x\n{p}\n{c}\n"),
            basis: format!("[{c}]:\n"),
            cofactors: "[[1]]:\n".to_string(),
            verdict: ACCEPT,
            read: 2 * N,
            written: 4 * N - 4,
        },
        // F = G = {x·c, y·c}: the S-polynomial y·(x·c) − x·(y·c) cancels to
        // zero, over GF(p) as the geobucket merges its second summand, over
        // ℚ in the extraction of its first step.
        Case {
            name: "an S-pair of long elements",
            instance: format!(
                "x,y\n{p}\n{xc},\n{yc}\n",
                xc = powers(N, 1, false),
                yc = powers(N, 0, true)
            ),
            basis: format!(
                "[{yc},\n{xc}]:\n",
                yc = powers(N, 0, true),
                xc = powers(N, 1, false)
            ),
            cofactors: "[[0,1],\n[1,0]]:\n".to_string(),
            verdict: ACCEPT,
            read: 4 * N,
            written: 8 * N - 4,
        },
    ]
}

/// The verdict of a check whose poll never stops, and how often it asked.
fn counted(case: &Case, mode: Mode) -> (Result<Option<Verdict>, Error>, usize) {
    let mut polls = 0;
    let got = check_polled(
        &case.instance,
        &case.basis,
        &case.cofactors,
        &Order::Grevlex,
        mode,
        &mut || {
            polls += 1;
            false
        },
    );
    (got, polls)
}

/// Test 1, .1 to .12: on each case, field, and mode, a poll that never
/// stops leaves `check`'s verdict, and the check asks it at least once per
/// `STEPS` terms it reads and writes: the texts' terms and the
/// expansions'.
#[test]
fn the_check_polls_as_it_reads_and_expands() {
    for p in FIELDS {
        for case in cases(p) {
            let mode = Mode::Exact;
            let want = check(
                &case.instance,
                &case.basis,
                &case.cofactors,
                &Order::Grevlex,
                mode,
            );
            assert_eq!(
                want,
                Ok(case.verdict.clone()),
                "{name} over {p} in {mode:?}",
                name = case.name
            );
            let (got, polls) = counted(&case, mode);
            assert_eq!(
                got,
                want.map(Some),
                "{name} over {p} in {mode:?}",
                name = case.name
            );
            let work = case.read + case.written;
            assert!(
                polls >= work / STEPS,
                "{name} over {p} in {mode:?}: {polls} polls for {work} terms",
                name = case.name
            );
        }
    }
}

/// Test 2, .2 to .12: a poll that answers true at its k-th call, k the
/// first, a quarter, half, three quarters, and the last of the calls of a
/// check that never stops, stops the check with `Ok(None)`, and is not
/// called again: inside the readings,
/// the expansions, the extractions, and the heap.
#[test]
fn a_poll_that_answers_true_anywhere_stops_the_check() {
    for p in FIELDS {
        for case in cases(p) {
            let mode = Mode::Exact;
            let (_, total) = counted(&case, mode);
            for k in [1, total / 4, total / 2, 3 * total / 4, total] {
                if k == 0 {
                    continue;
                }
                let mut calls = 0;
                let got = check_polled(
                    &case.instance,
                    &case.basis,
                    &case.cofactors,
                    &Order::Grevlex,
                    mode,
                    &mut || {
                        calls += 1;
                        calls >= k
                    },
                );
                assert_eq!(
                    got,
                    Ok(None),
                    "{name} over {p} in {mode:?}, stopped at {k}",
                    name = case.name
                );
                assert_eq!(
                    calls,
                    k,
                    "{name} over {p} in {mode:?}: called after it answered true",
                    name = case.name
                );
            }
        }
    }
}

/// The basis of one element in x and y over the characteristic `p`: the
/// N terms of `powers(N, 0, false)` and x^(2^32 − 1)·y, whose degree passes
/// `u32`, that term first where `first`, else last. A basis text's syntax
/// error has no structure, and this is the error a basis structure can hold.
fn overflowing(p: u64, first: bool) -> Basis {
    let mut g = Instance::new(2, p);
    let over = |g: &mut Instance| {
        g.push_rational(false, &[1], &[1])
            .copy_from_slice(&[u64::from(u32::MAX), 1]);
    };
    if first {
        over(&mut g);
    }
    for i in (0..N as u64).rev() {
        g.push_rational(false, &[1], &[1])[0] = i;
    }
    if !first {
        over(&mut g);
    }
    g.end_generator();
    Basis::of_generators(&g)
}

/// Test 3, .8: a reading error before the poll stops is the error; a
/// stop before the reading reaches an error is the stop.
#[test]
fn a_reading_error_before_the_stop_is_the_error() {
    let overflow = Err(Error::Overflow {
        part: Part::Basis,
        at: 1,
    });
    for p in FIELDS {
        let (f, _, d) = parts(&format!("x,y\n{p}\nx-1\n"), "[x-1]:\n", "[[1]]:\n");
        let stop = |g: &Basis| check_parts(&f, g, &d, &Order::Grevlex, Mode::Exact, &mut || true);
        let never = |g: &Basis| check_parts(&f, g, &d, &Order::Grevlex, Mode::Exact, &mut || false);
        // The error stands after N terms: a stop at the first call comes
        // before the reading reaches it.
        let late = overflowing(p, false);
        assert_eq!(never(&late), overflow, "over {p}");
        assert_eq!(stop(&late), Ok(None), "over {p}");
        // The error stands in the first term: no poll comes before it.
        assert_eq!(stop(&overflowing(p, true)), overflow, "over {p}");
    }
}

/// Test 4, .1: the edge cases of `OBJECTIVES.md` over x, y: a poll that
/// never stops leaves `check`'s verdict, the check asks it at least once,
/// and a poll that answers true at its first call stops the check.
#[test]
fn the_edge_cases() {
    // (name, generators, basis, cofactor rows)
    let edges = [
        ("the zero ideal", "0", "[]:\n", "[]:\n"),
        ("the unit ideal", "x,\nx-1", "[1]:\n", "[[1,-1]]:\n"),
        (
            "already a Gröbner basis",
            "x,\ny",
            "[y,\nx]:\n",
            "[[0,1],\n[1,0]]:\n",
        ),
        (
            "the zero polynomial among the generators",
            "0,\nx-1",
            "[x-1]:\n",
            "[[0,1]]:\n",
        ),
        (
            "an eliminable variable",
            "x-y,\ny^2-1",
            "[x-y,\ny^2-1]:\n",
            "[[1,0],\n[0,1]]:\n",
        ),
    ];
    for p in FIELDS {
        for (name, generators, basis, cofactors) in edges {
            let instance = format!("x,y\n{p}\n{generators}\n");
            let mode = Mode::Exact;
            let want = check(&instance, basis, cofactors, &Order::Grevlex, mode);
            assert_eq!(want, Ok(ACCEPT), "{name} over {p} in {mode:?}");
            let mut polls = 0;
            let got = check_polled(
                &instance,
                basis,
                cofactors,
                &Order::Grevlex,
                mode,
                &mut || {
                    polls += 1;
                    false
                },
            );
            assert_eq!(got, want.map(Some), "{name} over {p} in {mode:?}");
            assert!(polls > 0, "{name} over {p} in {mode:?}: no poll");
            let got = check_polled(
                &instance,
                basis,
                cofactors,
                &Order::Grevlex,
                mode,
                &mut || true,
            );
            assert_eq!(got, Ok(None), "{name} over {p} in {mode:?}");
        }
    }
}

/// `gf2x::steps` asks its poll at least once per point it draws, as
/// `check_polled`'s contract says, and holds where the poll never stops.
#[test]
fn the_points_over_gf2_poll_once_a_point() {
    let error = 1e-300;
    let (f, g, d) = parts(
        "x,y\n2\nx^2+y,\nx*y+1\n",
        "[x^2+y,\nx*y+1]:\n",
        "e[0] = f[0]\ne[1] = f[1]\nbasis: e[0], e[1]\n",
    );
    let ring = read::ring(&f, &Order::Grevlex).expect("the instance reads");
    let polls = Cell::new(0_usize);
    let mut callback = || {
        polls.set(polls.get() + 1);
        false
    };
    let mut poll = Poll::new(&mut callback);
    let mut gf2 = side::<Gfp>(&f, &ring, Field::new(2), &g, &mut poll)
        .expect("the basis reads")
        .expect("a poll that never stops lets the side be made");
    let d_first = 2 * u64::from(cheap::largest(&gf2, ring.w));
    let points = cheap::needed(error, cheap::in_field(f64::from(u64::BITS), d_first))
        .expect("a bound the points reach");
    let before = polls.get();
    let got =
        gf2x::steps(&mut gf2, &ring, &d, error, seed_of(1), &mut poll).expect("the steps read");
    let asked = polls.get() - before;
    assert!(
        matches!(got, cheap::Steps::Stage(Some(Ok(())))),
        "the steps hold at the points"
    );
    assert!(asked >= points, "{asked} polls for {points} points drawn");
}
