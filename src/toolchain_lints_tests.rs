//! toolchain-lints, the item's test code: each of the four switches of the test profile that the
//! item writes in the form of `f4::spares` returns what its thread-local holds on the thread that
//! calls it, and a call with each switch off returns on `OBJECTIVES.md`'s edge cases the basis the
//! call with every switch on returns (`iterations/0240-toolchain-lints/plan.md`, _Test code_, 1
//! and 2). The oracle is the call with every switch on. The edge cases are
//! `reduce_threads_tests::edge`'s, written out, each call in milliseconds.

use std::cell::Cell;
use std::thread::{self, LocalKey};

use crate::echelon::{FULL_RANK, SQUARES_OUT, full_rank_on, squares_out_on};
use crate::groebner;
use crate::q_replays_threads_tests::{basis, count};
use crate::reduce_threads_tests::{edge, params};
use crate::substitute::{INDICES, SUBSTITUTE, indices, substitutes};

/// A switch of the test profile: its thread-local, its name, and the function that reads it.
type Switch = (&'static LocalKey<Cell<bool>>, &'static str, fn() -> bool);

/// The four switches the item writes.
const SWITCHES: [Switch; 4] = [
    (&SQUARES_OUT, "SQUARES_OUT", squares_out_on),
    (&FULL_RANK, "FULL_RANK", full_rank_on),
    (&SUBSTITUTE, "SUBSTITUTE", substitutes),
    (&INDICES, "INDICES", indices),
];

/// Test 1: each switch is on where its thread set nothing, off where its thread set it false, on
/// on another thread meanwhile, and on again where its thread set it true.
#[test]
fn each_switch_reads_its_thread() {
    for (key, name, on) in SWITCHES {
        assert!(on(), "{name}: on where the thread set nothing");
        key.set(false);
        assert!(!on(), "{name}: off where the thread set it false");
        let other = thread::spawn(on).join().expect("the thread returns");
        assert!(other, "{name}: on on a thread that set nothing");
        key.set(true);
        assert!(on(), "{name}: on again where the thread set it true");
    }
}

/// Test 2: over 65521, 2, and ℚ, with the signatures and without, on one thread, each edge case
/// with each switch off returns the basis it returns with every switch on.
#[test]
fn edge_cases_with_each_switch_off() {
    for p in [65521, 2, 0] {
        for (case, text) in edge(p) {
            for signatures in [true, false] {
                let given = params(count(1), 1, signatures);
                let all = basis(case, &groebner(&text, &given));
                for (key, name, _) in SWITCHES {
                    key.set(false);
                    let got = groebner(&text, &given);
                    key.set(true);
                    assert_eq!(
                        basis(case, &got),
                        all,
                        "{case} over {p}, signatures {signatures}, {name} false"
                    );
                }
            }
        }
    }
}
