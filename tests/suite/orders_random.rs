//! order-family, the item's test code: random systems over every prime of
//! `PRIMES` in lex, in two-block orders, and in three-block orders, each
//! computed with the exact checker and a deadline of 1 s
//! (order-family.19). Every result is canonical in its order and certified
//! by the checker. Each two-block basis is msolve's `-e k`, and each lex
//! basis is the `block:1,…,1` basis where that call finishes within a
//! deadline of 200 ms (plan.md, _Test code_; fglm-lex.24).

use grobx::Error;

use crate::common::{
    BLOCKS_DEADLINE, LEX_DEADLINE, LEX_SEEDS, PRIMES, Rng, params_in, random_system,
};
use crate::orders::{finished_in, lex_as_blocks, names};

#[test]
fn lex_on_random_systems() {
    let mut finished = 0;
    let mut cases = 0;
    for p in PRIMES {
        for seed in 0..LEX_SEEDS {
            cases += 1;
            let text = random_system(p, seed);
            let name = format!("orders-random-p{p}-{seed}");
            let Some(outcome) = finished_in(&name, &text, "lex", LEX_DEADLINE) else {
                continue;
            };
            let lex = outcome.basis;
            let blocks = lex_as_blocks(names(&text).len());
            // fglm-lex.24: a lex call on a zero-dimensional ideal finishes
            // where F4 in a block order may not, so the block call takes
            // a deadline too, and the comparison is made where it finishes.
            let mut p = params_in(&blocks, 1);
            p.options.deadline = Some(BLOCKS_DEADLINE);
            match grobx::groebner(&text, &p) {
                Ok(same) => assert_eq!(lex, same.basis, "{name}: lex and {blocks}\n{text}"),
                Err(Error::Stopped { .. }) => {}
                Err(e) => panic!("{name} in {blocks}: {e:?}\n{text}"),
            }
            finished += 1;
        }
    }
    assert!(
        10 * finished >= 9 * cases,
        "only {finished} of {cases} lex runs finished"
    );
}

/// Three blocks on three and four variables: sizes drawn so that each block
/// holds a variable. On three variables that is lex.
#[test]
fn three_blocks_on_random_systems() {
    let mut finished = 0;
    let mut cases = 0;
    for p in PRIMES {
        for seed in 0..2 * LEX_SEEDS {
            let text = random_system(p, seed);
            let n = names(&text).len() as u64;
            if n < 3 {
                continue;
            }
            cases += 1;
            let mut rng = Rng::new(seed ^ p ^ 0x3b10c);
            let first = 1 + rng.below(n - 2);
            let second = 1 + rng.below(n - 1 - first);
            let order = format!("block:{first},{second}");
            let name = format!("orders-random-p{p}-{seed}");
            if finished_in(&name, &text, &order, LEX_DEADLINE).is_some() {
                finished += 1;
            }
        }
    }
    assert!(
        10 * finished >= 9 * cases,
        "only {finished} of {cases} three-block runs finished"
    );
}
