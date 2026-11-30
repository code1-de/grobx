//! trace-replay, sub-item 1: `learn` against a run with the mode off, and a
//! stopped `learn` (plan.md, _Test code_).

use std::time::Duration;

use grobx::trace::{NoTrace, Record};
use grobx::{Cancel, Error, Outcome, Params, Stop};

use crate::common::{PRIMES, TRACE_REPLAY_EDGE, dense, random_system, with};

/// The instances, name and text: the tiny one, two dense cubic systems, the edge
/// cases, and random systems.
fn instances() -> Vec<(String, String)> {
    let mut list: Vec<(String, String)> = vec![(
        "tiny".to_string(),
        "x,y\n65521\nx^2+y,\nx*y+1\n".to_string(),
    )];
    for (m, seed) in [(3, 1), (4, 2)] {
        list.push((format!("cubic-{m}"), dense(m, 3, 65521, seed)));
    }
    for (name, text) in TRACE_REPLAY_EDGE {
        list.push((name.to_string(), text.to_string()));
    }
    for p in PRIMES {
        for seed in 0..2 {
            list.push((format!("random-p{p}-{seed}"), random_system(p, seed)));
        }
    }
    list
}

fn learn(text: &str, params: &Params) -> (Outcome, Record) {
    grobx::learn(text, params, &mut NoTrace).unwrap_or_else(|e| panic!("{e:?}\n{text}"))
}

/// `learn` returns what a run returns but for the counts, and a record,
/// which its type holds.
#[test]
fn learn_returns_what_a_run_returns() {
    for (name, text) in instances() {
        for signatures in [false, true] {
            for cof in [false, true] {
                let params = with(1, signatures, cof);
                let (outcome, _) = learn(&text, &params);
                let run = grobx::groebner(&text, &params).unwrap();
                assert_eq!(
                    Outcome {
                        stats: run.stats,
                        ..outcome.clone()
                    },
                    run,
                    "{name}, signatures {signatures}, cofactors {cof}: all but the counts"
                );
            }
        }
    }
}

#[test]
fn a_stopped_learn_has_no_record() {
    let text = dense(8, 3, 65521, 1);
    for signatures in [false, true] {
        let mut cancelled = with(1, signatures, false);
        let cancel = Cancel::new();
        cancel.set();
        cancelled.options.cancel = Some(cancel);
        let mut late = with(1, signatures, false);
        late.options.deadline = Some(Duration::ZERO);
        for (params, why) in [(cancelled, Stop::Cancel), (late, Stop::Deadline)] {
            // `Error::Stopped` carries no basis and no record.
            let got = grobx::learn(&text, &params, &mut NoTrace);
            assert!(
                matches!(got, Err(Error::Stopped { stop, .. }) if stop == why),
                "signatures {signatures}: {got:?}"
            );
        }
    }
}
