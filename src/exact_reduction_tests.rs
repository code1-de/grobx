//! `Options::exact_reduction`: a call with it on returns the basis the call
//! with it off returns, over GF(2), GF(3), GF(65521), and Q, with the
//! signature run and without; and every run line of its runs at a prime
//! names `reduce=rows reduce-by=exact-reduction`, a replay's aside, and no
//! round line names a sketch draw.

use crate::gf2_bound_losses_tests::systems_up_to;
use crate::gf2_start_over_tests::{call, reported};
use crate::systems::random_sparse;

#[test]
fn exact_reduction_draws_nothing() {
    let mut texts: Vec<(String, String)> = systems_up_to(10, true);
    for p in [3, 65521, 0] {
        for seed in 0..3 {
            texts.push((
                format!("random_sparse(6, {p}, {seed})"),
                random_sparse(6, p, seed),
            ));
        }
    }
    let mut failures = Vec::new();
    for (name, text) in &texts {
        for signatures in [true, false] {
            let drawn = reported(7, signatures);
            let mut exact = drawn.clone();
            exact.options.exact_reduction = true;
            let (want, _) = call(text, &drawn, None);
            let (got, lines) = call(text, &exact, None);
            if got != want {
                failures.push(format!(
                    "{name}, signatures {signatures}: the basis differs"
                ));
            }
            for line in &lines {
                let replay = line.get("reduce-by") == Some("record");
                if line.kind == "run"
                    && !replay
                    && (line.get("reduce") != Some("rows")
                        || line.get("reduce-by") != Some("exact-reduction"))
                {
                    failures.push(format!("{name}, signatures {signatures}: {line:?}"));
                }
                if line.get("sketches").is_some() {
                    failures.push(format!(
                        "{name}, signatures {signatures}: a sketch drawn: {line:?}"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
