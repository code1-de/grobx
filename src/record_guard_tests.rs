//! The replay's guards against a record that is not a learn run's: each tampered record, replayed
//! on the instance and prime it was learned on, is a misfit, never a panic or a basis.

use crate::id::RowId;
use crate::report_tests::{Shared, lines};
use crate::shared_tests::params;
use crate::systems::dense;
use crate::trace::{NoTrace, Record};
use crate::{Error, MonomialOrder, ReportSink, learn, replay};

/// A tampering of a record, by name.
type Tamper = (&'static str, fn(&mut Record));

/// One tampering per guard of the replay.
const TAMPERS: &[Tamper] = &[
    ("a generator entered that is none", |r| {
        r.entered[0] = u32::MAX;
    }),
    ("a generator entered twice", |r| {
        let first = r.entered[0];
        r.entered.push(first);
    }),
    ("a step's entry past its leads", |r| {
        r.steps[0].entered.push(u32::MAX);
    }),
    ("a step's row entered twice", |r| {
        let first = r.steps[0].entered[0];
        r.steps[0].entered.push(first);
    }),
    ("a step's lead moved", |r| r.steps[0].leads[0] += 1),
    ("a step's pivot row there twice", |r| {
        let n = r.variables;
        let step = &mut r.steps[0];
        let pivot = (0..step.elements.len())
            .find(|&j| !step.reductees.contains(&RowId::at(j)))
            .expect("a step with a pivot row");
        step.elements.push(step.elements[pivot]);
        step.multipliers
            .extend_from_within(pivot * n..(pivot + 1) * n);
    }),
    ("an input lead past every format", |r| {
        let lead = r
            .inputs
            .iter_mut()
            .flatten()
            .next()
            .expect("a nonzero input");
        lead[0] = u32::MAX;
    }),
];

#[test]
fn a_tampered_record_misfits() {
    let text = dense(3, 3, 65521, 1);
    let mut failures = Vec::new();
    for signatures in [false, true] {
        let mut p = params(1);
        p.options.signatures = signatures;
        let (_, record) = learn(&text, &p, &mut NoTrace).expect("the learn call");
        assert!(
            !record.steps.is_empty() && !record.steps[0].entered.is_empty(),
            "signatures {signatures}: a record with a step"
        );
        for (name, tamper) in TAMPERS {
            let mut tampered = record.clone();
            tamper(&mut tampered);
            match replay(&text, &p, &tampered, &mut NoTrace) {
                Err(Error::Misfit { .. }) => {}
                got @ (Ok(_) | Err(_)) => {
                    failures.push(format!("{name}, signatures {signatures}: {got:?}"));
                }
            }
        }
        // A misfit names its step of the record, counted from 1, a step before
        // it that builds no matrix counted too.
        let mut unbuilt = record.steps[0].clone();
        unbuilt.elements.clear();
        unbuilt.multipliers.clear();
        unbuilt.reductees.clear();
        unbuilt.leads.clear();
        unbuilt.entered.clear();
        for (before, want) in [(false, 1), (true, 2)] {
            let mut tampered = record.clone();
            if before {
                tampered.steps.insert(0, unbuilt.clone());
            }
            tampered.steps[want - 1].entered.push(u32::MAX);
            let sink = Shared::default();
            let mut reported = params(1);
            reported.options.signatures = signatures;
            reported.options.report = true;
            reported.options.report_sink = Some(ReportSink::new(sink.clone()));
            let step_field = want.to_string();
            match replay(&text, &reported, &tampered, &mut NoTrace) {
                Err(Error::Misfit { step }) if step as usize == want => {}
                got @ (Ok(_) | Err(_)) => failures.push(format!(
                    "the misfit's step, an unbuilt step before {before}, signatures {signatures}: {got:?}"
                )),
            }
            let ran = [("outcome", "misfit"), ("step", step_field.as_str())];
            if !lines(&sink.text()).iter().any(|l| l.is("ran", &ran)) {
                failures.push(format!(
                    "no ran line of a misfit at step {want}, signatures {signatures}: {report}",
                    report = sink.text()
                ));
            }
        }
    }

    // fglm-lex.20: a changed record whose grevlex basis is not
    // zero-dimensional misfits one step past its last.
    let curve = "x,y,z\n65521\nx*y-1,\nx*z-1\n";
    let (_, mut changed) = learn(curve, &params(1), &mut NoTrace).expect("the learn call");
    changed.changed = true;
    let past = changed.steps.len() + 1;
    changed.order = MonomialOrder::Lex;
    let mut lex = params(1);
    lex.order = MonomialOrder::Lex;
    match replay(curve, &lex, &changed, &mut NoTrace) {
        Err(Error::Misfit { step }) if step as usize == past && past > 1 => {}
        got @ (Ok(_) | Err(_)) => failures.push(format!(
            "a changed record of a curve, a misfit at step {past}: {got:?}"
        )),
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
