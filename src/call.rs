//! A call: the crate's entry points `groebner` and `replay`. A call opens
//! its budget and its call report, reads the instance's header,
//! and runs over GF(p) in the field's copy of the run (`entry::call_in`),
//! or the lift over Q (`lift::lift`).

use std::num::NonZeroUsize;
use std::time::Instant;

use crate::blocks;
use crate::budget::{self, Budget};
#[cfg(test)]
use crate::crew::hold;
use crate::entry::{call_in, header_read, report_call, report_end, stopped};
use crate::lift::{self, Primes, Report};
use crate::monomial::{WIDTHS, Width};
use crate::report::{self as call_report, field_value};
use crate::terms::{self, Instance};
use crate::text::{Header, Prime, Unread};
use crate::trace::{Learner, NoLearner, NoTrace, Record, Trace};
use crate::{Ended, Error, Outcome, Output, Params, Stats, Threads};

/// The outcome of a run in the widths `WIDTHS`; `learner` hears what the
/// run records.
pub(crate) fn groebner<T: Trace, L: Learner>(
    text: &str,
    params: &Params,
    trace: &mut T,
    learner: &mut L,
) -> Result<Outcome, Error> {
    groebner_in(text, params, WIDTHS.0, WIDTHS.1, trace, learner)
}

// monomial-formats.14 design-checked -- the widths a call may take are a crate-internal parameter of the entry point, not a field of Params (not measured)
/// As `groebner`, in the widths from `first` to `last` over GF(p), each
/// raised to the field's narrowest width where it lies below: the call
/// starts in `first`, and over in the next wider width where a degree
/// passes the one it runs in. `Error::Overflow` where a degree passes
/// `last`. Over Q the lift's runs take every width, whatever these say.
pub(crate) fn groebner_in<T: Trace, L: Learner>(
    text: &str,
    params: &Params,
    first: Width,
    last: Width,
    trace: &mut T,
    learner: &mut L,
) -> Result<Outcome, Error> {
    // `text_result` relies on this: crate code that set the output to terms
    // gets the text all the same (`groebner_text_terms` is the tests' way to
    // terms).
    let forced;
    let params = match params.output {
        Output::Text => params,
        Output::Terms => {
            forced = Params {
                output: Output::Text,
                ..params.clone()
            };
            &forced
        }
    };
    let ended = call(
        Input::Text(text),
        params,
        None,
        (first, last),
        trace,
        learner,
    )?;
    settle(ended, text_result)
}

/// The outcome of a run of the instance of terms `instance` in the widths
/// `WIDTHS`, with the basis, the cofactors, and the derivation as terms.
pub(crate) fn groebner_terms(instance: &Instance, params: &Params) -> Result<TermsOutcome, Error> {
    let mut params = params.clone();
    params.output = Output::Terms;
    let ended = call(
        Input::Terms(instance),
        &params,
        None,
        WIDTHS,
        &mut NoTrace,
        &mut NoLearner,
    )?;
    settle(ended, terms_result)
}

/// The outcome of a run of the instance text `text` with the basis as
/// terms, which `terms_tests` compares with the instance of terms'.
#[cfg(test)]
pub(crate) fn groebner_text_terms(text: &str, params: &Params) -> Result<TermsOutcome, Error> {
    let mut params = params.clone();
    params.output = Output::Terms;
    let ended = call(
        Input::Text(text),
        &params,
        None,
        WIDTHS,
        &mut NoTrace,
        &mut NoLearner,
    )?;
    settle(ended, terms_result)
}

/// The outcome of a call that asks for terms.
type TermsOutcome = Outcome<terms::Basis, terms::Cofactors, terms::Derivation>;

/// The outcome of the run `ended`, its basis, cofactors, and derivation as
/// `result` takes them from it; or the error of the bound that stopped it,
/// `Error::Stopped`, or of the checker's rejection, `Error::Rejected`.
pub(crate) fn settle<B, C, D>(
    mut ended: Ended,
    result: impl FnOnce(&mut Ended) -> (B, Option<C>, Option<D>),
) -> Result<Outcome<B, C, D>, Error> {
    if let Some(stop) = ended.stopped {
        return Err(Error::Stopped {
            stop,
            stats: ended.stats,
            report: ended.report,
            sink_error: ended.sink_error,
        });
    }
    if let Some(flaw) = ended.flaw {
        return Err(Error::Rejected {
            flaw,
            stats: ended.stats,
            report: ended.report,
            sink_error: ended.sink_error,
        });
    }
    let (basis, cofactors, derivation) = result(&mut ended);
    Ok(Outcome {
        basis,
        cofactors,
        derivation,
        stats: ended.stats,
        report: ended.report,
        sink_error: ended.sink_error,
    })
}

/// The basis, cofactor, and derivation texts of a run that asked for text
/// and that no bound stopped.
#[allow(
    clippy::expect_used,
    reason = "a run that asks for text and that no bound stops writes its basis text: Run::finish and the lift's finish return the stop or the text"
)]
fn text_result(ended: &mut Ended) -> (String, Option<String>, Option<String>) {
    let basis = ended
        .basis
        .take()
        .expect("the basis text of a run that asked for text");
    (basis, ended.cofactors.take(), ended.derivation.take())
}

/// The basis, cofactors, and derivation as terms of a run that asked for
/// terms and that no bound stopped.
#[allow(
    clippy::expect_used,
    reason = "a run that asks for terms and that no bound stops makes its terms: Run::finish and the lift's finish_terms return the stop or the terms"
)]
fn terms_result(
    ended: &mut Ended,
) -> (
    terms::Basis,
    Option<terms::Cofactors>,
    Option<terms::Derivation>,
) {
    let basis = ended
        .terms
        .take()
        .expect("the terms of a run that asked for terms");
    let derivation = ended.derivation_terms.take().map(|d| *d);
    (basis, ended.cofactor_terms.take(), derivation)
}

/// The instance of a call: its text, or its terms.
#[derive(Clone, Copy)]
enum Input<'a> {
    Text(&'a str),
    Terms(&'a Instance),
}

/// The outcome of a replay of `record`, in the widths `WIDTHS`.
pub(crate) fn replay<T: Trace>(
    text: &str,
    params: &Params,
    record: &Record,
    trace: &mut T,
) -> Result<Outcome, Error> {
    replay_in(text, params, record, WIDTHS.0, WIDTHS.1, trace)
}

/// As `replay`, in the widths from `first` to `last`.
pub(crate) fn replay_in<T: Trace>(
    text: &str,
    params: &Params,
    record: &Record,
    first: Width,
    last: Width,
    trace: &mut T,
) -> Result<Outcome, Error> {
    let ended = call(
        Input::Text(text),
        params,
        Some(record),
        (first, last),
        trace,
        &mut NoLearner,
    )?;
    settle(ended, text_result)
}

/// The outcome of a run, or of a replay where there is a record, in the
/// widths from `first` to `last`. Over Q, the outcome of the lift
/// (`lift::lift`), whose runs take the widths `WIDTHS`;
/// `Error::Characteristic` where there is a record or `learner` listens.
/// An error ends the call report with its `error` line (`report_error`).
fn call<T: Trace, L: Learner>(
    input: Input<'_>,
    params: &Params,
    record: Option<&Record>,
    (first, last): (Width, Width),
    trace: &mut T,
    learner: &mut L,
) -> Result<Ended, Error> {
    debug_assert!(first <= last);
    #[cfg(test)]
    let _held = hold(params.options.threads.count().map_or(0, |n| n.get() - 1));
    let start = budget::start(params);
    let mut held: Option<Budget> = None;
    let missed = blocks::Missed::default();
    let called = (|| {
        let budget = held.insert(Budget::new(start, params)?);
        let report = match (&params.options.report_sink, start) {
            (Some(sink), Some(start)) if params.options.report => Some((start, sink.clone())),
            (Some(_) | None, Some(_) | None) => None,
        };
        let limit = budget.limit();
        // hard-memory-ceiling.8 design-checked -- the call's threads watch their requests for its limit as they watch them for its report, the watch carried to the crew's helpers and the lift's workers, not the budget handed to each site that makes a large request (not measured)
        let _limited = limit.map(blocks::limited);
        let limit = limit.map(|l| usize::try_from(l).unwrap_or(usize::MAX));
        // In the crate's test code a call with no ceiling watches for a limit
        // that refuses nothing, so that every test's call fails on a request no
        // `room` announced (`Missed::check`), not only the calls under a
        // ceiling, which reach few of the sites. The tests under `tests/` build
        // the crate without it.
        let limit = limit.or(cfg!(test).then_some(usize::MAX));
        let missed = missed.clone();
        let _watch = (report.is_some() || limit.is_some()).then(|| {
            blocks::watch(blocks::Watched {
                report,
                limit,
                missed,
            })
        });
        call_budgeted(input, params, record, (first, last), budget, trace, learner)
    })();
    missed.check();
    if let Err(e) = &called {
        report_error(held.as_mut(), params, start, e);
    }
    called
}

// error-report.1 design-checked -- a call that returns an error ends its report with an error line, which the sink keeps, not the report dropped with the error (not measured)
/// The call report's `error` line of `e`: the variant's name and its
/// message as one value (`field_value`). The budget's report writes it,
/// and where the error came before there was one, a report of its own on
/// the call's sink. With no `start` there is no report: the call asked for
/// none, or the system has no clock (`budget::start`).
pub(crate) fn report_error(
    budget: Option<&mut Budget>,
    params: &Params,
    start: Option<Instant>,
    e: &Error,
) {
    let mut own = None;
    let report = match (budget.and_then(Budget::report), start) {
        (Some(report), Some(_) | None) => report,
        (None, Some(start)) if params.options.report => own.insert(call_report::Report::new(
            start,
            params.options.report_sink.clone(),
        )),
        (None, Some(_) | None) => return,
    };
    report.line(
        "error",
        format_args!(
            " error={name} message={message}",
            name = e.name(),
            message = field_value(&e.to_string())
        ),
    );
}

/// `Error::NotBuilt` where the call asks for what the build leaves out:
/// the cofactors or the derivation without the feature `cofactors`, the
/// checker without `checker`, and threads other than `Threads::Count(1)`
/// without `threads`. Past this check a build without `cofactors` tracks
/// none, one without `checker` certifies nothing, and one without
/// `threads` runs on the call's thread alone. The unit tests skip a case
/// this refuses for the cofactors, the derivation, or the checker.
pub(crate) fn built(params: &Params) -> Result<(), Error> {
    if (params.options.cofactors || params.options.derivation) && !cfg!(feature = "cofactors") {
        return Err(Error::NotBuilt {
            feature: "cofactors",
        });
    }
    if params.options.checker.is_some() && !cfg!(feature = "checker") {
        return Err(Error::NotBuilt { feature: "checker" });
    }
    let many = match params.options.threads {
        Threads::Count(n) => n > NonZeroUsize::MIN,
        Threads::All => true,
    };
    if many && !cfg!(feature = "threads") {
        return Err(Error::NotBuilt { feature: "threads" });
    }
    Ok(())
}

/// `call` once its budget stands.
fn call_budgeted<T: Trace, L: Learner>(
    input: Input<'_>,
    params: &Params,
    record: Option<&Record>,
    (first, last): (Width, Width),
    budget: &mut Budget,
    trace: &mut T,
    learner: &mut L,
) -> Result<Ended, Error> {
    let named = &params.order;
    let entry = if L::LISTENS {
        "learn"
    } else if record.is_some() {
        "replay"
    } else {
        "groebner"
    };
    report_call(budget, params, entry, T::LISTENS);
    built(params)?;
    let read = match input {
        Input::Text(text) => Header::read(text, budget),
        Input::Terms(instance) => Header::of_terms(instance, budget),
    };
    let header = match read {
        Ok(header) => header,
        Err(Unread::Error(error)) => return Err(error),
        Err(Unread::Stop(why)) => return Ok(report_end(budget, stopped(why, Stats::default()))),
    };
    let outcome = if header.rational() {
        // q-lift.30 design-checked -- learn and replay refuse characteristic 0, and the lift's records stay inside the call, not learn over Q returning the record of its learn prime (not measured)
        if record.is_some() || L::LISTENS {
            return Err(Error::Characteristic {
                value: header.characteristic.to_string(),
            });
        }
        header_read(budget, &header, "q", params.options.threads)?;
        let mut primes = Primes::new(params.options.seed, Vec::new());
        let mut report = Report::default();
        lift::lift(
            params,
            named,
            &header,
            budget,
            trace,
            &mut primes,
            lift::Reconstruct::Chain,
            lift::Replays::Pairs,
            // q-learn-time.10 design-checked -- every learn of the lift starts as a pair learn, the first and each that learns afresh, in every order, with or without cofactors, not the pair learn in grevlex alone nor the first learn run alone a pair (not measured)
            lift::Learns::Pairs,
            &mut report,
        )?
    } else {
        let widths = (first, last);
        // gfp-large-primes.3 practice-checked: monomorphization -- the entry point matches the field once and runs a copy of the call compiled for Gf2, Gf8, Gf31, or Gf64, not one field type that holds which of them it is and matches at each operation
        match header.field()? {
            Prime::Gf2(field) => {
                header_read(budget, &header, "gf2", params.options.threads)?;
                call_in(
                    field, params, record, widths, named, &header, budget, trace, learner,
                )?
            }
            Prime::Gf8(field) => {
                header_read(budget, &header, "gf8", params.options.threads)?;
                call_in(
                    field, params, record, widths, named, &header, budget, trace, learner,
                )?
            }
            Prime::Gf31(field) => {
                header_read(budget, &header, "gf31", params.options.threads)?;
                call_in(
                    field, params, record, widths, named, &header, budget, trace, learner,
                )?
            }
            Prime::Gf64(field) => {
                header_read(budget, &header, "gf64", params.options.threads)?;
                call_in(
                    field, params, record, widths, named, &header, budget, trace, learner,
                )?
            }
        }
    };
    Ok(report_end(budget, outcome))
}
