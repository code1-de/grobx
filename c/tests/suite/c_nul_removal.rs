//! c-nul-removal, the item's test code: a text of a C result that holds a NUL byte fails the call
//! with `GROBX_ERROR` and a message that names the text's field and the NUL's place; an error's
//! message that holds one is replaced by such a message.

use std::ffi::{CStr, c_char, c_int};
use std::num::NonZeroUsize;

use grobx::{CheckerMode, Error, MonomialOrder, Outcome, Params, Threads, groebner};
use grobxc::{
    GROBX_ERROR, GROBX_REJECTED, GROBX_STOP_NONE, ended, failed, grobx_result, grobx_result_free,
    handed_back,
};

use crate::systems::dense;

/// The flaw of the rejection the test code builds.
const FLAW: &str = "a flaw of the test code";

/// The fields of the C result of `GROBX_OK` that hold a text of the outcome, in the order
/// `handed_back` searches them.
const OK_FIELDS: [&str; 3] = ["basis", "cofactors", "report"];

/// The fields of the C result of `GROBX_REJECTED` that hold a text of the rejection, in the order
/// `ended` searches them.
const REJECTED_FIELDS: [&str; 2] = ["flaw", "report"];

/// The places a test puts a NUL byte at in a text of `len` bytes, `len` at least 1: its first
/// byte, its middle, and its last.
const PLACES: [fn(usize) -> usize; 3] = [|_| 0, |len| len / 2, |len| len - 1];

/// A NUL byte put into the text of a field, at a place of `PLACES`.
type Nul = (&'static str, fn(usize) -> usize);

/// The NUL bytes of a case, and the field its refusal names.
type Case = (Vec<Nul>, &'static str);

/// The message of a text of the field `field` whose first NUL byte is at `at`.
fn holds_nul(field: &str, at: usize) -> String {
    format!("the {field} text holds a NUL byte at byte {at}")
}

/// `text` with a NUL byte in place of its byte at `at`; still UTF-8, as the crate's texts are
/// ASCII.
fn nul_at(text: &str, at: usize) -> String {
    let mut bytes = text.as_bytes().to_vec();
    bytes[at] = 0;
    String::from_utf8(bytes).expect("the crate's texts are ASCII")
}

/// The parameters of a call with cofactors, the exact checker, and the call report.
fn params() -> Params {
    let mut params = Params::new(
        MonomialOrder::Grevlex,
        Threads::Count(NonZeroUsize::new(1).unwrap()),
        1,
    );
    params.options.cofactors = true;
    params.options.checker = Some(CheckerMode::Exact);
    params.options.report = true;
    params
}

/// The outcome of a call of `params`, so that every field of `OK_FIELDS` holds a text.
fn outcome() -> Outcome {
    groebner(&dense(3, 3, 65521, 1), &params()).unwrap()
}

/// The checker's rejection of `outcome()` for the reason `FLAW`, with its stats and its report,
/// so that every field of `REJECTED_FIELDS` holds a text.
fn rejection() -> Error {
    let o = outcome();
    Error::Rejected {
        flaw: FLAW.to_string(),
        stats: o.stats,
        report: o.report,
        sink_error: None,
    }
}

/// The text of `field` in `outcome`.
fn ok_text<'a>(outcome: &'a mut Outcome, field: &str) -> &'a mut String {
    match field {
        "basis" => &mut outcome.basis,
        "cofactors" => outcome
            .cofactors
            .as_mut()
            .expect("the call asked for the cofactors"),
        "report" => outcome
            .report
            .as_mut()
            .expect("the call asked for the report"),
        other => panic!("no text field {other}"),
    }
}

/// The text of `field` in `rejection`.
fn rejected_text<'a>(rejection: &'a mut Error, field: &str) -> &'a mut String {
    let Error::Rejected { flaw, report, .. } = rejection else {
        panic!("not a rejection: {rejection:?}");
    };
    match field {
        "flaw" => flaw,
        "report" => report.as_mut().expect("the call asked for the report"),
        other => panic!("no text field {other}"),
    }
}

/// What `ended` makes of the call that returned `rejection`, the status of a result dropped.
fn hand_rejected(rejection: Error) -> Result<grobx_result, (c_int, String)> {
    ended(Err(rejection), &params()).map(|(_, result)| result)
}

/// The text at `ptr`, None where it is NULL.
fn read(ptr: *mut c_char) -> Option<String> {
    // SAFETY: `ptr` is NULL or a text of a result that `handed_back` or `failed` made, not freed.
    (!ptr.is_null()).then(|| unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_string())
}

/// The failures of the cases that put a NUL byte at each place of `PLACES` into each text of
/// `fields` of `make()`'s value, and of the cases of `pairs`: `hand` refuses each with
/// `GROBX_ERROR` and the message that names the case's field and the place of its NUL.
fn refusals<T>(
    make: fn() -> T,
    text_of: for<'a> fn(&'a mut T, &str) -> &'a mut String,
    hand: fn(T) -> Result<grobx_result, (c_int, String)>,
    fields: &[&'static str],
    pairs: Vec<Case>,
) -> Vec<String> {
    let mut failures = Vec::new();
    let mut cases: Vec<Case> = Vec::new();
    for &field in fields {
        for place in PLACES {
            cases.push((vec![(field, place)], field));
        }
    }
    cases.extend(pairs);
    for (nuls, named) in cases {
        let mut given = make();
        let mut want_at = None;
        for &(field, place) in &nuls {
            let text = text_of(&mut given, field);
            let at = place(text.len());
            *text = nul_at(text, at);
            if field == named {
                want_at = Some(at);
            }
        }
        let want = (
            GROBX_ERROR,
            holds_nul(named, want_at.expect("the named field holds a NUL")),
        );
        match hand(given) {
            Ok(mut result) => {
                failures.push(format!("{nuls:?}: no refusal"));
                // SAFETY: `result` is a result the library made, its texts not freed.
                unsafe { grobx_result_free(&raw mut result) };
            }
            Err(got) if got != want => failures.push(format!("{nuls:?}: {got:?}, not {want:?}")),
            Err(_) => {}
        }
    }
    failures
}

/// c-nul-removal.1, .2, and .4: an outcome with no NUL byte becomes the C result of `GROBX_OK`
/// with each text as the outcome holds it; a NUL at the first, the middle, or the last byte of
/// the basis, the cofactors, or the report fails it with `GROBX_ERROR` and the message that names
/// that field and the place; where two texts hold one, the message names the earlier of
/// `OK_FIELDS`.
#[test]
fn handed_back_refuses_a_nul() {
    let mut failures = Vec::new();
    let mut plain = outcome();
    let want: Vec<Option<String>> = OK_FIELDS
        .iter()
        .map(|f| Some(ok_text(&mut plain, f).clone()))
        .collect();
    match handed_back(plain) {
        Ok(mut result) => {
            let got = [result.basis, result.cofactors, result.report].map(read);
            for ((field, got), want) in OK_FIELDS.iter().zip(got).zip(&want) {
                if got.as_ref() != want.as_ref() {
                    failures.push(format!("no NUL: the {field} text {got:?}, not {want:?}"));
                }
            }
            if !result.flaw.is_null() || !result.error.is_null() {
                failures.push("no NUL: a flaw or an error text".to_string());
            }
            if result.stopped != GROBX_STOP_NONE {
                failures.push(format!(
                    "no NUL: stopped {stopped}",
                    stopped = result.stopped
                ));
            }
            // SAFETY: `result` is a result `handed_back` made, its texts not freed.
            unsafe { grobx_result_free(&raw mut result) };
        }
        Err(refused) => failures.push(format!("no NUL: refused with {refused:?}")),
    }
    failures.extend(refusals(
        outcome,
        ok_text,
        handed_back,
        &OK_FIELDS,
        vec![
            (
                vec![("cofactors", PLACES[2]), ("report", PLACES[0])],
                "cofactors",
            ),
            (vec![("basis", PLACES[1]), ("report", PLACES[1])], "basis"),
        ],
    ));
    assert!(failures.is_empty(), "{failures:#?}");
}

/// c-nul-removal.1, .2, and .4: the checker's rejection with no NUL byte becomes the C result of
/// `GROBX_REJECTED` with its flaw, its report, and its message, and no basis and no cofactors; a
/// NUL at the first, the middle, or the last byte of the flaw or the report fails it with
/// `GROBX_ERROR` and the message that names that field and the place; where both hold one, the
/// message names the flaw.
#[test]
fn ended_refuses_a_nul_in_a_rejection() {
    let mut failures = Vec::new();
    let mut plain = rejection();
    let want = [
        Some(FLAW.to_string()),
        Some(rejected_text(&mut plain, "report").clone()),
        Some(format!("the checker rejected the basis: {FLAW}")),
    ];
    match ended(Err(plain), &params()) {
        Ok((status, mut result)) => {
            if status != GROBX_REJECTED {
                failures.push(format!("no NUL: status {status}"));
            }
            let got = [result.flaw, result.report, result.error].map(read);
            for ((field, got), want) in ["flaw", "report", "error"].iter().zip(got).zip(&want) {
                if got.as_ref() != want.as_ref() {
                    failures.push(format!("no NUL: the {field} text {got:?}, not {want:?}"));
                }
            }
            if !result.basis.is_null() || !result.cofactors.is_null() {
                failures.push("no NUL: a basis or a cofactor text".to_string());
            }
            if result.stopped != GROBX_STOP_NONE {
                failures.push(format!(
                    "no NUL: stopped {stopped}",
                    stopped = result.stopped
                ));
            }
            // SAFETY: `result` is a result `ended` made, its texts not freed.
            unsafe { grobx_result_free(&raw mut result) };
        }
        Err(refused) => failures.push(format!("no NUL: refused with {refused:?}")),
    }
    failures.extend(refusals(
        rejection,
        rejected_text,
        hand_rejected,
        &REJECTED_FIELDS,
        vec![(vec![("flaw", PLACES[2]), ("report", PLACES[0])], "flaw")],
    ));
    assert!(failures.is_empty(), "{failures:#?}");
}

/// c-nul-removal.5: the result of a call that returned no outcome holds the message as its error
/// text and nothing else, an empty one among them; a message with a NUL at its first, middle, or
/// last byte becomes the message that names the error text and the place.
#[test]
fn failed_replaces_a_message_with_a_nul() {
    let mut failures = Vec::new();
    let message = "the call failed: a message of the test code";
    let mut cases = vec![
        (String::new(), String::new()),
        (message.to_string(), message.to_string()),
    ];
    for place in PLACES {
        let at = place(message.len());
        cases.push((nul_at(message, at), holds_nul("error", at)));
    }
    for (given, want) in cases {
        let mut result = failed(given.clone());
        let got = read(result.error);
        if got.as_deref() != Some(want.as_str()) {
            failures.push(format!("{given:?}: the error text {got:?}, not {want:?}"));
        }
        let texts = [result.basis, result.cofactors, result.flaw, result.report];
        if texts.iter().any(|p| !p.is_null()) {
            failures.push(format!("{given:?}: a text beside the error"));
        }
        let stopped = result.stopped;
        if stopped != GROBX_STOP_NONE {
            failures.push(format!("{given:?}: stopped {stopped}"));
        }
        // SAFETY: `result` is a result `failed` made, its texts not freed.
        unsafe { grobx_result_free(&raw mut result) };
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
