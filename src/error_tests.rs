//! `Error`'s names, which the call report's `error` line and the Python module's `grobx.Error`
//! give, and its messages.

use std::collections::BTreeSet;

use crate::{BadGenerator, Error, Place, Stats, Stop};

/// One error of every variant, each with its name and the values its message must carry.
fn every() -> Vec<(Error, &'static str, Vec<&'static str>)> {
    vec![
        (
            Error::Syntax {
                place: Place::Line(7),
                expected: "a comma",
            },
            "Syntax",
            vec!["line 7", "a comma"],
        ),
        (
            Error::Syntax {
                place: Place::Generator(BadGenerator::new(12, "x+")),
                expected: "a term",
            },
            "Syntax",
            vec!["generator 12: x+", "a term"],
        ),
        (
            Error::UnknownVariable {
                at: BadGenerator::new(8, "x*zz"),
                name: "zz".to_string(),
            },
            "UnknownVariable",
            vec!["generator 8: x*zz", "variable zz"],
        ),
        (
            Error::RepeatedVariable {
                name: "yy".to_string(),
            },
            "RepeatedVariable",
            vec!["yy"],
        ),
        (
            Error::Characteristic {
                value: "12".to_string(),
            },
            "Characteristic",
            vec!["12"],
        ),
        (
            Error::Overflow {
                at: Some(BadGenerator::new(9, "x^9")),
            },
            "Overflow",
            vec!["generator 9: x^9"],
        ),
        (Error::Overflow { at: None }, "Overflow", vec![]),
        (Error::Size, "Size", vec![]),
        (
            Error::NoInverse {
                at: BadGenerator::new(10, "1/0"),
            },
            "NoInverse",
            vec!["generator 10: 1/0"],
        ),
        (
            Error::Ring {
                at: BadGenerator::new(13, "y"),
            },
            "Ring",
            vec!["generator 13: y", "ring"],
        ),
        (
            Error::Order {
                name: "block:9".to_string(),
            },
            "Order",
            vec!["block:9"],
        ),
        (Error::Memory, "Memory", vec![]),
        (Error::Clock, "Clock", vec![]),
        (Error::Misfit { step: 11 }, "Misfit", vec!["11"]),
        (
            Error::Drops {
                misfits: 2,
                leads: 3,
                verification: 4,
            },
            "Drops",
            vec!["9 records", "2 after", "3 at", "4 at"],
        ),
        (
            Error::NotBuilt { feature: "checker" },
            "NotBuilt",
            vec!["checker"],
        ),
        (
            Error::Unsupported {
                what: "terms over Q",
            },
            "Unsupported",
            vec!["terms over Q"],
        ),
        (Error::Threads, "Threads", vec![]),
        (
            Error::Stopped {
                stop: Stop::Cancel,
                stats: Stats::default(),
                report: None,
                sink_error: None,
            },
            "Stopped",
            vec!["cancel"],
        ),
        (
            Error::Rejected {
                flaw: "element 12".to_string(),
                stats: Stats::default(),
                report: None,
                sink_error: None,
            },
            "Rejected",
            vec!["element 12"],
        ),
    ]
}

/// Every variant names itself.
#[test]
fn every_variant_names_itself() {
    let mut failures = Vec::new();
    for (error, name, _) in every() {
        if error.name() != name {
            failures.push(format!("{error:?}: {got}", got = error.name()));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// `generator_mut` gives the generator of every error that a generator
/// causes and of no other, its message ends with that generator and names no
/// line, and a replaced generator is the one it writes.
#[test]
fn generator_mut_gives_the_generator_of_the_message() {
    let mut failures = Vec::new();
    let mut found = BTreeSet::new();
    for (mut error, _, _) in every() {
        let message = error.to_string();
        let Some(at) = error.generator_mut() else {
            if message.contains("generator ") {
                failures.push(format!("{error:?} hides its generator: {message}"));
            }
            continue;
        };
        found.insert(at.index);
        if !message.ends_with(&at.to_string()) || message.contains("line") {
            failures.push(format!("{at:?}: {message}"));
        }
        *at = BadGenerator::new(at.index, "replaced");
        let message = error.to_string();
        if !message.ends_with(": replaced") {
            failures.push(format!("{error:?} writes {message}"));
        }
    }
    assert_eq!(found, BTreeSet::from([8, 9, 10, 12, 13]));
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Every message carries its values, and no two errors share one.
#[test]
fn every_message_carries_its_values() {
    let mut failures = Vec::new();
    let mut said = BTreeSet::new();
    for (error, _, values) in every() {
        let message = error.to_string();
        for value in values {
            if !message.contains(value) {
                failures.push(format!("{error:?} lacks {value:?}: {message}"));
            }
        }
        if !said.insert(message.clone()) {
            failures.push(format!("{error:?} repeats {message}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
