//! The errors of an instance text that a generator causes name it by its
//! index, from 0, and its string, and no line (`OBJECTIVES.md`,
//! _Interfaces_).

use grobx::{BadGenerator, Error, Place, text};

use crate::common::params;

#[test]
fn a_text_error_names_its_generator() {
    let at = |index, generator: &str| BadGenerator::new(index, generator);
    let syntax = |index, generator, expected| Error::Syntax {
        place: Place::Generator(at(index, generator)),
        expected,
    };
    let term = |index, generator| syntax(index, generator, "a term");
    let operator =
        |index, generator| syntax(index, generator, "a sign, a *, a /, a comma, or the end");
    let line = |line, expected| Error::Syntax {
        place: Place::Line(line),
        expected,
    };
    let unknown = |index, generator, name: &str| Error::UnknownVariable {
        at: at(index, generator),
        name: name.to_string(),
    };

    // A generator past the cut, with the error at its end.
    let long = format!("{sum}q", sum = "x+".repeat(300));
    let cases = [
        (",x".to_string(), term(0, "")),
        ("x,".to_string(), term(1, "")),
        ("x,,x".to_string(), term(1, "")),
        ("x+*,y,x".to_string(), term(0, "x+*")),
        ("x y".to_string(), operator(0, "x y")),
        ("x,\ny\n  + x\n  y,\nx".to_string(), operator(1, "y + x y")),
        // A character of more than one byte where the grammar breaks, and
        // before it in the generators.
        ("x,\ny+é*x".to_string(), term(1, "y+é*x")),
        ("x,\ny é".to_string(), operator(1, "y é")),
        ("x,y+\u{1b}".to_string(), term(1, "y+\u{1b}")),
        ("x^".to_string(), syntax(0, "x^", "an exponent")),
        ("x,y/z".to_string(), syntax(1, "y/z", "a denominator")),
        ("x,y,x+q*y,y".to_string(), unknown(2, "x+q*y", "q")),
        (long.clone(), unknown(0, long.as_str(), "q")),
        ("x,\ny/0".to_string(), Error::NoInverse { at: at(1, "y/0") }),
        (
            "x,\ny,\nx^2147483648+y".to_string(),
            Error::Overflow {
                at: Some(at(2, "x^2147483648+y")),
            },
        ),
    ];
    let mut failures = Vec::new();
    for p in ["7", "0"] {
        for (generators, want) in &cases {
            let instance = format!("x,y\n{p}\n{generators}\n");
            let got = grobx::groebner(&instance, &params(1)).err();
            if got.as_ref() != Some(want) {
                failures.push(format!("over {p}, {generators:?}: {got:?}, not {want:?}"));
            }
            let message = want.to_string();
            if message.contains('\n') || message.contains('\u{1b}') || message.contains("line ") {
                failures.push(format!("{generators:?}: the message {message:?}"));
            }
        }
    }
    for (generators, want) in &cases {
        let got = text::generators(&format!("x,y\n7\n{generators}\n")).err();
        if got.as_ref() != Some(want) {
            failures.push(format!("the reader, {generators:?}: {got:?}, not {want:?}"));
        }
    }

    // The two lines before the generators belong to none.
    let header = [
        ("x,\n7\nx\n", line(1, "a variable name")),
        ("x y\n7\nx\n", line(1, "a comma or a line feed")),
        ("x\n\nx\n", line(2, "the characteristic")),
        ("x\n7 x\n", line(2, "a line feed")),
    ];
    for (instance, want) in header {
        let got = grobx::groebner(instance, &params(1)).err();
        if got.as_ref() != Some(&want) {
            failures.push(format!("{instance:?}: {got:?}, not {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
