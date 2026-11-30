//! checker-bounded through the crate (`OBJECTIVES.md`, _Checker_): a call
//! whose checker runs at an error bound certifies the engine's result over
//! GF(65521), GF(2), and Q, on dense systems and on the edge cases, and its
//! call report names the bounded mode and its bound.

use grobx::{CheckerMode, ErrorBound};

use crate::common::systems::boolean;
use crate::common::{P, dense, params, reported};

/// The floor is 2^−256, the seed's bits. A bound above 0 and below it reads
/// as the exact checker and is no `ErrorBound`; the floor itself and every
/// bound above it draw; and a call at a bound below the floor reports the
/// exact mode.
#[test]
fn a_bound_below_the_floor_is_exact() {
    let mut failures = Vec::new();
    let bits = i32::try_from(u8::BITS as usize * ErrorBound::SEED_BYTES).expect("256 bits");
    let floor = ErrorBound::FLOOR;
    if floor.to_bits() != 2f64.powi(-bits).to_bits() {
        failures.push(format!("the floor is {floor:e}"));
    }
    let under = f64::from_bits(floor.to_bits() - 1);
    let exact = Some(CheckerMode::Exact);
    for error in [under, 1e-100, 1e-300, f64::MIN_POSITIVE, 5e-324] {
        if CheckerMode::from_error(error) != exact {
            failures.push(format!("{error:e} does not read as exact"));
        }
        if ErrorBound::new(error).is_some() {
            failures.push(format!("{error:e} is a bound"));
        }
        if !ErrorBound::below_floor(error) {
            failures.push(format!("{error:e} is not below the floor"));
        }
    }
    for error in [floor, 1e-77, 1e-20, 0.5] {
        let bounded = match CheckerMode::from_error(error) {
            Some(CheckerMode::Bounded(b)) => b.error().to_bits() == error.to_bits(),
            Some(CheckerMode::Exact) | None => false,
        };
        if !bounded {
            failures.push(format!("{error:e} does not read as bounded"));
        }
        if ErrorBound::below_floor(error) {
            failures.push(format!("{error:e} is below the floor"));
        }
    }
    for error in [0.0, -0.0, -1e-100, 1.0, f64::NAN] {
        if ErrorBound::below_floor(error) {
            failures.push(format!("{error:e} is below the floor"));
        }
        if ErrorBound::new(error).is_some() {
            failures.push(format!("{error:e} is a bound"));
        }
    }
    if CheckerMode::from_value("1e-100") != exact {
        failures.push("the text 1e-100 does not read as exact".to_string());
    }
    let mut p = reported(params(0xb0));
    p.options.checker = CheckerMode::from_error(1e-100);
    match grobx::groebner("x,y\n65521\nx*y-1,\nx^2+y\n", &p) {
        Ok(outcome) => {
            let report = outcome.report.unwrap_or_default();
            if !report.contains(" check mode=exact verdict=certified ") {
                failures.push(format!("no exact check line: {report}"));
            }
        }
        Err(e) => failures.push(format!("the call at 1e-100: {e:?}")),
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn bounded_calls_are_certified() {
    let mut failures = Vec::new();
    let bound = ErrorBound::new(1e-20).expect("1e-20 lies in (0, 1)");
    let mut cases = vec![
        ("cubic-4 over GF(65521)".to_string(), dense(4, 3, P, 1)),
        ("cubic-3 over Q".to_string(), dense(3, 3, 0, 1)),
        ("boolean-8 over GF(2)".to_string(), boolean(8, 16, 0xb0)),
    ];
    for (name, text) in [
        ("the zero ideal", "x,y\n65521\n0\n"),
        ("the unit ideal", "x,y\n65521\nx*y-1,\nx\n"),
        ("the unit ideal over GF(2)", "x,y\n2\nx*y+1,\nx\n"),
        ("a Gröbner basis already", "x,y\n65521\nx+y,\ny^2+1\n"),
        ("a zero generator", "x,y,z\n65521\nx*y-z,\n0,\ny^2-x\n"),
        (
            "an eliminable variable",
            "x,y,z\n65521\nx-y^2-3*z,\ny^3-z,\nz^2-1\n",
        ),
    ] {
        cases.push((name.to_string(), text.to_string()));
    }
    for (name, text) in &cases {
        let mut p = reported(params(0xb0));
        p.options.checker = Some(CheckerMode::Bounded(bound));
        let outcome = match grobx::groebner(text, &p) {
            Ok(outcome) => outcome,
            Err(e) => {
                failures.push(format!("{name}: {e:?}"));
                continue;
            }
        };
        let report = outcome.report.unwrap_or_default();
        if !report.contains(" checker=bounded error=1e-20 ") {
            failures.push(format!("{name}: no bounded checker on the call line"));
        }
        if !report.contains(" check mode=bounded error=1e-20 verdict=certified ") {
            failures.push(format!("{name}: no bounded check line"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
