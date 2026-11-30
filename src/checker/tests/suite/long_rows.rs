//! checker-long-row-memory, the checker's test code
//! (`iterations/0109-checker-long-row-memory/plan.md`, _Test code_): a
//! row of the cofactor matrix with more entries than F has generators is a
//! step with a summand of a generator F does not hold, an
//! `Error::Structure` at the row's step.

use crate::checker::tests::rows_verdicts::{Matrix, Term, rows, rows_built};
use crate::checker::{Error, Part};

/// The error of a row whose entry names a generator F does not hold.
fn past(at: usize) -> Error {
    Error::Structure {
        part: Part::Derivation,
        at,
        expected: "a generator of the instance",
    }
}

/// The row `[1,0,…,0]` of `entries` entries.
fn zeros_after_one(entries: usize) -> String {
    let mut row = String::from("[1");
    for _ in 1..entries {
        row.push_str(",0");
    }
    row.push(']');
    row
}

/// Test 2: over GF(7), GF(65521), and Q, F = {x} and G = {x}, a row of 2,
/// 3, and 1,000 entries, the long row after a true one past the last
/// element, and a true row after a long one past the last; and F with no
/// generator, G = {x}, and a row of 1 and 1,000 entries: each an error at
/// the long row's step, no longer `Shape`, since an entry past F is a
/// summand of a generator that is not there.
#[test]
fn long_rows_are_misshapen() {
    for p in [7, 65521, 0] {
        let instance = format!("x\n{p}\nx\n");
        let mut texts: Vec<(String, usize)> = [2, 3, 1000]
            .iter()
            .map(|&n| (format!("[{row}]:\n", row = zeros_after_one(n)), 1))
            .collect();
        texts.push((format!("[[1],\n{row}]:\n", row = zeros_after_one(1000)), 2));
        texts.push((format!("[{row},\n[1]]:\n", row = zeros_after_one(1000)), 1));
        for (cofactors, at) in &texts {
            let got = rows(&instance, "[x]:\n", cofactors);
            assert_eq!(got, Err(past(*at)), "p = {p}, {cofactors:?}");
        }
        let instance = format!("x\n{p}\n");
        for n in [1, 1000] {
            let cofactors = format!("[{row}]:\n", row = zeros_after_one(n));
            let got = rows(&instance, "[x]:\n", &cofactors);
            assert_eq!(got, Err(past(1)), "p = {p}, {cofactors:?}");
        }
    }
}

/// Test 3: an entry past the generators whose coefficient does not read is
/// refused for the generator it names, which is checked before its terms
/// are read: over Q a denominator 0, the entry 1,000 entries in, and the
/// entry in a row past the last element. The engine's reader takes no
/// denominator 0 in a text, so the rows are built by hand.
#[test]
fn reading_errors_past_the_generators() {
    let one: &[Term] = &[(1, 1, 0)];
    let zero_denominator: &[Term] = &[(1, 0, 0)];
    let mut far: Vec<&[Term]> = vec![one];
    far.extend(std::iter::repeat_n(&[] as &[Term], 998));
    far.push(zero_denominator);
    let cases: [(Matrix<'_>, usize); 3] = [
        (&[&[one, &[], zero_denominator]], 1),
        (&[far.as_slice()], 1),
        (&[&[one], &[&[], &[], zero_denominator]], 2),
    ];
    for (matrix, at) in cases {
        let got = rows_built("x\n0\nx\n", "[x]:\n", matrix);
        assert_eq!(got, Err(past(at)), "{matrix:?}");
    }
}

/// The edge cases (`OBJECTIVES.md`, _Domain specifics the workflow points
/// at_) as an instance, its reduced basis, and its cofactor rows, written
/// for characteristic `p`: the zero ideal, F = (0) with two zeros, the
/// unit ideal, an input already a Gröbner basis, a zero generator, and an
/// eliminable variable.
fn edges(p: u64) -> Vec<(String, &'static str, Vec<&'static str>)> {
    [
        ("x,y\n{p}\n0\n", "[]:\n", vec![]),
        ("x,y\n{p}\n0,\n0\n", "[]:\n", vec![]),
        ("x,y\n{p}\nx*y-1,\nx\n", "[1]:\n", vec!["[-1,y]"]),
        ("x,y\n{p}\nx,\ny\n", "[y,\nx]:\n", vec!["[0,1]", "[1,0]"]),
        ("x,y\n{p}\nx,\n0\n", "[x]:\n", vec!["[1,0]"]),
        (
            "x,y\n{p}\nx-y,\ny^2-1\n",
            "[x-y,\ny^2-1]:\n",
            vec!["[1,0]", "[0,1]"],
        ),
    ]
    .into_iter()
    .map(|(instance, basis, rows)| (instance.replace("{p}", &p.to_string()), basis, rows))
    .collect()
}

/// The matrix of `rows`, each row text as it stands.
fn matrix(rows: &[String]) -> String {
    format!("[{rows}]:\n", rows = rows.join(",\n"))
}

/// Test 4: each edge case over GF(7), GF(65521), and Q is certified as
/// written, and refused at the long row's step with its last row one entry
/// and 1,000 entries longer, and with a row past the last element of one
/// entry more than F has generators.
#[test]
fn edge_cases_with_long_rows() {
    for p in [7, 65521, 0] {
        for (instance, basis, edge) in edges(p) {
            let edge: Vec<String> = edge.iter().map(ToString::to_string).collect();
            let generators = instance.lines().skip(2).count();
            let got = rows(&instance, basis, &matrix(&edge));
            assert_eq!(got, Ok(Ok(())), "{instance:?} as written");
            let mut longer = Vec::new();
            if let Some(last) = edge.last() {
                for more in [1, 1000] {
                    let mut long = edge.clone();
                    long.pop();
                    long.push(format!(
                        "{row}{zeros}]",
                        row = &last[..last.len() - 1],
                        zeros = ",0".repeat(more)
                    ));
                    longer.push((long, edge.len()));
                }
            }
            let mut beyond = edge.clone();
            beyond.push(format!("[1{zeros}]", zeros = ",0".repeat(generators)));
            longer.push((beyond, edge.len() + 1));
            for (long, at) in longer {
                let cofactors = matrix(&long);
                let got = rows(&instance, basis, &cofactors);
                assert_eq!(got, Err(past(at)), "{instance:?} {cofactors:?}");
            }
        }
    }
}
