//! Test code shared by the checker's tests: the checker's verdict on texts,
//! and the hand-written instance, basis, and cofactors they rule on.
//!
//! The checker reads `terms::Instance`, `terms::Basis`, and
//! `terms::Derivation`. The tests write them as texts: the instance as an
//! instance text, the basis as a basis text, and the derivation as a cofactor
//! matrix, `[[c00,c01],\n[c10,c11]]:\n`, row i the cofactors of element i, or
//! in the steps form of the derivation text. The engine's instance reader
//! takes every polynomial of them apart, and the structures hold its terms
//! as they stand, unreduced and uncombined, so a test can hand the checker a
//! malformed basis or derivation.

use crate::budget::Budget;
use crate::checker::check::Plan;
use crate::checker::random::Seed;
use crate::checker::{
    Error, Flaw, Mode, Order, Verdict, certify_polled, check_polled as checked, poll,
};
use crate::terms::{Basis, Derivation, Instance};
use crate::text::Header;

/// The instance `text` holds, as the engine reads it for the checker. A text
/// the reader refuses fails the test.
pub fn instance(text: &str) -> Instance {
    let budget = &mut Budget::unbounded();
    let header = Header::read(text, budget).unwrap_or_else(|e| panic!("{text:?}: {e:?}"));
    let instance = header
        .instance(budget)
        .unwrap_or_else(|e| panic!("{text:?}: {e:?}"));
    // A text that breaks the grammar or names a denominator 0 reads as an
    // instance of no generators, the refusal left to the engine's map.
    if instance.generators().next().is_none()
        && let Some(e) = refusal(text)
    {
        panic!("{text:?}: {e:?}");
    }
    instance
}

/// The error the engine's reader refuses the instance text `text` with, None
/// where it reads it. Over Q it is read over GF(2^64 − 59), the reader's
/// only path to the parse's error outside a call: a denominator that prime
/// divides would be refused too, and no test writes one.
pub fn refusal(text: &str) -> Option<crate::Error> {
    let over_q = header(text).lines().nth(1).is_some_and(|l| l.trim() == "0");
    let text = if over_q {
        let mut seen = 0;
        text.split_inclusive('\n')
            .map(|l| {
                if l.trim_start().starts_with('#') || l.trim().is_empty() {
                    return l.to_string();
                }
                seen += 1;
                if seen == 2 {
                    "18446744073709551557\n".to_string()
                } else {
                    l.to_string()
                }
            })
            .collect()
    } else {
        text.to_string()
    };
    crate::text::generators(&text).err()
}

/// The header of the instance text `text`: its names line and its
/// characteristic line, each with its line feed.
fn header(text: &str) -> String {
    text.split_inclusive('\n')
        .filter(|l| !l.trim_start().starts_with('#') && !l.trim().is_empty())
        .take(2)
        .collect()
}

/// The polynomials `polys`, each a text, over the names and characteristic
/// of the instance text `of`, as the generators of an instance.
pub fn polys<'a>(of: &str, polys: impl IntoIterator<Item = &'a str>) -> Instance {
    let body: Vec<&str> = polys.into_iter().map(str::trim).collect();
    let (head, body) = (header(of), body.join(",\n"));
    instance(&format!("{head}{body}\n"))
}

/// The basis the basis text `text` writes, over the names and
/// characteristic of the instance text `of`.
pub fn basis(of: &str, text: &str) -> Basis {
    let body = bracketed(text);
    Basis::of_generators(&polys(of, split_top(body, ',')))
}

/// The derivation `text` writes over the instance text `of`: a cofactor
/// matrix, or the steps form where it holds `basis:`.
pub fn derivation(of: &str, text: &str) -> Derivation {
    if text.contains("basis:") {
        return steps(of, text);
    }
    let body = bracketed(text);
    let rows: Vec<Instance> = split_top(body, ',')
        .into_iter()
        .map(|row| polys(of, split_top(bracketed(row), ',')))
        .collect();
    Derivation::of_rows(&instance(of), &rows)
}

/// The text between a leading `[` and a closing `]`, a trailing `:` and
/// white space dropped.
fn bracketed(text: &str) -> &str {
    let t = text.trim().trim_end_matches(':').trim();
    t.strip_prefix('[')
        .and_then(|t| t.strip_suffix(']'))
        .unwrap_or_else(|| panic!("not a bracketed list: {text:?}"))
}

/// The pieces of `text` between the separators `sep` outside brackets and
/// parentheses, none where `text` is blank.
fn split_top(text: &str, sep: char) -> Vec<&str> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let (mut depth, mut start, mut out) = (0_i32, 0, Vec::new());
    for (i, c) in text.char_indices() {
        match c {
            '[' | '(' => depth += 1,
            ']' | ')' => depth -= 1,
            c if c == sep && depth == 0 => {
                out.push(&text[start..i]);
                start = i + c.len_utf8();
            }
            _ => {}
        }
    }
    out.push(&text[start..]);
    out
}

/// The derivation of the steps form `text` over the instance text `of`:
/// `e[k] = q*r + …` per step in turn, r `f[j]` or `e[i]` and q a
/// polynomial, `(…)`, a number, a sign, or nothing, then `basis:` and the
/// steps of the elements. `#` starts a comment to the end of its line.
fn steps(of: &str, text: &str) -> Derivation {
    let text: String = text
        .lines()
        .map(|l| l.split_once('#').map_or(l, |(code, _)| code))
        .collect::<Vec<_>>()
        .join("\n");
    let (body, basis) = text
        .split_once("basis:")
        .unwrap_or_else(|| panic!("no basis line: {text:?}"));
    let basis: Vec<usize> = basis
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| reference(s.trim()).1)
        .collect();
    let mut sums: Vec<Vec<(u64, String)>> = Vec::new();
    let mut rest = body;
    while let Some(at) = definition(rest) {
        let after = &rest[at..];
        let eq = after.find('=').expect("a definition holds =");
        let next = definition(&after[eq..]).map_or(after.len(), |d| eq + d);
        sums.push(summands(&after[eq + 1..next]));
        rest = &after[next..];
    }
    let instances: Vec<Vec<(u64, Instance)>> = sums
        .into_iter()
        .map(|step| {
            step.into_iter()
                .map(|(r, q)| (r, polys(of, [q.as_str()])))
                .collect()
        })
        .collect();
    let terms: Vec<Vec<(u64, &Instance, usize)>> = instances
        .iter()
        .map(|step| {
            step.iter()
                .flat_map(|(r, q)| q.generators().flatten().map(move |t| (*r, q, t)))
                .collect()
        })
        .collect();
    Derivation::of_steps(&instance(of), &terms, basis)
}

/// Where the next definition `e[k] =` of `text` starts.
fn definition(text: &str) -> Option<usize> {
    let mut from = 0;
    while let Some(i) = text[from..].find("e[") {
        let at = from + i;
        let close = text[at..].find(']')? + at;
        if text[close + 1..].trim_start().starts_with('=') {
            return Some(at);
        }
        from = close + 1;
    }
    None
}

/// The source of the reference `f[j]` or `e[i]` at the start of `text`, as
/// `Derivation::sources` stores it, and its number.
fn reference(text: &str) -> (u64, usize) {
    let (kind, rest) = text.split_at(1);
    let n: usize = rest
        .strip_prefix('[')
        .and_then(|r| r.split_once(']'))
        .and_then(|(n, _)| n.trim().parse().ok())
        .unwrap_or_else(|| panic!("not a reference: {text:?}"));
    let shifted = (n as u64) << 1;
    match kind {
        "f" => (shifted, n),
        "e" => (shifted | 1, n),
        _ => panic!("not a reference: {text:?}"),
    }
}

/// The summands of a step's sum, each its source and its multiplier as a
/// polynomial text.
fn summands(sum: &str) -> Vec<(u64, String)> {
    let mut out = Vec::new();
    let (mut depth, mut start) = (0_i32, 0);
    let bytes = sum.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth -= 1,
            b'f' | b'e' if depth == 0 && bytes.get(i + 1) == Some(&b'[') => {
                let close = sum[i..].find(']').expect("a reference closes") + i;
                let (source, _) = reference(&sum[i..=close]);
                out.push((source, multiplier(&sum[start..i])));
                start = close + 1;
                i = close;
            }
            _ => {}
        }
        i += 1;
    }
    assert!(
        sum[start..].trim().is_empty(),
        "text after the last summand: {sum:?}"
    );
    out
}

/// The multiplier `q` written before a reference, `+`, `*`, and white space
/// around it dropped, as a polynomial text: 1 where it is empty, −1 where it
/// is a minus alone.
fn multiplier(q: &str) -> String {
    let q = q.trim().trim_end_matches('*').trim();
    let (negative, q) = match q.strip_prefix('-') {
        Some(rest) => (true, rest.trim()),
        None => (false, q.strip_prefix('+').unwrap_or(q).trim()),
    };
    let q = q
        .strip_prefix('(')
        .and_then(|q| q.strip_suffix(')'))
        .unwrap_or(q);
    match (negative, q.is_empty()) {
        (false, true) => "1".to_string(),
        (true, true) => "-1".to_string(),
        (false, false) => q.to_string(),
        (true, false) => split_top(&q.replace(" - ", " + -").replace('-', "+-"), '+')
            .into_iter()
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(|t| {
                t.strip_prefix('-')
                    .map_or_else(|| format!("-{t}"), str::to_string)
            })
            .collect::<Vec<_>>()
            .join("+"),
    }
}

/// The checker's verdict on the texts, `check_polled` in `mode` with a poll
/// that never stops it.
pub fn check(
    instance: &str,
    basis: &str,
    cofactors: &str,
    order: &Order,
    mode: Mode,
) -> Result<Verdict, Error> {
    check_polled(instance, basis, cofactors, order, mode, &mut || false)
        .map(|v| v.expect("a poll that never stops lets the check end"))
}

/// `checker::check_polled` on the texts.
pub fn check_polled(
    instance: &str,
    basis: &str,
    cofactors: &str,
    order: &Order,
    mode: Mode,
    poll: &mut dyn FnMut() -> bool,
) -> Result<Option<Verdict>, Error> {
    let (f, g, d) = parts(instance, basis, cofactors);
    checked(&f, &g, &d, order, mode, poll)
}

/// `checker::certify_polled` on the texts at the error bound `error`, with
/// a poll that never stops it.
pub fn certify(
    instance: &str,
    basis: &str,
    cofactors: &str,
    order: &Order,
    error: f64,
) -> Result<Verdict, Error> {
    let (f, g, d) = parts(instance, basis, cofactors);
    certify_polled(&f, &g, &d, order, error, &mut || false)
        .map(|v| v.expect("a poll that never stops lets the check end"))
}

/// The test's seed `seed`: its eight bytes, then zeros.
pub fn seed_of(seed: u64) -> Seed {
    let mut bytes = Seed::default();
    bytes[..8].copy_from_slice(&seed.to_le_bytes());
    bytes
}

/// The bounded check of the texts at the error bound `error`, every draw
/// from `seed`: a seed the test chooses is no draw of the checker's, and
/// the bound does not hold over it.
pub fn certify_seeded(
    instance: &str,
    basis: &str,
    cofactors: &str,
    order: &Order,
    error: f64,
    seed: u64,
) -> Result<Verdict, Error> {
    let (f, g, d) = parts(instance, basis, cofactors);
    seeded(&f, &g, &d, order, error, seed)
}

/// `certify_seeded` on the structures.
pub fn seeded(
    f: &Instance,
    g: &Basis,
    d: &Derivation,
    order: &Order,
    error: f64,
    seed: u64,
) -> Result<Verdict, Error> {
    let plan = if error == 0.0 {
        Plan::Mode(Mode::Exact)
    } else {
        Plan::Bounded {
            error,
            seed: seed_of(seed),
        }
    };
    let never = &mut || false;
    let poll = &mut poll::Poll::new(never);
    crate::checker::check::check(f, g, d, order, plan, poll)
        .map(|v| v.expect("a poll that never stops lets the check end"))
}

/// The rows stage's result on the texts, the ⟨G⟩ ⊆ ⟨F⟩ direction: the
/// check's `Shape` or `Cofactors` flaw, or `Ok(())` where it reports an
/// `SPair` or none. A generator that does not reduce to zero fails the test,
/// since the check rules on no derivation then.
pub fn check_cofactors(
    instance: &str,
    basis: &str,
    cofactors: &str,
    order: &Order,
    mode: Mode,
) -> Result<Result<(), Flaw>, Error> {
    let (f, g, d) = parts(instance, basis, cofactors);
    rows_stage(&f, &g, &d, order, mode)
}

/// `check_cofactors` on the structures.
pub fn rows_stage(
    f: &Instance,
    g: &Basis,
    d: &Derivation,
    order: &Order,
    mode: Mode,
) -> Result<Result<(), Flaw>, Error> {
    let v = checked(f, g, d, order, mode, &mut || false)?
        .expect("a poll that never stops lets the check end");
    match v.groebner {
        Ok(()) | Err(Flaw::SPair(..)) => Ok(Ok(())),
        Err(flaw @ (Flaw::Shape | Flaw::Cofactors(_))) => Ok(Err(flaw)),
        Err(flaw @ (Flaw::Generator(_) | Flaw::Scale(_) | Flaw::Divisible { .. })) => {
            panic!("the rows stage is not reached: {flaw:?}")
        }
    }
}

/// The structures the three texts write.
pub fn parts(instance: &str, basis: &str, cofactors: &str) -> (Instance, Basis, Derivation) {
    (
        self::instance(instance),
        self::basis(instance, basis),
        derivation(instance, cofactors),
    )
}

/// The checker's verdict in exact mode in grevlex; a refusal fails the test.
pub fn verdict(instance: &str, basis: &str, cofactors: &str) -> Verdict {
    check(instance, basis, cofactors, &Order::Grevlex, Mode::Exact)
        .unwrap_or_else(|e| panic!("refused {basis:?} with {cofactors:?}: {e:?}"))
}

/// The checker's verdict in exact mode in grevlex, or the error it refused
/// the texts with.
pub fn ruled(instance: &str, basis: &str, cofactors: &str) -> Result<Verdict, String> {
    check(instance, basis, cofactors, &Order::Grevlex, Mode::Exact).map_err(|e| format!("{e:?}"))
}

/// The verdict on a result that holds: a Gröbner basis, and reduced.
pub fn holds() -> Verdict {
    Verdict {
        groebner: Ok(()),
        reduced: Ok(()),
    }
}

/// F = {x + y, y^2 + 1} over Q, a reduced Gröbner basis in grevlex already.
pub const INSTANCE_Q: &str = "x,y\n0\nx+y,\ny^2+1\n";
/// The generators of `INSTANCE_Q` over GF(7).
pub const INSTANCE_GF7: &str = "x,y\n7\nx+y,\ny^2+1\n";
/// 2^-64, the error bound of the bounded checks of the test code.
pub const BOUND: f64 = 5.421_010_862_427_522e-20;
/// The reduced basis of `INSTANCE_Q`, and of its generators over GF(7).
pub const BASIS: &str = "[x+y,\ny^2+1]:\n";
/// The cofactors of `BASIS` in those generators: each element is its own
/// generator.
pub const COFACTORS: &str = "[[1,0],\n[0,1]]:\n";
