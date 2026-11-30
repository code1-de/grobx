//! The instance text's grammar (`MANUAL.md`, _Instance text_): each text
//! read to the generators or refused with the error and place the manual
//! names. Over GF(p) by `text::generators`, over ℚ by a call.

use crate::shared_tests::with_cofactors;
use crate::text::generators;
use crate::{BadGenerator, Error, Place, groebner};

/// What a reader makes of a text.
#[derive(Clone, Copy, Debug)]
enum Want {
    /// The generators as `text::generators` writes them.
    Read(&'static str),
    /// Over ℚ, a basis the exact checker certified.
    Certified,
    /// `Syntax` on line 1 or 2, counted from 1.
    SyntaxLine(usize),
    /// `Syntax` in the generator of this index, counted from 0, as in the
    /// errors below.
    Syntax(usize),
    Unknown(usize, &'static str),
    Repeated(&'static str),
    Characteristic,
    Overflow(usize),
    NoInverse(usize),
}

impl Want {
    /// Whether `got` is the error this names.
    fn refuses(self, got: &Error) -> bool {
        let want = match self {
            Want::Read(_) | Want::Certified => return false,
            // What the reader expected there, and the value a characteristic
            // gives, are not part of the case.
            Want::SyntaxLine(line) => Error::Syntax {
                place: Place::Line(line),
                expected: "",
            },
            Want::Syntax(index) => Error::Syntax {
                place: Place::Generator(blank(index)),
                expected: "",
            },
            Want::Characteristic => return got.name() == "Characteristic",
            Want::Unknown(index, name) => Error::UnknownVariable {
                at: blank(index),
                name: name.to_string(),
            },
            Want::Repeated(name) => Error::RepeatedVariable {
                name: name.to_string(),
            },
            Want::Overflow(index) => Error::Overflow {
                at: Some(blank(index)),
            },
            Want::NoInverse(index) => Error::NoInverse { at: blank(index) },
        };
        blurred(got) == want
    }

    /// Whether `got` is what this names over GF(p).
    fn over_p(self, got: &Result<String, Error>) -> bool {
        match got {
            Ok(text) => match self {
                Want::Read(want) => text == want,
                Want::Certified
                | Want::SyntaxLine(_)
                | Want::Syntax(_)
                | Want::Unknown(..)
                | Want::Repeated(_)
                | Want::Characteristic
                | Want::Overflow(_)
                | Want::NoInverse(_) => false,
            },
            Err(e) => self.refuses(e),
        }
    }
}

/// The generator `index` with its text left out, as `blurred` leaves it.
fn blank(index: usize) -> BadGenerator {
    BadGenerator {
        index,
        generator: String::new(),
    }
}

/// `got` without what the cases leave open: the text of the generator it
/// names and what the reader expected there.
fn blurred(got: &Error) -> Error {
    let mut e = got.clone();
    if let Some(at) = e.generator_mut() {
        at.generator.clear();
    }
    match &mut e {
        Error::Syntax { expected, .. } => *expected = "",
        Error::UnknownVariable { .. }
        | Error::NoInverse { .. }
        | Error::Overflow { .. }
        | Error::Ring { .. }
        | Error::RepeatedVariable { .. }
        | Error::Characteristic { .. }
        | Error::Size
        | Error::Order { .. }
        | Error::Memory
        | Error::Clock
        | Error::Misfit { .. }
        | Error::Drops { .. }
        | Error::NotBuilt { .. }
        | Error::Unsupported { .. }
        | Error::Threads
        | Error::Stopped { .. }
        | Error::Rejected { .. } => {}
    }
    e
}

/// The texts over GF(7) and their readings.
const OVER_7: &[(&str, Want)] = &[
    // OBJECTIVES.md's edge cases.
    ("x,y\n7\n", Want::Read("[]:\n")),
    ("x,y\n7", Want::Read("[]:\n")),
    ("x,y\n7\n\n  \n", Want::Read("[]:\n")),
    ("x,y\n7\n0\n", Want::Read("[]:\n")),
    ("x,y\n7\nx*y-1,\nx\n", Want::Read("[x*y+6,\nx]:\n")),
    ("x,y\n7\nx+y,\ny^2+1\n", Want::Read("[x+y,\ny^2+1]:\n")),
    (
        "x,y,z\n7\nx*y-z,\n0,\ny^2-x\n",
        Want::Read("[x*y+6*z,\ny^2+6*x]:\n"),
    ),
    (
        "x,y,z\n7\nx-y^2-z,\ny*z-1,\nz^2-y\n",
        Want::Read("[y^2+6*x+z,\ny*z+6,\nz^2+6*y]:\n"),
    ),
    // Whitespace.
    (
        "x,y\r\n7\r\nx^2+y,\r\nx*y-1\r\n",
        Want::Read("[x^2+y,\nx*y+6]:\n"),
    ),
    (
        "x,y\n7\nx^2+y,\x0cx*y-1\n",
        Want::Read("[x^2+y,\nx*y+6]:\n"),
    ),
    (
        "\x0cx,\x0cy\x0c\n\x0c7\x0c\n\x0cx\x0c^\x0c2\x0c+\x0c1\x0c/\x0c2\x0c*\x0cy\x0c\n",
        Want::Read("[x^2+4*y]:\n"),
    ),
    ("\tx ,\ty \r\n 7\t\n\tx\t*\ty\n", Want::Read("[x*y]:\n")),
    ("x,y\n7\nx\x0b+y\n", Want::Syntax(0)),
    ("x,y\n7\nx\0+y\n", Want::Syntax(0)),
    ("x,y\n7\nx\u{a0}+y\n", Want::Syntax(0)),
    ("x,y\n7\nx\u{2003}+y\n", Want::Syntax(0)),
    ("x,\x0by\n7\nx\n", Want::SyntaxLine(1)),
    // Line 1.
    (
        "x_1,_y2,Z9\n7\nx_1*_y2-Z9^3\n",
        Want::Read("[Z9^3+6*x_1*_y2]:\n"),
    ),
    ("x,x\n7\nx\n", Want::Repeated("x")),
    ("x,x\n7\nx+y,\ny^2+1\n", Want::Repeated("x")),
    ("1x,y\n7\ny\n", Want::SyntaxLine(1)),
    ("x y\n7\nx\n", Want::SyntaxLine(1)),
    ("x,y", Want::SyntaxLine(1)),
    ("x,y\n", Want::SyntaxLine(1)),
    ("", Want::SyntaxLine(1)),
    ("\n7\nx\n", Want::SyntaxLine(1)),
    ("x,\n7\nx\n", Want::SyntaxLine(1)),
    ("x,,y\n7\nx+y,\ny^2+1\n", Want::SyntaxLine(1)),
    // Line 2.
    ("x\n007\nx^2+1\n", Want::Read("[x^2+1]:\n")),
    ("x\n\n7\nx\n", Want::SyntaxLine(2)),
    ("x\n+7\nx\n", Want::SyntaxLine(2)),
    ("x\n7 x\nx\n", Want::SyntaxLine(2)),
    ("x\n7a\nx\n", Want::SyntaxLine(2)),
    ("x,y\n-7\nx+y,\ny^2+1\n", Want::SyntaxLine(2)),
    // Signs.
    ("x\n7\n-x\n", Want::Read("[x]:\n")),
    ("x\n7\n+x\n", Want::Read("[x]:\n")),
    ("x\n7\n--x\n", Want::Syntax(0)),
    ("x\n7\nx+-1\n", Want::Syntax(0)),
    ("x\n7\nx-+1\n", Want::Syntax(0)),
    ("x\n7\n-\n", Want::Syntax(0)),
    // Numbers and fractions.
    ("x,y\n7\n2*x*3*x^2-1/2*y*4\n", Want::Read("[x^3+2*y]:\n")),
    ("x\n7\n0/5*x+1\n", Want::Read("[1]:\n")),
    ("x\n7\nx+1/0\n", Want::NoInverse(0)),
    ("x\n7\nx+1/7\n", Want::NoInverse(0)),
    ("x\n7\nx+1/14\n", Want::NoInverse(0)),
    ("x\n7\nx/2\n", Want::Read("[x]:\n")),
    ("x,y\n7\nx^2/3*y-y / 5\n", Want::Read("[x^2*y+5*y]:\n")),
    ("x,y\n7\n2*x/3/5*y/2\n", Want::Read("[x*y]:\n")),
    ("x\n7\nx/0\n", Want::NoInverse(0)),
    ("x\n7\nx/14\n", Want::NoInverse(0)),
    ("x,y\n7\nx/y\n", Want::Syntax(0)),
    ("x\n7\nx/\n", Want::Syntax(0)),
    ("x\n7\n1/2/3*x\n", Want::Read("[x]:\n")),
    ("x\n7\n1/ 3*x\n", Want::Read("[x]:\n")),
    ("x\n7\n1/\n", Want::Syntax(0)),
    (
        "x\n7\n123456789012345678901234567890*x+1\n",
        Want::Read("[1]:\n"),
    ),
    ("x\n2\nx+1+1\n", Want::Read("[x]:\n")),
    // A denominator after any factor divides the term by it.
    ("x,y\n7\ny/3+x\n", Want::Read("[x+5*y]:\n")),
    ("x,y\n7\n1/3*y+x\n", Want::Read("[x+5*y]:\n")),
    ("x\n7\n1/2/3*x+x/1\n", Want::Read("[]:\n")),
    // Variables and exponents.
    ("x,y\n7\nx*x^2*y*y\n", Want::Read("[x^3*y^2]:\n")),
    ("x,y\n7\nx*z\n", Want::Unknown(0, "z")),
    ("x,y\n7\nx+z,\ny^2+1\n", Want::Unknown(0, "z")),
    ("x,y\n7\n2x\n", Want::Syntax(0)),
    ("x,y\n7\nx y\n", Want::Syntax(0)),
    ("x\n7\nx^ 2\n", Want::Read("[x^2]:\n")),
    ("x\n7\nx ^2\n", Want::Read("[x^2]:\n")),
    ("x\n7\nx^+2\n", Want::Syntax(0)),
    ("x\n7\nx^-1\n", Want::Syntax(0)),
    ("x\n7\nx^\n", Want::Syntax(0)),
    ("x\n7\nx^0\n", Want::Read("[1]:\n")),
    ("x\n7\nx^007\n", Want::Read("[x^7]:\n")),
    // Commas and what follows the generators.
    ("x,y\n7\nx,,y\n", Want::Syntax(1)),
    ("x,y\n7\nx,\n", Want::Syntax(1)),
    ("x,y\n7\n,x\n", Want::Syntax(0)),
    ("x,y\n7\nx+y,\n,y^2+1\n", Want::Syntax(1)),
    ("x,y\n7\nx;\n", Want::Syntax(0)),
    ("x,y\n7\nx\n)\n", Want::Syntax(0)),
    // The degree, tested once the term is read, so that a later error in
    // the term comes first.
    ("x\n7\nx^2147483647\n", Want::Read("[x^2147483647]:\n")),
    ("x\n7\nx^2147483648\n", Want::Overflow(0)),
    ("x,y\n7\nx^1073741824*y^1073741824\n", Want::Overflow(0)),
    ("x\n7\nx^4294967295\n", Want::Overflow(0)),
    ("x\n7\nx^4294967296\n", Want::Overflow(0)),
    ("x\n7\nx^99999999999999999999\n", Want::Overflow(0)),
    ("x\n7\n0*x^2147483648\n", Want::Overflow(0)),
    ("x,y\n7\nx^2147483647*y\n", Want::Overflow(0)),
    ("x,y\n7\nx^2147483647*x\n", Want::Overflow(0)),
    ("x,y\n7\nx^4294967295*x^5\n", Want::Overflow(0)),
    ("x,y\n7\ny*x^2147483648\n", Want::Overflow(0)),
    ("x,y\n7\nx^99999999999*z\n", Want::Unknown(0, "z")),
    ("x,y\n7\nx^99999999999*\n", Want::Syntax(0)),
    ("x,y\n7\nx^99999999999*y^\n", Want::Syntax(0)),
    ("x,y\n7\nx^4294967296*1/\n", Want::Syntax(0)),
    ("x,y\n7\nx^99999999999*1/7\n", Want::NoInverse(0)),
    // Over ℚ `text::generators` reads no instance.
    ("x,y\n0\nx^2+y\n", Want::Characteristic),
];

/// Like terms combined and `^0` read as 1, over 2, 3, and 7: each text's
/// readings in that order.
const COMBINED: &[(&str, [Want; 3])] = &[
    (
        "x*y+y*x",
        [
            Want::Read("[]:\n"),
            Want::Read("[x*y]:\n"),
            Want::Read("[x*y]:\n"),
        ],
    ),
    (
        "x*y+y*x+x^1*y^1",
        [
            Want::Read("[x*y]:\n"),
            Want::Read("[]:\n"),
            Want::Read("[x*y]:\n"),
        ],
    ),
    (
        "y*x^0*x+x*y*y^0",
        [
            Want::Read("[]:\n"),
            Want::Read("[x*y]:\n"),
            Want::Read("[x*y]:\n"),
        ],
    ),
    ("x*x^2*x^0-x^3", [Want::Read("[]:\n"); 3]),
    ("x^0", [Want::Read("[1]:\n"); 3]),
    (
        "x^0*y^0+1",
        [
            Want::Read("[]:\n"),
            Want::Read("[1]:\n"),
            Want::Read("[1]:\n"),
        ],
    ),
];

/// The characteristics of line 2, each with whether it is a prime below 2^64.
const CHARACTERISTICS: [(&str, bool); 17] = [
    ("1", false),
    ("2", true),
    ("3", true),
    ("4", false),
    ("9", false),
    ("65521", true),
    ("65535", false),
    ("561", false),
    ("2047", false),
    ("2147483647", true),
    ("2305843009213693951", true),
    ("3825123056546413051", false),
    ("18446744030759878681", false),
    ("18446744073709551557", true),
    ("18446744073709551615", false),
    ("18446744073709551616", false),
    ("1000000000000000000000000000000", false),
];

/// The instance x² + 3/2·y, x·y − 1 over GF(7), `{b}` standing where
/// blanks may stand in its first two lines and `{w}` where whitespace may
/// stand among its generators.
const TEMPLATE: &str =
    "{b}x{b},{b}y{b}\n{b}7{b}\n{w}x{w}^{w}2{w}+{w}3{w}/{w}2{w}*{w}y{w},{w}x{w}*{w}y{w}-{w}1{w}";

/// The names of n variables in the shape `shape`: `x1` on; letters in
/// base 26 after a `v`; a prefix chain `a`, `a1`, `a11`, …; names with
/// underscores; and names of mixed case.
fn names(shape: usize, n: usize) -> Vec<String> {
    (0..n)
        .map(|i| match shape {
            0 => format!("x{i}", i = i + 1),
            1 => {
                let mut s = String::from("v");
                let mut k = i;
                loop {
                    s.push(char::from(b'a' + u8::try_from(k % 26).unwrap()));
                    k /= 26;
                    if k == 0 {
                        break s;
                    }
                }
            }
            2 => format!("a{ones}", ones = "1".repeat(i)),
            3 => format!("_{i}_x"),
            _ => format!("Xy{i}Z"),
        })
        .collect()
}

#[test]
fn generators_reads_the_grammar() {
    let mut failures = Vec::new();
    let mut check = |text: &str, want: Want| {
        let got = generators(text);
        if !want.over_p(&got) {
            failures.push(format!("{text:?}: want {want:?}, got {got:?}"));
        }
    };
    for &(text, want) in OVER_7 {
        check(text, want);
    }
    for (g, wants) in COMBINED {
        for (p, want) in [2, 3, 7].into_iter().zip(wants) {
            check(&format!("x,y\n{p}\n{g}\n"), *want);
        }
    }
    // Whitespace between every two tokens.
    let blanks = ["", " ", "\t", "\r", "\x0c", " \t\r\x0c"];
    let spaces = ["", " ", "\t", "\r", "\x0c", "\n", " \r\n\t\x0c"];
    for b in blanks {
        for w in spaces {
            let text = TEMPLATE.replace("{b}", b).replace("{w}", w);
            check(&text, Want::Read("[x^2+5*y,\nx*y+6]:\n"));
        }
    }
    // Other bytes are no whitespace.
    for bad in ["\x0b", "\0", "\u{a0}", "\u{2003}"] {
        check(&format!("x,y\n7\nx{bad}^2+y,\nx*y-1\n"), Want::Syntax(0));
        check(
            &format!("x,{bad}y\n7\nx^2+y,\nx*y-1\n"),
            Want::SyntaxLine(1),
        );
    }
    for (p, prime) in CHARACTERISTICS {
        let read = format!("x,y\n{p}\nx^2+y,\nx*y-1\n");
        let broken = format!("x,y\n{p}\nx^2+,\n");
        let got = (generators(&read), generators(&broken));
        let fine = if prime {
            let minus_one = p.parse::<u64>().unwrap() - 1;
            got.0.as_deref() == Ok(format!("[x^2+y,\nx*y+{minus_one}]:\n").as_str())
                && Want::Syntax(0).over_p(&got.1)
        } else {
            let want = Err(Error::Characteristic {
                value: p.to_string(),
            });
            [&got.0, &got.1].iter().all(|g| **g == want)
        };
        if !fine {
            failures.push(format!("characteristic {p}: got {got:?}"));
        }
    }
    // A repeated name at its place 2 to 300, after names of each shape, and
    // a known name with a byte more, a byte less, or another case.
    for shape in 0..5 {
        for n in [2, 8, 9, 16, 17, 33, 300] {
            let mut names = names(shape, n);
            let repeated = names[(n - 1) / 2].clone();
            names[n - 1] = repeated.clone();
            let text = format!("{names}\n7\n1\n", names = names.join(","));
            let got = generators(&text);
            let want = Err(Error::RepeatedVariable { name: repeated });
            if got != want {
                failures.push(format!("shape {shape}, {n} names: got {got:?}"));
            }
        }
        let names = names(shape, 40);
        let known = &names[17];
        let unknown = [
            format!("{known}q"),
            known[..known.len() - 1].to_string(),
            known.to_uppercase(),
        ];
        for u in unknown
            .iter()
            .filter(|u| !names.contains(u) && !u.is_empty())
        {
            let text = format!(
                "{names}\n7\n{known}+1,\n{known}*{u}+2\n",
                names = names.join(",")
            );
            let got = generators(&text);
            let want = Some(Error::UnknownVariable {
                at: blank(1),
                name: u.clone(),
            });
            let fine = got.as_ref().err().map(blurred) == want;
            if !fine {
                failures.push(format!("{text:?}: got {got:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The texts over ℚ and their readings.
const OVER_Q: &[(&str, Want)] = &[
    ("x,y\n0\n", Want::Certified),
    ("x,y\n0\n0\n", Want::Certified),
    ("x,y\n0\nx*y-1,\nx\n", Want::Certified),
    ("x,y\n0\nx+y,\ny^2+1\n", Want::Certified),
    ("x,y,z\n0\nx*y-z,\n0,\ny^2-x\n", Want::Certified),
    ("x,y,z\n0\nx-y^2-z,\ny*z-1,\nz^2-y\n", Want::Certified),
    ("x,y\n00\n1/2*x^2-3/4*y,\nx*y+5\n", Want::Certified),
    (
        "x,y\n0\n123456789012345678901234567890/7*x-y^3,\nx*y-1/3\n",
        Want::Certified,
    ),
    ("x,y\n0\nx^2+y,\x0cx*y-1\n", Want::Certified),
    (
        "x,y\n0\ny/3-x^2/2*y/5,\nx*y/123456789012345678901234567890+1\n",
        Want::Certified,
    ),
    ("x\n0\nx^2147483647\n", Want::Certified),
    ("x,y\n0\nx^2+y,\x0bx*y-1\n", Want::Syntax(1)),
    ("x\n0\nx+1/0\n", Want::NoInverse(0)),
    ("x\n0\nx+1/000\n", Want::NoInverse(0)),
    ("x\n0\nx+1/\n", Want::Syntax(0)),
    ("x\n0\nx/0\n", Want::NoInverse(0)),
    ("x,y\n0\nx/y\n", Want::Syntax(0)),
    ("x\n0\nx^2147483648\n", Want::Overflow(0)),
    ("x,y\n0\nx^99999999999*z\n", Want::Unknown(0, "z")),
    ("x,y\n0\nx*z\n", Want::Unknown(0, "z")),
    ("x,x\n0\nx\n", Want::Repeated("x")),
    ("x,y\n0\nx+1/0*y,\ny^2+1\n", Want::NoInverse(0)),
    ("x,y\n-0\nx+y,\ny^2+1\n", Want::SyntaxLine(2)),
    ("x,y\n0/1\nx+y,\ny^2+1\n", Want::SyntaxLine(2)),
    ("x,y\n0\nx+y/x,\ny^2+1\n", Want::Syntax(0)),
    ("x,y\n0\nx+y/,\ny^2+1\n", Want::Syntax(0)),
    ("x,y\n0\nx+y/0,\ny^2+1\n", Want::NoInverse(0)),
    ("x,y\n0\nx+y/-2,\ny^2+1\n", Want::Syntax(0)),
];

/// The spellings of one term over ℚ, each pair one basis.
const SPELLINGS: [(&str, &str); 4] = [
    ("x,y\n0\ny/3+x\n", "x,y\n0\n1/3*y+x\n"),
    ("x,y\n0\nx^2/3*y-y / 5\n", "x,y\n0\n1/3*x^2*y-1/5*y\n"),
    ("x,y\n0\n2*x/3/5*y/2\n", "x,y\n0\n2/30*x*y\n"),
    ("x\n0\n1/2/3*x+x/1\n", "x\n0\n1/6*x+x\n"),
];

#[test]
fn groebner_reads_the_grammar_over_q() {
    let p = with_cofactors(1);
    let mut failures = Vec::new();
    for &(text, want) in OVER_Q {
        let got = groebner(text, &p);
        let fine = match &got {
            // The exact checker rejects what it does not certify.
            Ok(_) => match want {
                Want::Certified => true,
                Want::Read(_)
                | Want::SyntaxLine(_)
                | Want::Syntax(_)
                | Want::Unknown(..)
                | Want::Repeated(_)
                | Want::Characteristic
                | Want::Overflow(_)
                | Want::NoInverse(_) => false,
            },
            Err(e) => want.refuses(e),
        };
        if !fine {
            failures.push(format!("{text:?}: want {want:?}, got {got:?}"));
        }
    }
    for (spelled, written) in SPELLINGS {
        let basis = |text| groebner(text, &p).map(|o| o.basis);
        match (basis(spelled), basis(written)) {
            (Ok(got), Ok(want)) if got == want => {}
            got @ (Ok(_) | Err(_), Ok(_) | Err(_)) => {
                failures.push(format!("{spelled:?} and {written:?}: {got:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
