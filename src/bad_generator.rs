//! The generator that causes an error, as `Error` names it
//! (`OBJECTIVES.md`, _Interfaces_).

use std::fmt::{self, Write};

/// The characters of a generator that an error holds.
pub(crate) const SHOWN: usize = 200;

/// A generator that causes an error: its index among the generators, counted
/// from 0, and the generator as a string on one line, cut after 200
/// characters with `…`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct BadGenerator {
    pub index: usize,
    pub generator: String,
}

impl BadGenerator {
    /// The generator `index` that `generator` writes: its runs of ASCII
    /// whitespace as one space and none at its ends, any other control
    /// character escaped, cut after 200 characters with `…`. `generator`
    /// is asked for no more than the cut takes.
    pub fn new(index: usize, generator: impl fmt::Display) -> BadGenerator {
        let mut shown = Shown::default();
        match write!(shown, "{generator}") {
            // An error is the writer's at the cut or the generator's own,
            // and either way the text written so far stands.
            Ok(()) | Err(fmt::Error) => BadGenerator {
                index,
                generator: shown.text,
            },
        }
    }
}

impl fmt::Display for BadGenerator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let BadGenerator { index, generator } = self;
        write!(f, "generator {index}: {generator}")
    }
}

/// The string of `BadGenerator::new` as it is written.
#[derive(Default)]
struct Shown {
    text: String,
    /// The characters of `text`.
    chars: usize,
    /// Whether whitespace stands between `text` and the next character.
    space: bool,
}

impl Shown {
    fn push(&mut self, c: char) -> fmt::Result {
        if self.chars == SHOWN {
            self.text.push('…');
            return Err(fmt::Error);
        }
        self.text.push(c);
        self.chars += 1;
        Ok(())
    }
}

impl Write for Shown {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for c in s.chars() {
            if c.is_ascii_whitespace() {
                self.space = !self.text.is_empty();
                continue;
            }
            if self.space {
                self.space = false;
                self.push(' ')?;
            }
            if c.is_control() {
                c.escape_default().try_for_each(|e| self.push(e))?;
            } else {
                self.push(c)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::fmt;

    use super::{BadGenerator, SHOWN};

    /// A generator without end, which counts the pieces it writes.
    struct Endless<'a>(&'a Cell<usize>);

    impl fmt::Display for Endless<'_> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            loop {
                self.0.set(self.0.get() + 1);
                f.write_str("x")?;
            }
        }
    }

    /// A generator whose writing fails after its first piece.
    struct Failing;

    impl fmt::Display for Failing {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("x+")?;
            Err(fmt::Error)
        }
    }

    #[test]
    fn new_writes_a_generator() {
        let exact = "ä".repeat(SHOWN);
        let short = "a".repeat(SHOWN - 1);
        let nearly = "a".repeat(SHOWN - 2);
        let cases = [
            (String::new(), String::new()),
            (" \t\r\n\x0c".to_string(), String::new()),
            ("  x +\n\t y \r\n".to_string(), "x + y".to_string()),
            // Other whitespace than ASCII's stands as it is.
            ("x\u{2003}y".to_string(), "x\u{2003}y".to_string()),
            ("x\u{1b}[1m\0".to_string(), r"x\u{1b}[1m\u{0}".to_string()),
            (exact.clone(), exact.clone()),
            (format!("{exact} \n"), exact.clone()),
            (format!("{exact}x"), format!("{exact}…")),
            (format!("{exact} x"), format!("{exact}…")),
            // The cut after a space, and inside an escape.
            (format!("{short} b"), format!("{short} …")),
            (nearly.clone() + "\u{1}", nearly.clone() + r"\u…"),
        ];
        let mut failures = Vec::new();
        for (given, want) in cases {
            let got = BadGenerator::new(3, &given);
            if (got.index, &got.generator) != (3, &want) {
                failures.push(format!("{given:?}: {got:?}, not {want:?}"));
            }
        }

        let written = Cell::new(0);
        let got = BadGenerator::new(0, Endless(&written)).generator;
        if got != format!("{x}…", x = "x".repeat(SHOWN)) || written.get() != SHOWN + 1 {
            failures.push(format!(
                "without end: {n} pieces, {got:?}",
                n = written.get()
            ));
        }
        let got = BadGenerator::new(0, Failing).generator;
        if got != "x+" {
            failures.push(format!("a failing writing: {got:?}"));
        }
        let message = BadGenerator::new(7, "x\ny").to_string();
        if message != "generator 7: x y" {
            failures.push(format!("the message: {message:?}"));
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }
}
