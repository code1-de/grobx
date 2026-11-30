//! The reading of the CLI's arguments and of a call's result. `parse` reads
//! the switches into a `grobx::Params` and the paths, `header` writes the
//! report file's first lines, and `ending` reads a call's result into what
//! is written, an exit status, and a line for standard error. The binary
//! `grobx` reads the files, calls the crate, writes, and takes SIGINT
//! (`MANUAL.md`, _CLI_).

use std::ffi::{OsStr, OsString};
use std::fmt::Display;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

use grobx::{CheckerMode, Error, ErrorBound, MonomialOrder, Outcome, Params, Threads, random_seed};

/// The basis was written, and the checker accepted it or was not asked; or
/// the help or the version was printed.
pub const DONE: u8 = 0;
/// A bound stopped the call: its deadline, its memory ceiling, or SIGINT.
pub const STOPPED: u8 = 1;
/// An error: the watch on SIGINT, the arguments, the instance, an
/// output file or standard output, or a call the crate refuses.
pub const ERROR: u8 = 2;
// cli.14 design-checked -- a result the checker rejects exits 3 with no basis, cofactors, or derivation written, as every interface hands out a basis only where the call succeeds, not exit 3 with them written (not measured)
/// The checker rejected the result, of which nothing is written.
pub const REJECTED: u8 = 3;

/// What `--help` prints below its first line and the empty line after it.
const USAGE: &str = "\
Usage: grobx [SWITCH]... [FILE]

Computes the reduced Gröbner basis of the instance in FILE, or in standard
input where FILE is absent or -, and writes the basis text to standard
output.

The instance text is msolve's input format. Line 1 names the variables,
separated by commas, the largest first. Line 2 is the characteristic: a
prime below 2^64, or 0 for the rationals. The generators follow,
separated by commas:

  x,y,z
  65521
  x^2 + y*z - 1,
  2*x*y - 1/3*z,
  z^3 - x

Switches:
  --order NAME      grevlex, deglex, lex, or block:k1,...,km; default grevlex
  --threads N       how many threads the call may use, 0 for all; default 0
  --seed N          the seed of every random choice, 0 to 2^64-1; drawn at
                    random and written to standard error where absent
  --deadline TIME   a time limit on the call: milliseconds, or a number with
                    s, m, or h for seconds, minutes, or hours
  --memory BYTES    a ceiling on the memory grobx allocates: bytes, or a number
                    with k, m, g, or t (either case) for KiB, MiB, GiB, or TiB
  --checker BOUND   the checker rules on the result: an error bound in
                    [0, 1) such as 1e-20, the largest chance that a wrong
                    result is certified, 0 for exact; below 2^-256 the
                    checker rules exactly and a warning says so
  --exact-reduction reduces every row on its own at every prime, ruling no
                    row zero by random draws; slower on some instances
  --cofactors FILE  writes the cofactor text to FILE; cofactors will make
                    the call considerably slower
  --derivation FILE writes the derivation text to FILE: how each element of
                    the basis is made from the generators, the certificate
                    the checker rules on
  --report FILE     writes the call report to FILE: a log of every step of
                    the computation, with its sizes and times, which shows
                    where the call spends its time; a stopped or failed
                    call writes one too
  -O, --output FILE writes the basis text to FILE, not to standard output
  -h, --help        prints this help and exits
  -V, --version     prints the version and exits

A switch takes its value as --name VALUE or --name=VALUE. -- ends the
switches. Ctrl-C ends grobx while it reads the instance. After that,
Ctrl-C stops the call at its next check, and a second Ctrl-C ends the
process.

Exit status: 0 the basis, the help, or the version was written, 1 a bound
or Ctrl-C stopped the call, 2 an error, 3 the checker rejected the result.
A basis, cofactors, and a derivation are written at status 0 alone.
";

/// `grobx` and the crate version, which `--version` and `--help` start
/// with.
fn title() -> String {
    format!("grobx {version}", version = grobx::VERSION)
}

// cli.8 practice-checked: GNU --version convention -- --version prints grobx, the version, and a line feed, not the version alone
/// What `--version` prints.
#[must_use]
pub fn version() -> String {
    title() + "\n"
}

/// What `--help` prints.
#[must_use]
pub fn help() -> String {
    format!(
        "{title} -- reduced Gröbner bases. Copyright Code1 GmbH.\n\n{USAGE}",
        title = title()
    )
}

/// Where the instance text comes from.
#[derive(Debug)]
pub enum Input {
    Stdin,
    File(PathBuf),
}

/// A call to run: the parameters the switches set, cancel None, the
/// paths, and the arguments.
#[derive(Debug)]
pub struct Run {
    pub params: Params,
    /// Whether `params.options.seed` was drawn at random, `--seed` being absent.
    pub drawn: bool,
    /// Whether `--checker` named a bound above 0 and below
    /// `ErrorBound::FLOOR`, at which the checker rules exactly.
    pub floored: bool,
    /// The arguments after the program's name, as given.
    pub args: Vec<OsString>,
    pub input: Input,
    /// The file the basis text goes to; standard output where None.
    pub output: Option<PathBuf>,
    /// The file the cofactor text goes to.
    pub cofactors: Option<PathBuf>,
    /// The file the derivation text goes to.
    pub derivation: Option<PathBuf>,
    /// The file the call report goes to.
    pub report: Option<PathBuf>,
}

/// What the arguments ask for.
#[derive(Debug)]
pub enum Command {
    Help,
    Version,
    Run(Box<Run>),
}

/// Why the arguments cannot be read: the message, without the program's
/// name.
#[derive(Debug, PartialEq, Eq)]
pub struct Usage(pub String);

/// The switches that take a value.
// cli.11 design-checked -- field and prime are the instance text's, and no switch sets them, not a switch --prime that replaces its second line (not measured)
// cli.12 design-checked -- no switch turns Params::signatures off, not a switch for it (not measured)
// input-redundancy-time.10 design-checked -- no keyword, switch, or field sets Params::echelon: the call runs with it on, as with signatures, not a keyword, a switch, and a field for it (not measured)
#[derive(Clone, Copy)]
enum Switch {
    Order,
    Threads,
    Seed,
    Deadline,
    Memory,
    Checker,
    ExactReduction,
    Cofactors,
    Derivation,
    Report,
    Output,
}

impl Switch {
    /// Whether the switch reads a value after it; `--exact-reduction` alone
    /// stands by itself.
    fn takes_value(self) -> bool {
        match self {
            Switch::ExactReduction => false,
            Switch::Order
            | Switch::Threads
            | Switch::Seed
            | Switch::Deadline
            | Switch::Memory
            | Switch::Checker
            | Switch::Cofactors
            | Switch::Derivation
            | Switch::Report
            | Switch::Output => true,
        }
    }
}

// cli.4 design-checked -- every switch is long, and -h, -V, and -O are the short ones, not short switches as msolve's -f, -o, and -t (not measured)
const SWITCHES: [(&str, Switch); 12] = [
    ("--order", Switch::Order),
    ("--threads", Switch::Threads),
    ("--seed", Switch::Seed),
    ("--deadline", Switch::Deadline),
    ("--memory", Switch::Memory),
    ("--checker", Switch::Checker),
    ("--exact-reduction", Switch::ExactReduction),
    ("--cofactors", Switch::Cofactors),
    ("--derivation", Switch::Derivation),
    // call-report.18 design-checked -- the CLI's --report FILE writes the report text to FILE, a stopped call's too, not the report on standard error, which carries the checker's verdict, nor on standard output, which carries the basis (not measured)
    ("--report", Switch::Report),
    ("--output", Switch::Output),
    ("-O", Switch::Output),
];

/// The values the switches read so far.
#[derive(Default)]
struct Values {
    order: Option<MonomialOrder>,
    threads: Option<Threads>,
    seed: Option<u64>,
    deadline: Option<Duration>,
    memory: Option<u64>,
    checker: Option<CheckerMode>,
    floored: bool,
    exact_reduction: bool,
    cofactors: Option<PathBuf>,
    derivation: Option<PathBuf>,
    report: Option<PathBuf>,
    output: Option<PathBuf>,
}

impl Values {
    /// Whether `switch` has its value.
    fn has(&self, switch: Switch) -> bool {
        match switch {
            Switch::Order => self.order.is_some(),
            Switch::Threads => self.threads.is_some(),
            Switch::Seed => self.seed.is_some(),
            Switch::Deadline => self.deadline.is_some(),
            Switch::Memory => self.memory.is_some(),
            Switch::Checker => self.checker.is_some(),
            Switch::ExactReduction => self.exact_reduction,
            Switch::Cofactors => self.cofactors.is_some(),
            Switch::Derivation => self.derivation.is_some(),
            Switch::Report => self.report.is_some(),
            Switch::Output => self.output.is_some(),
        }
    }

    /// Reads `value` as the value of `switch`, named `name`.
    fn set(&mut self, switch: Switch, name: &str, value: OsString) -> Result<(), Usage> {
        match switch {
            Switch::Order => self.order = Some(order(name, &text(name, value)?)?),
            // f4-gfp.31 design-checked -- threads = 0 means all the machine has, not None (not measured)
            Switch::Threads => {
                let n = number(name, &text(name, value)?, usize::MAX)?;
                self.threads = Some(NonZeroUsize::new(n).map_or(Threads::All, Threads::Count));
            }
            Switch::Seed => self.seed = Some(number(name, &text(name, value)?, u64::MAX)?),
            Switch::Deadline => self.deadline = Some(deadline(name, &text(name, value)?)?),
            Switch::Memory => self.memory = Some(memory(name, &text(name, value)?)?),
            Switch::Checker => {
                let value = text(name, value)?;
                self.checker = Some(checker(name, &value)?);
                self.floored = value.parse().is_ok_and(ErrorBound::below_floor);
            }
            Switch::ExactReduction => self.exact_reduction = true,
            Switch::Cofactors => self.cofactors = Some(value.into()),
            Switch::Derivation => self.derivation = Some(value.into()),
            Switch::Report => self.report = Some(value.into()),
            Switch::Output => self.output = Some(value.into()),
        }
        Ok(())
    }
}

/// The value `value` of the switch `name` as text; a path alone may be
/// other than UTF-8.
fn text(name: &str, value: OsString) -> Result<String, Usage> {
    value
        .into_string()
        .map_err(|_| Usage(format!("{name}: the value is not UTF-8")))
}

// cli.13 design-checked -- a number is decimal digits alone, with no sign, no space, and no suffix but a deadline's s, m, or h and a memory ceiling's k, m, g, or t in either case, in the units of grobx.groebner's keywords where it has none, not a deadline in seconds (not measured)
/// The number `value` of the switch `name`: one or more ASCII digits that
/// lie in `T`, whose largest value is `max`.
fn number<T: FromStr + Display + Copy>(name: &str, value: &str, max: T) -> Result<T, Usage> {
    digits(value).ok_or_else(|| {
        Usage(format!(
            "{name} {value:?}: not a decimal number from 0 to {max}"
        ))
    })
}

/// `value` as a `T` where it is one or more ASCII digits that lie in `T`.
fn digits<T: FromStr>(value: &str) -> Option<T> {
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    value.parse().ok()
}

/// `value` as decimal digits, or as digits followed by a suffix of `units`
/// and multiplied by that suffix's multiple, where the result lies in `u64`.
fn scaled(value: &str, units: &[(char, u64)]) -> Option<u64> {
    let (count, unit) = units
        .iter()
        .find_map(|&(suffix, unit)| value.strip_suffix(suffix).map(|count| (count, unit)))
        .unwrap_or((value, 1));
    digits::<u64>(count).and_then(|n| n.checked_mul(unit))
}

/// The suffixes of `--memory`, each with its bytes.
const MEMORY_UNITS: [(char, u64); 8] = [
    ('k', 1 << 10),
    ('K', 1 << 10),
    ('m', 1 << 20),
    ('M', 1 << 20),
    ('g', 1 << 30),
    ('G', 1 << 30),
    ('t', 1 << 40),
    ('T', 1 << 40),
];

/// The value of `--memory`: decimal digits, in bytes, or followed by `k`,
/// `m`, `g`, or `t`, in either case, for KiB, MiB, GiB, or TiB, at most
/// 2^64 − 1 bytes in all.
fn memory(name: &str, value: &str) -> Result<u64, Usage> {
    scaled(value, &MEMORY_UNITS).ok_or_else(|| {
        Usage(format!(
            "{name} {value:?}: a decimal number of bytes, or one followed by k, m, g, or t \
             in either case, up to {max} bytes",
            max = u64::MAX
        ))
    })
}

/// The suffixes of `--deadline`, each with its milliseconds.
const DEADLINE_UNITS: [(char, u64); 3] = [('s', 1_000), ('m', 60_000), ('h', 3_600_000)];

/// The value of `--deadline`: decimal digits, in milliseconds, or followed
/// by `s`, `m`, or `h` for seconds, minutes, or hours, at most 2^64 − 1
/// milliseconds in all.
fn deadline(name: &str, value: &str) -> Result<Duration, Usage> {
    scaled(value, &DEADLINE_UNITS)
        .map(Duration::from_millis)
        .ok_or_else(|| {
            Usage(format!(
                "{name} {value:?}: a decimal number of milliseconds, or one followed by s, m, \
                 or h, up to {max} milliseconds",
                max = u64::MAX
            ))
        })
}

// derivation.10 design-checked -- `--checker` takes the error bound as a number in any spelling, 0 for exact, read by `CheckerMode::from_value`, not a word for the exact checker beside 0 nor a spelling that tells the bound from another mode's count (not measured)
/// The value of `--checker`: an error bound in [0, 1), 0 for exact.
fn checker(name: &str, value: &str) -> Result<CheckerMode, Usage> {
    CheckerMode::from_value(value).ok_or_else(|| {
        Usage(format!(
            "{name} {value:?}: an error bound in [0, 1) such as 1e-20, 0 for exact"
        ))
    })
}

/// The value of `--order`: `grevlex`, `deglex`, `lex`, or `block:k1,…,km`.
/// Whether a block order's sizes fit the variables, the call finds.
fn order(name: &str, value: &str) -> Result<MonomialOrder, Usage> {
    value.parse().map_err(|_| {
        Usage(format!(
            "{name} {value:?}: grevlex, deglex, lex, or block:k1,...,km"
        ))
    })
}

// cli.2 design-checked -- the switches are read by code of the CLI's own, not by clap (not measured)
/// The command the arguments after the program's name ask for, read in
/// order.
///
/// # Errors
///
/// `Usage` where a switch is unknown, given twice, or lacks or misreads
/// its value, where `--help` or `--version` is given a value, or where
/// more than one FILE is given.
pub fn parse<I: IntoIterator<Item = OsString>>(args: I) -> Result<Command, Usage> {
    let given: Vec<OsString> = args.into_iter().collect();
    let mut args = given.iter().cloned();
    let mut values = Values::default();
    let mut operand: Option<OsString> = None;
    let mut ended = false;
    while let Some(arg) = args.next() {
        let bytes = arg.as_encoded_bytes();
        if ended || bytes == b"-" || !bytes.starts_with(b"-") {
            if let Some(first) = &operand {
                return Err(Usage(format!(
                    "more than one instance: {first} and {arg}",
                    first = first.to_string_lossy(),
                    arg = arg.to_string_lossy()
                )));
            }
            operand = Some(arg);
            continue;
        }
        // cli.5 practice-checked: POSIX end-of-options marker -- -- ends the switches and every argument after it is an operand, not a path that begins with - written ./-x
        if bytes == b"--" {
            ended = true;
            continue;
        }
        // cli.3 practice-checked: GNU long options -- a switch takes its value as --name value or --name=value, not in one form alone
        let (name, inline) = match bytes.iter().position(|&b| b == b'=') {
            Some(at) if bytes.starts_with(b"--") => {
                // SAFETY: the bytes start right after `=`, and bytes of
                // as_encoded_bytes may be split right after any ASCII byte
                // (OsStr::from_encoded_bytes_unchecked, Safety).
                let value = unsafe { OsStr::from_encoded_bytes_unchecked(&bytes[at + 1..]) };
                (&bytes[..at], Some(value.to_owned()))
            }
            Some(_) | None => (bytes, None),
        };
        // cli.7 design-checked -- --help and --version act where the reading reaches them, and an error before them is returned, not either one anywhere on the line before every error (not measured)
        let command = match name {
            b"--help" | b"-h" => Some(Command::Help),
            b"--version" | b"-V" => Some(Command::Version),
            _ => None,
        };
        if let Some(command) = command {
            if inline.is_some() {
                let name = String::from_utf8_lossy(name);
                return Err(Usage(format!("{name} takes no value")));
            }
            return Ok(command);
        }
        let Some(&(name, switch)) = SWITCHES.iter().find(|(n, _)| n.as_bytes() == name) else {
            return Err(Usage(format!(
                "unknown switch {arg}",
                arg = arg.to_string_lossy()
            )));
        };
        // cli.6 design-checked -- a switch given twice is a usage error, not the last one counting (not measured)
        if values.has(switch) {
            return Err(Usage(format!("{name} given twice")));
        }
        let value = match inline {
            Some(_) if !switch.takes_value() => {
                return Err(Usage(format!("{name} takes no value")));
            }
            Some(value) => value,
            None if !switch.takes_value() => OsString::new(),
            None => args
                .next()
                .ok_or_else(|| Usage(format!("{name} takes a value")))?,
        };
        values.set(switch, name, value)?;
    }
    let (seed, drawn) = match values.seed {
        Some(seed) => (seed, false),
        None => (random_seed(), true),
    };
    // cli.9 design-checked -- --order defaults to grevlex, as grobx.groebner's keyword does, not a required switch (not measured)
    let order = values.order.unwrap_or(MonomialOrder::Grevlex);
    // cli.10 design-checked -- --threads defaults to 0, all the machine has, as grobx.groebner's keyword does, not 1 (not measured)
    let threads = values.threads.unwrap_or(Threads::All);
    let mut params = Params::new(order, threads, seed);
    params.options.deadline = values.deadline;
    params.options.memory = values.memory;
    params.options.checker = values.checker;
    params.options.exact_reduction = values.exact_reduction;
    params.options.cofactors = values.cofactors.is_some();
    params.options.derivation = values.derivation.is_some();
    params.options.report = values.report.is_some();
    let input = match operand {
        None => Input::Stdin,
        Some(operand) if operand == "-" => Input::Stdin,
        Some(operand) => Input::File(operand.into()),
    };
    Ok(Command::Run(Box::new(Run {
        params,
        drawn,
        floored: values.floored,
        args: given,
        input,
        output: values.output,
        cofactors: values.cofactors,
        derivation: values.derivation,
        report: values.report,
    })))
}

/// The lines the report file opens with, before the call report's: the
/// crate version, and the command line of `run` as given.
#[must_use]
pub fn header(run: &Run) -> String {
    let mut command = String::from("grobx");
    for arg in &run.args {
        command.push(' ');
        command.push_str(&quote(&arg.to_string_lossy()));
    }
    format!(
        "version {version}\ncommand {command}\n",
        version = grobx::VERSION
    )
}

/// `arg` as a shell word: as it is where it is not empty and every
/// character is safe, in single quotes otherwise.
fn quote(arg: &str) -> String {
    let safe = |c: char| c.is_ascii_alphanumeric() || "-_./:=,+@%".contains(c);
    if !arg.is_empty() && arg.chars().all(safe) {
        return arg.to_string();
    }
    format!("'{escaped}'", escaped = arg.replace('\'', "'\\''"))
}

/// What a call ends with, as the binary writes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ending {
    /// The basis, cofactor, and derivation texts, where the call returned
    /// them: none where a bound stopped it or the checker rejected its
    /// result.
    pub basis: Option<String>,
    pub cofactors: Option<String>,
    pub derivation: Option<String>,
    /// The call report and the sink's first write error, as the call
    /// returned them.
    pub report: Option<String>,
    pub sink_error: Option<String>,
    pub status: u8,
    /// The line standard error gets, without the program's name and
    /// without a line feed; None where it gets none. The names of the
    /// bounds are those of Python's `grobx.Stopped.stopped`.
    pub diagnostic: Option<String>,
}

/// The ending of a call under `params` that returned `called`.
///
/// # Errors
///
/// The call's error, but `Error::Stopped` and `Error::Rejected`.
pub fn ending(called: Result<Outcome, Error>, params: &Params) -> Result<Ending, Error> {
    match called {
        Ok(outcome) => Ok(Ending {
            basis: Some(outcome.basis),
            cofactors: outcome.cofactors,
            derivation: outcome.derivation,
            report: outcome.report,
            sink_error: outcome.sink_error,
            status: DONE,
            diagnostic: params
                .options
                .checker
                .map(|_| "checker: certified".to_string()),
        }),
        Err(Error::Stopped {
            stop,
            report,
            sink_error,
            ..
        }) => Ok(Ending {
            basis: None,
            cofactors: None,
            derivation: None,
            report,
            sink_error,
            status: STOPPED,
            diagnostic: Some(format!("stopped: {bound}", bound = stop.name())),
        }),
        Err(Error::Rejected {
            flaw,
            report,
            sink_error,
            ..
        }) => Ok(Ending {
            basis: None,
            cofactors: None,
            derivation: None,
            report,
            sink_error,
            status: REJECTED,
            diagnostic: Some(format!("checker: rejected: {flaw}")),
        }),
        Err(e) => Err(e),
    }
}
