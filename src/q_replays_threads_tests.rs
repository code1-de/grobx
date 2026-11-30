//! q-replays-threads, the item's test code: a call over ℚ on several threads returns what the call
//! on one thread returns, along the same path under any schedule, with the call's bounds kept on
//! every thread (`iterations/0184-q-replays-threads/plan.md`, _Test code_, 1 to 7). The oracle is
//! the call on one thread, the checker, and the bases written out. The systems are small and
//! generated, with coefficients of many digits, so that the lift takes many primes in milliseconds.

use std::collections::HashSet;
use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::panic;
use std::time::Duration;

use rand_xoshiro::Xoshiro256PlusPlus;

use crate::call_stop_sites_tests::{Case, forced};
use crate::chain_tests::EDGE;
use crate::field::is_prime_64;
use crate::lift::{
    BEHIND_FORCED, Behind, Learns, Reconstruct, Replays, Report, WORKER_PANICS, issued,
    lift_text_as,
};
use crate::misfit_loop_tests::{L, U, W, product, span};
use crate::report_tests::{Line, lines};
use crate::shared_tests::{LIFT_DEADLINE, below, rng, stop_of};
use crate::trace::NoTrace;
use crate::{
    Cancel, CheckerMode, Ended, Error, MonomialOrder, Outcome, Params, ReportSink, Stop, Threads,
    groebner,
};

/// The thread counts the tests take beside one: one worker or helper, the least split, and
/// `MANY`.
pub(crate) const COUNTS: [usize; 2] = [2, MANY];

/// The seeds of the thread tests' systems and calls. A second seed drew more systems of the same
/// kinds and doubled the tests' calls on threads, whose timing varies from run to run anyway.
pub(crate) const SEEDS: [u64; 1] = [1];

/// The most threads a call of the tests takes. A count past the machine's cores keeps the call's
/// waits off their cores, and a call holds a helper of the test profile's gate (`crew::hold`) for
/// each of its threads but one, so that two calls of `MANY` fit beside each other on 16 cores
/// where one of 16 holds them all.
pub(crate) const MANY: usize = 8;

/// `Threads::Count(n)`.
pub(crate) fn count(n: usize) -> Threads {
    Threads::Count(NonZeroUsize::new(n).expect("a count of 1 or more"))
}

/// The parameters of a call over ℚ in grevlex on `threads` under `seed`, with the lift's deadline.
pub(crate) fn params(threads: Threads, seed: u64) -> Params {
    let mut p = Params::new(MonomialOrder::Grevlex, threads, seed);
    p.options.deadline = Some(LIFT_DEADLINE);
    p
}

/// A drawn integer of `digits` decimal digits, its first not 0, with a drawn sign.
fn integer(rng: &mut Xoshiro256PlusPlus, digits: usize) -> String {
    let mut s = String::from(if below(rng, 2) == 0 { "-" } else { "+" });
    s.push(char::from(
        b'1' + u8::try_from(below(rng, 9)).expect("a digit"),
    ));
    for _ in 1..digits {
        s.push(char::from(
            b'0' + u8::try_from(below(rng, 10)).expect("a digit"),
        ));
    }
    s
}

/// The monomials of degree at most 3 on `names`, as the instance text writes them, the constant
/// an empty string.
fn monomials(names: &[String]) -> Vec<String> {
    let n = names.len();
    let mut out = Vec::new();
    let mut e = vec![0u32; n];
    loop {
        if e.iter().sum::<u32>() <= 3 {
            let factors: Vec<String> = names
                .iter()
                .zip(&e)
                .filter(|&(_, &k)| k > 0)
                .map(|(x, &k)| {
                    if k == 1 {
                        x.clone()
                    } else {
                        format!("{x}^{k}")
                    }
                })
                .collect();
            out.push(factors.join("*"));
        }
        let Some(i) = (0..n).rev().find(|&i| e[i] < 3) else {
            break;
        };
        e[i] += 1;
        e[i + 1..].fill(0);
    }
    out
}

/// `vars` generators on x1, …, x`vars` over ℚ, each with every monomial of degree at most 3 and
/// a coefficient of `digits` digits: a zero-dimensional ideal of degree 3^`vars` on most seeds,
/// whose reduced basis has coefficients of many more digits, so that the lift takes many primes.
/// The systems are `systems::dense` of degree 3 with coefficients of many digits, of no family of
/// the instance corpus (`WORKFLOW.md`, step 5); quadrics would be `mq`'s, at any size.
pub(crate) fn wide(vars: usize, digits: usize, seed: u64) -> String {
    let mut rng = rng(seed);
    let names: Vec<String> = (1..=vars).map(|i| format!("x{i}")).collect();
    let monomials = monomials(&names);
    let generators: Vec<String> = (0..vars)
        .map(|_| {
            monomials
                .iter()
                .map(|m| {
                    let c = integer(&mut rng, digits);
                    if m.is_empty() { c } else { format!("{c}*{m}") }
                })
                .collect::<String>()
        })
        .collect();
    let (names, generators) = (names.join(","), generators.join(",\n"));
    format!("{names}\n0\n{generators}\n")
}

/// The generated systems of test 1: two variables of 40 and 120 digits, three of 10.
fn systems() -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = EDGE
        .iter()
        .map(|&(name, text)| (name.to_string(), text.to_string()))
        .collect();
    for seed in 1..=3 {
        out.push((format!("wide(2, 40, {seed})"), wide(2, 40, seed)));
        out.push((format!("wide(2, 120, {seed})"), wide(2, 120, seed)));
        out.push((format!("wide(3, 10, {seed})"), wide(3, 10, seed)));
    }
    out
}

/// The lift of `text` under `params`, as the call runs it, and the lift's report.
pub(crate) fn lifted(
    text: &str,
    params: &Params,
    forced: &[u64],
) -> (Result<Ended, Error>, Report) {
    let mut report = Report::default();
    let got = lift_text_as(
        text,
        params,
        forced.to_vec(),
        Reconstruct::Chain,
        Replays::Pairs,
        Learns::Pairs,
        &mut NoTrace,
        &mut report,
    );
    (got, report)
}

/// What a call or a lift returns, as far as `basis` reads it.
pub(crate) trait BasisText: std::fmt::Debug {
    /// The basis text, None where a bound stopped the run.
    fn basis_text(&self) -> Option<&str>;
}

impl BasisText for Outcome {
    fn basis_text(&self) -> Option<&str> {
        Some(&self.basis)
    }
}

impl BasisText for Ended {
    fn basis_text(&self) -> Option<&str> {
        self.basis.as_deref().filter(|_| self.stopped.is_none())
    }
}

/// The basis of `got`, which a bound did not stop.
pub(crate) fn basis<T: BasisText>(case: &str, got: &Result<T, Error>) -> String {
    got.as_ref()
        .ok()
        .and_then(BasisText::basis_text)
        .unwrap_or_else(|| panic!("{case}: no basis: {got:?}"))
        .to_owned()
}

/// The lift's lists of primes, which the window's draws leave as one thread draws them where no
/// record drops and the verification takes the learn's second prime.
fn primes(report: &Report) -> [Vec<u64>; 4] {
    [
        report.learned.clone(),
        report.combined.clone(),
        report.skipped.clone(),
        report.verified.iter().map(|&(q, _)| q).collect(),
    ]
}

/// Test 1, q-replays-threads.1 to .4, .9, .11: the edge cases and the generated systems on every
/// thread count, seeds 1 to 3, return the basis of the call on one thread; where the call on one
/// thread drops no record and pairs every learn, the lift's lists of primes are its own too.
#[test]
fn results_on_every_thread_count() {
    let all = Threads::All;
    for (name, text) in systems() {
        for seed in 1..=3 {
            let (one, report1) = lifted(&text, &params(count(1), seed), &[]);
            let same_draws = report1.misfit.is_empty() && report1.unpaired.is_empty();
            let one = one.unwrap_or_else(|e| panic!("{name}, seed {seed}: {e:?}"));
            for threads in COUNTS.iter().map(|&n| count(n)).chain([all]) {
                let case = format!("{name}, seed {seed}, {threads:?}");
                let (got, report) = lifted(&text, &params(threads, seed), &[]);
                let got = got.unwrap_or_else(|e| panic!("{case}: {e:?}"));
                assert_eq!(got.basis, one.basis, "{case}");
                assert_eq!(got.stopped, None, "{case}");
                if same_draws {
                    assert_eq!(primes(&report), primes(&report1), "{case}: {report:?}");
                }
            }
        }
    }
}

/// A call report's lines with every field that varies from run to run left out: times, the
/// figures of the resident set, and every field of a decimal point.
pub(crate) fn timeless(text: &str) -> Vec<(String, Vec<(String, String)>)> {
    lines(text)
        .into_iter()
        .map(|Line { kind, fields, .. }| {
            let kept = fields
                .into_iter()
                .filter(|(k, v)| !k.starts_with("process-rss") && !v.contains('.'))
                .collect();
            (kind, kept)
        })
        .collect()
}

/// Test 2, q-replays-threads.2, .3, .5: a system of more pair replays than eight jobs, on four and
/// eight threads, five calls each under one seed: the same basis, the same lift report, and the
/// same call report save what varies from run to run. Every worker and the call's thread take a
/// shape once, and the replays from a shape and the shapes taken sum to the call's on one thread.
#[test]
fn the_same_path_under_any_schedule() {
    let text = wide(2, 400, 7);
    let (one, report1) = lifted(&text, &params(count(1), 1), &[]);
    let one = basis("one thread", &one);
    assert!(
        report1.combined.len() > 2 * 8 + 2,
        "the system takes more pairs than eight: {report1:?}"
    );
    for n in [4, 8] {
        let mut p = params(count(n), 1);
        p.options.report = true;
        let mut first: Option<(Report, String)> = None;
        for call in 0..5 {
            let case = format!("{n} threads, call {call}");
            let (got, report) = lifted(&text, &p, &[]);
            assert_eq!(basis(&case, &got), one, "{case}");
            let text = got.expect("a basis").report.expect("the report on");
            assert_eq!(report.reshaped, n as u64, "{case}: {report:?}");
            assert_eq!(
                report.shaped + report.reshaped,
                report1.shaped + report1.reshaped,
                "{case}: {report:?}"
            );
            match &first {
                None => first = Some((report, text)),
                Some((report0, text0)) => {
                    assert_eq!(&report, report0, "{case}");
                    assert_eq!(timeless(&text), timeless(text0), "{case}");
                }
            }
        }
    }
}

/// `n` primes of [2^61 + 2^60, 2^62) from the least past W's last on, lucky for every case here:
/// the window's draws of the jobs that a drop abandons.
fn padding(n: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(n);
    let mut c = W[W.len() - 1] + 2;
    while out.len() < n {
        if is_prime_64(c) {
            out.push(c);
        }
        c += 2;
    }
    out
}

// q-combine-beside-replays.9 design-checked -- the forced primes pad a record's window by the jobs `lift::issued` keeps issued at its first job, less the first, so that the window has one definition and a record's learn takes its primes, not the window's size written here as the thread count (not measured)
/// The forced primes of `rounds` records on `threads`: each a pair learn at two primes of `U`,
/// whose record misfits at its first job's pair of `W`, its first prime alone and then its second,
/// and drops; on more than one thread the other jobs of the record's first window (`issued`)
/// follow, each a pair of `padding`, abandoned at the drop.
pub(crate) fn misfit_rounds(rounds: usize, threads: usize) -> Vec<u64> {
    let ahead = 2 * (issued(threads, 0) - 1);
    let pad = padding(ahead * rounds);
    (0..rounds)
        .flat_map(|k| {
            let mut v = vec![U[2 * k], U[2 * k + 1], W[2 * k], W[2 * k + 1]];
            v.extend_from_slice(&pad[ahead * k..ahead * (k + 1)]);
            v
        })
        .collect()
}

/// Test 3, q-replays-threads.8, .9, .14: records dropped at misfits with the window's jobs in
/// flight, on four threads, return what one thread returns: the basis below four drops and
/// `Error::Drops` at the fourth, the same misfits and learns; a forced prime that divides a
/// denominator is skipped at its job's turn; a forced pair below 2^61 falls back and replays its
/// primes alone, combined in their order.
#[test]
fn drops_and_skips_on_threads() {
    let text = span(&product(&U[..8]));
    for rounds in 0..=4 {
        let (one, report1) = lifted(&text, &params(count(1), 1), &misfit_rounds(rounds, 1));
        let (got, report) = lifted(&text, &params(count(4), 1), &misfit_rounds(rounds, 4));
        let case = format!("{rounds} rounds");
        assert_eq!(got, one, "{case}: {report:?}");
        assert_eq!(report.misfit, report1.misfit, "{case}: {report:?}");
        assert_eq!(
            report.learned[..rounds],
            report1.learned[..rounds],
            "{case}"
        );
        if rounds == 4 {
            assert!(
                matches!(got, Err(Error::Drops { misfits: 4, .. })),
                "{case}: {got:?}"
            );
        }
    }
    let skipped = format!("x,y\n0\nx-1/{p},\ny^2-2\n", p = W[0]);
    let forced = [L[0], L[1], W[0], W[1]];
    let (one, report1) = lifted(&skipped, &params(count(1), 1), &forced);
    let (got, report) = lifted(&skipped, &params(count(4), 1), &forced);
    assert_eq!(basis("skip", &got), basis("skip, one thread", &one));
    assert!(report.skipped.contains(&W[0]), "{report:?}");
    assert_eq!(report.skipped, report1.skipped, "{report:?}");
    let ranged = wide(2, 40, 1);
    let forced = [L[0], L[1], L[2], L[3]];
    let (one, report1) = lifted(&ranged, &params(count(1), 1), &forced);
    let (got, report) = lifted(&ranged, &params(count(4), 1), &forced);
    assert_eq!(basis("range", &got), basis("range, one thread", &one));
    assert_eq!(report.combined[..2], [L[2], L[3]], "{report:?}");
    assert_eq!(report.combined, report1.combined, "{report:?}");
}

/// Test 4, q-replays-threads.13: with cofactors and the exact checker the replays run one prime a
/// job on four threads, certified, the basis and the cofactor text those of one thread; in lex the
/// basis that of one thread.
#[test]
#[cfg_attr(not(feature = "checker"), ignore = "the build leaves out the checker")]
fn cofactors_and_lex_on_threads() {
    for seed in 1..=3 {
        let text = wide(2, 40, seed);
        let mut one = params(count(1), seed);
        one.options.cofactors = true;
        one.options.checker = Some(CheckerMode::Exact);
        let mut four = one.clone();
        four.options.threads = count(4);
        let a = groebner(&text, &one).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        let b = groebner(&text, &four).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        assert_eq!(
            (b.basis, b.cofactors),
            (a.basis, a.cofactors),
            "seed {seed}"
        );
        let mut lex = params(count(1), seed);
        lex.order = MonomialOrder::Lex;
        let mut lex4 = lex.clone();
        lex4.options.threads = count(4);
        let a = groebner(&text, &lex).unwrap_or_else(|e| panic!("lex, seed {seed}: {e:?}"));
        let b = groebner(&text, &lex4).unwrap_or_else(|e| panic!("lex, seed {seed}: {e:?}"));
        assert_eq!(b.basis, a.basis, "lex, seed {seed}");
    }
}

/// A report sink that raises `cancel` at the first `combine` line it takes.
struct CancelAtCombine(Cancel);

impl Write for CancelAtCombine {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.windows(9).any(|w| w == b" combine ") {
            self.0.set();
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Test 5, q-replays-threads.6, .8: on eight threads, a system of many pairs: a cancel raised at
/// the first `combine` line, with the workers' jobs in flight, returns `Cancel`; a deadline of
/// 1 ms returns `Deadline`; a memory ceiling of one page returns `Memory`; and a call after each
/// returns the basis of the call on one thread.
#[test]
fn bounds_on_threads() {
    let text = wide(2, 400, 7);
    let one = basis("one thread", &groebner(&text, &params(count(1), 1)));
    let again = || basis("again", &groebner(&text, &params(count(8), 1)));
    let cancel = Cancel::new();
    let mut p = params(count(8), 1);
    p.options.cancel = Some(cancel.clone());
    p.options.report = true;
    p.options.report_sink = Some(ReportSink::new(CancelAtCombine(cancel)));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Cancel), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(8), 1);
    p.options.deadline = Some(Duration::from_millis(1));
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Deadline), "{got:?}");
    assert_eq!(again(), one);
    let mut p = params(count(8), 1);
    p.options.memory = Some(4096);
    let got = groebner(&text, &p).expect_err("a stopped call");
    assert_eq!(stop_of(&got).map(|s| s.0), Some(Stop::Memory), "{got:?}");
    assert_eq!(again(), one);
}

/// q-replays-threads.10: a panic of a worker's replay is resumed on the call's thread with its
/// payload, on every count of `COUNTS`, with the lift never reading itself behind and with it
/// reading the workers' channels.
#[test]
fn a_workers_panic_reaches_the_caller() {
    let text = wide(2, 120, 3);
    WORKER_PANICS.set(true);
    for behind in [Behind::Never, Behind::Ready] {
        BEHIND_FORCED.set(behind);
        for n in COUNTS {
            let caught = panic::catch_unwind(|| lifted(&text, &params(count(n), 1), &[]).0);
            let payload = caught.expect_err("a worker panics at its first job");
            assert_eq!(
                payload.downcast_ref::<&str>(),
                Some(&"a worker's replay panics"),
                "{n} threads, {behind:?}"
            );
        }
    }
    BEHIND_FORCED.set(Behind::Never);
    WORKER_PANICS.set(false);
}

/// Test 6, q-replays-threads.6: a stop forced at each site a call over ℚ on one thread checks
/// stops the call on four threads there, as `Deadline`; the sites a call on four threads checks
/// are those of the call on one.
#[test]
fn forced_stops_reach_the_workers() {
    let text = wide(2, 120, 3);
    let mut one = Case::new(text.clone(), "grevlex", false);
    one.params.options.deadline = Some(LIFT_DEADLINE);
    let mut four = Case::new(text, "grevlex", false);
    four.params.options.deadline = Some(LIFT_DEADLINE);
    four.params.options.threads = count(4);
    let (got, sites1) = forced(&one, None);
    assert!(got.is_ok(), "one thread, forced checks");
    let (got, sites4) = forced(&four, None);
    assert!(got.is_ok(), "four threads, forced checks");
    let (sites1, sites4): (HashSet<_>, HashSet<_>) =
        (sites1.into_iter().collect(), sites4.into_iter().collect());
    assert_eq!(sites4, sites1);
    for &site in &sites1 {
        let (got, _) = forced(&four, Some(site));
        let stop = got.as_ref().err().and_then(stop_of).map(|s| s.0);
        assert_eq!(stop, Some(Stop::Deadline), "{site:?}: {got:?}");
    }
}

/// The kinds whose lines name the lift's primes, and the key of the primes each names.
const PRIMED: [(&str, &str); 7] = [
    ("run", "primes"),
    ("learn", "primes"),
    ("combine", "prime"),
    ("verify", "prime"),
    ("skip", "prime"),
    ("misfit", "prime"),
    ("pair", "primes"),
];

/// Test 7, q-replays-threads.7: the call report on four threads against one: the same kinds in
/// the same order, the same primes on the lines that name them, the runs numbered 1, 2, … in
/// order, and times that never decrease (`lines`).
#[test]
fn the_report_on_threads() {
    for seed in 1..=3 {
        let text = wide(2, 120, seed);
        let report_of = |threads: Threads| {
            let mut p = params(threads, seed);
            p.options.report = true;
            let got = groebner(&text, &p).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
            lines(&got.report.expect("the report on"))
        };
        let (one, four) = (report_of(count(1)), report_of(count(4)));
        let kinds = |ls: &[Line]| ls.iter().map(|l| l.kind.clone()).collect::<Vec<_>>();
        assert_eq!(kinds(&four), kinds(&one), "seed {seed}");
        for (a, b) in four.iter().zip(&one) {
            if let Some(&(_, key)) = PRIMED.iter().find(|&&(kind, _)| kind == a.kind) {
                assert_eq!(a.get(key), b.get(key), "seed {seed}: {a:?} against {b:?}");
            }
        }
        let numbers: Vec<u32> = four
            .iter()
            .filter(|l| l.kind == "run")
            .map(|l| {
                l.get("number")
                    .expect("a run's number")
                    .parse()
                    .expect("a number")
            })
            .collect();
        assert_eq!(
            numbers,
            (1..=u32::try_from(numbers.len()).expect("runs a u32 numbers")).collect::<Vec<_>>(),
            "seed {seed}"
        );
    }
}
