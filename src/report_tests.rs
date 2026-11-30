//! call-report, sub-item 1, the crate's test code: the report's lines and
//! stage times alone, the budget's counts of the units spent as subtracted
//! and as added, and what the handover's tests read
//! (`iterations/0064-call-report/plan.md`, _Test code_, 1, 2, and 4).

use std::alloc::{GlobalAlloc, Layout};
use std::io;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};
use std::thread::sleep;
use std::time::{Duration, Instant};

use crate::blocks::{ANNOUNCED, Allocator, REPORTED, Watched, room, watch};
use crate::budget::Site;
use crate::call::{built, report_error};
use crate::child_tests::measures_here;
use crate::f4::{EARLY_ZEROS, Handover};
use crate::report::{Report, Stage, field_value};
use crate::shared_tests::{budget, report};
use crate::{
    BadGenerator, CheckerMode, Error, MonomialOrder, Params, ReportSink, Threads, VERSION, groebner,
};

/// One line of a report: its time, its kind, and its fields.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Line {
    pub(crate) time: f64,
    pub(crate) kind: String,
    pub(crate) fields: Vec<(String, String)>,
}

impl Line {
    pub(crate) fn get(&self, key: &str) -> Option<&str> {
        self.fields
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    pub(crate) fn is(&self, kind: &str, fields: &[(&str, &str)]) -> bool {
        self.kind == kind && fields.iter().all(|&(k, v)| self.get(k) == Some(v))
    }
}

/// Whether `v` is a time: digits, a point, and six digits.
fn is_time(v: &str) -> bool {
    v.split_once('.').is_some_and(|(s, f)| {
        !s.is_empty()
            && s.bytes().all(|b| b.is_ascii_digit())
            && f.len() == 6
            && f.bytes().all(|b| b.is_ascii_digit())
    })
}

/// The lines of the report `text`, each checked against the grammar of
/// `plan.md`, _The report text_, and their times checked never to
/// decrease.
pub(crate) fn lines(text: &str) -> Vec<Line> {
    assert!(text.is_empty() || text.ends_with('\n'), "{text:?}");
    let mut out: Vec<Line> = Vec::new();
    for line in text.lines() {
        let mut words = line.split(' ');
        let time = words.next().unwrap();
        assert!(is_time(time), "the time of {line:?}");
        let kind = words.next().expect("a kind");
        assert!(
            !kind.is_empty() && kind.bytes().all(|b| b.is_ascii_lowercase()),
            "the kind of {line:?}"
        );
        let mut fields = Vec::new();
        for word in words {
            let (k, v) = word.split_once('=').expect("a field");
            assert!(
                !k.is_empty() && k.bytes().all(|b| b.is_ascii_lowercase() || b == b'-'),
                "the key {k:?} of {line:?}"
            );
            assert!(
                !v.is_empty() && !v.contains('='),
                "the value {v:?} of {line:?}"
            );
            fields.push((k.to_string(), v.to_string()));
        }
        let time: f64 = time.parse().unwrap();
        if let Some(last) = out.last() {
            assert!(last.time <= time, "the time falls at {line:?}");
        }
        out.push(Line {
            time,
            kind: kind.to_string(),
            fields,
        });
    }
    out
}

/// Test 1, call-report.1, .7, .8: a report alone. Its lines follow the
/// grammar in the order written, with times that never decrease; a time is
/// seconds truncated to six decimals; `mark` adds the time since the last
/// mark, or since `open`, to its stage alone; `open` zeroes every stage and
/// notes the counts that `grown` measures from.
#[test]
fn a_report_alone() {
    let start = Instant::now();
    let mut report = Report::new(start, None);
    report.line(
        "call",
        format_args!(" entry=groebner seed={seed}", seed = 7),
    );
    report.line("read", format_args!(" variables=3 characteristic=65521"));
    report.open((10, 20));
    sleep(Duration::from_millis(3));
    report.mark(Stage::Select);
    let select = report.time(Stage::Select);
    assert!(select >= Duration::from_millis(3), "{select:?}");
    assert_eq!(report.time(Stage::Reduce), Duration::ZERO);
    sleep(Duration::from_millis(2));
    report.mark(Stage::Reduce);
    assert_eq!(
        report.time(Stage::Select),
        select,
        "a mark adds to its stage alone"
    );
    assert!(report.time(Stage::Reduce) >= Duration::from_millis(2));
    report.mark(Stage::Select);
    assert!(report.time(Stage::Select) >= select, "a stage adds up");
    assert_eq!(report.grown((15, 26)), (5, 6));
    report.open((15, 26));
    for stage in [Stage::Select, Stage::Reduce, Stage::Update, Stage::Text] {
        assert_eq!(report.time(stage), Duration::ZERO, "open zeroes {stage:?}");
    }
    assert_eq!(report.grown((15, 26)), (0, 0));
    report.line("end", format_args!(" result=basis bytes=12"));
    let (text, sink_error) = report.finish();
    assert_eq!(sink_error, None, "a report without a sink");
    let read = lines(&text);
    let kinds: Vec<&str> = read.iter().map(|l| l.kind.as_str()).collect();
    assert_eq!(kinds, ["call", "read", "end"], "{text}");
    assert!(
        read[0].is("call", &[("entry", "groebner"), ("seed", "7")]),
        "{text}"
    );
    assert!(read[2].time >= 0.005, "{text}");
    assert!(
        read[2].time <= start.elapsed().as_secs_f64() + 1e-6,
        "{text}"
    );

    assert_eq!(
        crate::report::Secs(Duration::from_nanos(1_234_567_890)).to_string(),
        "1.234567"
    );
    assert_eq!(crate::report::Secs(Duration::ZERO).to_string(), "0.000000");
    assert_eq!(
        crate::report::Secs(Duration::from_micros(61_000_001)).to_string(),
        "61.000001"
    );
}

/// Whether the target is one whose processor `cpu` and `cpu-id` name from
/// what Linux shows; a machine may show neither.
const AARCH64_LINUX: bool = cfg!(all(target_arch = "aarch64", target_os = "linux"));

/// The `call` line's `cpu`: a value the line's grammar takes, on x86-64
/// always present, since every x86-64 part has the brand leaves.
#[test]
fn the_cpu_brand() {
    let brand = crate::report::cpu();
    if cfg!(target_arch = "x86_64") {
        assert!(brand.is_some(), "x86-64 has a brand string");
    } else if !AARCH64_LINUX {
        assert_eq!(brand, None);
    }
    if let Some(brand) = brand {
        assert!(!brand.is_empty(), "{brand:?}");
        assert!(
            !brand.contains(char::is_whitespace) && !brand.contains('=') && !brand.contains('\0'),
            "{brand:?}"
        );
    }
}

/// The identification of an aarch64 core from `MIDR_EL1` as sysfs writes it.
#[test]
fn a_midr() {
    let mut failed = Vec::new();
    for (register, want) in [
        // A Cortex-A76 r4p1, a Raspberry Pi 5's, and a Cortex-A72 r0p3.
        ("0x00000000414fd0b1\n", Some("0x41-0xd0b.4.1")),
        ("0x410fd083", Some("0x41-0xd08.0.3")),
        ("0x0", Some("0x00-0x000.0.0")),
        ("0x1414fd0b100000000", None),
        ("414fd0b1", None),
        ("0xgg", None),
        ("", None),
    ] {
        let got = crate::report::midr_id(register);
        if got.as_deref() != want {
            failed.push(format!("{register:?} gave {got:?}, want {want:?}"));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// The family, model, and stepping of a signature, against what
/// `/proc/cpuinfo` gives for the part.
#[test]
fn a_signature() {
    let mut failed = Vec::new();
    for (part, eax, want) in [
        (
            "Ryzen 7 PRO 7840U, family 0xF widened",
            0x00A7_0F41,
            [25, 116, 1],
        ),
        ("i7-14700K, family 6 widened", 0x000B_0671, [6, 183, 1]),
        ("family 5, extended model ignored", 0x000F_0543, [5, 4, 3]),
        (
            "Pentium 4, family 0xF, no extension",
            0x0000_0F29,
            [15, 2, 9],
        ),
        ("high bits ignored", 0xF000_0671, [6, 7, 1]),
    ] {
        let got = crate::report::signature(eax);
        if got != want {
            failed.push(format!("{part}: {eax:#010x} gave {got:?}, want {want:?}"));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// The name and, on RISC-V, the identification that `/proc/cpuinfo` holds.
#[test]
fn a_cpuinfo() {
    let riscv = "processor\t: 0\nuarch\t\t: sifive,u74-mc\nmvendorid\t: 0x489\n\
                 marchid\t\t: 0x8000000000000007\nmimpid\t\t: 0x4210427\n";
    let mut failed = Vec::new();
    for (text, name, id) in [
        (
            riscv,
            Some("sifive,u74-mc"),
            Some("0x489-0x8000000000000007.0x4210427"),
        ),
        (
            "cpu\t\t: POWER9, altivec supported\n",
            Some("POWER9,_altivec_supported"),
            None,
        ),
        (
            "cpu family\t: 6\nmodel name\t:\ncpu model\t: Loongson-3\n",
            Some("Loongson-3"),
            None,
        ),
        ("processor\t: 0\n", None, None),
        ("", None, None),
    ] {
        let got = (
            crate::report::cpuinfo_name(text),
            crate::report::riscv_cpuinfo_id(text),
        );
        if (got.0.as_deref(), got.1.as_deref()) != (name, id) {
            failed.push(format!("{text:?} gave {got:?}, want {name:?} and {id:?}"));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// The `call` line's `cpu-id`: on x86-64 always present, and
/// `<vendor>-<family>.<model>.<stepping>`.
#[test]
fn the_cpu_id() {
    let id = crate::report::cpu_id();
    if AARCH64_LINUX {
        if let Some(id) = id {
            assert!(id.starts_with("0x") && id.contains("-0x"), "{id:?}");
        }
    } else if cfg!(target_arch = "x86_64") {
        let id = id.expect("x86-64 has a vendor");
        let (vendor, numbers) = id.rsplit_once('-').unwrap_or_else(|| panic!("{id:?}"));
        assert!(!vendor.is_empty(), "{id:?}");
        assert!(
            !id.contains(char::is_whitespace) && !id.contains('=') && !id.contains('\0'),
            "{id:?}"
        );
        let numbers: Vec<&str> = numbers.split('.').collect();
        assert_eq!(numbers.len(), 3, "{id:?}");
        for n in numbers {
            n.parse::<u32>().unwrap_or_else(|e| panic!("{id:?}: {e}"));
        }
    } else {
        assert_eq!(id, None);
    }
}

/// The `call` line's `simd`: names joined by `,`, each one of `std`'s, none
/// twice; None off x86-64 and aarch64.
#[test]
fn the_simd() {
    let offered = crate::report::offered_names(&[("a", true), ("b", false), ("c", true)]);
    assert_eq!(offered.as_deref(), Some("a,c"));
    assert_eq!(crate::report::offered_names(&[("a", false)]), None);
    assert_eq!(crate::report::os(), Some(std::env::consts::OS));
    let simd = crate::report::simd();
    if !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
        assert_eq!(simd, None);
        return;
    }
    let Some(simd) = simd else { return };
    let names: Vec<&str> = simd.split(',').collect();
    let mut unique = names.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), names.len(), "{simd:?}");
    for name in names {
        assert!(
            !name.is_empty()
                && name
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '.'),
            "{simd:?}"
        );
    }
}

/// error-report.1: a text as a value of the grammar, its words joined by
/// `_`, whatever whitespace stood between them, and each `=` an `_`.
#[test]
fn a_field_value() {
    for (text, value) in [
        ("", ""),
        ("one", "one"),
        ("line 3: a degree", "line_3:_a_degree"),
        ("  lead\tand\ntrail  ", "lead_and_trail"),
        ("a=b c==d", "a_b_c__d"),
        ("ℚ über GF(p)\u{200b} x", "ℚ_über_GF(p)\u{200b}_x"),
    ] {
        assert_eq!(field_value(text), value, "{text:?}");
    }
}

/// A writer whose bytes the test reads back.
/// `record_guard_tests.rs` takes it too.
#[derive(Clone, Default)]
pub(crate) struct Shared(Arc<Mutex<Vec<u8>>>);

impl Shared {
    pub(crate) fn text(&self) -> String {
        String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
    }
}

impl io::Write for Shared {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// error-report.1: a call that returns an error ends the report on its sink
/// with the `error` line, its message one value; with the report off the
/// sink hears nothing; an error before the call's budget, which holds no
/// report yet, is written by a report of its own.
#[test]
fn the_error_line() {
    let overflow = "x\n7\nx^2147483648\n";
    for report in [true, false] {
        let sink = Shared::default();
        let mut params = Params::new(MonomialOrder::Grevlex, Threads::Count(NonZeroUsize::MIN), 1);
        params.options.report = report;
        params.options.report_sink = Some(ReportSink::new(sink.clone()));
        let got = crate::groebner(overflow, &params);
        let at = Some(BadGenerator::new(0, "x^2147483648"));
        assert_eq!(got, Err(Error::Overflow { at }));
        if !report {
            assert_eq!(sink.text(), "", "the report off");
            continue;
        }
        let l = lines(&sink.text());
        assert_eq!(l.first().map(|l| l.kind.as_str()), Some("call"), "{l:?}");
        assert_eq!(
            l.first().and_then(|l| l.get("version")),
            Some(VERSION),
            "{l:?}"
        );
        let last = l.last().expect("a line");
        assert!(
            last.is(
                "error",
                &[
                    ("error", "Overflow"),
                    (
                        "message",
                        "a_degree_past_the_widest_monomial_format_in_generator_0:_x^2147483648"
                    )
                ]
            ),
            "{last:?}"
        );
    }
    let sink = Shared::default();
    let mut params = Params::new(MonomialOrder::Grevlex, Threads::Count(NonZeroUsize::MIN), 1);
    params.options.report = true;
    params.options.report_sink = Some(ReportSink::new(sink.clone()));
    report_error(None, &params, Some(Instant::now()), &Error::Memory);
    let l = lines(&sink.text());
    assert_eq!(l.len(), 1, "{l:?}");
    assert!(
        l[0].is(
            "error",
            &[
                ("error", "Memory"),
                (
                    "message",
                    "a_memory_ceiling_where_the_global_allocator_is_not_grobx::Allocator"
                )
            ]
        ),
        "{l:?}"
    );
}

/// error-report.4, .6: while a call watches, a request of `REPORTED` bytes
/// or more, served by `alloc`, `alloc_zeroed`, or `realloc`, and a refused
/// one are `alloc` lines on its sink, each with its stack on Linux; a
/// request below `REPORTED` is none, and no request is one before the watch
/// or after it. hard-memory-ceiling.6: under a limit, a request or a growth
/// of `ANNOUNCED` bytes that `room` did not announce is a line with
/// `announced=no`, and one it announced, or one below `ANNOUNCED`, none.
/// The blocks of `REPORTED` bytes are never written, so they take no memory.
#[test]
fn the_alloc_lines() {
    let sink = Shared::default();
    let below = Layout::from_size_align(REPORTED - 1, 8).unwrap();
    let large = Layout::from_size_align(REPORTED, 8).unwrap();
    let refused = Layout::from_size_align(1 << 62, 8).unwrap();
    // SAFETY: each block is freed at the layout it was served at.
    let unwatched = |sink: &Shared| unsafe {
        let before = sink.text();
        let p = Allocator.alloc(large);
        assert!(!p.is_null());
        Allocator.dealloc(p, large);
        assert_eq!(sink.text(), before, "a request heard without a watch");
    };
    unwatched(&sink);
    let start = Instant::now();
    let watch = watch(Watched {
        report: Some((start, ReportSink::new(sink.clone()))),
        ..Watched::default()
    });
    // SAFETY: each block is freed at the layout it was served or last
    // resized at.
    unsafe {
        let p = Allocator.alloc(below);
        assert!(!p.is_null());
        Allocator.dealloc(p, below);
        assert_eq!(sink.text(), "", "a request below REPORTED heard");
        let p = Allocator.alloc(large);
        assert!(!p.is_null());
        let grown = Allocator.realloc(p, large, REPORTED + 4096);
        assert!(!grown.is_null());
        Allocator.dealloc(grown, Layout::from_size_align(REPORTED + 4096, 8).unwrap());
        let p = Allocator.alloc_zeroed(large);
        assert!(!p.is_null());
        Allocator.dealloc(p, large);
        // An allocation whose result is only compared with null may be
        // elided, the comparison folded to non-null: the test profile's
        // optimizer did so (log 0116-1, _Step 5_). The result passes
        // through `black_box`, so the request is made.
        let p = std::hint::black_box(Allocator.alloc(refused));
        assert!(p.is_null(), "2^62 bytes served");
    }
    drop(watch);
    unwatched(&sink);
    let limited = crate::blocks::watch(Watched {
        report: Some((start, ReportSink::new(sink.clone()))),
        limit: Some(usize::MAX),
        ..Watched::default()
    });
    let small = Layout::from_size_align(ANNOUNCED - 1, 8).unwrap();
    let announce = Layout::from_size_align(ANNOUNCED, 8).unwrap();
    // SAFETY: each block is freed at the layout it was served or last
    // resized at.
    unsafe {
        let p = std::hint::black_box(Allocator.alloc(small));
        assert!(!p.is_null());
        Allocator.dealloc(p, small);
        let p = std::hint::black_box(Allocator.alloc(announce));
        assert!(!p.is_null());
        let grown = std::hint::black_box(Allocator.realloc(p, announce, 2 * ANNOUNCED));
        assert!(!grown.is_null());
        Allocator.dealloc(grown, Layout::from_size_align(2 * ANNOUNCED, 8).unwrap());
        assert!(
            room(ANNOUNCED).is_ok(),
            "no room under a limit of usize::MAX"
        );
        let p = std::hint::black_box(Allocator.alloc(announce));
        assert!(!p.is_null());
        Allocator.dealloc(p, announce);
    }
    drop(limited);
    let l = lines(&sink.text());
    let large = REPORTED.to_string();
    let announced = ANNOUNCED.to_string();
    let expected: [&[(&str, &str)]; 6] = [
        &[("kind", "alloc"), ("bytes", &large), ("result", "served")],
        &[
            ("kind", "realloc"),
            ("bytes", &(REPORTED + 4096).to_string()),
            ("from", &large),
            ("result", "served"),
        ],
        &[("kind", "zeroed"), ("bytes", &large), ("result", "served")],
        &[
            ("kind", "alloc"),
            ("bytes", &(1_u64 << 62).to_string()),
            ("result", "refused"),
        ],
        &[
            ("kind", "alloc"),
            ("bytes", &announced),
            ("result", "served"),
            ("announced", "no"),
        ],
        &[
            ("kind", "realloc"),
            ("bytes", &(2 * ANNOUNCED).to_string()),
            ("from", &announced),
            ("result", "served"),
            ("announced", "no"),
        ],
    ];
    assert_eq!(l.len(), expected.len(), "{l:?}");
    for (line, fields) in l.iter().zip(expected) {
        assert!(line.is("alloc", fields), "{line:?}");
        let stack = line.get("stack");
        if cfg!(all(target_os = "linux", target_env = "gnu")) {
            let stack = stack.expect("a stack on Linux");
            assert!(stack.split(',').all(|f| f.contains("0x")), "{stack}");
            assert!(stack.contains("+0x"), "no frame in an object: {stack}");
        } else {
            assert_eq!(stack, None, "{line:?}");
        }
    }
}

/// The `end` line's resident sets: in a child process of this test binary,
/// which runs this test alone, 64 MiB written after the report began raise
/// the peak above the start by at least that much. The parent runs the
/// child.
#[test]
fn the_resident_sets() {
    if !measures_here("report_tests::the_resident_sets") {
        return;
    }
    let report = Report::new(Instant::now(), None);
    let size = 64 << 20;
    let block = vec![1u8; size];
    let (start, peak) = report
        .rss()
        .expect("the resident set and its peak are readable here");
    assert!(start > 0, "no resident set at the start");
    assert!(
        peak - start >= u64::try_from(size).unwrap(),
        "peak {peak} start {start} below {size}"
    );
    drop(std::hint::black_box(block));
}

/// Test 2, call-report.4: the budget counts the units spent as subtracted
/// and as added, apart from those spent otherwise, across full checks.
#[test]
fn the_budget_counts_its_row_operations() {
    let mut b = budget();
    b.set_work(100);
    assert_eq!(b.counts(), (0, 0));
    let mut want = (0u64, 0u64);
    let mut all = 0u64;
    for k in 0..1000usize {
        let units = 1 + k % 37;
        match k % 3 {
            0 => {
                b.spend(units, Site::Row).unwrap();
            }
            1 => {
                b.spend_subtracted(units, Site::Row).unwrap();
                want.0 += units as u64;
            }
            _ => {
                b.spend_added(units, Site::Row).unwrap();
                want.1 += units as u64;
            }
        }
        all += units as u64;
    }
    assert_eq!(b.counts(), want);
    assert_eq!(b.spent(), all, "every unit is spent");
    assert!(b.checks() > 100, "the counts cross full checks");
}

/// `after_round` on a new or given `Handover`, with a `divisible` that
/// returns `n`, and what its tests read.
fn read(
    h: &mut Handover,
    early: bool,
    gap: bool,
    (made, zeros, n): (usize, usize, usize),
) -> (
    bool,
    Option<bool>,
    Option<bool>,
    Option<bool>,
    Option<usize>,
) {
    let handed = h.after_round(early, gap, made, zeros, || Ok(n)).unwrap();
    let t = h.tests();
    (handed, t.early, t.gap, t.outgrown, t.divisible)
}

/// Test 4, call-report.12: what `Handover::after_round` records of the
/// tests that read a round, by handover-eight-threads.1 and handover-time.2
/// to .5 and .7: the early test
/// reads the early round, the gap
/// test the gap round where the early test stayed, the outgrown test
/// every round that made an element where neither handed over
/// (outgrown-round-size.4), and the count where a test reads it. Every
/// `Handover` here is one whose plain run would reduce each row alone.
#[test]
fn the_handover_records_its_tests() {
    // No test reads a round that made no element.
    let mut h = Handover::new(false, EARLY_ZEROS);
    assert_eq!(
        read(&mut h, false, false, (0, 0, 0)),
        (false, None, None, None, None)
    );
    // The outgrown test reads a small round that is neither early nor a
    // gap round: 99 in 99 hand over.
    assert_eq!(
        read(
            &mut Handover::new(false, EARLY_ZEROS),
            false,
            false,
            (99, 1, 99)
        ),
        (true, None, None, Some(true), Some(99))
    );
    // A round of 100 elements: 79 in 100 stay, 80 hand over.
    assert_eq!(
        read(&mut h, false, false, (100, 0, 79)),
        (false, None, None, Some(false), Some(79))
    );
    assert_eq!(
        read(&mut h, false, false, (100, 0, 80)),
        (true, None, None, Some(true), Some(80))
    );
    // The early round: too few zeros hand over before the count.
    let mut h = Handover::new(false, EARLY_ZEROS);
    assert_eq!(
        read(&mut h, true, false, (100, 24, 100)),
        (true, Some(true), None, None, None)
    );
    // The early round stays, and the outgrown test reads the same count.
    let mut h = Handover::new(false, EARLY_ZEROS);
    assert_eq!(
        read(&mut h, true, false, (100, 34, 60)),
        (false, Some(false), None, Some(false), Some(60))
    );
    // A second early round: the early test reads no more.
    assert_eq!(
        read(&mut h, true, false, (100, 34, 61)),
        (false, None, None, Some(false), Some(61))
    );
    // The gap round: fewer zeros than half the elements hand over.
    let mut h = Handover::new(false, EARLY_ZEROS);
    assert_eq!(
        read(&mut h, false, true, (100, 49, 0)),
        (true, None, Some(true), None, None)
    );
    // Half of them stay unless more than 6 in 10 are divisible, and the
    // outgrown test reads the same count.
    let mut h = Handover::new(false, EARLY_ZEROS);
    assert_eq!(
        read(&mut h, false, true, (99, 50, 59)),
        (false, None, Some(false), Some(false), Some(59))
    );
    // The gap round decides once: the gap test reads no more, and the
    // outgrown test hands over.
    assert_eq!(
        read(&mut h, false, true, (99, 0, 99)),
        (true, None, None, Some(true), Some(99))
    );
    let mut h = Handover::new(false, EARLY_ZEROS);
    assert_eq!(
        read(&mut h, false, true, (99, 50, 60)),
        (true, None, Some(true), None, Some(60))
    );
    // One round both early and the gap round: the early test first, then
    // the gap test, then the outgrown test, on one count.
    let mut h = Handover::new(false, EARLY_ZEROS);
    assert_eq!(
        read(&mut h, true, true, (100, 50, 60)),
        (false, Some(false), Some(false), Some(false), Some(60))
    );
}

/// A call on every thread with the checker at an error bound: its `call` line says `threads=all`
/// and `checker=bounded`, and its `check` line `mode=bounded` with the bound.
#[test]
fn the_report_names_all_threads_and_the_bounded_checker() {
    let mut params = Params::new(MonomialOrder::Grevlex, Threads::All, 1);
    params.options.cofactors = true;
    params.options.checker = Some(CheckerMode::from_error(1e-20).unwrap());
    params.options.report = true;
    if built(&params).is_err() {
        return;
    }
    let outcome = groebner("x,y\n65521\nx^2+y,\nx*y+1\n", &params).expect("the call");
    let lines = report(&outcome);
    let call = lines
        .iter()
        .find(|l| l.kind == "call")
        .expect("a call line");
    assert_eq!(call.get("threads"), Some("all"), "{lines:?}");
    assert_eq!(call.get("checker"), Some("bounded"), "{lines:?}");
    assert_eq!(call.get("error"), Some("1e-20"), "{lines:?}");
    let check = lines
        .iter()
        .find(|l| l.kind == "check")
        .expect("a check line");
    assert_eq!(check.get("mode"), Some("bounded"), "{lines:?}");
    assert_eq!(check.get("error"), Some("1e-20"), "{lines:?}");
}
